# SPDX-License-Identifier: MIT OR Apache-2.0
"""The encoder contract (proposal, "The contract"; #4478 `encoder/2`).

Every choice that turns hidden states into one vector is declared here
and hashed: layer, final norm, pooling, end-of-text rule, padding side,
max tokens, truncation, prefixes/template, normalization and the
centering vector per role. Pooling, centering and normalization run in
fp32 whatever the model dtype.

Layers are hooked: a forward hook on the chosen decoder/encoder layer
keeps that layer's output only. The library's all-layer hidden-state
output is never requested (it would hold every layer at once). Layer
numbering is 1-based like the library's hidden_states tuple: layer k is
the output of block k, `last` is the last block. A hooked block output
is BEFORE the final RMSNorm; `final_norm: true` applies the model's
final norm to it (so layer=last, final_norm=true equals the library's
last hidden state, which a test asserts).
"""

from dataclasses import asdict, dataclass, field

import numpy as np

from .common import sha256_array, sha256_json

POOLINGS = ("last_token", "mean", "position_weighted")
NORMALIZE = ("center_then_l2", "l2", "none")
ROLES = ("query", "document")


@dataclass(frozen=True)
class Contract:
    dim: int
    layer: object = "last"            # 'last' or int k in 1..L
    final_norm: bool = True
    pooling: str = "last_token"       # #4478 step D default
    eos: str = "append"               # 'append' | 'none'
    padding: str = "right"            # 'right' | 'left'
    normalize: str = "center_then_l2"
    max_tokens: int = 64
    truncate: str = "right"           # cut the end ('right') or the start ('left')
    prefix: dict = field(default_factory=lambda: {"query": "", "document": ""})
    template: dict = field(default_factory=dict)   # role -> "...{text}..."
    add_special_tokens: bool = False  # BERT-style [CLS]/[SEP]; false for the decoder

    def __post_init__(self):
        if self.pooling not in POOLINGS:
            raise ValueError(f"pooling must be one of {POOLINGS}")
        if self.normalize not in NORMALIZE:
            raise ValueError(f"normalize must be one of {NORMALIZE}")
        if self.eos not in ("append", "none"):
            raise ValueError("eos must be append or none")
        if self.padding not in ("right", "left"):
            raise ValueError("padding must be right or left")
        if self.truncate not in ("right", "left"):
            raise ValueError("truncate must be right or left")
        if self.layer != "last" and not (isinstance(self.layer, int) and self.layer >= 1):
            raise ValueError("layer must be 'last' or an int >= 1")
        if self.max_tokens < 2:
            raise ValueError("max_tokens must be >= 2")

    def to_dict(self):
        return asdict(self)

    def contract_hash(self, centering_hashes=None):
        """Hash of the contract plus the centering-vector hash per role."""
        return sha256_json({"contract": self.to_dict(),
                            "centering": centering_hashes or {}})

    def replace(self, **kw):
        d = self.to_dict()
        d.update(kw)
        return Contract(**d)


def contract_from_config(cfg):
    return Contract(**cfg)


# --- model structure ---------------------------------------------------

def blocks_of(model):
    """The transformer blocks, for the two families used here."""
    if hasattr(model, "layers"):                           # Qwen2Model
        return list(model.layers)
    if hasattr(model, "encoder") and hasattr(model.encoder, "layer"):   # BertModel
        return list(model.encoder.layer)
    raise TypeError(f"don't know the blocks of {type(model).__name__}")


def final_norm_of(model):
    norm = getattr(model, "norm", None)
    if norm is None:
        raise ValueError(f"{type(model).__name__} has no final norm; declare final_norm: false")
    return norm


def resolve_layer(contract, model):
    n = len(blocks_of(model))
    k = n if contract.layer == "last" else contract.layer
    if not 1 <= k <= n:
        raise ValueError(f"layer {k} not in 1..{n}")
    return k


def _block_output(out):
    return out[0] if isinstance(out, (tuple, list)) else out


# --- tokenization --------------------------------------------------------

@dataclass
class TokenTable:
    """frozen_tokens/2 for one role: int32 [N, L] ids, lengths, truncation."""
    ids: np.ndarray
    lengths: np.ndarray
    truncated: np.ndarray
    pad_id: int

    def table_hash(self):
        return sha256_json({"ids": sha256_array(self.ids),
                            "lengths": sha256_array(self.lengths)})

    @property
    def truncation_fraction(self):
        return float(self.truncated.mean()) if len(self.truncated) else 0.0


def tokenize(contract, tokenizer, texts, role):
    if role not in ROLES:
        raise ValueError(f"role must be one of {ROLES}")
    eos_id = tokenizer.eos_token_id
    if contract.eos == "append" and eos_id is None:
        raise ValueError("eos: append, but the tokenizer has no end-of-text token")
    budget = contract.max_tokens - (1 if contract.eos == "append" else 0)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos_id
    if pad_id is None:
        raise ValueError("tokenizer has neither a pad nor an end-of-text token")
    tmpl = contract.template.get(role)
    rows, trunc = [], []
    for text in texts:
        if tmpl:
            text = tmpl.format(text=text)
        text = contract.prefix.get(role, "") + text
        full = tokenizer(text, add_special_tokens=contract.add_special_tokens)["input_ids"]
        if len(full) > budget:
            trunc.append(True)
            if contract.add_special_tokens:
                tokenizer.truncation_side = contract.truncate
                full = tokenizer(text, add_special_tokens=True, truncation=True,
                                 max_length=budget)["input_ids"]
            else:
                full = full[:budget] if contract.truncate == "right" else full[-budget:]
        else:
            trunc.append(False)
        if contract.eos == "append":
            full = list(full) + [eos_id]
        if not full:
            raise ValueError(f"text {text!r} has no tokens under this contract "
                             f"(eos: none); last_token and mean pooling need at least one")
        rows.append(full)
    length = max(1, max((len(r) for r in rows), default=1))
    ids = np.full((len(rows), length), pad_id, dtype=np.int32)
    for i, r in enumerate(rows):
        if contract.padding == "right":
            ids[i, :len(r)] = r
        else:
            ids[i, length - len(r):] = r
    lengths = np.array([len(r) for r in rows], dtype=np.int32)
    return TokenTable(ids, lengths, np.array(trunc, dtype=bool), int(pad_id))


def batch_tensors(contract, table, rows, device):
    """Ids, mask and (for left padding) position ids for some table rows.

    Rows are cut to the longest length in the batch, from the padded side.
    """
    import torch
    ids = table.ids[rows]
    lengths = table.lengths[rows]
    width = int(lengths.max())
    ids = ids[:, :width] if contract.padding == "right" else ids[:, ids.shape[1] - width:]
    pos = np.arange(width)[None, :]
    if contract.padding == "right":
        mask = pos < lengths[:, None]
    else:
        mask = pos >= (width - lengths)[:, None]
    ids_t = torch.as_tensor(ids, dtype=torch.long, device=device)
    mask_t = torch.as_tensor(mask.astype(np.int64), device=device)
    position_ids = None
    if contract.padding == "left":
        position_ids = (mask_t.cumsum(-1) - 1).clamp(min=0)
    return ids_t, mask_t, position_ids


# --- forward with hooks, pooling, normalization ----------------------------

class StopForward(Exception):
    """Raised by the hook once the chosen layer has run (blocks above it
    neither run nor, with adapters, receive gradients)."""


class LayerCapture:
    """Forward hooks: keep the chosen layer's output; optionally record the
    largest |value| of every block (for the fp16 health check) without
    keeping those tensors. Without the health record, the forward stops
    at the chosen layer."""

    def __init__(self, model, layer_k, record_absmax=False):
        self.blocks = blocks_of(model)
        self.k = layer_k
        self.stop = not record_absmax and layer_k < len(self.blocks)
        self.kept = None
        self.absmax = [0.0] * len(self.blocks) if record_absmax else None
        self.nonfinite = [False] * len(self.blocks) if record_absmax else None
        self.handles = []
        for i, block in enumerate(self.blocks, 1):
            if i == layer_k or record_absmax:
                self.handles.append(block.register_forward_hook(self._hook(i)))

    def _hook(self, i):
        def hook(module, args, out):
            h = _block_output(out)
            if self.absmax is not None:
                hd = h.detach()
                finite = bool(hd.isfinite().all())
                self.nonfinite[i - 1] |= not finite
                m = float(hd.float().abs().nan_to_num(posinf=float("inf")).max())
                self.absmax[i - 1] = max(self.absmax[i - 1], m)
            if i == self.k:
                self.kept = h
                if self.stop:
                    raise StopForward()
        return hook

    def close(self):
        for h in self.handles:
            h.remove()
        self.handles = []


def pool(contract, hidden, mask):
    """[B, T, D] (any dtype) -> [B, D] fp32."""
    import torch
    h = hidden.float()
    m = mask.to(h.dtype)
    if contract.pooling == "mean":
        return (h * m[..., None]).sum(1) / m.sum(1, keepdim=True).clamp(min=1.0)
    if contract.pooling == "position_weighted":
        # SGPT-style: real token i (1-based, counting real tokens only) of n
        # gets weight i / (1 + ... + n); padding gets 0, on either side.
        pos = torch.cumsum(m, dim=1) * m
        w = pos / pos.sum(1, keepdim=True).clamp(min=1.0)
        return (h * w[..., None]).sum(1)
    if contract.padding == "right":
        last = mask.long().sum(1) - 1
    else:
        last = torch.full((h.shape[0],), h.shape[1] - 1, dtype=torch.long, device=h.device)
    return h[torch.arange(h.shape[0], device=h.device), last]


def normalize(contract, pooled, center=None):
    """fp32 centering (fixed vector per role) then L2, as declared."""
    import torch
    v = pooled.float()
    if contract.normalize == "center_then_l2":
        if center is None:
            raise ValueError("center_then_l2 needs the role's centering vector")
        v = v - torch.as_tensor(center, dtype=torch.float32, device=v.device)
    if contract.normalize in ("center_then_l2", "l2"):
        v = v / v.norm(dim=-1, keepdim=True).clamp(min=1e-12)
    return v


def forward_pooled(contract, model, ids, mask, position_ids=None, capture_absmax=False):
    """Run the model with hooks; return (pooled fp32 [B, D], capture)."""
    k = resolve_layer(contract, model)
    cap = LayerCapture(model, k, record_absmax=capture_absmax)
    try:
        kw = {"input_ids": ids, "attention_mask": mask}
        if position_ids is not None:
            kw["position_ids"] = position_ids
        model(**kw)
    except StopForward:
        pass
    finally:
        cap.close()
    h = cap.kept
    if contract.final_norm:
        h = final_norm_of(model)(h)
    pooled = pool(contract, h, mask)
    return pooled, cap
