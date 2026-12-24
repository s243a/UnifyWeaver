# SPDX-License-Identifier: MIT OR Apache-2.0
"""Model sources: a checkpoint, or a tiny random model built from a config.

Every source is first resolved to a local directory, whose weight and
tokenizer files are hashed; the model is then loaded from that directory
with `AutoModel` (the base model, no language-model head: the
[tokens, vocab] logits are never computed).

- `checkpoint`: a hub name or local path, with a required `revision`.
  `sha256` is the sha256 of the sorted JSON map {weight file name: sha256
  of its bytes} (the per-file hashes are recorded too); it is verified
  when given;
  when absent the computed value is recorded with `sha256_verified:
  false`. Untested in this repository (no hub access in CI): it is the
  path the Colab configs use.
- `tiny_random`: a few-layer model of the same family with random
  weights and a byte-level BPE (decoder) or WordPiece (BERT) tokenizer
  trained on the fixture's texts. Used by the tests and the CPU configs.
  Nothing is downloaded.
"""

import hashlib
import os
from pathlib import Path

from .common import sha256_file, sha256_json

WEIGHT_SUFFIXES = (".safetensors", ".bin")
SNAPSHOT_PATTERNS = ["*.json", "*.safetensors", "*.txt", "*.model"]
PLACEHOLDER = "PIN_ME"


def is_pinned(source):
    """A checkpoint source is pinned when it names a 40-hex commit and both
    hashes (weights and tokenizer). tiny_random sources need no pin."""
    import re
    if source.get("kind") != "checkpoint":
        return True
    rev = str(source.get("revision") or "")
    return bool(re.fullmatch(r"[0-9a-f]{40}", rev)) and \
        all(source.get(k) and source.get(k) != PLACEHOLDER for k in ("sha256", "tokenizer_sha256"))


def dir_hashes(local):
    """(weights sha256, tokenizer sha256) of a local model directory."""
    w, t, _, _ = _dir_hashes(local)
    return w, t
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "vocab.txt",
                   "vocab.json", "merges.txt", "special_tokens_map.json")


def _dir_hashes(local):
    local = Path(local)
    weights = {p.name: sha256_file(p) for p in sorted(local.iterdir())
               if p.suffix in WEIGHT_SUFFIXES}
    toks = {p.name: sha256_file(p) for p in sorted(local.iterdir())
            if p.name in TOKENIZER_FILES}
    return sha256_json(weights), sha256_json(toks), weights, toks


def _train_tokenizer(texts, family, out_dir):
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers, decoders, normalizers
    from transformers import PreTrainedTokenizerFast
    if family == "qwen2":
        tok = Tokenizer(models.BPE())
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tok.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(vocab_size=300, special_tokens=["<|endoftext|>"],
                                      initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
        tok.train_from_iterator(texts, trainer)
        fast = PreTrainedTokenizerFast(tokenizer_object=tok, eos_token="<|endoftext|>",
                                       pad_token="<|endoftext|>")
    elif family == "bert":
        tok = Tokenizer(models.WordPiece(unk_token="[UNK]"))
        tok.normalizer = normalizers.BertNormalizer(lowercase=True)
        tok.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
        trainer = trainers.WordPieceTrainer(
            vocab_size=300, special_tokens=["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"])
        tok.train_from_iterator(texts, trainer)
        from tokenizers.processors import TemplateProcessing
        tok.post_processor = TemplateProcessing(
            single="[CLS] $A [SEP]", special_tokens=[("[CLS]", tok.token_to_id("[CLS]")),
                                                     ("[SEP]", tok.token_to_id("[SEP]"))])
        fast = PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="[UNK]",
                                       pad_token="[PAD]", cls_token="[CLS]",
                                       sep_token="[SEP]", eos_token="[SEP]")
    else:
        raise ValueError(f"unknown tiny family {family!r}")
    fast.save_pretrained(out_dir)
    return fast


def build_tiny_random(spec, texts, cache_dir):
    """Build (or reuse) a tiny random model + tokenizer in a local directory."""
    import torch
    from transformers import BertConfig, BertModel, Qwen2Config, Qwen2Model
    family = spec["family"]
    key = sha256_json({"spec": spec, "texts": sorted(set(texts))})[:16]
    out = Path(cache_dir) / f"tiny_{family}_{key}"
    if (out / "config.json").exists():
        return out
    out.mkdir(parents=True, exist_ok=True)
    tok = _train_tokenizer(sorted(set(texts)), family, out)
    torch.manual_seed(int(spec.get("seed", 0)))
    hidden = int(spec.get("hidden", 32))
    layers = int(spec.get("layers", 3))
    heads = int(spec.get("heads", 4))
    if family == "qwen2":
        cfg = Qwen2Config(vocab_size=len(tok), hidden_size=hidden,
                          intermediate_size=int(spec.get("intermediate", 2 * hidden)),
                          num_hidden_layers=layers, num_attention_heads=heads,
                          num_key_value_heads=int(spec.get("kv_heads", 2)),
                          max_position_embeddings=256, tie_word_embeddings=True,
                          eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id)
        model = Qwen2Model(cfg)
    else:
        cfg = BertConfig(vocab_size=len(tok), hidden_size=hidden,
                         intermediate_size=int(spec.get("intermediate", 4 * hidden)),
                         num_hidden_layers=layers, num_attention_heads=heads,
                         max_position_embeddings=256, pad_token_id=tok.pad_token_id,
                         hidden_dropout_prob=0.0, attention_probs_dropout_prob=0.0)
        model = BertModel(cfg, add_pooling_layer=False)
    model.save_pretrained(out, safe_serialization=True)
    return out


def resolve_source(source, texts=(), cache_dir=None):
    """Return (local_dir, source record) for a `source:` config entry."""
    kind = source.get("kind")
    cache_dir = cache_dir or os.environ.get("QES_CACHE", "outputs/model_cache")
    if kind == "tiny_random":
        local = build_tiny_random(source, list(texts), cache_dir)
        rec = {"kind": kind, "family": source["family"], "spec": source,
               "revision": "tiny_random"}
    elif kind == "checkpoint":
        if not source.get("revision"):
            raise ValueError("checkpoint source needs a pinned revision")
        path = source["path"]
        if Path(path).is_dir():
            local = Path(path)
        else:  # hub name: needs network; untested here
            from huggingface_hub import snapshot_download
            local = Path(snapshot_download(path, revision=source["revision"],
                                           allow_patterns=SNAPSHOT_PATTERNS))
        rec = {"kind": kind, "path": path, "revision": source["revision"],
               # hub snapshots live in .../snapshots/<commit>; a branch name such
               # as 'main' is allowed for hands-off runs, the commit is recorded.
               "resolved_commit": local.name if local.parent.name == "snapshots" else None,
               "revision_pinned": len(str(source["revision"])) == 40}
    else:
        raise ValueError(f"unknown model source kind {kind!r}")
    weights_hash, tok_hash, weights, toks = _dir_hashes(local)
    expected = source.get("sha256")
    if expected and expected != weights_hash:
        raise ValueError(f"weights sha256 {weights_hash} != declared {expected}")
    rec.update({"local_dir": str(local), "sha256": weights_hash,
                "sha256_verified": bool(expected), "weight_files": weights,
                "tokenizer_sha256": tok_hash,
                "tokenizer_sha256_verified": bool(source.get("tokenizer_sha256"))
                and source.get("tokenizer_sha256") == tok_hash,
                "tokenizer_files": toks})
    if source.get("tokenizer_sha256") and source["tokenizer_sha256"] != tok_hash:
        raise ValueError("tokenizer sha256 does not match the declared value")
    return local, rec


def load_tokenizer(local):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(str(local))


def load_model(local, dtype="fp32", quantization=None, device="cpu"):
    """Load the base model (no LM head) in a dtype, optionally quantized.

    quantization: None | {'type': 'nf4', ...} (bitsandbytes) |
    {'type': 'standin_nf4', ...} (fake quantization, see quantize.py).
    """
    import torch
    from transformers import AutoModel
    from .common import torch_dtype
    from . import quantize as qz
    qtype = (quantization or {}).get("type", "none")
    if qtype == "nf4":
        model = qz.load_bnb_nf4(local, quantization, device)
    else:
        model = AutoModel.from_pretrained(str(local), dtype=torch_dtype(dtype))
        model.to(device)
        if qtype == "standin_nf4":
            qz.standin_nf4_(model, quantization)
            model.to(torch_dtype(dtype))
        elif qtype != "none":
            raise ValueError(f"unknown quantization {qtype!r}")
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model
