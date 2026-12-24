# SPDX-License-Identifier: MIT OR Apache-2.0
"""Quantization of the encoder's base weights.

- `nf4`: bitsandbytes NF4 through transformers' BitsAndBytesConfig
  (double quantization, block size, compute dtype recorded). This is the
  real QLoRA base. If bitsandbytes or its kernels cannot run here,
  `bnb_nf4_available()` says why and callers skip cleanly.
- `standin_nf4`: **a STAND-IN, not NF4 as bitsandbytes runs it.** Each
  linear weight inside the transformer blocks is fake-quantized in
  place: per block of `block_size` values, scaled by the block's absmax,
  rounded to the nearest of the 16 NF4 code values, and dequantized back
  to the model dtype. No double quantization, no packed storage, no
  memory saving, and the embedding is untouched. It exists so the 2 x 2
  grid and QLoRA code paths can be exercised where bitsandbytes cannot
  run; any result it produces is labelled `standin_nf4` in the manifest
  and the record and must not be reported as an NF4 result.
"""

# The 16 NF4 code values (QLoRA paper; bitsandbytes get_4bit_type('nf4')).
NF4_CODE = [-1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453,
            -0.28444138169288635, -0.18477343022823334, -0.09105003625154495, 0.0,
            0.07958029955625534, 0.16093020141124725, 0.24611230194568634,
            0.33791524171829224, 0.44070982933044434, 0.5626170039176941,
            0.7229568362236023, 1.0]

STANDIN_LABEL = "standin_nf4 (fake-quantized NF4 codebook; NOT bitsandbytes NF4)"


def quant_manifest(q):
    """The quantization field for a table manifest / run record."""
    q = q or {"type": "none"}
    t = q.get("type", "none")
    if t == "none":
        return {"type": "none"}
    out = {"type": t, "double_quant": bool(q.get("double_quant", t == "nf4")),
           "block_size": int(q.get("block_size", 64)),
           "compute_dtype": q.get("compute_dtype", "fp16")}
    if t == "standin_nf4":
        out["label"] = STANDIN_LABEL
        out["double_quant"] = False
    return out


def bnb_nf4_available(device="cpu"):
    """(ok, reason). Tries a tiny NF4 matmul on the device.

    QES_FORCE_NO_BNB=1 reports NF4 as unavailable (tests of the skip and
    stand-in paths)."""
    import os
    if os.environ.get("QES_FORCE_NO_BNB") == "1":
        return False, "forced unavailable by QES_FORCE_NO_BNB=1"
    try:
        import torch
        import bitsandbytes as bnb
    except Exception as exc:  # ImportError or a broken native library
        return False, f"bitsandbytes not importable: {exc}"
    try:
        lin = bnb.nn.Linear4bit(64, 16, bias=False, compute_dtype=torch.float32,
                                quant_type="nf4")
        lin.weight = bnb.nn.Params4bit(torch.randn(16, 64), requires_grad=False,
                                       quant_type="nf4")
        lin = lin.to(device)
        y = lin(torch.randn(2, 64, device=device))
        if not bool(torch.isfinite(y).all()):
            return False, "bitsandbytes NF4 matmul gave non-finite output"
    except Exception as exc:
        return False, f"bitsandbytes NF4 cannot run on {device}: {exc}"
    return True, f"bitsandbytes {bnb.__version__} NF4 runs on {device}"


def load_bnb_nf4(local, q, device):
    import torch
    from transformers import AutoModel, BitsAndBytesConfig
    from .common import torch_dtype
    ok, why = bnb_nf4_available(str(device))
    if not ok:
        raise RuntimeError(why)
    cfg = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=bool(q.get("double_quant", True)),
        bnb_4bit_compute_dtype=torch_dtype(q.get("compute_dtype", "fp16")))
    if int(q.get("block_size", 64)) != 64:
        raise ValueError("bitsandbytes via transformers uses block size 64 for NF4")
    dev = torch.device(device)
    device_map = {"": dev.index if dev.type == "cuda" else "cpu"}
    model = AutoModel.from_pretrained(str(local), quantization_config=cfg,
                                      device_map=device_map,
                                      dtype=torch_dtype(q.get("compute_dtype", "fp16")))
    if dev.type == "cpu":
        # bitsandbytes repacks NF4 weights into an inference-only CPU layout
        # on the first eval forward, after which training fails. Keep the
        # standard layout so the same model serves tables and QLoRA steps.
        for mod in model.modules():
            if isinstance(mod, bnb_nn().Linear4bit):
                mod.support_avx512bf16_for_cpu = False
    return model


def bnb_nn():
    import bitsandbytes as bnb
    return bnb.nn


def fake_nf4(weight, block_size=64):
    """Fake NF4 quantization of one tensor (fp32 math); same shape and dtype."""
    import torch
    w = weight.detach().float().reshape(-1)
    pad = (-w.numel()) % block_size
    if pad:
        w = torch.cat([w, w.new_zeros(pad)])
    blocks = w.view(-1, block_size)
    scale = blocks.abs().amax(dim=1, keepdim=True).clamp(min=1e-12)
    code = torch.tensor(NF4_CODE, dtype=torch.float32, device=w.device)
    idx = (blocks / scale).unsqueeze(-1).sub(code).abs().argmin(-1)
    deq = (code[idx] * scale).reshape(-1)[:weight.numel()]
    return deq.view_as(weight).to(weight.dtype)


def standin_nf4_(model, q=None):
    """Fake-quantize every nn.Linear inside the transformer blocks, in place."""
    import torch
    from .contract import blocks_of
    bs = int((q or {}).get("block_size", 64))
    n = 0
    with torch.no_grad():
        for block in blocks_of(model):
            for mod in block.modules():
                if isinstance(mod, torch.nn.Linear):
                    mod.weight.copy_(fake_nf4(mod.weight, bs))
                    n += 1
    model._qes_standin_nf4 = n
    return n
