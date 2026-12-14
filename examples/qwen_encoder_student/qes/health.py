# SPDX-License-Identifier: MIT OR Apache-2.0
"""fp16 health check (proposal, check 7).

Encode a sample in fp16 and in fp32 with the same contract. Record the
largest |hidden value| of every block in fp16 (fp16 overflows at
65,504), require the cosine between the fp16 and fp32 pooled vectors to
reach a stated threshold on every sampled text, and fail on any inf or
NaN, which also sets the sticky error flag. Run it on MiniLM first (the
control): a failure there is the card or driver, not the encoder under
test.
"""

import numpy as np

FP16_MAX = 65504.0


def fp16_health(enc16, enc32, texts, role="query", cos_threshold=0.999,
                headroom=1.0, flag=None, batch_size=64):
    """Compare an fp16 encoder with its fp32 twin on `texts`.

    `headroom` < 1 tightens the overflow limit (fail at headroom * 65,504).
    Returns a report dict; `passed` is the verdict.
    """
    tok16 = enc16.tokens(texts, role)
    tok32 = enc32.tokens(texts, role)
    if not np.array_equal(tok16.ids, tok32.ids):
        raise RuntimeError("fp16 and fp32 encoders tokenized differently")
    v16, cap16 = enc16.pooled(tok16, batch_size=batch_size, capture_absmax=True)
    v32, cap32 = enc32.pooled(tok32, batch_size=batch_size, capture_absmax=True)
    absmax = cap16["absmax_per_layer"]
    nonfinite_layers = [i + 1 for i, bad in enumerate(cap16["nonfinite_per_layer"]) if bad]
    finite = bool(np.isfinite(v16).all()) and not nonfinite_layers
    limit = headroom * FP16_MAX
    over = [i + 1 for i, m in enumerate(absmax) if not m < limit]
    a = v16.astype(np.float64)
    b = v32.astype(np.float64)
    cos = (a * b).sum(1) / np.maximum(np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1), 1e-300)
    cos_min = float(np.nanmin(cos)) if finite and len(cos) else float("nan")
    passed = finite and not over and cos_min >= cos_threshold
    if flag is not None and not finite:
        flag.set(f"fp16_health({enc16.name}): non-finite hidden or pooled values "
                 f"(layers {nonfinite_layers})")
    return {
        "encoder": enc16.name, "samples": len(texts), "role": role,
        "absmax_per_layer_fp16": absmax,
        "absmax_per_layer_fp32": cap32["absmax_per_layer"],
        "fp16_limit": limit, "layers_over_limit": over,
        "nonfinite_layers": nonfinite_layers, "finite": finite,
        "cos_threshold": cos_threshold, "cos_min": cos_min,
        "cos_mean": float(np.nanmean(cos)) if finite and len(cos) else float("nan"),
        "passed": bool(passed),
    }
