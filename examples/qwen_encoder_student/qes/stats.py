# SPDX-License-Identifier: MIT OR Apache-2.0
"""Paired bootstrap, the non-inferiority rule and the win rule.

Proposal, "The interval": per-query differences, averaged over at least
three seeds, resampled over held-out queries, 95 % percentile interval.

- Non-inferiority (QLoRA vs LoRA-fp16, and each cell of the frozen
  quantization grid vs fp16/fp16): with Delta = KL(candidate) -
  KL(reference) per query, PASS iff the upper bound of the 95 % interval
  on mean Delta is below the margin delta (> 0). An interval that merely
  includes zero is not enough.
- Win (Qwen vs a baseline; rank 64 vs rank 8): the whole interval on
  mean KL(candidate) - KL(baseline) is below zero.
- Secondary metrics get their own intervals and never change a verdict.
"""

import numpy as np


def per_query_mean_over_seeds(values):
    """[seeds, queries] or [queries] -> [queries]."""
    v = np.asarray(values, dtype=np.float64)
    return v.mean(0) if v.ndim == 2 else v


def paired_bootstrap(candidate, reference, resamples=10000, seed=0, level=0.95):
    """Interval on mean(candidate - reference) over queries.

    Inputs are [seeds, queries] or [queries], paired by query (same order).
    """
    c = per_query_mean_over_seeds(candidate)
    r = per_query_mean_over_seeds(reference)
    if c.shape != r.shape:
        raise ValueError("paired inputs must have the same queries")
    d = c - r
    n = len(d)
    if n == 0:
        raise ValueError("no queries")
    rng = np.random.default_rng(seed)
    # Chunked so memory stays at about 4M indices however many resamples.
    chunk = max(1, (1 << 22) // n)
    means = np.empty(int(resamples))
    for s in range(0, int(resamples), chunk):
        m = min(chunk, int(resamples) - s)
        means[s:s + m] = d[rng.integers(0, n, size=(m, n))].mean(1)
    lo, hi = np.quantile(means, [(1 - level) / 2, 1 - (1 - level) / 2])
    return {"mean": float(d.mean()), "lo": float(lo), "hi": float(hi),
            "level": level, "resamples": int(resamples), "seed": int(seed),
            "queries": int(n)}


def non_inferior(candidate, reference, delta, **kw):
    if not delta > 0:
        raise ValueError("the margin delta must be positive and declared before the run")
    ci = paired_bootstrap(candidate, reference, **kw)
    return {"rule": "non_inferiority", "delta": float(delta), "interval": ci,
            "passed": bool(ci["hi"] < delta)}


def wins(candidate, baseline, **kw):
    ci = paired_bootstrap(candidate, baseline, **kw)
    return {"rule": "win", "interval": ci, "passed": bool(ci["hi"] < 0)}


def delta_from_validation(frozen_fp16_val_kl, fraction=0.02, absolute=None):
    """Proposal default: delta = 2 % of frozen fp16 Qwen's mean validation KL.

    `absolute` (nats) overrides it (open question 2). Never looks at
    held-out data.
    """
    if absolute is not None:
        d = float(absolute)
    else:
        d = float(fraction) * float(np.mean(frozen_fp16_val_kl))
    if not d > 0:
        raise ValueError(f"delta must be positive, got {d}")
    return d
