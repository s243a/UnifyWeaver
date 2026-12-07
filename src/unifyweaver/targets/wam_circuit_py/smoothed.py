# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Smoothed Circuit IR ops and Dot's first temperature sweep (A3/A11).

Exact mode stays in ``evaluator.py`` + ``jax_backend.py``. This module is a
separate smoothed path: temperature-controlled soft comparisons and
centered-bin soft ``index_read``, plus a ``jax.vmap`` sweep that scores
accuracy and gradient signal against the unmodified-WAM noise baseline.

Noise is injected *before* the discrete op (A3), so weight scaling cannot
drown a fixed post-sum disturbance. The baseline is empirical whole-op /
whole-chunk agreement of the frozen hard WAM under the same input noise.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

try:
    import jax
    import jax.numpy as jnp
    from jax.scipy.special import ndtr

    HAVE_JAX = True
except ImportError:  # pragma: no cover
    HAVE_JAX = False
    jax = None  # type: ignore
    jnp = None  # type: ignore
    ndtr = None  # type: ignore


def _require_jax() -> None:
    if not HAVE_JAX:
        raise ImportError(
            "jax is required for smoothed mode; install with "
            "`pip install 'jax[cpu]'`"
        )


def _phi(z: Any) -> Any:
    """Standard normal CDF Φ(z) in float32 via ``ndtr``."""
    return ndtr(jnp.asarray(z, dtype=jnp.float32)).astype(jnp.float32)


def smooth_gt(x: Any, y: Any, sigma: Any) -> Any:
    """E[1{x+ε > y}] for ε~N(0,σ²) = Φ((x−y)/σ)."""
    _require_jax()
    s = jnp.maximum(jnp.asarray(sigma, dtype=jnp.float32), jnp.float32(1e-8))
    return _phi((jnp.asarray(x, dtype=jnp.float32) - jnp.asarray(y, dtype=jnp.float32)) / s)


def smooth_ge(x: Any, y: Any, sigma: Any) -> Any:
    """Soft ≥: same describing function as ``>`` for continuous noise."""
    return smooth_gt(x, y, sigma)


def smooth_lt(x: Any, y: Any, sigma: Any) -> Any:
    return smooth_gt(y, x, sigma)


def smooth_eq(x: Any, y: Any, sigma: Any) -> Any:
    """Soft equality via centered unit bin: P(|x+ε−y| < 0.5).

    Matches A3's centered-bin idea for discrete equality on the integer
    grid: mass of N(x−y, σ²) inside (−0.5, +0.5).
    """
    _require_jax()
    s = jnp.maximum(jnp.asarray(sigma, dtype=jnp.float32), jnp.float32(1e-8))
    d = jnp.asarray(x, dtype=jnp.float32) - jnp.asarray(y, dtype=jnp.float32)
    return _phi((jnp.float32(0.5) - d) / s) - _phi((jnp.float32(-0.5) - d) / s)


def hard_gt(x: Any, y: Any) -> Any:
    _require_jax()
    return jnp.where(
        jnp.asarray(x, dtype=jnp.float32) > jnp.asarray(y, dtype=jnp.float32),
        jnp.float32(1.0),
        jnp.float32(0.0),
    )


def hard_eq(x: Any, y: Any) -> Any:
    _require_jax()
    return jnp.where(
        jnp.asarray(x, dtype=jnp.float32) == jnp.asarray(y, dtype=jnp.float32),
        jnp.float32(1.0),
        jnp.float32(0.0),
    )


def soft_index_read(table: Any, index: Any, sigma: Any) -> Tuple[Any, Any]:
    """Centered-bin soft ``index_read`` (A3).

    ``p_σ(j|i) = Φ((j+0.5−i)/σ) − Φ((j−0.5−i)/σ)``. Returns
    ``(expected_value, in_range_mass)``. Mass outside ``[0, n)`` is the
    soft incomplete signal (not clamped into the table).
    """
    _require_jax()
    arr = jnp.asarray(table, dtype=jnp.float32)
    i = jnp.asarray(index, dtype=jnp.float32)
    s = jnp.maximum(jnp.asarray(sigma, dtype=jnp.float32), jnp.float32(1e-8))
    n = arr.shape[0]
    js = jnp.arange(n, dtype=jnp.float32)
    p = _phi((js + jnp.float32(0.5) - i) / s) - _phi((js - jnp.float32(0.5) - i) / s)
    value = jnp.sum(p * arr)
    in_range = jnp.sum(p)
    return value, in_range


def hard_index_read_centered(table: Any, index: Any) -> Tuple[Any, Any]:
    """Exact centered-bin read: ``floor(i + 0.5)`` gather + in-range flag."""
    _require_jax()
    arr = jnp.asarray(table, dtype=jnp.float32)
    i = jnp.asarray(index, dtype=jnp.float32)
    idx = jnp.floor(i + jnp.float32(0.5)).astype(jnp.int32)
    n = arr.shape[0]
    in_bounds = (idx >= jnp.int32(0)) & (idx < jnp.int32(n))
    last = jnp.maximum(jnp.int32(n) - jnp.int32(1), jnp.int32(0))
    safe = jnp.clip(idx, jnp.int32(0), last)
    gathered = arr[safe]
    value = jnp.where(in_bounds, gathered, jnp.float32(0.0))
    return value, in_bounds.astype(jnp.float32)


# ---------------------------------------------------------------------------
# Temperature sweep: one gate + one short chunk vs noise baseline
# ---------------------------------------------------------------------------

DEFAULT_SIGMAS: Tuple[float, ...] = (0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0)


@dataclass
class SweepRow:
    """One σ row of the temperature-sweep summary."""

    sigma: float
    gate_soft_accuracy: float
    gate_grad_signal: float
    gate_noise_baseline: float
    chunk_soft_accuracy: float
    chunk_grad_signal: float
    chunk_noise_baseline: float

    def as_dict(self) -> Dict[str, float]:
        return {
            "sigma": self.sigma,
            "gate_soft_accuracy": self.gate_soft_accuracy,
            "gate_grad_signal": self.gate_grad_signal,
            "gate_noise_baseline": self.gate_noise_baseline,
            "chunk_soft_accuracy": self.chunk_soft_accuracy,
            "chunk_grad_signal": self.chunk_grad_signal,
            "chunk_noise_baseline": self.chunk_noise_baseline,
        }


def _gate_probe_points() -> Any:
    """Inputs around the decision boundary for a single comparison gate."""
    # x relative to threshold 0: deep negative, near, boundary, near, deep positive
    return jnp.asarray(
        [-2.0, -1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 1.0, 2.0],
        dtype=jnp.float32,
    )


def gate_soft_accuracy(sigma: Any, xs: Any) -> Any:
    """Mean |soft − hard| complement on clean probes (1 = perfect match)."""
    soft = smooth_gt(xs, jnp.float32(0.0), sigma)
    hard = hard_gt(xs, jnp.float32(0.0))
    return jnp.float32(1.0) - jnp.mean(jnp.abs(soft - hard))


def gate_grad_signal(sigma: Any) -> Any:
    """|∂ soft_gt(x,0)/∂x| at the boundary (describing-function slope)."""

    def f(x):
        return smooth_gt(x, jnp.float32(0.0), sigma)

    g = jax.grad(f)(jnp.float32(0.0))
    return jnp.abs(g)


def gate_noise_baseline(sigma: Any, xs: Any, key: Any, n_samples: int = 64) -> Any:
    """Unmodified hard gate under pre-op Gaussian noise (empirical agreement)."""
    keys = jax.random.split(key, n_samples)

    def one(k):
        eps = jax.random.normal(k, shape=xs.shape, dtype=jnp.float32) * jnp.asarray(
            sigma, dtype=jnp.float32
        )
        noisy = hard_gt(xs + eps, jnp.float32(0.0))
        clean = hard_gt(xs, jnp.float32(0.0))
        return jnp.mean((noisy == clean).astype(jnp.float32))

    return jnp.mean(jax.vmap(one)(keys))


def _chunk_tables() -> Tuple[Any, Any]:
    """Tiny heap for a get_constant-like chunk: CON(7) at cell 0."""
    # tag: 1=CON, val: 7
    heap_tag = jnp.asarray([1.0, 0.0, 0.0, 0.0], dtype=jnp.float32)
    heap_val = jnp.asarray([7.0, 0.0, 0.0, 0.0], dtype=jnp.float32)
    return heap_tag, heap_val


def chunk_hard(addr: Any, const_id: Any, heap_tag: Any, heap_val: Any) -> Any:
    """Hard short chunk: read tag/val at centered addr, succeed if CON & match.

    Returns float32 success bit (1=ok). Mimics get_constant's match path
    without the full evaluator.
    """
    tag, in_t = hard_index_read_centered(heap_tag, addr)
    val, in_v = hard_index_read_centered(heap_val, addr)
    in_range = in_t * in_v
    is_con = hard_eq(tag, jnp.float32(1.0))
    match = hard_eq(val, const_id)
    return in_range * is_con * match


def chunk_soft(addr: Any, const_id: Any, heap_tag: Any, heap_val: Any, sigma: Any) -> Any:
    """Smoothed short chunk: soft index_read + soft eq, temperature σ."""
    tag, mass_t = soft_index_read(heap_tag, addr, sigma)
    val, mass_v = soft_index_read(heap_val, addr, sigma)
    in_range = mass_t * mass_v
    is_con = smooth_eq(tag, jnp.float32(1.0), sigma)
    match = smooth_eq(val, const_id, sigma)
    return in_range * is_con * match


def _chunk_probe_addrs() -> Any:
    # Exact cell 0, near-bin edges, and one OOR address.
    return jnp.asarray([0.0, 0.4, 0.6, 1.0, -1.0], dtype=jnp.float32)


def chunk_soft_accuracy(sigma: Any) -> Any:
    heap_tag, heap_val = _chunk_tables()
    addrs = _chunk_probe_addrs()
    const_id = jnp.float32(7.0)

    def one(addr):
        soft = chunk_soft(addr, const_id, heap_tag, heap_val, sigma)
        hard = chunk_hard(addr, const_id, heap_tag, heap_val)
        # Snap soft to {0,1} via 0.5 threshold for accuracy vs hard.
        soft_bit = jnp.where(soft >= jnp.float32(0.5), jnp.float32(1.0), jnp.float32(0.0))
        return (soft_bit == hard).astype(jnp.float32)

    return jnp.mean(jax.vmap(one)(addrs))


def chunk_grad_signal(sigma: Any) -> Any:
    """|∂ soft_index_read / ∂i| at a centered-bin edge (memory attention).

    The full chunk success bit saturates on the matching cell, so its
    address gradient vanishes there. The informative A3 signal for the
    short chunk is the soft-attention slope of ``index_read`` at a bin
    boundary (i=0.5 between slots 0 and 1).
    """
    heap_tag, heap_val = _chunk_tables()
    del heap_tag  # value table carries the distinguishable payload

    def f(index):
        value, _mass = soft_index_read(heap_val, index, sigma)
        return value

    return jnp.abs(jax.grad(f)(jnp.float32(0.5)))


def chunk_noise_baseline(sigma: Any, key: Any, n_samples: int = 64) -> Any:
    """Frozen hard chunk under pre-op address noise (whole-chunk agreement)."""
    heap_tag, heap_val = _chunk_tables()
    addrs = _chunk_probe_addrs()
    const_id = jnp.float32(7.0)
    keys = jax.random.split(key, n_samples)

    def one(k):
        eps = jax.random.normal(k, shape=addrs.shape, dtype=jnp.float32) * jnp.asarray(
            sigma, dtype=jnp.float32
        )
        noisy_addrs = addrs + eps

        def at(addr_clean, addr_noisy):
            clean = chunk_hard(addr_clean, const_id, heap_tag, heap_val)
            noisy = chunk_hard(addr_noisy, const_id, heap_tag, heap_val)
            return (clean == noisy).astype(jnp.float32)

        return jnp.mean(jax.vmap(at)(addrs, noisy_addrs))

    return jnp.mean(jax.vmap(one)(keys))


def _metrics_for_sigma(sigma: Any, xs: Any, key_gate: Any, key_chunk: Any) -> Any:
    return jnp.stack(
        [
            jnp.asarray(sigma, dtype=jnp.float32),
            gate_soft_accuracy(sigma, xs),
            gate_grad_signal(sigma),
            gate_noise_baseline(sigma, xs, key_gate),
            chunk_soft_accuracy(sigma),
            chunk_grad_signal(sigma),
            chunk_noise_baseline(sigma, key_chunk),
        ]
    )


def run_temperature_sweep(
    sigmas: Optional[Sequence[float]] = None,
    *,
    seed: int = 20260307,
    n_baseline_samples: int = 64,
) -> List[SweepRow]:
    """``jax.vmap`` over σ: one gate + short chunk vs noise baseline (A3/A11).

    Returns a list of ``SweepRow`` suitable for the summary table. The
    inner metric kernel is ``jax.jit``-compiled; the σ axis is vmapped.
    """
    _require_jax()
    del n_baseline_samples  # baked into the jitted helpers' default; kept for API
    sigma_arr = jnp.asarray(
        list(sigmas if sigmas is not None else DEFAULT_SIGMAS),
        dtype=jnp.float32,
    )
    xs = _gate_probe_points()
    key = jax.random.PRNGKey(int(seed))
    key_gate, key_chunk = jax.random.split(key)
    keys_gate = jax.random.split(key_gate, sigma_arr.shape[0])
    keys_chunk = jax.random.split(key_chunk, sigma_arr.shape[0])

    @jax.jit
    def sweep(sig_vec, kg, kc):
        return jax.vmap(
            lambda s, g, c: _metrics_for_sigma(s, xs, g, c)
        )(sig_vec, kg, kc)

    mat = sweep(sigma_arr, keys_gate, keys_chunk)
    rows: List[SweepRow] = []
    for row in mat.tolist():
        rows.append(
            SweepRow(
                sigma=float(row[0]),
                gate_soft_accuracy=float(row[1]),
                gate_grad_signal=float(row[2]),
                gate_noise_baseline=float(row[3]),
                chunk_soft_accuracy=float(row[4]),
                chunk_grad_signal=float(row[5]),
                chunk_noise_baseline=float(row[6]),
            )
        )
    return rows


def format_sweep_table(rows: Sequence[SweepRow]) -> str:
    """Markdown table for the temperature-sweep summary."""
    header = (
        "| sigma | gate_acc | gate_grad | gate_baseline | "
        "chunk_acc | chunk_grad | chunk_baseline |"
    )
    sep = (
        "|------:|---------:|----------:|--------------:|"
        "---------:|-----------:|---------------:|"
    )
    lines = [header, sep]
    for r in rows:
        lines.append(
            f"| {r.sigma:.4g} | {r.gate_soft_accuracy:.4f} | "
            f"{r.gate_grad_signal:.4f} | {r.gate_noise_baseline:.4f} | "
            f"{r.chunk_soft_accuracy:.4f} | {r.chunk_grad_signal:.4f} | "
            f"{r.chunk_noise_baseline:.4f} |"
        )
    return "\n".join(lines)


def soft_index_read_zero_noise_limit(
    table: Sequence[float], index: float, sigma: float = 1e-4
) -> float:
    """Helper for tests: soft read ≈ hard centered read as σ→0."""
    _require_jax()
    val, _mass = soft_index_read(
        jnp.asarray(table, dtype=jnp.float32),
        jnp.float32(index),
        jnp.float32(sigma),
    )
    return float(val)
