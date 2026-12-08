# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Smoothed Circuit IR ops and Dot's first temperature sweep (A3/A11).

Exact mode stays in ``evaluator.py`` + ``jax_backend.py``. This module is a
separate smoothed path: temperature-controlled soft comparisons and
centered-bin soft ``index_read``, plus a ``jax.vmap`` sweep that scores
accuracy and gradient signal against the unmodified-WAM noise baseline.

Noise is injected *before* the discrete op (A3), so weight scaling cannot
drown a fixed post-sum disturbance. For the single comparison gate the
Gaussian describing function is already the expected noisy-hard score, so
the gate baseline is that analytic quantity (not a Monte Carlo). The chunk
baseline remains an empirical whole-chunk agreement under address noise.
Chunk probe addresses use a dense grid that maps the decision boundary;
they are not a reliability estimate on their own.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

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


def address_bin_probs(index: Any, n: int, sigma: Any) -> Any:
    """Centered-bin address probabilities ``p_σ(j|i)`` for ``j = 0..n-1``."""
    _require_jax()
    i = jnp.asarray(index, dtype=jnp.float32)
    s = jnp.maximum(jnp.asarray(sigma, dtype=jnp.float32), jnp.float32(1e-8))
    js = jnp.arange(int(n), dtype=jnp.float32)
    return _phi((js + jnp.float32(0.5) - i) / s) - _phi(
        (js - jnp.float32(0.5) - i) / s
    )


def soft_index_read(table: Any, index: Any, sigma: Any) -> Tuple[Any, Any]:
    """Centered-bin soft ``index_read`` (A3).

    ``p_σ(j|i) = Φ((j+0.5−i)/σ) − Φ((j−0.5−i)/σ)``. Returns
    ``(expected_value, in_range_mass)``. Mass outside ``[0, n)`` is the
    soft incomplete signal (not clamped into the table).
    """
    _require_jax()
    arr = jnp.asarray(table, dtype=jnp.float32)
    n = int(arr.shape[0])
    if n == 0:
        return jnp.float32(0.0), jnp.float32(0.0)
    p = address_bin_probs(index, n, sigma)
    value = jnp.sum(p * arr)
    in_range = jnp.sum(p)
    return value, in_range


def hard_index_read_centered(table: Any, index: Any) -> Tuple[Any, Any]:
    """Exact centered-bin read: ``floor(i + 0.5)`` gather + in-range flag."""
    _require_jax()
    arr = jnp.asarray(table, dtype=jnp.float32)
    n = int(arr.shape[0])
    i = jnp.asarray(index, dtype=jnp.float32)
    idx = jnp.floor(i + jnp.float32(0.5)).astype(jnp.int32)
    if n == 0:
        return jnp.float32(0.0), jnp.float32(0.0)
    in_bounds = (idx >= jnp.int32(0)) & (idx < jnp.int32(n))
    last = jnp.int32(n) - jnp.int32(1)
    safe = jnp.clip(idx, jnp.int32(0), last)
    gathered = arr[safe]
    value = jnp.where(in_bounds, gathered, jnp.float32(0.0))
    return value, in_bounds.astype(jnp.float32)


# ---------------------------------------------------------------------------
# Temperature sweep: one gate + one short chunk vs noise baseline
# ---------------------------------------------------------------------------

DEFAULT_SIGMAS: Tuple[float, ...] = (0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0)

# Dense address grid for the short-chunk sweep. Maps the centered-bin
# decision boundary (and one OOR side); not a reliability estimate alone.
CHUNK_PROBE_ADDR_START = -1.5
CHUNK_PROBE_ADDR_STOP = 2.5
CHUNK_PROBE_ADDR_COUNT = 41


@dataclass
class SweepRow:
    """One σ row of the temperature-sweep summary."""

    sigma: float
    gate_soft_accuracy: float
    gate_grad_signal: float
    gate_noise_baseline: float
    chunk_separate_acc: float
    chunk_paired_acc: float
    chunk_all_zero_baseline: float
    chunk_noisy_hard_agreement: float
    chunk_grad_signal: float
    # Back-compat aliases used by older tests / call sites.
    chunk_soft_accuracy: float = 0.0
    chunk_noise_baseline: float = 0.0

    def as_dict(self) -> Dict[str, float]:
        return {
            "sigma": self.sigma,
            "gate_soft_accuracy": self.gate_soft_accuracy,
            "gate_grad_signal": self.gate_grad_signal,
            "gate_noise_baseline": self.gate_noise_baseline,
            "chunk_separate_acc": self.chunk_separate_acc,
            "chunk_paired_acc": self.chunk_paired_acc,
            "chunk_all_zero_baseline": self.chunk_all_zero_baseline,
            "chunk_noisy_hard_agreement": self.chunk_noisy_hard_agreement,
            "chunk_grad_signal": self.chunk_grad_signal,
            "chunk_soft_accuracy": self.chunk_soft_accuracy,
            "chunk_noise_baseline": self.chunk_noise_baseline,
        }


@dataclass
class SharedAddressComparison:
    """Separate tag/val mixing vs paired ``Σ p_k match_k`` at a bin edge."""

    addr: float
    sigma: float
    separate_mix: float
    paired_match: float
    hard_match_slot0: float
    hard_match_slot1: float

    def as_dict(self) -> Dict[str, float]:
        return {
            "addr": self.addr,
            "sigma": self.sigma,
            "separate_mix": self.separate_mix,
            "paired_match": self.paired_match,
            "hard_match_slot0": self.hard_match_slot0,
            "hard_match_slot1": self.hard_match_slot1,
        }


def _gate_probe_points() -> Any:
    """Inputs around the decision boundary for a single comparison gate."""
    # x relative to threshold 0: deep negative, near, boundary, near, deep positive
    return jnp.asarray(
        [-2.0, -1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 1.0, 2.0],
        dtype=jnp.float32,
    )


def gate_soft_accuracy(sigma: Any, xs: Any) -> Any:
    """Mean |soft − hard| complement on clean probes (1 = perfect match).

    For a hard threshold under Gaussian input noise this equals the
    expected noisy-hard agreement (analytic gate baseline).
    """
    soft = smooth_gt(xs, jnp.float32(0.0), sigma)
    hard = hard_gt(xs, jnp.float32(0.0))
    return jnp.float32(1.0) - jnp.mean(jnp.abs(soft - hard))


def gate_grad_signal(sigma: Any) -> Any:
    """|∂ soft_gt(x,0)/∂x| at the boundary (describing-function slope)."""

    def f(x):
        return smooth_gt(x, jnp.float32(0.0), sigma)

    g = jax.grad(f)(jnp.float32(0.0))
    return jnp.abs(g)


def gate_noise_baseline(sigma: Any, xs: Any) -> Any:
    """Analytic Gaussian baseline for the unmodified hard gate.

    ``E[hard(x+ε) == hard(x)]`` with ε~N(0,σ²) equals
    ``1 - |Φ((x-θ)/σ) - hard(x)|`` pointwise, i.e. the same quantity as
    ``gate_soft_accuracy``. No Monte Carlo.
    """
    return gate_soft_accuracy(sigma, xs)


def _chunk_tables() -> Tuple[Any, Any]:
    """Tiny heap for a get_constant-like chunk: CON(7) at cell 0."""
    # tag: 1=CON, val: 7 — slot 1 is REF(0), so a bin-edge mix can erase match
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


def chunk_soft_separate_mix(
    addr: Any, const_id: Any, heap_tag: Any, heap_val: Any, sigma: Any
) -> Any:
    """Soft chunk with *independent* tag/val soft reads (can break pairing).

    Soft-mixing tag and value separately lets mass from different slots
    recombine (e.g. CON from slot 0 with val from slot 1), which can erase
    a valid match near a bin edge.
    """
    tag, mass_t = soft_index_read(heap_tag, addr, sigma)
    val, mass_v = soft_index_read(heap_val, addr, sigma)
    in_range = mass_t * mass_v
    is_con = smooth_eq(tag, jnp.float32(1.0), sigma)
    match = smooth_eq(val, const_id, sigma)
    return in_range * is_con * match


# Back-compat alias used by the temperature-sweep accuracy metric.
chunk_soft = chunk_soft_separate_mix


def chunk_soft_paired(
    addr: Any, const_id: Any, heap_tag: Any, heap_val: Any, sigma: Any
) -> Any:
    """Soft chunk that preserves ``(tag, val)`` pairing per slot.

    ``Σ_k p_σ(k|addr) · match_k`` with
    ``match_k = 1{tag[k]=CON} · 1{val[k]=const}``. Shared address
    probabilities keep each slot's tag/value together.
    """
    heap_tag = jnp.asarray(heap_tag, dtype=jnp.float32)
    heap_val = jnp.asarray(heap_val, dtype=jnp.float32)
    n = int(heap_tag.shape[0])
    p = address_bin_probs(addr, n, sigma)
    match_k = hard_eq(heap_tag, jnp.float32(1.0)) * hard_eq(
        heap_val, jnp.asarray(const_id, dtype=jnp.float32)
    )
    return jnp.sum(p * match_k)


def compare_shared_address_at_bin_edge(
    *,
    addr: float = 0.5,
    sigma: float = 0.25,
) -> SharedAddressComparison:
    """Compare separate mixing vs paired match at a centered-bin edge.

    At ``addr=0.5`` between slot 0 (CON,7 — match) and slot 1 (REF,0 —
    miss), separate soft reads can erase the match while
    ``Σ p_k match_k`` keeps the paired mass ≈ p_0.
    """
    _require_jax()
    heap_tag, heap_val = _chunk_tables()
    const_id = jnp.float32(7.0)
    a = jnp.float32(addr)
    s = jnp.float32(sigma)
    separate = chunk_soft_separate_mix(a, const_id, heap_tag, heap_val, s)
    paired = chunk_soft_paired(a, const_id, heap_tag, heap_val, s)
    match0 = float(
        (hard_eq(heap_tag[0], jnp.float32(1.0)) * hard_eq(heap_val[0], const_id)).item()
    )
    match1 = float(
        (hard_eq(heap_tag[1], jnp.float32(1.0)) * hard_eq(heap_val[1], const_id)).item()
    )
    return SharedAddressComparison(
        addr=float(addr),
        sigma=float(sigma),
        separate_mix=float(separate),
        paired_match=float(paired),
        hard_match_slot0=match0,
        hard_match_slot1=match1,
    )


def _chunk_probe_addrs() -> Any:
    """Dense address grid mapping the centered-bin decision boundary.

    Spans an OOR region through the matching cell and neighbouring bins.
    This maps where soft/hard decisions flip; it is not by itself a
    multi-step reliability estimate (see A3 ``E_baseline(σ, k)``).
    """
    return jnp.linspace(
        jnp.float32(CHUNK_PROBE_ADDR_START),
        jnp.float32(CHUNK_PROBE_ADDR_STOP),
        int(CHUNK_PROBE_ADDR_COUNT),
        dtype=jnp.float32,
    )


def _chunk_thresholded_accuracy(soft_fn, sigma: Any) -> Any:
    """Share of probe addrs where ``(soft >= 0.5)`` matches hard lookup."""
    heap_tag, heap_val = _chunk_tables()
    addrs = _chunk_probe_addrs()
    const_id = jnp.float32(7.0)

    def one(addr):
        soft = soft_fn(addr, const_id, heap_tag, heap_val, sigma)
        hard = chunk_hard(addr, const_id, heap_tag, heap_val)
        soft_bit = jnp.where(
            soft >= jnp.float32(0.5), jnp.float32(1.0), jnp.float32(0.0)
        )
        return (soft_bit == hard).astype(jnp.float32)

    return jnp.mean(jax.vmap(one)(addrs))


def chunk_separate_accuracy(sigma: Any) -> Any:
    """Thresholded accuracy of ``chunk_soft_separate_mix`` vs hard."""
    return _chunk_thresholded_accuracy(chunk_soft_separate_mix, sigma)


def chunk_paired_accuracy(sigma: Any) -> Any:
    """Thresholded accuracy of ``chunk_soft_paired`` vs hard.

    For this toy lookup the paired score is the probability that a noisy
    hard read still lands on a matching slot (``Σ p_k match_k``). At high
    σ even a centered address puts well under half its mass on the match
    bin (~38.3% at σ=1), so the 0.5-thresholded paired predictor collapses
    to all-zeros — matching the all-zero baseline, not beating the noisy
    hard agreement. The win is preserving the right probability (e.g.
    ~0.499968 at the bin edge vs 0.0 for separate mixing), not high-σ
    thresholded accuracy.
    """
    return _chunk_thresholded_accuracy(chunk_soft_paired, sigma)


# Back-compat name: separate-mix thresholded accuracy.
chunk_soft_accuracy = chunk_separate_accuracy


def chunk_all_zero_baseline(_sigma: Any = None) -> Any:
    """Agreement of an all-zero predictor with hard on the probe grid.

    On the default 41-point boundary map, hard matches on 10 addresses, so
    all-zero scores ``31/41 ≈ 0.7561`` (independent of σ).
    """
    heap_tag, heap_val = _chunk_tables()
    addrs = _chunk_probe_addrs()
    const_id = jnp.float32(7.0)
    hard = jax.vmap(
        lambda a: chunk_hard(a, const_id, heap_tag, heap_val)
    )(addrs)
    return jnp.mean((hard == jnp.float32(0.0)).astype(jnp.float32))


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


def chunk_noisy_hard_agreement(
    sigma: Any, key: Any, n_samples: int = 64
) -> Any:
    """Gaussian noisy-hard agreement on the chunk (pre-op address noise).

    Empirical ``E[hard(addr+ε) == hard(addr)]`` over the probe grid — the
    unmodified-WAM noise baseline for the short chunk. Labelled separately
    from the all-zero and thresholded soft columns.
    """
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


# Back-compat alias.
chunk_noise_baseline = chunk_noisy_hard_agreement


def _metrics_for_sigma(sigma: Any, xs: Any, key_chunk: Any) -> Any:
    separate = chunk_separate_accuracy(sigma)
    paired = chunk_paired_accuracy(sigma)
    all_zero = chunk_all_zero_baseline(sigma)
    noisy_hard = chunk_noisy_hard_agreement(sigma, key_chunk)
    return jnp.stack(
        [
            jnp.asarray(sigma, dtype=jnp.float32),
            gate_soft_accuracy(sigma, xs),
            gate_grad_signal(sigma),
            gate_noise_baseline(sigma, xs),
            separate,
            paired,
            all_zero,
            noisy_hard,
            chunk_grad_signal(sigma),
        ]
    )


def run_temperature_sweep(
    sigmas: Optional[Sequence[float]] = None,
    *,
    seed: int = 20260307,
    n_baseline_samples: int = 64,
) -> List[SweepRow]:
    """``jax.vmap`` over σ: one gate + short chunk vs noise baseline (A3/A11).

    Gate baseline is analytic (equals soft accuracy). The main table reports
    thresholded ``chunk_soft_separate_mix`` and ``chunk_soft_paired`` side by
    side at the 0.5 threshold, the all-zero baseline (31/41 ≈ 0.7561 on the
    default probe grid), and Gaussian noisy-hard agreement as its own column.

    For this toy lookup the paired score is the probability that a noisy
    hard read matches; at σ=1 even a centered address puts ~38.3% mass in
    the matching bin, so thresholded paired lookup also predicts 0
    everywhere. The win is preserving the right probability (e.g. ~0.499968
    at the bin edge vs 0.0 for separate mixing), not beating the noisy
    baseline at high σ.

    Chunk probes use a dense boundary-mapping grid (not a standalone
    reliability study). Inner kernel is ``jax.jit``-compiled; σ is vmapped.
    """
    _require_jax()
    del n_baseline_samples  # baked into the jitted chunk baseline; kept for API
    sigma_arr = jnp.asarray(
        list(sigmas if sigmas is not None else DEFAULT_SIGMAS),
        dtype=jnp.float32,
    )
    xs = _gate_probe_points()
    key = jax.random.PRNGKey(int(seed))
    keys_chunk = jax.random.split(key, sigma_arr.shape[0])

    @jax.jit
    def sweep(sig_vec, kc):
        return jax.vmap(lambda s, c: _metrics_for_sigma(s, xs, c))(sig_vec, kc)

    mat = sweep(sigma_arr, keys_chunk)
    rows: List[SweepRow] = []
    for row in mat.tolist():
        separate = float(row[4])
        noisy = float(row[7])
        rows.append(
            SweepRow(
                sigma=float(row[0]),
                gate_soft_accuracy=float(row[1]),
                gate_grad_signal=float(row[2]),
                gate_noise_baseline=float(row[3]),
                chunk_separate_acc=separate,
                chunk_paired_acc=float(row[5]),
                chunk_all_zero_baseline=float(row[6]),
                chunk_noisy_hard_agreement=noisy,
                chunk_grad_signal=float(row[8]),
                chunk_soft_accuracy=separate,
                chunk_noise_baseline=noisy,
            )
        )
    return rows


def format_sweep_table(rows: Sequence[SweepRow]) -> str:
    """Markdown table for the temperature-sweep summary."""
    header = (
        "| sigma | gate_acc | gate_grad | gate_baseline | "
        "sep_acc | paired_acc | all_zero | noisy_hard | chunk_grad |"
    )
    sep = (
        "|------:|---------:|----------:|--------------:|"
        "-------:|-----------:|---------:|-----------:|-----------:|"
    )
    lines = [
        (
            "_Chunk probes: dense address grid "
            f"[{CHUNK_PROBE_ADDR_START}, {CHUNK_PROBE_ADDR_STOP}] "
            f"× {CHUNK_PROBE_ADDR_COUNT} mapping the decision boundary "
            "(not a reliability estimate on its own). "
            "Gate baseline is analytic (= gate_acc). "
            "`sep_acc` / `paired_acc` are 0.5-thresholded "
            "`chunk_soft_separate_mix` / `chunk_soft_paired` vs hard; "
            "`all_zero` is 31/41≈0.7561 on this grid; "
            "`noisy_hard` is Gaussian noisy-hard agreement. "
            "Paired score = P(noisy hard read matches); at σ=1 a centered "
            "address keeps only ~38.3% mass on the match bin, so "
            "thresholded paired also predicts 0 everywhere — the win is "
            "preserving probability (~0.499968 at the bin edge vs 0.0 "
            "separate), not beating noisy_hard at high σ._"
        ),
        "",
        header,
        sep,
    ]
    for r in rows:
        lines.append(
            f"| {r.sigma:.4g} | {r.gate_soft_accuracy:.4f} | "
            f"{r.gate_grad_signal:.4f} | {r.gate_noise_baseline:.4f} | "
            f"{r.chunk_separate_acc:.4f} | {r.chunk_paired_acc:.4f} | "
            f"{r.chunk_all_zero_baseline:.4f} | "
            f"{r.chunk_noisy_hard_agreement:.4f} | "
            f"{r.chunk_grad_signal:.4f} |"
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
