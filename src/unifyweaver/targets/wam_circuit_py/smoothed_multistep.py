# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Fixed-trace multi-step smoothed WAM *calibration* benchmark.

Extends the single-chunk ``chunk_soft_paired`` finding (A3/A11) to short
``get_constant`` / ``proceed``-style chains (``color(red)``, ``pair(a, b)``).

This is a **fixed-trace, independent-noise calibration** experiment — not a
robustness study on a stateful WAM. Each get_* step draws a fresh ε~N(0,σ²)
on its own address; there is no carried heap pointer or shared base noise
across steps. Under that noise model the paired product
``∏_steps Σ_k p_σ(k|addr_step) match_k`` is identically the analytic
noisy-hard success probability, so the Monte Carlo Brier/L1 comparison
confirms the implementation rather than measuring a new estimator.

At the ``pair(a,b)`` bin edge (base=0.5, mid σ), three independent noisy
reads give mass ≈ (1/2)³ = 1/8; one *shared* noisy base across the three
aligned offsets would give ≈ 1/2. That shared-base control is a good
follow-up; this module does not build a stateful rollout.

Imports ``smoothed.py`` and ``jax_backend.py`` read-only. Exact Circuit IR
evaluation stays in ``evaluator.py``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    import jax
    import jax.numpy as jnp

    HAVE_JAX = True
except ImportError:  # pragma: no cover
    HAVE_JAX = False
    jax = None  # type: ignore
    jnp = None  # type: ignore

from .jax_backend import floor_add_half_traceable, index_read_traceable
from .smoothed import (
    address_bin_probs,
    hard_eq,
    soft_index_read,
    smooth_eq,
)


def _require_jax() -> None:
    if not HAVE_JAX:
        raise ImportError(
            "jax is required for smoothed multi-step mode; install with "
            "`pip install 'jax[cpu]'`"
        )


# Tags mirror the single-chunk toy: CON=1, REF=0; STR=2 for structure heads.
TAG_REF = 0.0
TAG_CON = 1.0
TAG_STR = 2.0

COLOR_FID = 21.0
RED_ID = 7.0
PAIR_FID = 42.0
A_ID = 10.0
B_ID = 11.0

# σ grid requested for the multi-step extension (no σ=2 row).
MULTISTEP_SIGMAS: Tuple[float, ...] = (0.01, 0.05, 0.1, 0.25, 0.5, 1.0)

# Dense base-address grid (same spirit as smoothed.CHUNK_PROBE_*).
PROBE_ADDR_START = -1.5
PROBE_ADDR_STOP = 2.5
PROBE_ADDR_COUNT = 41

# Monte Carlo samples for unmodified-WAM noisy-hard agreement / calibration.
DEFAULT_NOISE_SAMPLES = 64


@dataclass(frozen=True)
class MatchStep:
    """One address-bearing head-match step (get_structure / get_constant)."""

    offset: int
    tag: float
    value: float
    name: str


@dataclass(frozen=True)
class TraceSpec:
    """A short get_* + proceed chain over a fixed toy heap."""

    name: str
    heap_tag: Tuple[float, ...]
    heap_val: Tuple[float, ...]
    steps: Tuple[MatchStep, ...]
    # Proceed is a control latch: multiplies success by 1, no address noise.
    proceed: bool = True

    @property
    def n_steps(self) -> int:
        return len(self.steps) + (1 if self.proceed else 0)


def color_red_trace() -> TraceSpec:
    """``color(red)``-style chain: get_structure + get_constant + proceed."""
    return TraceSpec(
        name="color_red",
        # cell0 STR(color/1), cell1 CON(red), cell2 REF distractor, …
        heap_tag=(TAG_STR, TAG_CON, TAG_REF, TAG_REF),
        heap_val=(COLOR_FID, RED_ID, 0.0, 0.0),
        steps=(
            MatchStep(0, TAG_STR, COLOR_FID, "get_structure color/1"),
            MatchStep(1, TAG_CON, RED_ID, "get_constant red"),
        ),
        proceed=True,
    )


def pair_ab_trace() -> TraceSpec:
    """``pair(a, b)``-style chain: structure + two constants + proceed."""
    return TraceSpec(
        name="pair_ab",
        # cell0 STR(pair/2), cell1 CON(a), cell2 CON(b), cell3 REF distractor
        heap_tag=(TAG_STR, TAG_CON, TAG_CON, TAG_REF, TAG_REF),
        heap_val=(PAIR_FID, A_ID, B_ID, 0.0, 0.0),
        steps=(
            MatchStep(0, TAG_STR, PAIR_FID, "get_structure pair/2"),
            MatchStep(1, TAG_CON, A_ID, "get_constant a"),
            MatchStep(2, TAG_CON, B_ID, "get_constant b"),
        ),
        proceed=True,
    )


def _probe_addrs() -> Any:
    return jnp.linspace(
        jnp.float32(PROBE_ADDR_START),
        jnp.float32(PROBE_ADDR_STOP),
        int(PROBE_ADDR_COUNT),
        dtype=jnp.float32,
    )


def _heap_arrays(trace: TraceSpec) -> Tuple[Any, Any]:
    return (
        jnp.asarray(trace.heap_tag, dtype=jnp.float32),
        jnp.asarray(trace.heap_val, dtype=jnp.float32),
    )


def exact_centered_read(table: Any, index: Any) -> Tuple[Any, Any]:
    """Exact unmodified-WAM centered-bin read via ``jax_backend`` primitives.

    ``floor(i + 0.5)`` then clipped gather + in-range flag — the hard path
    the soft readers approximate as σ → 0.
    """
    _require_jax()
    idx = floor_add_half_traceable(index)
    val, in_bounds = index_read_traceable(table, idx)
    return val, in_bounds.astype(jnp.float32)


def step_hard(
    base: Any,
    step: MatchStep,
    heap_tag: Any,
    heap_val: Any,
) -> Any:
    """Hard get_* match at ``base + offset`` (success bit)."""
    addr = jnp.asarray(base, dtype=jnp.float32) + jnp.float32(step.offset)
    tag, in_t = exact_centered_read(heap_tag, addr)
    val, in_v = exact_centered_read(heap_val, addr)
    in_range = in_t * in_v
    tag_ok = hard_eq(tag, jnp.float32(step.tag))
    val_ok = hard_eq(val, jnp.float32(step.value))
    return in_range * tag_ok * val_ok


def step_soft_separate(
    base: Any,
    step: MatchStep,
    heap_tag: Any,
    heap_val: Any,
    sigma: Any,
) -> Any:
    """Independent soft tag/val reads (pairing can collapse at bin edges)."""
    addr = jnp.asarray(base, dtype=jnp.float32) + jnp.float32(step.offset)
    tag, mass_t = soft_index_read(heap_tag, addr, sigma)
    val, mass_v = soft_index_read(heap_val, addr, sigma)
    in_range = mass_t * mass_v
    tag_ok = smooth_eq(tag, jnp.float32(step.tag), sigma)
    val_ok = smooth_eq(val, jnp.float32(step.value), sigma)
    return in_range * tag_ok * val_ok


def step_soft_paired(
    base: Any,
    step: MatchStep,
    heap_tag: Any,
    heap_val: Any,
    sigma: Any,
) -> Any:
    """Paired slot lookup: ``Σ_k p_σ(k|addr) · match_k`` (shared address bins)."""
    addr = jnp.asarray(base, dtype=jnp.float32) + jnp.float32(step.offset)
    n = int(jnp.asarray(heap_tag).shape[0])
    p = address_bin_probs(addr, n, sigma)
    match_k = hard_eq(heap_tag, jnp.float32(step.tag)) * hard_eq(
        heap_val, jnp.float32(step.value)
    )
    return jnp.sum(p * match_k)


def rollout_hard(base: Any, trace: TraceSpec, heap_tag: Any, heap_val: Any) -> Any:
    """Exact multi-step success bit (product of hard get_* matches)."""
    success = jnp.float32(1.0)
    for step in trace.steps:
        success = success * step_hard(base, step, heap_tag, heap_val)
    # proceed: control latch, no heap read
    return success


def rollout_soft_separate(
    base: Any, trace: TraceSpec, heap_tag: Any, heap_val: Any, sigma: Any
) -> Any:
    """Multi-step success score with independent tag/val soft reads per step."""
    success = jnp.float32(1.0)
    for step in trace.steps:
        success = success * step_soft_separate(
            base, step, heap_tag, heap_val, sigma
        )
    return success


def rollout_soft_paired(
    base: Any, trace: TraceSpec, heap_tag: Any, heap_val: Any, sigma: Any
) -> Any:
    """Multi-step success score with paired ``Σ p_k match_k`` per step."""
    success = jnp.float32(1.0)
    for step in trace.steps:
        success = success * step_soft_paired(
            base, step, heap_tag, heap_val, sigma
        )
    return success


def analytic_noisy_hard_success_prob(
    base: Any, trace: TraceSpec, heap_tag: Any, heap_val: Any, sigma: Any
) -> Any:
    """Analytic P(success) under *independent* per-step address noise.

    Fresh ε~N(0,σ²) per get_* step makes each hard centered-bin landing
    distribution equal to ``address_bin_probs``, so the per-step success
    probability is the paired score and the joint probability is exactly
    ``rollout_soft_paired`` (product across steps). Proceed contributes 1.

    This identity is specific to the fixed-trace independent-noise
    benchmark; a shared noisy base across aligned offsets would differ
    (≈1/2 at the pair bin edge vs ≈1/8 for three independent reads).
    """
    return rollout_soft_paired(base, trace, heap_tag, heap_val, sigma)


def rollout_noisy_hard_sample(
    base: Any,
    trace: TraceSpec,
    heap_tag: Any,
    heap_val: Any,
    sigma: Any,
    key: Any,
) -> Any:
    """One unmodified-WAM sample: independent pre-op Gaussian noise per step."""
    keys = jax.random.split(key, len(trace.steps))
    success = jnp.float32(1.0)
    s = jnp.asarray(sigma, dtype=jnp.float32)
    for step, k in zip(trace.steps, keys):
        eps = jax.random.normal(k, shape=(), dtype=jnp.float32) * s
        noisy_base = jnp.asarray(base, dtype=jnp.float32) + eps
        success = success * step_hard(noisy_base, step, heap_tag, heap_val)
    return success


@dataclass
class MultiStepSweepRow:
    """One σ row for the fixed-trace independent-noise calibration sweep."""

    sigma: float
    separate_acc: float
    paired_acc: float
    noisy_hard_agreement: float
    all_zero_acc: float
    majority_acc: float
    separate_brier: float
    paired_brier: float
    all_zero_brier: float
    separate_l1: float
    paired_l1: float
    all_zero_l1: float
    # |∂score/∂base| at the centered-bin edge (base=0.5).
    separate_grad: float
    paired_grad: float
    # Mean |∂score/∂base| over the full probe grid (41 addresses).
    separate_grad_mean: float
    paired_grad_mean: float
    n_steps: int
    trace_name: str

    def as_dict(self) -> Dict[str, float]:
        return {
            "sigma": self.sigma,
            "separate_acc": self.separate_acc,
            "paired_acc": self.paired_acc,
            "noisy_hard_agreement": self.noisy_hard_agreement,
            "all_zero_acc": self.all_zero_acc,
            "majority_acc": self.majority_acc,
            "separate_brier": self.separate_brier,
            "paired_brier": self.paired_brier,
            "all_zero_brier": self.all_zero_brier,
            "separate_l1": self.separate_l1,
            "paired_l1": self.paired_l1,
            "all_zero_l1": self.all_zero_l1,
            "separate_grad": self.separate_grad,
            "paired_grad": self.paired_grad,
            "separate_grad_mean": self.separate_grad_mean,
            "paired_grad_mean": self.paired_grad_mean,
            "n_steps": float(self.n_steps),
        }


def _threshold_bit(p: Any) -> Any:
    return jnp.where(p >= jnp.float32(0.5), jnp.float32(1.0), jnp.float32(0.0))


def _grad_at_bin_edge(soft_fn, edge: float = 0.5) -> Any:
    """|∂score/∂base| at one centered-bin edge (default base=0.5)."""

    def f(base):
        return soft_fn(base)

    return jnp.abs(jax.grad(f)(jnp.float32(edge)))


def _grad_grid_mean(soft_fn, addrs: Any) -> Any:
    """Mean |∂score/∂base| over every probe address on the grid."""

    def abs_grad(base):
        return jnp.abs(jax.grad(soft_fn)(base))

    return jnp.mean(jax.vmap(abs_grad)(addrs))


def _noisy_hard_success_grid(
    sigma: Any,
    trace: TraceSpec,
    heap_tag: Any,
    heap_val: Any,
    addrs: Any,
    key: Any,
) -> Any:
    """One MC sample of per-address noisy-hard success bits.

    Independent pre-op ε~N(0,σ²) per (step, address) — unmodified WAM.
    """
    n_steps = len(trace.steps)
    n_addr = int(addrs.shape[0])
    s = jnp.asarray(sigma, dtype=jnp.float32)
    eps = (
        jax.random.normal(key, shape=(n_steps, n_addr), dtype=jnp.float32) * s
    )
    success = jnp.ones((n_addr,), dtype=jnp.float32)
    for i, step in enumerate(trace.steps):
        noisy_bases = addrs + eps[i]

        def one(nb):
            return step_hard(nb, step, heap_tag, heap_val)

        success = success * jax.vmap(one)(noisy_bases)
    return success


def _metrics_for_sigma(
    sigma: Any,
    trace: TraceSpec,
    heap_tag: Any,
    heap_val: Any,
    addrs: Any,
    key: Any,
    n_samples: int,
    majority_bit: Any,
) -> Any:
    """Stack of summary metrics for one σ (vmappable)."""

    def soft_sep(base):
        return rollout_soft_separate(base, trace, heap_tag, heap_val, sigma)

    def soft_pair(base):
        return rollout_soft_paired(base, trace, heap_tag, heap_val, sigma)

    def hard(base):
        return rollout_hard(base, trace, heap_tag, heap_val)

    hard_bits = jax.vmap(hard)(addrs)
    sep_p = jax.vmap(soft_sep)(addrs)
    pair_p = jax.vmap(soft_pair)(addrs)

    # MC noisy-hard success probability + agreement vs clean hard.
    keys = jax.random.split(key, n_samples)
    noisy_bits = jax.vmap(
        lambda k: _noisy_hard_success_grid(
            sigma, trace, heap_tag, heap_val, addrs, k
        )
    )(keys)
    # y[a] ≈ P(noisy-hard succeeds at address a)
    y = jnp.mean(noisy_bits, axis=0)
    agree = jnp.mean(
        (noisy_bits == hard_bits[None, :]).astype(jnp.float32)
    )

    sep_acc = jnp.mean((_threshold_bit(sep_p) == hard_bits).astype(jnp.float32))
    pair_acc = jnp.mean((_threshold_bit(pair_p) == hard_bits).astype(jnp.float32))
    all_zero_acc = jnp.mean((hard_bits == jnp.float32(0.0)).astype(jnp.float32))
    majority_acc = jnp.mean((majority_bit == hard_bits).astype(jnp.float32))

    sep_brier = jnp.mean((sep_p - y) ** 2)
    pair_brier = jnp.mean((pair_p - y) ** 2)
    zero_brier = jnp.mean((jnp.float32(0.0) - y) ** 2)
    sep_l1 = jnp.mean(jnp.abs(sep_p - y))
    pair_l1 = jnp.mean(jnp.abs(pair_p - y))
    zero_l1 = jnp.mean(jnp.abs(jnp.float32(0.0) - y))

    sep_grad = _grad_at_bin_edge(soft_sep, edge=0.5)
    pair_grad = _grad_at_bin_edge(soft_pair, edge=0.5)
    sep_grad_mean = _grad_grid_mean(soft_sep, addrs)
    pair_grad_mean = _grad_grid_mean(soft_pair, addrs)

    return jnp.stack(
        [
            jnp.asarray(sigma, dtype=jnp.float32),
            sep_acc,
            pair_acc,
            agree,
            all_zero_acc,
            majority_acc,
            sep_brier,
            pair_brier,
            zero_brier,
            sep_l1,
            pair_l1,
            zero_l1,
            sep_grad,
            pair_grad,
            sep_grad_mean,
            pair_grad_mean,
        ]
    )


def run_multistep_sweep(
    trace: Optional[TraceSpec] = None,
    sigmas: Optional[Sequence[float]] = None,
    *,
    seed: int = 20261208,
    n_samples: int = DEFAULT_NOISE_SAMPLES,
) -> List[MultiStepSweepRow]:
    """Fixed-trace independent-noise calibration sweep over σ.

    Reports thresholded accuracy vs clean hard, Brier/L1 vs MC noisy-hard
    success probability (which equals the paired product under this noise
    model — MC confirms the implementation), unmodified-WAM noisy-hard
    agreement, all-zero / majority baselines, bin-edge |∂score/∂base| at
    base=0.5, and grid-mean |∂score/∂base| over all probe addresses.
    """
    _require_jax()
    tr = trace if trace is not None else pair_ab_trace()
    sigma_arr = jnp.asarray(
        list(sigmas if sigmas is not None else MULTISTEP_SIGMAS),
        dtype=jnp.float32,
    )
    heap_tag, heap_val = _heap_arrays(tr)
    addrs = _probe_addrs()
    hard_bits = jax.vmap(
        lambda a: rollout_hard(a, tr, heap_tag, heap_val)
    )(addrs)
    # Majority-class baseline: constant predictor = mode of hard labels.
    frac_one = jnp.mean(hard_bits)
    majority_bit = jnp.where(
        frac_one >= jnp.float32(0.5), jnp.float32(1.0), jnp.float32(0.0)
    )

    key = jax.random.PRNGKey(int(seed))
    keys = jax.random.split(key, sigma_arr.shape[0])
    n_samp = int(n_samples)

    @jax.jit
    def sweep(sig_vec, kc):
        return jax.vmap(
            lambda s, c: _metrics_for_sigma(
                s, tr, heap_tag, heap_val, addrs, c, n_samp, majority_bit
            )
        )(sig_vec, kc)

    mat = sweep(sigma_arr, keys)
    rows: List[MultiStepSweepRow] = []
    for row in mat.tolist():
        rows.append(
            MultiStepSweepRow(
                sigma=float(row[0]),
                separate_acc=float(row[1]),
                paired_acc=float(row[2]),
                noisy_hard_agreement=float(row[3]),
                all_zero_acc=float(row[4]),
                majority_acc=float(row[5]),
                separate_brier=float(row[6]),
                paired_brier=float(row[7]),
                all_zero_brier=float(row[8]),
                separate_l1=float(row[9]),
                paired_l1=float(row[10]),
                all_zero_l1=float(row[11]),
                separate_grad=float(row[12]),
                paired_grad=float(row[13]),
                separate_grad_mean=float(row[14]),
                paired_grad_mean=float(row[15]),
                n_steps=tr.n_steps,
                trace_name=tr.name,
            )
        )
    return rows


def compare_bin_edge_multistep(
    trace: Optional[TraceSpec] = None,
    *,
    base: float = 0.5,
    sigma: float = 0.25,
) -> Dict[str, float]:
    """Separate vs paired scores at a centered-bin edge (fixed-trace).

    For ``pair_ab`` at base=0.5 each of the three get_* addresses sits on a
    bin edge, so independent noisy reads give paired mass ≈ (1/2)³ = 1/8.
    A shared noisy base across the three aligned offsets would give ≈ 1/2
    (future control; not implemented here).
    """
    _require_jax()
    tr = trace if trace is not None else pair_ab_trace()
    heap_tag, heap_val = _heap_arrays(tr)
    b = jnp.float32(base)
    s = jnp.float32(sigma)
    separate = float(
        rollout_soft_separate(b, tr, heap_tag, heap_val, s)
    )
    paired = float(rollout_soft_paired(b, tr, heap_tag, heap_val, s))
    hard = float(rollout_hard(b, tr, heap_tag, heap_val))
    return {
        "base": float(base),
        "sigma": float(sigma),
        "separate": separate,
        "paired": paired,
        "hard": hard,
        "n_steps": float(tr.n_steps),
    }


def format_multistep_table(rows: Sequence[MultiStepSweepRow]) -> str:
    """Markdown summary table for the fixed-trace calibration sweep."""
    if not rows:
        return "_empty multi-step sweep_"
    tr_name = rows[0].trace_name
    n_steps = rows[0].n_steps
    note = (
        f"_Fixed-trace independent-noise calibration (`{tr_name}`, "
        f"{n_steps} steps: get_* chain + proceed) — not a stateful-WAM "
        f"robustness study. Probe bases [{PROBE_ADDR_START}, {PROBE_ADDR_STOP}] "
        f"× {PROBE_ADDR_COUNT}. `sep_*` = independent tag/val soft reads; "
        "`paired_*` = `Σ p_k match_k` per step (product across steps). "
        "Fresh ε per step ⇒ paired product ≡ analytic noisy-hard success "
        "probability; MC Brier/L1 confirms that identity. "
        "`noisy_hard` = unmodified-WAM agreement vs clean hard; "
        "`all_zero` / `majority` = constant predictors. "
        "`sep_grad` / `paired_grad` = `|∂score/∂base|` at base=0.5; "
        "`sep_grad_mean` / `paired_grad_mean` = mean over the full grid. "
        "At the pair bin edge, three independent reads ≈ 1/8; a shared "
        "noisy base across aligned offsets would ≈ 1/2 (future control). "
        "At high σ thresholded paired can fall to all-zero — calibration, "
        "not thresholded accuracy, is the paired win._"
    )
    header = (
        "| sigma | sep_acc | paired_acc | noisy_hard | all_zero | majority | "
        "sep_brier | paired_brier | zero_brier | sep_l1 | paired_l1 | "
        "sep_grad | paired_grad | sep_grad_mean | paired_grad_mean |"
    )
    sep = (
        "|------:|--------:|-----------:|-----------:|---------:|---------:|"
        "---------:|-------------:|----------:|------:|----------:|"
        "---------:|------------:|--------------:|----------------:|"
    )
    lines = [note, "", header, sep]
    for r in rows:
        lines.append(
            f"| {r.sigma:.4g} | {r.separate_acc:.4f} | {r.paired_acc:.4f} | "
            f"{r.noisy_hard_agreement:.4f} | {r.all_zero_acc:.4f} | "
            f"{r.majority_acc:.4f} | {r.separate_brier:.4f} | "
            f"{r.paired_brier:.4f} | {r.all_zero_brier:.4f} | "
            f"{r.separate_l1:.4f} | {r.paired_l1:.4f} | "
            f"{r.separate_grad:.4f} | {r.paired_grad:.4f} | "
            f"{r.separate_grad_mean:.4f} | {r.paired_grad_mean:.4f} |"
        )
    return "\n".join(lines)


def format_combined_tables(
    pair_rows: Sequence[MultiStepSweepRow],
    color_rows: Sequence[MultiStepSweepRow],
) -> str:
    """Markdown for both ``pair(a,b)`` and ``color(red)`` calibration sweeps."""
    return (
        "### pair(a, b) — 4-step fixed trace\n\n"
        + format_multistep_table(pair_rows)
        + "\n\n### color(red) — 3-step fixed trace\n\n"
        + format_multistep_table(color_rows)
    )
