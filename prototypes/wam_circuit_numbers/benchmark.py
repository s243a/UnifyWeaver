# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Rotating-counter benchmark runner (first slice)."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from typing import Iterable

import numpy as np

from .layouts import (
    LAYOUTS,
    RANGE_N,
    DecodeResult,
    Layout,
    decide_overflow_step,
)
from .precision import PRECISIONS, store

SEED = 20261206
K_VALUES = (1, 8, 64, 512)
CLEANUP_SETTINGS = (False, True)  # False = decode only at chunk end

# Compiler-chosen alphabets used by this slice's layouts (validate each).
COMPILER_LEVELS = (7, 10, 11, 13, 17)

# Exhaustive size sweep caps. Pass/fail is not monotone in size (int8: 380
# fails, 381 passes), so binary search is invalid; every size in 1..cap is
# tested. Caps keep CI bounded.
SIZE_SWEEP_CAPS = {"fp32": 1024, "fp16": 1024, "bf16": 1024, "int8": 512}


@dataclass
class SweepMetrics:
    layout: str
    precision: str
    k: int
    cleanup_every_step: bool
    wrong_decodes: int
    wrong_decisions: int
    exact_fallbacks: int
    exact_fallbacks_in_range: int
    exact_fallbacks_bound_crossing: int
    traps_phase: int
    traps_host: int
    starts: int
    in_range_starts: int


@dataclass
class DecisionCaseResult:
    case: str
    layout: str
    precision: str
    ok: bool
    detail: str
    wrong_decision: bool = False
    exact_fallback: bool = False
    trap_source: str | None = None


@dataclass
class SizeSweepResult:
    precision: str
    k: int
    max_tested: int
    passing_sizes: list[int]
    passing_ranges: list[tuple[int, int]]
    largest_passing: int | None
    # True when every size in 1..max_tested passed (capacity is the cap, not
    # a failure threshold).
    all_pass_to_cap: bool
    note: str = ""


@dataclass
class LevelValidation:
    precision: str
    k: int
    level: int
    passed: bool


def sizes_to_ranges(sizes: Iterable[int]) -> list[tuple[int, int]]:
    """Compress a sorted unique size list into inclusive (lo, hi) ranges."""
    xs = sorted({int(s) for s in sizes})
    if not xs:
        return []
    ranges: list[tuple[int, int]] = []
    lo = hi = xs[0]
    for x in xs[1:]:
        if x == hi + 1:
            hi = x
        else:
            ranges.append((lo, hi))
            lo = hi = x
    ranges.append((lo, hi))
    return ranges


def format_ranges(ranges: list[tuple[int, int]]) -> str:
    parts = []
    for lo, hi in ranges:
        parts.append(str(lo) if lo == hi else f"{lo}–{hi}")
    return ", ".join(parts) if parts else "(none)"


def _run_chunk(
    layout: Layout,
    starts: np.ndarray,
    k: int,
    precision: str,
    cleanup_every_step: bool,
) -> tuple[list[DecodeResult], np.ndarray]:
    """Encode starts, rotate +1 k times with storage; optional per-step cleanup."""
    pairs = layout.encode(starts)
    pairs = store(pairs, precision)
    for _ in range(k):
        pairs = layout.rotate_plus_one(pairs)
        pairs = store(pairs, precision)
        if cleanup_every_step:
            pairs = layout.cleanup(pairs)
            pairs = store(pairs, precision)
    decoded = layout.decode(pairs, overflow_policy="trap")
    return decoded, pairs


def run_sweep(
    layout: Layout,
    precision: str,
    k: int,
    cleanup_every_step: bool,
) -> SweepMetrics:
    """Sweep every start in 0..RANGE_N-1 for one layout/precision/k/cleanup."""
    starts = np.arange(RANGE_N, dtype=np.int64)
    decoded, _ = _run_chunk(layout, starts, k, precision, cleanup_every_step)

    wrong_decodes = 0
    wrong_decisions = 0
    exact_fallbacks = 0
    fallbacks_in_range = 0
    fallbacks_bound = 0
    traps_phase = 0
    traps_host = 0
    in_range = 0

    for start in range(RANGE_N):
        expected = int(start + k)
        bound_crossing = expected >= RANGE_N
        d = decoded[start]
        if d.fallback:
            exact_fallbacks += 1
            if bound_crossing:
                fallbacks_bound += 1
            else:
                fallbacks_in_range += 1
            continue
        if not bound_crossing:
            in_range += 1
            if d.overflow:
                wrong_decisions += 1
            elif d.value is None or int(d.value) != expected:
                wrong_decodes += 1
            continue

        # Bound-crossing under trap: phase overflow, host trap on alias, or error.
        if d.overflow and (d.trap_source or "phase") == "phase":
            traps_phase += 1
            continue
        if d.overflow and d.trap_source == "host":
            traps_host += 1
            continue
        if d.value is not None and 0 <= int(d.value) < RANGE_N:
            # Phase code aliased into range; exact host check would trap.
            traps_host += 1
            wrong_decisions += 1
        else:
            wrong_decodes += 1

    return SweepMetrics(
        layout=layout.name,
        precision=precision,
        k=k,
        cleanup_every_step=cleanup_every_step,
        wrong_decodes=wrong_decodes,
        wrong_decisions=wrong_decisions,
        exact_fallbacks=exact_fallbacks,
        exact_fallbacks_in_range=fallbacks_in_range,
        exact_fallbacks_bound_crossing=fallbacks_bound,
        traps_phase=traps_phase,
        traps_host=traps_host,
        starts=RANGE_N,
        in_range_starts=in_range,
    )


def run_carry_case(
    layout: Layout,
    precision: str,
    start: int,
    cleanup_every_step: bool = True,
) -> tuple[bool, str]:
    """Ordinary carry: start → start+1 must decode exactly (in-range)."""
    starts = np.asarray([start], dtype=np.int64)
    decoded, _ = _run_chunk(layout, starts, 1, precision, cleanup_every_step)
    d = decoded[0]
    if d.fallback:
        return False, f"fallback on {start}+1"
    if d.overflow:
        return False, f"false overflow on {start}+1"
    if d.value != start + 1:
        return False, f"decoded {d.value}, expected {start + 1}"
    return True, "ok"


def run_decision_cases(precisions: Iterable[str] = ("int8",)) -> list[DecisionCaseResult]:
    """Carries, overflow trap/wrap, and int8 order comparisons."""
    rng = np.random.default_rng(SEED)
    _ = int(rng.integers(0, 1))  # pin seed use even when no jitter is applied

    results: list[DecisionCaseResult] = []
    layouts = list(LAYOUTS.values())

    for precision in ("fp32", "int8"):
        for layout in layouts:
            for start, label in ((9, "carry_9_10"), (99, "carry_99_100")):
                ok, detail = run_carry_case(layout, precision, start, cleanup_every_step=True)
                results.append(
                    DecisionCaseResult(
                        case=label,
                        layout=layout.name,
                        precision=precision,
                        ok=ok,
                        detail=detail,
                        wrong_decision=not ok,
                    )
                )

    for layout in layouts:
        for precision in ("fp32", "int8"):
            trap = decide_overflow_step(layout, 999, precision, "trap", store)
            trap_ok = bool(trap.overflow) and trap.value != 0
            results.append(
                DecisionCaseResult(
                    case="overflow_999_trap",
                    layout=layout.name,
                    precision=precision,
                    ok=trap_ok,
                    detail=(
                        f"overflow={trap.overflow} value={trap.value} "
                        f"trap_source={trap.trap_source}"
                    ),
                    wrong_decision=not trap_ok,
                    trap_source=trap.trap_source,
                )
            )
            wrap = decide_overflow_step(layout, 999, precision, "wrap", store)
            wrap_ok = (not wrap.overflow) and wrap.value == 0 and not wrap.fallback
            results.append(
                DecisionCaseResult(
                    case="overflow_999_wrap",
                    layout=layout.name,
                    precision=precision,
                    ok=wrap_ok,
                    detail=(
                        f"overflow={wrap.overflow} value={wrap.value} "
                        f"fallback={wrap.fallback}"
                    ),
                    wrong_decision=not wrap_ok,
                    exact_fallback=bool(wrap.fallback),
                )
            )

    order_cases = (
        ("order_81_lt_82", 81, 82, True),
        ("order_82_lt_81", 82, 81, False),
        ("order_81_lt_81", 81, 81, False),
    )
    for precision in precisions:
        for layout in layouts:
            for case, a, b, expect_lt in order_cases:
                pa = store(layout.encode(np.asarray([a])), precision)
                pb = store(layout.encode(np.asarray([b])), precision)
                decision, used_fb = layout.compare_lt(pa[0], pb[0])
                if decision == "fallback":
                    got_lt = a < b
                    ok = got_lt == expect_lt
                    results.append(
                        DecisionCaseResult(
                            case=case,
                            layout=layout.name,
                            precision=precision,
                            ok=ok,
                            detail=f"exact_fallback decision lt={got_lt}",
                            wrong_decision=not ok,
                            exact_fallback=True,
                        )
                    )
                    continue
                got_lt = decision == "lt"
                ok = got_lt == expect_lt
                results.append(
                    DecisionCaseResult(
                        case=case,
                        layout=layout.name,
                        precision=precision,
                        ok=ok,
                        detail=f"decision={decision} used_fallback={used_fb}",
                        wrong_decision=not ok,
                        exact_fallback=False,
                    )
                )
    return results


def trial_one_pair(precision: str, k: int, levels: int) -> bool:
    """One phase pair with ``levels`` angles; full start sweep; cleanup every step."""
    if levels < 1:
        return False
    twopi = 2.0 * np.pi
    starts = np.arange(levels, dtype=np.int64)
    angles = twopi * starts.astype(np.float64) / levels
    pairs = np.stack([np.cos(angles), np.sin(angles)], axis=-1).astype(np.float32)
    pairs = pairs[:, None, :]
    delta = twopi / levels
    c = np.float32(np.cos(delta))
    s = np.float32(np.sin(delta))
    for _ in range(k):
        x = pairs[..., 0]
        y = pairs[..., 1]
        pairs = np.stack([x * c - y * s, x * s + y * c], axis=-1).astype(np.float32)
        pairs = store(pairs, precision)
        ang = np.arctan2(pairs[..., 1], pairs[..., 0])
        step = twopi / levels
        idx = np.rint(ang / step) % levels
        snapped = idx * step
        pairs = np.stack([np.cos(snapped), np.sin(snapped)], axis=-1).astype(np.float32)
        pairs = store(pairs, precision)
    ang = np.arctan2(pairs[..., 1], pairs[..., 0])[..., 0]
    step = twopi / levels
    got = (np.rint(ang / step) % levels).astype(np.int64)
    expected = (starts + k) % levels
    return bool(np.all(got == expected))


def measure_passing_sizes(
    precision: str,
    k: int,
    max_L: int | None = None,
) -> SizeSweepResult:
    """Exhaustive size sweep: pass/fail is not monotone, so no binary search.

    Returns every passing size in ``1..max_L`` compressed to ranges. The
    largest passing size is a tested capacity, not a guarantee that every
    smaller size works.
    """
    cap = int(max_L if max_L is not None else SIZE_SWEEP_CAPS.get(precision, 512))
    passing: list[int] = []
    for levels in range(1, cap + 1):
        if trial_one_pair(precision, k, levels):
            passing.append(levels)
    ranges = sizes_to_ranges(passing)
    largest = max(passing) if passing else None
    all_pass = len(passing) == cap
    note = (
        "largest passing size is a tested capacity, not a guarantee that "
        "every smaller size works (pass/fail is not monotone in size)"
    )
    if all_pass:
        note = (
            f"all sizes 1–{cap} passed within the exhaustive cap; "
            + note
        )
    return SizeSweepResult(
        precision=precision,
        k=k,
        max_tested=cap,
        passing_sizes=passing,
        passing_ranges=ranges,
        largest_passing=largest,
        all_pass_to_cap=all_pass,
        note=note,
    )


def validate_compiler_levels(
    precisions: Iterable[str] = PRECISIONS,
    ks: Iterable[int] = (64, 512),
    levels: Iterable[int] = COMPILER_LEVELS,
) -> list[LevelValidation]:
    """Pass/fail for the bases/moduli this slice's layouts actually use."""
    out: list[LevelValidation] = []
    for precision in precisions:
        for k in ks:
            for level in levels:
                out.append(
                    LevelValidation(
                        precision=precision,
                        k=k,
                        level=int(level),
                        passed=trial_one_pair(precision, k, int(level)),
                    )
                )
    return out


def run_l_measurement(
    precisions: Iterable[str] = PRECISIONS,
    ks: Iterable[int] = (64, 512),
) -> list[SizeSweepResult]:
    """Exhaustive passing-size sweeps per precision at k = 64 and 512."""
    out: list[SizeSweepResult] = []
    for precision in precisions:
        for k in ks:
            out.append(measure_passing_sizes(precision, k))
    return out


def _size_result_dict(r: SizeSweepResult) -> dict:
    d = asdict(r)
    # Keep JSON lean: ranges + largest are enough; full size lists are long.
    d["passing_ranges_str"] = format_ranges(r.passing_ranges)
    d["n_passing"] = len(r.passing_sizes)
    # Drop the raw list from the default payload (still recoverable from ranges).
    d.pop("passing_sizes", None)
    return d


def run_benchmark(
    layouts: Iterable[str] | None = None,
    precisions: Iterable[str] = PRECISIONS,
    ks: Iterable[int] = K_VALUES,
    include_decisions: bool = True,
    include_L: bool = True,
) -> dict:
    """Run the full first-slice benchmark. Fixed seed."""
    np.random.seed(SEED)
    layout_names = list(layouts) if layouts is not None else list(LAYOUTS.keys())
    sweeps: list[SweepMetrics] = []
    for name in layout_names:
        layout = LAYOUTS[name]
        for precision in precisions:
            for k in ks:
                for cleanup in CLEANUP_SETTINGS:
                    sweeps.append(run_sweep(layout, precision, k, cleanup))

    decisions = run_decision_cases() if include_decisions else []
    L_rows = run_l_measurement(precisions=precisions) if include_L else []
    level_rows = validate_compiler_levels(precisions=precisions) if include_L else []

    return {
        "seed": SEED,
        "range": [0, RANGE_N - 1],
        "sweeps": [asdict(s) for s in sweeps],
        "decisions": [asdict(d) for d in decisions],
        "L": [_size_result_dict(r) for r in L_rows],
        "compiler_levels": [asdict(v) for v in level_rows],
    }


def results_as_tables(results: dict) -> str:
    """Render markdown tables for PR / proposal results section."""
    lines: list[str] = []
    lines.append(
        "### Sweep (wrong decodes / wrong decisions / fallbacks in-range|bound / "
        "traps phase|host)"
    )
    lines.append("")
    lines.append(
        "| Layout | Precision | k | Cleanup | Wrong decodes | Wrong decisions | "
        "Fallbacks (in-range / bound) | Traps (phase / host) |"
    )
    lines.append("|---|---|---:|---|---:|---:|---:|---:|")
    for s in results["sweeps"]:
        cleanup = "every step" if s["cleanup_every_step"] else "end only"
        fb = (
            f"{s['exact_fallbacks_in_range']}/{s['exact_fallbacks_bound_crossing']}"
        )
        traps = f"{s['traps_phase']}/{s['traps_host']}"
        lines.append(
            f"| {s['layout']} | {s['precision']} | {s['k']} | {cleanup} | "
            f"{s['wrong_decodes']} | {s['wrong_decisions']} | {fb} | {traps} |"
        )

    lines.append("")
    lines.append(
        "### Passing sizes per pair (exhaustive sweep; cleanup every step)"
    )
    lines.append("")
    lines.append(
        "Pass/fail is not monotone in size, so sizes are listed as ranges. "
        "The largest passing size is a tested capacity, not a guarantee that "
        "every smaller size works."
    )
    lines.append("")
    lines.append(
        "| Precision | k | Max tested | Passing ranges | Largest passing |"
    )
    lines.append("|---|---:|---:|---|---:|")
    for r in results["L"]:
        lines.append(
            f"| {r['precision']} | {r['k']} | {r['max_tested']} | "
            f"{r['passing_ranges_str']} | {r['largest_passing']} |"
        )

    lines.append("")
    lines.append(
        "### Compiler bases/moduli validation (7, 10, 11, 13, 17)"
    )
    lines.append("")
    lines.append("| Precision | k | Level | Pass |")
    lines.append("|---|---:|---:|---|")
    for v in results["compiler_levels"]:
        lines.append(
            f"| {v['precision']} | {v['k']} | {v['level']} | "
            f"{'yes' if v['passed'] else 'no'} |"
        )

    lines.append("")
    lines.append("### Decision / overflow cases")
    lines.append("")
    lines.append("| Case | Layout | Precision | OK | Detail |")
    lines.append("|---|---|---|---|---|")
    for d in results["decisions"]:
        lines.append(
            f"| {d['case']} | {d['layout']} | {d['precision']} | "
            f"{'yes' if d['ok'] else 'no'} | {d['detail']} |"
        )
    return "\n".join(lines)


def main() -> None:
    results = run_benchmark()
    print(results_as_tables(results))
    print()
    print("JSON_SUMMARY_BEGIN")
    print(json.dumps(results, indent=2, sort_keys=True))
    print("JSON_SUMMARY_END")


# Back-compat alias used by older call sites / tests that want "largest only".
def measure_L(precision: str, k: int, max_L: int = 4096) -> int:
    """Largest passing size in an exhaustive sweep up to ``max_L`` (or 0)."""
    result = measure_passing_sizes(precision, k, max_L=max_L)
    return int(result.largest_passing or 0)


if __name__ == "__main__":
    main()
