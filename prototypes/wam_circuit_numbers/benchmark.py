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


@dataclass
class SweepMetrics:
    layout: str
    precision: str
    k: int
    cleanup_every_step: bool
    wrong_decodes: int
    wrong_decisions: int
    exact_fallbacks: int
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


@dataclass
class LResult:
    precision: str
    k: int
    L: int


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
    in_range = 0

    for start in range(RANGE_N):
        expected = int(start + k)
        d = decoded[start]
        if d.fallback:
            exact_fallbacks += 1
            continue
        if expected < RANGE_N:
            in_range += 1
            if d.overflow:
                wrong_decisions += 1
            elif d.value is None or int(d.value) != expected:
                wrong_decodes += 1
        else:
            # Out of declared range under default trap: must report overflow,
            # never silently alias an in-range value.
            if d.overflow:
                continue
            if d.value is not None and 0 <= int(d.value) < RANGE_N:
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
                    detail=f"overflow={trap.overflow} value={trap.value}",
                    wrong_decision=not trap_ok,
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


def measure_L(precision: str, k: int, max_L: int = 4096) -> int:
    """Largest levels-per-pair with zero wrong decodes over a full sweep.

    One phase pair with ``L`` discrete angles; start at every value in
    ``0..L-1``; rotate +1 ``k`` times with independent snap cleanup after
    every step; decode must equal ``(start + k) mod L``.
    """
    twopi = 2.0 * np.pi

    def trial(levels: int) -> bool:
        if levels < 1:
            return False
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

    lo, hi = 1, max_L
    best = 1
    while lo <= hi:
        mid = (lo + hi) // 2
        if trial(mid):
            best = mid
            lo = mid + 1
        else:
            hi = mid - 1
    while best < max_L and trial(best + 1):
        best += 1
    return best


def run_l_measurement(
    precisions: Iterable[str] = PRECISIONS,
    ks: Iterable[int] = (64, 512),
) -> list[LResult]:
    """Measure L per precision. fp32 may hit the search cap (reported as that cap)."""
    out: list[LResult] = []
    # Caps keep CI bounded. fp32 with per-step cleanup stays exact far past
    # practical digit/residue alphabets; report the cap when no failure is found.
    caps = {"fp32": 65536, "fp16": 8192, "bf16": 2048, "int8": 512}
    for precision in precisions:
        for k in ks:
            L = measure_L(precision, k, max_L=caps.get(precision, 1024))
            out.append(LResult(precision=precision, k=k, L=L))
    return out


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

    return {
        "seed": SEED,
        "range": [0, RANGE_N - 1],
        "sweeps": [asdict(s) for s in sweeps],
        "decisions": [asdict(d) for d in decisions],
        "L": [asdict(r) for r in L_rows],
    }


def results_as_tables(results: dict) -> str:
    """Render markdown tables for PR / proposal results section."""
    lines: list[str] = []
    lines.append("### Sweep (wrong decodes / wrong decisions / exact fallbacks)")
    lines.append("")
    lines.append(
        "| Layout | Precision | k | Cleanup | Wrong decodes | "
        "Wrong decisions | Exact fallbacks | In-range starts |"
    )
    lines.append("|---|---|---:|---|---:|---:|---:|---:|")
    for s in results["sweeps"]:
        cleanup = "every step" if s["cleanup_every_step"] else "end only"
        lines.append(
            f"| {s['layout']} | {s['precision']} | {s['k']} | {cleanup} | "
            f"{s['wrong_decodes']} | {s['wrong_decisions']} | "
            f"{s['exact_fallbacks']} | {s['in_range_starts']} |"
        )

    lines.append("")
    lines.append("### L (levels per pair, cleanup every step)")
    lines.append("")
    lines.append("| Precision | k | L |")
    lines.append("|---|---:|---:|")
    for r in results["L"]:
        lines.append(f"| {r['precision']} | {r['k']} | {r['L']} |")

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


if __name__ == "__main__":
    main()
