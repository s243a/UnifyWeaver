#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""1/2/4/8-tick WAM circuit capacity benchmark (existing backends).

Runs Prolog A15 serial + guarded k=2 rows, then times NumPy / JAX /
Handwired JS on the dumped serial-unroll cases. Writes a markdown report.

Optional / manual — does not modify required CI jobs.

Usage (from repo root):
  python3 scripts/benchmark_wam_circuit_capacity.py
  python3 scripts/benchmark_wam_circuit_capacity.py --out benchmarks/wam_circuit_capacity_1_2_4_8.md
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
TARGETS = REPO_ROOT / "src" / "unifyweaver" / "targets"
DUMP_PL = REPO_ROOT / "tests" / "wam_circuit_capacity_dump.pl"
PROLOG_BENCH = REPO_ROOT / "scripts" / "benchmark_wam_circuit_capacity.pl"
HANDWIRED = TARGETS / "wam_circuit_handwired"
DEFAULT_OUT = REPO_ROOT / "benchmarks" / "wam_circuit_capacity_1_2_4_8.md"

sys.path.insert(0, str(TARGETS))


def _run_jsonl(cmd: list[str]) -> list[dict]:
    proc = subprocess.run(
        cmd,
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise SystemExit(
            f"command failed ({proc.returncode}): {' '.join(cmd)}\n{proc.stderr[-4000:]}"
        )
    rows = []
    for line in proc.stdout.splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def _dump_cases() -> list[dict]:
    return _run_jsonl(["swipl", "-q", "-g", "main", "-t", "halt", str(DUMP_PL)])


def _prolog_rows() -> list[dict]:
    return _run_jsonl(
        ["swipl", "-q", "-g", "main", "-t", "halt", str(PROLOG_BENCH)]
    )


def _time_eval(eval_fn, case: dict, warmup: int = 1, iters: int = 3) -> float:
    for _ in range(warmup):
        eval_fn(case)
    t0 = time.perf_counter()
    for _ in range(iters):
        eval_fn(case)
    t1 = time.perf_counter()
    return (t1 - t0) * 1000.0 / iters


def _numpy_rows(cases: list[dict]) -> list[dict]:
    try:
        from wam_circuit_py.evaluator import evaluate_circuit
        from wam_circuit_py.numpy_backend import NumpyBackend
    except ImportError:
        return []
    backend = NumpyBackend()
    rows = []
    for case in cases:
        if not str(case["name"]).endswith(
            tuple(f"_serial_{b}" for b in (1, 2, 4, 8))
        ) and "serial_" not in case["name"]:
            continue
        # Only primary workloads (skip early_halt / guard_reject seeds).
        if case["name"].startswith(("early_halt", "guard_reject")):
            continue
        warm = _time_eval(lambda c: evaluate_circuit(c, backend=backend), case)

        def once(c=case):
            return evaluate_circuit(c, backend=backend)

        # compile_ms already measured in Prolog dump; backends consume prepared ops.
        compile_ms = float(case.get("compile_ms", 0.0))
        workload = case["name"].rsplit("_serial_", 1)[0]
        rows.append(
            {
                "workload": workload,
                "mode": "serial_unroll",
                "backend": "numpy",
                "budget": int(case["budget"]),
                "lowered_depth": int(case["lowered_depth"]),
                "op_count": int(case["op_count"]),
                "peak_state_cells": int(case["peak_state_cells"]),
                "compile_ms": compile_ms,
                "warm_ms": warm,
                "ticks_inside_call": int(case["ticks_inside_call_oracle"]),
                "ticks_via_continuation": 0,  # filled below from live check
                "ticks_via_fallback": 0,
                "bundling": "unsupported",
            }
        )
        got = once()
        wires = got.snapshot(backend)["wires"]
        halted = (
            wires.get("done", 0) == 1
            or wires.get("fail", 0) == 1
            or wires.get("incomplete", 0) == 1
        )
        if not halted:
            # Remaining ticks estimated as oracle continuation from dump name budget.
            # Host would re-invoke; mark as needing continuation (>0 unknown exact).
            rows[-1]["ticks_via_continuation"] = -1  # unknown without host loop
        # Fix continuation using dump oracle vs halted: recompute via Prolog split
        # already present for primary cases — keep 0 when halted else leave marker.
        if halted:
            rows[-1]["ticks_via_continuation"] = 0
    return rows


def _jax_rows(cases: list[dict]) -> list[dict]:
    try:
        from wam_circuit_py.evaluator import evaluate_circuit
        from wam_circuit_py.jax_backend import JaxBackend
    except ImportError:
        return []
    backend = JaxBackend()
    rows = []
    for case in cases:
        if case["name"].startswith(("early_halt", "guard_reject")):
            continue
        if "_serial_" not in case["name"]:
            continue
        warm = _time_eval(lambda c: evaluate_circuit(c, backend=backend), case)
        got = evaluate_circuit(case, backend=backend)
        wires = got.snapshot(backend)["wires"]
        halted = (
            wires.get("done", 0) == 1
            or wires.get("fail", 0) == 1
            or wires.get("incomplete", 0) == 1
        )
        workload = case["name"].rsplit("_serial_", 1)[0]
        rows.append(
            {
                "workload": workload,
                "mode": "serial_unroll",
                "backend": "jax",
                "budget": int(case["budget"]),
                "lowered_depth": int(case["lowered_depth"]),
                "op_count": int(case["op_count"]),
                "peak_state_cells": int(case["peak_state_cells"]),
                "compile_ms": float(case.get("compile_ms", 0.0)),
                "warm_ms": warm,
                "ticks_inside_call": int(case["ticks_inside_call_oracle"]),
                "ticks_via_continuation": 0 if halted else -1,
                "ticks_via_fallback": 0,
                "bundling": "unsupported",
            }
        )
    return rows


def _handwired_eval(case: dict) -> dict:
    eval_mjs = REPO_ROOT / "scripts" / "wam_circuit_capacity_handwired_eval.mjs"
    with tempfile.TemporaryDirectory() as td:
        case_path = Path(td) / "case.json"
        case_path.write_text(json.dumps(case), encoding="utf-8")
        proc = subprocess.run(
            ["node", str(eval_mjs), str(case_path)],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(proc.stderr[-2000:])
        return json.loads(proc.stdout)


def _handwired_rows(cases: list[dict]) -> list[dict]:
    if not shutil.which("node"):
        return []
    rows = []
    for case in cases:
        if case["name"].startswith(("early_halt", "guard_reject")):
            continue
        if "_serial_" not in case["name"]:
            continue
        # warmup
        _handwired_eval(case)
        times = []
        last = None
        for _ in range(3):
            last = _handwired_eval(case)
            times.append(last["ms"])
        warm = sum(times) / len(times)
        wires = last["wires"]
        halted = (
            wires.get("done", 0) == 1
            or wires.get("fail", 0) == 1
            or wires.get("incomplete", 0) == 1
        )
        workload = case["name"].rsplit("_serial_", 1)[0]
        rows.append(
            {
                "workload": workload,
                "mode": "serial_unroll",
                "backend": "handwired_js",
                "budget": int(case["budget"]),
                "lowered_depth": int(case["lowered_depth"]),
                "op_count": int(case["op_count"]),
                "peak_state_cells": int(case["peak_state_cells"]),
                "compile_ms": float(case.get("compile_ms", 0.0)),
                "warm_ms": warm,
                "ticks_inside_call": int(case["ticks_inside_call_oracle"]),
                "ticks_via_continuation": 0 if halted else -1,
                "ticks_via_fallback": 0,
                "bundling": "unsupported",
            }
        )
    return rows


def _fill_continuation_from_prolog(rows: list[dict], prolog_rows: list[dict]) -> None:
    idx = {
        (r["workload"], r["mode"], r["budget"]): r
        for r in prolog_rows
        if r["mode"] == "serial_unroll"
    }
    for r in rows:
        key = (r["workload"], "serial_unroll", r["budget"])
        if key in idx:
            r["ticks_via_continuation"] = idx[key]["ticks_via_continuation"]
            r["ticks_inside_call"] = idx[key]["ticks_inside_call"]


def _fmt(v) -> str:
    if isinstance(v, float):
        return f"{v:.2f}"
    return str(v)


def _markdown(rows: list[dict], machine: str) -> str:
    lines = [
        "# WAM Circuit Multi-Tick Capacity (1/2/4/8)",
        "",
        "Proposal sketch: `docs/proposals/WAM_CIRCUIT_COMPOSITION_PROPOSAL.md`",
        "section *Multi-tick capacity test sketch (existing backends)*.",
        "",
        "## Setup",
        "",
        f"- Machine: `{machine}`",
        "- Oracle: serial exact `ref_wam_step/3` reference ticks (not instructions).",
        "- Modes: `serial_unroll` (N concatenated full step lowerings in one call);",
        "  `guarded_bundle_k2` (Prolog A15 only; multipass k=2 window within budget).",
        "- Bundling: **unsupported** on NumPy / JAX / Handwired JS.",
        "- 24 transformer MLP blocks are a **reference budget only** — this report",
        "  does **not** convert IR dependency depth into layer-equivalence.",
        "- Warm method: 1 dry run then mean of 3 timed evals (Prolog / NumPy / JAX);",
        "  Handwired JS uses 1 dry run + mean of 3 Node evals.",
        "- Timing noise: single-host wall times; treat as order-of-magnitude.",
        "",
        "## Results",
        "",
        "| Workload | Budget | Mode | Backend | Depth | Ops | Peak cells | Compile ms | Warm ms | Ticks in call | Cont | Fallback | Bundling |",
        "|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    order = sorted(
        rows,
        key=lambda r: (
            r["workload"],
            int(r["budget"]),
            r["mode"],
            r["backend"],
        ),
    )
    for r in order:
        lines.append(
            "| {workload} | {budget} | {mode} | {backend} | {depth} | {ops} | {peak} | {c_ms} | {w_ms} | {tin} | {cont} | {fb} | {bundle} |".format(
                workload=r["workload"],
                budget=r["budget"],
                mode=r["mode"],
                backend=r["backend"],
                depth=r["lowered_depth"],
                ops=r["op_count"],
                peak=r["peak_state_cells"],
                c_ms=_fmt(float(r["compile_ms"])),
                w_ms=_fmt(float(r["warm_ms"])),
                tin=r["ticks_inside_call"],
                cont=r["ticks_via_continuation"],
                fb=r["ticks_via_fallback"],
                bundle=r.get("bundling", ""),
            )
        )
    lines.extend(
        [
            "",
            "## Caveats",
            "",
            "- `compile_ms` for NumPy/JAX/Handwired is the Prolog lower+compile time of the",
            "  exported op list (backends consume prepared primitives).",
            "- `guarded_bundle_k2` at budgets 4/8 is multipass over a compiled k=2 window,",
            "  not a single compiled 4/8-tick parallel bundle.",
            "- Full `cir_lower_step` mux dominates op count/depth; specialization is a",
            "  separate A15 Slice 1 result (`benchmarks/wam_circuit_bundle_k2_slice1.md`).",
            "- Peak state cells = sum of declared table sizes (static footprint).",
            "",
            "## Re-run",
            "",
            "```bash",
            "python3 scripts/benchmark_wam_circuit_capacity.py",
            "swipl -q -g run_tests -t halt tests/test_wam_circuit_capacity.pl",
            "python3 -m unittest tests.test_wam_circuit_capacity_backends -v",
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--skip-handwired", action="store_true")
    ap.add_argument("--skip-jax", action="store_true")
    ap.add_argument(
        "--prolog-rows",
        type=Path,
        default=None,
        help="Reuse an existing Prolog JSONL row file instead of re-running SWI",
    )
    args = ap.parse_args()

    if args.prolog_rows:
        print(f"Loading Prolog rows from {args.prolog_rows}...", flush=True)
        prolog_rows = [
            json.loads(line)
            for line in args.prolog_rows.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    else:
        print("Running Prolog capacity benchmark rows...", flush=True)
        prolog_rows = _prolog_rows()
    print(f"  {len(prolog_rows)} Prolog rows", flush=True)

    print("Dumping serial-unroll JSONL cases...", flush=True)
    cases = _dump_cases()
    print(f"  {len(cases)} cases", flush=True)

    print("Timing NumPy...", flush=True)
    numpy_rows = _numpy_rows(cases)
    _fill_continuation_from_prolog(numpy_rows, prolog_rows)
    print(f"  {len(numpy_rows)} NumPy rows", flush=True)

    jax_rows: list[dict] = []
    if not args.skip_jax:
        print("Timing JAX...", flush=True)
        jax_rows = _jax_rows(cases)
        _fill_continuation_from_prolog(jax_rows, prolog_rows)
        print(f"  {len(jax_rows)} JAX rows", flush=True)

    hw_rows: list[dict] = []
    if not args.skip_handwired:
        print("Timing Handwired JS...", flush=True)
        hw_rows = _handwired_rows(cases)
        _fill_continuation_from_prolog(hw_rows, prolog_rows)
        print(f"  {len(hw_rows)} Handwired rows", flush=True)

    rows = prolog_rows + numpy_rows + jax_rows + hw_rows
    machine = f"{platform.node()} / {platform.platform()} / Python {platform.python_version()}"
    md = _markdown(rows, machine)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(md, encoding="utf-8")
    print(f"Wrote {args.out}", flush=True)

    # Also stash a copy under artifacts for the PR walkthrough.
    art = Path("/opt/cursor/artifacts")
    if art.is_dir():
        (art / "wam_circuit_capacity_1_2_4_8.md").write_text(md, encoding="utf-8")
        (art / "wam_circuit_capacity_rows.json").write_text(
            json.dumps(rows, indent=2), encoding="utf-8"
        )


if __name__ == "__main__":
    main()
