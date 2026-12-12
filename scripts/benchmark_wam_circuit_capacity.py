#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""1/2/4/8-tick WAM circuit capacity benchmark (existing backends).

Runs Prolog A15 serial + guarded k=2 rows, then times NumPy / JAX /
Handwired JS on the dumped serial-unroll cases. Writes a markdown report.

JAX primary rows (``jax_jit``) wrap each circuit's pure array state→state
evaluation in one whole-circuit ``jax.jit``, with compile timed via
``.lower(...).compile()`` as ``jit_compile_ms`` / ``backend_compile_ms``
and warm runs timed with ``jax.block_until_ready``. Comparison rows keep
per-primitive JIT as ``jax_jit_primitives`` and eager as ``jax_eager``.

Optional / manual — does not modify required CI jobs.

Usage (from repo root):
  python3 scripts/benchmark_wam_circuit_capacity.py
  python3 scripts/benchmark_wam_circuit_capacity.py --out benchmarks/wam_circuit_capacity_1_2_4_8.md
"""

from __future__ import annotations

import argparse
import json
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
TARGETS = REPO_ROOT / "src" / "unifyweaver" / "targets"
DUMP_PL = REPO_ROOT / "tests" / "wam_circuit_capacity_dump.pl"
PROLOG_BENCH = REPO_ROOT / "scripts" / "benchmark_wam_circuit_capacity.pl"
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


def _primary_cases(cases: list[dict]) -> list[dict]:
    out = []
    for case in cases:
        if case["name"].startswith(("early_halt", "guard_reject")):
            continue
        if "_serial_" not in case["name"]:
            continue
        out.append(case)
    return out


def _fill_ticks_from_prolog(rows: list[dict], prolog_rows: list[dict]) -> None:
    idx = {
        (r["workload"], r["budget"]): r
        for r in prolog_rows
        if r["mode"] == "serial_unroll"
    }
    for r in rows:
        key = (r["workload"], r["budget"])
        if key in idx:
            p = idx[key]
            r["ticks_per_invocation"] = p["ticks_per_invocation"]
            r["invocations"] = p["invocations"]
            r["total_compiled_ticks"] = p["total_compiled_ticks"]
            r["ticks_via_continuation"] = p["ticks_via_continuation"]
            r["ticks_via_fallback"] = p["ticks_via_fallback"]


def _base_row(case: dict, backend: str) -> dict:
    workload = case["name"].rsplit("_serial_", 1)[0]
    return {
        "workload": workload,
        "mode": "serial_unroll",
        "backend": backend,
        "budget": int(case["budget"]),
        "lowered_depth": int(case["lowered_depth"]),
        "op_count": int(case["op_count"]),
        "peak_state_cells_static": int(
            case.get("peak_state_cells_static", case.get("peak_state_cells", 0))
        ),
        "lower_ms": float(case.get("lower_ms", case.get("compile_ms", 0.0))),
        "backend_compile_ms": float(case.get("backend_compile_ms", 0.0)),
        "jit_compile_ms": None,
        "warm_ms": 0.0,
        "ticks_per_invocation": int(
            case.get(
                "ticks_per_invocation_oracle",
                case.get("ticks_inside_call_oracle", 0),
            )
        ),
        "invocations": int(case.get("invocations", 1)),
        "total_compiled_ticks": int(
            case.get(
                "total_compiled_ticks_oracle",
                case.get("ticks_inside_call_oracle", 0),
            )
        ),
        "ticks_via_continuation": 0,
        "ticks_via_fallback": 0,
        "bundling": "unsupported",
    }


def _numpy_rows(cases: list[dict]) -> list[dict]:
    try:
        from wam_circuit_py.evaluator import evaluate_circuit, states_equal
        from wam_circuit_py.numpy_backend import NumpyBackend
    except ImportError:
        return []
    backend = NumpyBackend()
    rows = []
    for case in cases:
        # backend_compile_ms: NumPy state load / setup cost (not Prolog lower).
        t0 = time.perf_counter()
        from wam_circuit_py.evaluator import load_circuit_state

        _ = load_circuit_state(case, backend=backend)
        t1 = time.perf_counter()
        setup_ms = (t1 - t0) * 1000.0

        def run(c=case):
            return evaluate_circuit(c, backend=backend)

        run()  # warm
        tw0 = time.perf_counter()
        for _ in range(3):
            got = run()
        tw1 = time.perf_counter()
        warm = (tw1 - tw0) * 1000.0 / 3.0
        assert states_equal(got.snapshot(backend), case["expected"]), case["name"]
        row = _base_row(case, "numpy")
        row["backend_compile_ms"] = setup_ms
        row["warm_ms"] = warm
        rows.append(row)
    return rows


def _block_ready(state, backend) -> None:
    import jax

    # Force device completion for tables/wires used in the snapshot.
    for vec in state.tables.values():
        jax.block_until_ready(vec)
    for val in state.wires.values():
        jax.block_until_ready(val)


def _jax_whole_circuit_one(case: dict) -> dict:
    """Compile+time+parity one case in-process (used by subprocess worker)."""
    from wam_circuit_py.evaluator import states_equal
    from wam_circuit_py.jax_circuit_jit import (
        compile_whole_circuit,
        time_whole_circuit_warm,
    )

    eng = compile_whole_circuit(case)
    warm = time_whole_circuit_warm(eng, iters=3)
    snap = eng.run()
    assert states_equal(snap, case["expected"]), case["name"]
    row = _base_row(case, "jax_jit")
    # Compile counted once in jit_compile_ms (not duplicated into backend_compile_ms).
    row["jit_compile_ms"] = float(eng.jit_compile_ms)
    row["backend_compile_ms"] = None
    row["warm_ms"] = warm
    return row


def _jax_whole_circuit_rows(cases: list[dict]) -> list[dict]:
    """Primary ``jax_jit`` rows: one whole-circuit ``jax.jit`` per case.

    Each case runs in a fresh subprocess so XLA peak memory is released
    between budgets (budget-8 circuits otherwise OOM a 16GB host).
    """
    try:
        import jax  # noqa: F401
    except ImportError:
        return []

    rows = []
    worker = REPO_ROOT / "scripts" / "_bench_jax_whole_circuit_worker.py"
    for case in cases:
        print(
            f"  jax_jit compile {case['name']} ({case['op_count']} ops)...",
            flush=True,
        )
        with tempfile.TemporaryDirectory() as td:
            case_path = Path(td) / "case.json"
            out_path = Path(td) / "row.json"
            case_path.write_text(json.dumps(case), encoding="utf-8")
            proc = subprocess.run(
                [
                    sys.executable,
                    str(worker),
                    str(case_path),
                    str(out_path),
                ],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode != 0:
                raise RuntimeError(
                    f"jax_jit worker failed for {case['name']} "
                    f"(exit {proc.returncode}):\n{proc.stderr[-4000:]}\n"
                    f"{proc.stdout[-2000:]}"
                )
            row = json.loads(out_path.read_text(encoding="utf-8"))
        rows.append(row)
        print(
            f"    jit_compile_ms={row['jit_compile_ms']:.2f} "
            f"warm_ms={row['warm_ms']:.4f}",
            flush=True,
        )
    return rows


def _jax_loop_rows(cases: list[dict], *, jit_primitives: bool, label: str) -> list[dict]:
    """Comparison rows: Python op-loop with optional per-primitive JIT."""
    try:
        from wam_circuit_py.evaluator import evaluate_circuit, states_equal
        from wam_circuit_py.jax_backend import JaxBackend
    except ImportError:
        return []
    backend = JaxBackend(jit_primitives=jit_primitives)
    rows = []
    for case in cases:
        # First call: includes JAX trace/compile of jitted primitives (when enabled).
        t0 = time.perf_counter()
        got0 = evaluate_circuit(case, backend=backend)
        _block_ready(got0, backend)
        t1 = time.perf_counter()
        first_ms = (t1 - t0) * 1000.0

        times = []
        got = got0
        for _ in range(3):
            tw0 = time.perf_counter()
            got = evaluate_circuit(case, backend=backend)
            _block_ready(got, backend)
            tw1 = time.perf_counter()
            times.append((tw1 - tw0) * 1000.0)
        warm = sum(times) / len(times)
        assert states_equal(got.snapshot(backend), case["expected"]), case["name"]

        row = _base_row(case, label)
        # Not a separate XLA compile of the whole circuit — first evaluation time.
        row["jit_compile_ms"] = None
        row["backend_compile_ms"] = first_ms  # first-call (primitives) / first-touch (eager)
        row["first_call_ms"] = first_ms if jit_primitives else None
        row["warm_ms"] = warm
        rows.append(row)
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
        times = []
        last = None
        for _ in range(3):
            r = _handwired_eval(case)
            assert r["ok"], case["name"]
            times.append(r["ms"])
            last = r
        # Each sample is a fresh Node process; ``ms`` is evaluateCircuit only
        # (process startup excluded). Not a warm in-process reuse.
        fresh = sum(times) / len(times)
        row = _base_row(case, "handwired_js")
        row["backend_compile_ms"] = None
        row["jit_compile_ms"] = None
        row["warm_ms"] = fresh
        row["timing_note"] = "fresh_process_startup_excluded"
        assert last is not None
        rows.append(row)
    return rows


def _fmt(v: Any) -> str:
    if v is None:
        return "—"
    if isinstance(v, float):
        return f"{v:.2f}"
    return str(v)


def _jax_device_lines() -> list[str]:
    try:
        import jax
    except ImportError:
        return ["- JAX: not installed"]
    backend = jax.default_backend()
    devices = ", ".join(str(d) for d in jax.devices())
    return [
        f"- JAX default_backend: `{backend}`",
        f"- JAX devices: `{devices}`",
    ]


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
        *_jax_device_lines(),
        "- Oracle: serial exact `ref_wam_step/3` reference ticks (not instructions).",
        "- Modes: `serial_unroll` (N concatenated full step lowerings in one call);",
        "  `guarded_bundle_k2` (Prolog A15 only; multipass k=2 window within budget).",
        "- Bundling: **unsupported** on NumPy / JAX / Handwired JS.",
        "- 24 transformer MLP blocks are a **reference budget only** — this report",
        "  does **not** convert IR dependency depth into layer-equivalence.",
        "- Tick columns:",
        "  - `Ticks/inv` = reference ticks completed in **one** compiled invocation",
        "  - `Invocs` / `Compiled ticks` = number of compiled invocations and their",
        "    total reference ticks (e.g. three k=2 passes ⇒ 2 / 3 / 6)",
        "  - `Cont` = continuation ticks still needed after the measured window",
        "  - `Fallback` = host exact-step ticks (never counted as compiled ticks)",
        "- Timing columns:",
        "  - `lower_ms` = shared Prolog IR lowering time",
        "  - `backend_compile_ms` = backend-local setup / first-call time:",
        "    - `jax_jit`: — (whole-circuit compile counted only in `jit_compile_ms`)",
        "    - `jax_jit_primitives` / `jax_eager`: first-call / first-touch wall time",
        "    - `handwired_js`: — (no separate compile; see `warm_ms`)",
        "  - `jit_compile_ms` = whole-circuit `.lower(...).compile()` only (`jax_jit`)",
        "  - `warm_ms` = mean of 3 timed runs:",
        "    - JAX/NumPy/Prolog: post-compile warm runs (`block_until_ready` for JAX)",
        "    - `handwired_js`: fresh-process evals (Node startup excluded; timed inside process)",
        "- `Peak cells (static)` = sum of declared table sizes (static footprint).",
        "- JAX labels:",
        "  - `jax_jit` = whole-circuit `jax.jit` of pure array state→state eval",
        "    (op list encoded + `lax.scan` interpreter; compile via `.lower().compile()`)",
        "  - `jax_jit_primitives` = Python op-loop with per-primitive `jax.jit`",
        "  - `jax_eager` = Python op-loop, no JIT",
        "- Timing noise: single-host wall times; treat as order-of-magnitude.",
        "",
        "## Results",
        "",
        "| Workload | Budget | Mode | Backend | Depth | Ops | Peak cells (static) | lower_ms | backend_compile_ms | jit_compile_ms | warm_ms | Ticks/inv | Invocs | Compiled ticks | Cont | Fallback | Bundling |",
        "|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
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
            "| {workload} | {budget} | {mode} | {backend} | {depth} | {ops} | {peak} | {lo} | {bc} | {jc} | {wm} | {tpi} | {inv} | {tot} | {cont} | {fb} | {bundle} |".format(
                workload=r["workload"],
                budget=r["budget"],
                mode=r["mode"],
                backend=r["backend"],
                depth=r["lowered_depth"],
                ops=r["op_count"],
                peak=r["peak_state_cells_static"],
                lo=_fmt(float(r.get("lower_ms") or 0.0)),
                bc=_fmt(r.get("backend_compile_ms")),
                jc=_fmt(r.get("jit_compile_ms")),
                wm=_fmt(float(r["warm_ms"])),
                tpi=r["ticks_per_invocation"],
                inv=r["invocations"],
                tot=r["total_compiled_ticks"],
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
            "- `lower_ms` is shared Prolog lowering; backends reuse the exported op list.",
            "- `guarded_bundle_k2` at budgets 4/8 is multipass over a compiled k=2 window,",
            "  not a single compiled 4/8-tick parallel bundle. Report ticks/inv = 2 with",
            "  Invocs = N, not N×2 as one forward pass.",
            "- Full `cir_lower_step` mux dominates op count/depth; specialization is a",
            "  separate A15 Slice 1 result (`benchmarks/wam_circuit_bundle_k2_slice1.md`).",
            "- Peak cells (static) is declared table footprint, not measured live occupancy.",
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
    ap.add_argument("--skip-jax-primitives", action="store_true")
    ap.add_argument("--skip-eager-jax", action="store_true")
    ap.add_argument("--prolog-rows", type=Path, default=None)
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
    cases = _primary_cases(_dump_cases())
    print(f"  {len(cases)} primary cases", flush=True)

    print("Timing NumPy...", flush=True)
    numpy_rows = _numpy_rows(cases)
    _fill_ticks_from_prolog(numpy_rows, prolog_rows)
    print(f"  {len(numpy_rows)} NumPy rows", flush=True)

    jax_rows: list[dict] = []
    prim_rows: list[dict] = []
    eager_rows: list[dict] = []
    if not args.skip_jax:
        print("Timing whole-circuit JAX JIT (jax_jit)...", flush=True)
        jax_rows = _jax_whole_circuit_rows(cases)
        _fill_ticks_from_prolog(jax_rows, prolog_rows)
        print(f"  {len(jax_rows)} jax_jit rows", flush=True)
        if not args.skip_jax_primitives:
            print("Timing JAX per-primitive JIT (jax_jit_primitives)...", flush=True)
            prim_rows = _jax_loop_rows(
                cases, jit_primitives=True, label="jax_jit_primitives"
            )
            _fill_ticks_from_prolog(prim_rows, prolog_rows)
            print(f"  {len(prim_rows)} jax_jit_primitives rows", flush=True)
        if not args.skip_eager_jax:
            print("Timing JAX eager (jax_eager)...", flush=True)
            eager_rows = _jax_loop_rows(cases, jit_primitives=False, label="jax_eager")
            _fill_ticks_from_prolog(eager_rows, prolog_rows)
            print(f"  {len(eager_rows)} jax_eager rows", flush=True)

    hw_rows: list[dict] = []
    if not args.skip_handwired:
        print("Timing Handwired JS...", flush=True)
        hw_rows = _handwired_rows(cases)
        _fill_ticks_from_prolog(hw_rows, prolog_rows)
        print(f"  {len(hw_rows)} Handwired rows", flush=True)

    rows = prolog_rows + numpy_rows + jax_rows + prim_rows + eager_rows + hw_rows
    machine = (
        f"{platform.node()} / {platform.platform()} / Python {platform.python_version()}"
    )
    md = _markdown(rows, machine)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(md, encoding="utf-8")
    print(f"Wrote {args.out}", flush=True)

    art = Path("/opt/cursor/artifacts")
    if art.is_dir():
        (art / "wam_circuit_capacity_1_2_4_8.md").write_text(md, encoding="utf-8")
        (art / "wam_circuit_capacity_rows.json").write_text(
            json.dumps(rows, indent=2), encoding="utf-8"
        )


if __name__ == "__main__":
    main()
