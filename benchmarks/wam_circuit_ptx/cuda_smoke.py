#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""CUDA smoke test for the PTX backend: load, run, compare with the simulator.

Small, self-contained (no SWI-Prolog, no fixtures): it builds a handful of
synthetic circuits that use every op kind, then for each one

1. generates the PTX kernel and loads it through the CUDA driver
   (``cuModuleLoadData``; this is the first time the loader runs);
2. runs one step on the GPU and on the PTX-semantics CPU simulator, and
   requires identical wires, tables and status. For the cases that must
   fail, it requires the same exception type and message. Each case is also
   checked against the NumPy reference evaluator;
3. launches a batch of threads with **different** states and compares every
   thread's raw result (wires, tables, first failing check, bad value,
   incomplete latch) with the simulator on that state. This catches
   per-thread offset or stride mistakes that a batch of identical copies
   would hide;
4. runs a 3-step loop and compares every step of the trace.

Run on a CUDA machine from the repo root::

    pip install numpy cuda-python
    python3 benchmarks/wam_circuit_ptx/cuda_smoke.py            # sm_75 (GTX 1660 SUPER)
    python3 benchmarks/wam_circuit_ptx/cuda_smoke.py --target sm_86

It prints one line per check and ``CUDA_SMOKE PASS n/n`` (exit 0) or
``CUDA_SMOKE FAIL ...`` (exit 1). Exit 2 means no CUDA device is visible.
"""

from __future__ import annotations

import argparse
import copy
import random
import sys
import time
import traceback
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src" / "unifyweaver" / "targets"))

from wam_circuit_py.evaluator import evaluate_circuit, states_equal  # noqa: E402
from wam_circuit_py.numpy_backend import NumpyBackend  # noqa: E402
from wam_circuit_py.ptx_backend import PtxCircuit, cuda_available  # noqa: E402


def base_case(ops, *, max_steps=1):
    return {
        "name": "smoke",
        "max_steps": max_steps,
        "decls": {
            "tables": [
                {"name": "heap_tag", "size": 4, "grid": [0, 3]},
                {"name": "heap_val", "size": 4, "grid": [0, 1_000_000]},
            ],
            "wires": [
                {"name": "fail", "grid": [0, 1]},
                {"name": "incomplete", "grid": [0, 1]},
                {"name": "heap_top", "grid": [0, 8]},
                {"name": "acc", "grid": [-1_000_000, 1_000_000]},
                {"name": "mode_read", "grid": [0, 1]},
            ],
        },
        "state0": {
            "tables": {"heap_tag": [0, 1, 2, 3], "heap_val": [10, 20, 30, 40]},
            "wires": {"fail": 0, "incomplete": 0, "heap_top": 2, "acc": 0, "mode_read": 1},
            "status": "ok",
        },
        "ops": ops,
    }


# Every op kind, both affine paths (f32 fast path and s64 with checks),
# ReGLU on both sides of 0, short circuit, in- and out-of-range reads.
CASES = {
    "affine_f32_path": base_case([
        {"op": "affine", "out": "heap_top", "bias": 1, "terms": [{"w": 1, "x": "heap_top"}]},
    ]),
    "affine_s64_path": base_case([
        {"op": "index_read", "out": "v", "table": "heap_val", "index": "heap_top"},
        # 20 * 1,000,000 can exceed 2^24, so this affine keeps its s64 checks.
        {"op": "affine", "out": "acc", "bias": -5, "terms": [{"w": 20, "x": "v"}, {"w": -2, "x": "heap_top"}]},
    ]),
    "reglu_both_signs": base_case([
        {"op": "param", "out": "g", "init": -4, "frozen": True},
        {"op": "reglu", "out": "r0", "gate": "g", "val": 7},
        {"op": "index_read", "out": "v", "table": "heap_val", "index": 1},
        {"op": "reglu", "out": "r1", "gate": "heap_top", "val": "v"},
        {"op": "affine", "out": "acc", "bias": 0, "terms": [{"w": 1, "x": "r0"}, {"w": 1, "x": "r1"}]},
    ]),
    "boolean_and_short_circuit": base_case([
        {"op": "boolean", "out": "b", "expr": {"op": "and", "args": [
            {"op": "ge", "args": ["heap_top", 1]},
            {"op": "or", "args": [{"op": "eq", "args": ["acc", 0]}, "missing_wire"]},
        ]}},
        {"op": "affine", "out": "mode_read", "bias": 0, "terms": [{"w": 1, "x": "b"}]},
    ]),
    "slot_assign_then_read": base_case([
        {"op": "param", "out": "t", "init": 3, "frozen": True},
        {"op": "slot_assign", "table": "heap_tag", "index": 0, "value": "t"},
        {"op": "index_read", "out": "x", "table": "heap_tag", "index": 0},
        {"op": "affine", "out": "heap_top", "bias": 0, "terms": [{"w": 2, "x": "x"}]},
    ]),
    "out_of_range_read_sets_incomplete": base_case([
        {"op": "index_read", "out": "x", "table": "heap_val", "index": 9},
    ]),
    "must_fail_affine_overflow": base_case([
        {"op": "affine", "out": "x", "bias": 16777216, "terms": []},
        {"op": "affine", "out": "y", "bias": 1, "terms": [{"w": 1, "x": "x"}]},
    ]),
    "must_fail_grid": base_case([
        {"op": "param", "out": "heap_top", "init": 9, "frozen": True},
    ]),
    "must_fail_missing_name": base_case([
        {"op": "affine", "out": "x", "bias": 0, "terms": [{"w": 1, "x": "nowhere"}]},
    ]),
}


def outcome(fn):
    try:
        return "ok", fn()
    except (ValueError, KeyError, TypeError) as exc:
        return type(exc).__name__, str(exc)


def same(a, b):
    if a[0] != b[0]:
        return False
    return states_equal(a[1], b[1]) if a[0] == "ok" else a[1] == b[1]


def device_info():
    from cuda.bindings import driver as cu

    cu.cuInit(0)
    _e, dev = cu.cuDeviceGet(0)
    _e, name = cu.cuDeviceGetName(100, dev)
    attr = cu.CUdevice_attribute
    _e, major = cu.cuDeviceGetAttribute(attr.CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev)
    _e, minor = cu.cuDeviceGetAttribute(attr.CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev)
    _e, drv = cu.cuDriverGetVersion()
    name = name.split(b"\0", 1)[0].decode() if isinstance(name, bytes) else str(name)
    return f"{name} (sm_{major}{minor}), driver {drv}"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--target", default="sm_75")
    ap.add_argument("--batch", type=int, default=513)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument(
        "--dry-run-sim",
        action="store_true",
        help="check this script's plumbing without a GPU: the simulator stands in "
        "for the GPU (proves nothing about the loader)",
    )
    args = ap.parse_args()
    engine = "sim" if args.dry_run_sim else "cuda"

    if args.dry_run_sim:
        print("DRY RUN: simulator in place of the GPU; this does not test the loader")
    elif not cuda_available():
        print("No CUDA device visible to cuda-python (pip install cuda-python; is the NVIDIA driver installed?)")
        return 2
    if not args.dry_run_sim:
        print("device:", device_info(), "| target:", args.target)
    nb = NumpyBackend()
    rng = random.Random(args.seed)
    results = []

    def record(name, ok, detail=""):
        results.append(ok)
        print(f"{'PASS' if ok else 'FAIL'} {name}{(' — ' + detail) if detail else ''}", flush=True)

    for name, case in CASES.items():
        # 1-2. load, one step on GPU vs simulator vs NumPy.
        try:
            t0 = time.perf_counter()
            gpu = PtxCircuit(case, engine=engine, target=args.target)
            load_ms = (time.perf_counter() - t0) * 1000.0
        except Exception:  # noqa: BLE001 - report loader failures plainly
            record(f"{name}: load", False, traceback.format_exc(limit=3))
            continue
        try:
            sim = PtxCircuit(case, engine="sim", target=args.target)
            g = outcome(gpu.run)
            s = outcome(sim.run)
            r = outcome(lambda: evaluate_circuit(case, backend=nb).snapshot(nb))
            record(f"{name}: one step (load {load_ms:.1f} ms) gpu==sim", same(g, s), f"gpu={g} sim={s}" if not same(g, s) else "")
            record(f"{name}: one step gpu==numpy", same(g, r), f"gpu={g} numpy={r}" if not same(g, r) else "")
            if name.startswith("must_fail"):
                record(f"{name}: raised {g[0]}", g[0] != "ok", str(g[1])[:160])

            # 3. a batch of different states, thread by thread.
            slots0, tables0, _status = sim.initial_state()
            states = []
            for i in range(args.batch):
                sl = list(slots0)
                tb = list(tables0)
                # Vary heap_top (an index) and table contents per thread,
                # inside their grids so the same kernel applies.
                sl[sim.prog.wire_names.index("heap_top")] = float(i % 5)
                for j in range(len(tb)):
                    tb[j] = float(rng.randrange(0, 4)) if j < 4 else float(rng.randrange(0, 1000))
                states.append((sl, tb))
            got = gpu.step_batch(states)
            want = sim.step_batch(states)
            bad = [i for i, (a, b) in enumerate(zip(got, want)) if a != b]
            record(
                f"{name}: batch of {args.batch} different states, every thread == sim",
                not bad,
                f"first mismatch thread {bad[0]}: gpu={got[bad[0]]} sim={want[bad[0]]}" if bad else "",
            )
        finally:
            gpu.close()

    # 4. a 3-step loop: heap_top counts up, then MaxSteps -> incomplete.
    loop = base_case(
        [{"op": "affine", "out": "heap_top", "bias": 1, "terms": [{"w": 1, "x": "heap_top"}]}],
        max_steps=3,
    )
    gpu = PtxCircuit(copy.deepcopy(loop), engine=engine, target=args.target)
    try:
        g_trace, g_final = gpu.run_steps()
    finally:
        gpu.close()
    s_trace, s_final = PtxCircuit(loop, engine="sim", target=args.target).run_steps()
    ok = len(g_trace) == len(s_trace) == 3 and all(
        states_equal(a, b) for a, b in zip(g_trace, s_trace)
    ) and states_equal(g_final, s_final)
    record("step loop: 3 steps + MaxSteps, every step gpu==sim", ok,
           f"gpu_final={g_final} sim_final={s_final}" if not ok else "")

    n_ok = sum(results)
    if n_ok == len(results):
        print(f"CUDA_SMOKE PASS {n_ok}/{len(results)}")
        return 0
    print(f"CUDA_SMOKE FAIL {len(results) - n_ok} of {len(results)} checks failed")
    return 1


if __name__ == "__main__":
    sys.exit(main())
