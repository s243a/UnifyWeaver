#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Replay the ancestry kernels on the existing NumPy Circuit IR evaluator.

Input: the JSONL written by ``dump_ancestry_numpy/1`` in
tests/test_wam_circuit_ancestry.pl (one line per forest x strategy, with
decls, tables, compiled ops and [node, hop, anc, expected] queries).

For each case the tables are loaded once (host work, not timed per query).
Per query, "prep" writes the query wires and clears the halt wires, and
"eval" runs the compiled ops with the NumPy backend. The public
``evaluate_ops`` copies every table on each call; the tables here are
read-only, so this script runs the same per-op evaluator on the loaded
state instead, so table copying is not counted as circuit work.

Usage:
    swipl -q -g "consult('tests/test_wam_circuit_ancestry.pl'), \\
                 dump_ancestry_numpy('/tmp/ancestry_cases.jsonl'), halt." -t halt
    python3 benchmarks/wam_circuit_ancestry_numpy.py /tmp/ancestry_cases.jsonl

Exits non-zero on any mismatch against the Prolog reference (the parent
walk, or for count_dot/tree_dist the LCA walk) or any query that does not
finish with status ok. For count_dot/tree_dist rows, node is A and anc
is B.
"""

from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src" / "unifyweaver" / "targets"))

from wam_circuit_py.evaluator import (  # noqa: E402
    _eval_one,
    _finalize_status,
    load_circuit_state,
)
from wam_circuit_py.numpy_backend import NumpyBackend  # noqa: E402


def run_query(backend, state, ops, node, hop, anc):
    t0 = time.perf_counter()
    wires = state.wires
    wires["q_node"] = backend.scalar(node)
    wires["q_hop"] = backend.scalar(hop)
    wires["q_anc"] = backend.scalar(anc)
    wires["fail"] = backend.scalar(0)
    wires["incomplete"] = backend.scalar(0)
    state.status = "ok"
    state.env = {}
    t1 = time.perf_counter()
    for op in ops:
        _eval_one(backend, state, op)
    _finalize_status(backend, state)
    t2 = time.perf_counter()
    out = int(backend.as_python_float(state.wires["out"]))
    return out, state.status, t1 - t0, t2 - t1


def run_case(backend, case):
    state = load_circuit_state(case, backend=backend)
    ops = case["ops"]
    queries = case["queries"]
    for node, hop, anc, _ in queries:  # warm-up
        run_query(backend, state, ops, node, hop, anc)
    preps, evals, bad = [], [], 0
    for node, hop, anc, expected in queries:
        out, status, prep, ev = run_query(backend, state, ops, node, hop, anc)
        preps.append(prep)
        evals.append(ev)
        if out != expected or status != "ok":
            bad += 1
    t0 = time.perf_counter()
    for node, hop, anc, _ in queries:
        run_query(backend, state, ops, node, hop, anc)
    batch = time.perf_counter() - t0
    return {
        "prep_us": statistics.median(preps) * 1e6,
        "eval_us": statistics.median(evals) * 1e6,
        "qps": len(queries) / max(batch, 1e-9),
        "bad": bad,
        "n": len(queries),
    }


def main(argv):
    if len(argv) != 2:
        print(__doc__)
        return 2
    backend = NumpyBackend()
    total_bad = 0
    print("| Forest | Strategy | Reads | Dependent reads | Ops | SSA depth "
          "| Width | Prep us | Eval us | Batch q/s | Mismatches |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    with open(argv[1], encoding="utf-8") as fh:
        for line in fh:
            case = json.loads(line)
            r = run_case(backend, case)
            m = case["metrics"]
            total_bad += r["bad"]
            print(f"| {case['forest']} | {case['strategy']} | {m['reads']} "
                  f"| {m['dependent_reads']} | {m['ops']} | {m['depth']} | {m['width']} "
                  f"| {r['prep_us']:.2f} | {r['eval_us']:.2f} "
                  f"| {r['qps']:.0f} | {r['bad']} |")
    return 1 if total_bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
