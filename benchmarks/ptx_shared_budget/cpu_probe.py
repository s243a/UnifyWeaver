#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""CPU probes behind docs/proposals/PTX_SHARED_BUDGET_DESIGN.md. No GPU.

    python3 benchmarks/ptx_shared_budget/cpu_probe.py [kernels|merge|split|facts|all] [--out F.jsonl]

* ``kernels``: Circuit IR ops against the registers per thread and spill
  bytes that ``ptxas`` reports for sm_75, and the rows that fit on a GTX 1660
  SUPER at once at that register count (arithmetic, not a measurement).
* ``merge``: two predicates written as one body, against the same two alone.
* ``split``: ways to choose which members of a group to loop under one cap,
  against trying every subset, on made-up groups (fixed seed);
* ``facts``: whether the PTX text, and so the driver's cache entry, changes
  with the loaded facts.

All but ``split`` need ``swipl``; ``kernels`` and ``merge`` also need ``ptxas`` (``pip install
nvidia-cuda-nvcc-cu12``). ptxas is the offline assembler: the driver's own
JIT can allocate registers differently, so the numbers are a guide until
``CU_FUNC_ATTRIBUTE_NUM_REGS`` is read on the card.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import random
import re
import statistics
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO = Path(__file__).resolve().parents[2]
for p in ("src", "tests", "benchmarks/ptx_findall_trace"):
    sys.path.insert(0, str(REPO / p))

import findall_trace as F  # noqa: E402
import test_ptx_rows as T  # noqa: E402
from unifyweaver.targets.wam_circuit_py import ptx_rows as R  # noqa: E402
from unifyweaver.targets.wam_circuit_py.ptx_backend import find_ptxas  # noqa: E402

# GTX 1660 SUPER (sm_75): 1,408 cores at 64 per SM. Per SM (NVIDIA's Turing
# Tuning Guide): 64k 32-bit registers, 32 warps, 16 blocks.
SMS, SM_REGS, SM_WARPS, SM_BLOCKS, WARP = 22, 65536, 32, 16, 32
BLOCK = 128          # threads per block, as _CudaRowKernel.launch uses
REG_UNIT = 8         # assumed allocation unit, registers per thread


def rows_at_once(regs: int) -> int:
    """Rows (threads) the card can hold at once at ``regs`` per thread."""
    per_thread = -(-regs // REG_UNIT) * REG_UNIT
    warps = min(SM_WARPS, SM_REGS // (per_thread * WARP))
    blocks = min(SM_BLOCKS, warps // (BLOCK // WARP))
    return SMS * blocks * BLOCK


def assemble(ptx: str, opt: int, max_regs: Optional[int] = None) -> Dict[str, Any]:
    exe = find_ptxas()
    if exe is None:
        raise SystemExit("ptxas not found (pip install nvidia-cuda-nvcc-cu12)")
    with tempfile.TemporaryDirectory() as d:
        src, out = Path(d) / "k.ptx", Path(d) / "k.cubin"
        src.write_text(ptx, encoding="utf-8")
        cmd = [exe, "-arch=sm_75", "-v", f"-O{opt}", str(src), "-o", str(out)]
        if max_regs:
            cmd += ["--maxrregcount", str(max_regs)]
        t0 = time.perf_counter()
        p = subprocess.run(cmd, capture_output=True, text=True, check=True)
        secs = time.perf_counter() - t0
        text = p.stdout + p.stderr
        regs = int(re.search(r"Used (\d+) registers", text).group(1))
        spill = re.search(r"(\d+) bytes spill stores", text)
        return {"opt": opt, "max_regs": max_regs, "regs": regs,
                "spill_bytes": int(spill.group(1)) if spill else 0,
                "rows_at_once": rows_at_once(regs),
                "ptxas_s": round(secs, 2), "cubin_kb": out.stat().st_size // 1024}


TREE = T.tree_facts(T.DECL_TREE)
IN_KERNEL = {"in_kernel": True}

# Two consumers of one walk, written three ways.
PAIRS = T.walk_text() + """
:- mode(near_w(+, +, +, -)).
:- ptx_id_inputs(near_w/4, [1, 2]).
near_w(A, B, K, T) :- walk_distance(A, B, D), ( D =< K -> T = 1 ; T = 0 ).

% Merged as written: near_w/4 calls the walk again.
:- mode(called_twice(+, +, +, -, -)).
:- ptx_id_inputs(called_twice/5, [1, 2]).
called_twice(A, B, K, D, T) :- walk_distance(A, B, D), near_w(A, B, K, T).

% Merged by hand: one walk, two uses.
:- mode(called_once(+, +, +, -, -)).
:- ptx_id_inputs(called_once/5, [1, 2]).
called_once(A, B, K, D, T) :- walk_distance(A, B, D), ( D =< K -> T = 1 ; T = 0 ).

% Two unrelated walks in one body.
:- mode(unrelated(+, +, +, +, -, -)).
:- ptx_id_inputs(unrelated/6, [1, 2, 3, 4]).
unrelated(A, B, C, E, D1, D2) :- walk_distance(A, B, D1), walk_distance(C, E, D2).
"""


def lower(pred: str, text: str, facts: str, options: Dict[str, Any], label: str,
          program: Sequence[str] = ()) -> Tuple[Dict[str, Any], str]:
    export = R.lower(list(program), pred, facts, program_text=text, options=options)
    rp = R.RowPredicate(export)
    trips = ((export.get("loop") or {}).get("in_kernel") or {}).get("max_trips")
    return {"kernel": label, "ops": len(rp.case["ops"]), "max_trips": trips}, rp.ptx


def kids(s: int, m: int) -> Tuple[str, str]:
    text, _table = F.program("kids", n=s + 1, s=s, m=m, k=1)
    return text, " ".join(f"child(1, {c})." for c in range(2, s + 2))


def run(jobs: List[Tuple[Any, ...]], opts, caps=(None,)) -> List[Dict[str, Any]]:
    with ThreadPoolExecutor(os.cpu_count() or 1) as ex:
        kernels = list(ex.map(lambda j: lower(*j), jobs))
        # As RowPredicateOp's "auto": level 1 above LARGE_KERNEL_OPS.
        work = [(k, ptx, o, c) for k, ptx in kernels for o in opts
                if o == 1 or k["ops"] <= R.LARGE_KERNEL_OPS for c in caps]
        return list(ex.map(lambda w: {**w[0], **assemble(*w[1:])}, work))


def kernels() -> List[Dict[str, Any]]:
    walk = T.walk_text()
    jobs: List[Tuple[Any, ...]] = [
        ("walk_distance/3", walk, TREE, o, f"walk, {n}") for n, o in [
            ("single pass", {}),
            ("loop, max_ops(2000)", {"max_ops": 2000}),
            ("loop, max_ops(1000)", {"max_ops": 1000}),
            ("loop, 4 levels", {"levels_per_pass": 4, **IN_KERNEL}),
            ("loop, 2 levels", {"levels_per_pass": 2, **IN_KERNEL}),
            ("loop, 1 level", {"levels_per_pass": 1, **IN_KERNEL})]]
    jobs.append(("near/4", "", TREE, {}, "near/4 after its tree_distance launch",
                 (T.DEFINITION, T.NEAR)))
    for s, m in ((32, 32), (175, 175)):
        text, facts = kids(s, m)
        jobs.append(("kids/2", text, facts, {}, f"findall, {s} slots, list of {m}"))
    out = run(jobs, (3, 1))
    prior = R.RowPredicate(R.lower([T.DEFINITION, T.NEAR], "near/4", TREE)).priors[0].src
    out += [{"kernel": "tree_distance/3, near/4's prior launch", "ops": len(prior["case"]["ops"]),
             "max_trips": None, **assemble(prior["ptx"], o)} for o in (3, 1)]
    out += run([jobs[2]], (3,), (128, 64))
    return out


def merge() -> List[Dict[str, Any]]:
    forms = [("single pass", {}), ("max_ops(1000)", {"max_ops": 1000}),
             ("8 levels", {"levels_per_pass": 8, **IN_KERNEL})]
    preds = ["walk_distance/3", "near_w/4", "called_twice/5", "called_once/5", "unrelated/6"]
    return run([(p, PAIRS, TREE, o, f"{p}, {n}") for p in preds for n, o in forms], (1,))


# --------------------------------------------------------------------------
# Which members to loop, given one cap
# --------------------------------------------------------------------------
# A member is (single-pass ops, looped ops, loss if looped).
Member = Tuple[int, int, float]


def ops(ms: Sequence[Member], looped: Sequence[int]) -> int:
    return sum(m[1] if x else m[0] for m, x in zip(ms, looped))


def loss(ms: Sequence[Member], looped: Sequence[int]) -> float:
    return sum(m[2] for m, x in zip(ms, looped) if x)


def every_subset(ms: Sequence[Member], cap: float) -> List[int]:
    fits = (c for c in itertools.product((0, 1), repeat=len(ms)) if ops(ms, c) <= cap)
    return list(min(fits, key=lambda c: loss(ms, c)))


def by_order(ms: Sequence[Member], cap: float, order: Sequence[int], undo: bool) -> List[int]:
    c = [0] * len(ms)
    for i in order:
        if ops(ms, c) <= cap:
            break
        c[i] = 1
    if undo:  # put back any single pass that turned out to fit, dearest first
        for i in sorted((i for i in range(len(ms)) if c[i]), key=lambda i: -ms[i][2]):
            c[i] = 0
            if ops(ms, c) > cap:
                c[i] = 1
    return c


def least_loss_per_op(ms: Sequence[Member], cap: float) -> List[int]:
    order = sorted(range(len(ms)), key=lambda i: ms[i][2] / (ms[i][0] - ms[i][1]))
    return by_order(ms, cap, order, True)


def largest_first(ms: Sequence[Member], cap: float) -> List[int]:
    return by_order(ms, cap, sorted(range(len(ms)), key=lambda i: -ms[i][0]), False)


def equal_shares(ms: Sequence[Member], cap: float) -> Optional[List[int]]:
    c = [int(m[0] > cap / len(ms)) for m in ms]
    return c if ops(ms, c) <= cap else None


def split(groups: int = 1500) -> List[Dict[str, Any]]:
    rng = random.Random(1)
    rules = (("least loss per op freed", least_loss_per_op), ("largest first", largest_first),
             ("equal shares", equal_shares))
    out = []
    for rows in ("same rows", "rows vary 1000-fold"):
        for n in (2, 3, 5, 8):
            extra: Dict[str, List[float]] = {name: [] for name, _ in rules}
            misses = 0
            for _ in range(groups):
                ms = []
                for _i in range(n):
                    single = int(2 ** rng.uniform(8, 13))
                    looped = max(50, int(single * rng.uniform(.1, .35)))
                    r = 1.0 if rows == "same rows" else 10 ** rng.uniform(0, 3)
                    ms.append((single, looped, single * r))  # section 5's loss
                cap = rng.uniform(sum(m[1] for m in ms), sum(m[0] for m in ms))
                best = loss(ms, every_subset(ms, cap))
                worst = sum(m[2] for m in ms)
                for name, rule in rules:
                    c = rule(ms, cap)
                    if c is None:
                        misses += 1
                    else:
                        extra[name].append((loss(ms, c) - best) / worst)
            for name, v in extra.items():
                out.append({"rows": rows, "members": n, "rule": name,
                            "as_good_as_best_pct": round(100 * sum(x < 1e-9 for x in v) / groups),
                            "mean_extra_loss_pct": round(100 * statistics.mean(v), 1),
                            "no_answer_pct": round(100 * misses / groups)
                            if name == "equal shares" else 0})
    return out


def facts() -> List[Dict[str, Any]]:
    def ptx(nodes: int, seed: int) -> str:
        tree = T.tree_facts(T.random_tree(nodes, seed))
        return lower("walk_distance/3", T.walk_text(), tree, {"max_ops": 1000}, "")[1]

    base = ptx(50, 1)
    return [{"change": "other tree, same node count", "same_ptx": ptx(50, 2) == base},
            {"change": "more nodes", "same_ptx": ptx(80, 1) == base}]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("what", nargs="?", default="all", choices=("kernels", "merge", "split", "facts", "all"))
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    probes = {"kernels": kernels, "merge": merge, "split": split, "facts": facts}
    lines = []
    for name, fn in probes.items():
        if a.what in (name, "all"):
            for rec in fn():
                lines.append(json.dumps({"probe": name, **rec}))
                print(lines[-1], flush=True)
    if a.out:
        a.out.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
