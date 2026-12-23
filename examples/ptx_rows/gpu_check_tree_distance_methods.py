#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""GPU checks for tree_distance/3 on the method list (PTX_PREDICATE_BODIES.md
§4, ``wam_circuit_py/ptx_named_methods.py``).

Run on a CUDA machine from the repo root:

    pip install numpy torch cuda-python
    python3 examples/ptx_rows/gpu_check_tree_distance_methods.py

Checks, each printed as PASS / FAIL:

1. The named kernel with rows past its bound (``deep=True``), on CUDA: a
   warmed ``op(x)`` runs with no host sync and matches the kernel on the
   simulator (outputs, bad, status), with ``incomplete`` rows among them;
2. ``op.checked(x)`` with ``[named(builder), parent_walk([max_depth(8)]),
   host(swi)]`` matches ``NamedChain.run_cpu`` row for row (outputs, bad,
   status, method): the named kernel, then the walk's in-kernel loop, then
   SWI, and every answer agrees with the addendum's definition;
3. the default list on a random tree of 2,000 nodes (bound 16, the walk
   bounded by the tree's depth, about 450): ``op.checked(x)`` on 512 rows
   matches ``run_cpu``; the walk answers the deep rows and none reaches SWI;
4. 2 again with the op warmed first, then on a non-default stream with
   other work queued on it first;
5. the chain's one input rule ([dot] on #4566): the same rows as int32,
   int64, float32 and float64 tensors (integral floats, fractions, NaN,
   infinity, out of range), with the named kernel first and with the walk
   first (IDs not root first): ``op.checked(x)`` matches ``run_cpu`` on the
   rows as given, for every dtype.
"""

from __future__ import annotations

import random
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src" / "unifyweaver" / "targets"))
sys.path.insert(0, str(REPO_ROOT / "tests"))

import torch  # noqa: E402

from wam_circuit_py import ptx_named_methods as NM  # noqa: E402
from wam_circuit_py import ptx_rows as R  # noqa: E402
import test_ptx_rows as T  # noqa: E402
import test_ptx_tree_distance_methods as TM  # noqa: E402

WALK_8 = "[named(builder), parent_walk([max_depth(8)]), host(swi)]"
ROWS = [[a, b] for a in (-1, 0, 1, 4, 6, 9, 13, 18, 19) for b in (1, 2, 5, 9, 13, 14, 18)]


def as_rows(r, names):
    return [(R.STATUS_NAMES[int(s)], int(b), [int(v) for v in o], names[int(m)])
            for o, b, s, m in zip(r["outputs"].cpu(), r["bad"].cpu(), r["status"].cpu(),
                                  r["method"].cpu())]


def want_rows(results):
    return [(g["status"], int(g["bad"]), [int(v) for v in g["outputs"]], g["method"])
            for g in results]


def checked_matches(chain, rows, stream=None, op=None, want=None, dtype=torch.int64) -> bool:
    op = op or NM.NamedChainOp(chain)
    ctx = torch.cuda.stream(stream) if stream is not None else torch.cuda.stream(
        torch.cuda.current_stream())
    with ctx:
        if stream is not None:
            # The IDs are written on this stream after a sleep ([dot]): an op
            # that launched on another stream would read them unwritten.
            torch.cuda._sleep(1_000_000)
            x = torch.zeros((len(rows), 2), dtype=dtype, device="cuda")
            x.copy_(torch.tensor(rows, dtype=dtype).pin_memory(), non_blocking=True)
        else:
            x = torch.tensor(rows, dtype=dtype, device="cuda")
        r = op.checked(x)
    torch.cuda.synchronize()
    got = as_rows(r, op.method_names)
    want = want_rows(chain.run_cpu(rows) if want is None else want)
    bad = [(row, g, w) for row, g, w in zip(rows, got, want) if g != w]
    for row, g, w in bad[:10]:
        print(f"  row {row}: gpu {g} != cpu {w}")
    return not bad


def check1() -> bool:
    _p, chain = TM.chain_for(TM.deep_tree(), 3, WALK_8)
    op = NM.NamedChainOp(chain)
    x = torch.tensor(ROWS, dtype=torch.int64, device="cuda")
    op(x)                                   # first call: kernel and tables
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        outs, bad, status = op(x)
    finally:
        torch.cuda.set_sync_debug_mode("default")
    dev = [(R.STATUS_NAMES[int(s)], int(b), int(o[0]))
           for s, b, o in zip(status.cpu(), bad.cpu(), outs.cpu())]
    sim = [(g["status"], g["bad"], g["outputs"][0])
           for g in chain.named_rows("named(builder)", ROWS)]
    ok = dev == sim and any(d[0] == "incomplete" for d in dev)
    if not ok:
        print(f"  no-sync op {dev} != simulator {sim}")
    return ok


def check2() -> bool:
    parents = TM.deep_tree()
    _p, chain = TM.chain_for(parents, 3, WALK_8)
    ok = checked_matches(chain, ROWS)
    got = chain.run_cpu(ROWS)
    _valid, want = T.definition_rows(T.tree_facts(parents), ROWS)
    defn = [T.as_definition(g) for g in got] == want
    methods = {g["method"] for g in got}
    print(f"  methods used: {sorted(methods)}")
    return ok and defn and methods == {"named(builder)", "parent_walk([max_depth(8)])",
                                       "host(swi)"}


def check3() -> bool:
    parents = T.random_tree(2000, 3)
    rng = random.Random(9)
    n = len(parents)
    rows = [[rng.randint(-2, n + 2), rng.randint(-2, n + 2)] for _ in range(512)]
    p, chain = TM.chain_for(parents, 16)
    print(f"  tree depth {p['tree_depth']}, {p['deep_nodes']} nodes past the bound")
    cpu = chain.run_cpu(rows)
    ok = checked_matches(chain, rows, want=cpu)
    used = {g["method"] for g in cpu}
    print(f"  methods used: {sorted(used)}")
    return ok and "host(swi)" not in used and len(used) == 2


def check4() -> bool:
    _p, chain = TM.chain_for(TM.deep_tree(), 3, WALK_8)
    op = NM.NamedChainOp(chain)
    op.checked(torch.tensor(ROWS, dtype=torch.int64, device="cuda"))
    torch.cuda.synchronize()
    return checked_matches(chain, ROWS, torch.cuda.Stream(), op=op)


def check5() -> bool:
    ok = True
    walk_first = TM.PM.plan([], "tree_distance/3",
                            "root(2). parent(1, 2). parent(3, 1). parent(4, 3).",
                            program_text=TM.decl(1))
    cases = (("named first", TM.chain_for(TM.deep_tree(), 3, WALK_8)[1], TM.MIXED),
             ("walk first", NM.NamedChain(walk_first),
              [[4.0, 2.0], [4.0, 2.5], [TM.NAN, 1.0], [3.0, float(2 ** 25)], [1, 3]]))
    for name, chain, rows in cases:
        op = NM.NamedChainOp(chain)
        ints = [TM.as_ids(r) for r in rows]                  # what the rule maps rows to
        floats = [[float(v) for v in r] for r in rows]       # (a bool reads 1.0 here)
        want = {False: chain.run_cpu(ints), True: chain.run_cpu(floats)}
        for dtype in (torch.int32, torch.int64, torch.float32, torch.float64):
            src = floats if dtype.is_floating_point else ints
            good = checked_matches(chain, src, op=op, want=want[dtype.is_floating_point],
                                   dtype=dtype)
            print(f"  {name} {dtype}: {'ok' if good else 'differs'}")
            ok = ok and good
    return ok


def main() -> int:
    if not torch.cuda.is_available():
        print("needs CUDA")
        return 2
    print(f"device: {torch.cuda.get_device_name()}")
    failed = 0
    for i, check in enumerate((check1, check2, check3, check4, check5), 1):
        try:
            ok = check()
        except Exception as e:  # report and go on
            print(f"  {type(e).__name__}: {e}")
            ok = False
        print(f"{i}. {'PASS' if ok else 'FAIL'}")
        failed += not ok
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
