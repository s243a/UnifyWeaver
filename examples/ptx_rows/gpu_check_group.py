#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""GPU smoke for a group's shared prior launch (PTX_PREDICATE_BODIES.md §12).

Run on a CUDA machine from the repo root:

    pip install numpy torch cuda-python
    python3 examples/ptx_rows/gpu_check_group.py

``--cpu`` runs the same script on CPU tensors (the simulator), without the
sync check, the streams or the timing: it checks the script, not the GPU.

Checks, each printed as PASS / FAIL (5 may be INCONCLUSIVE), on ``near(a, b, k, _)``,
``weighted_distance(a, b, w, _)`` and ``via(a, b, c, _)`` (whose second
prior launch is on b and c), with bad IDs and values past exact mode:

1. after ``preload``, a call matches the simulator row for row and each
   member's op alone, with 2 prior launches in place of 4, and compiles and
   uploads nothing more;
2. a warmed call runs with no host sync;
3. the same on a non-default stream with other work queued on it first;
4. ``checked`` with a member whose own recursion passes its bound: its rows
   go to SWI, the others stay, all from one prior launch;
5. two streams with work queued first each run the group on inputs of their
   own; then the group, its tables and its inputs are dropped, and memory of
   the same sizes is allocated on the default stream while neither has made
   its first launch, and overwritten. None of it is the tables' memory, and the results still
   match. Whether the overwriting could overtake the two streams is printed
   and not required: the card may run them one after another.

``--control`` runs only check 5's steps with ``record_stream`` left out, in a
process of its own since it reads freed memory on purpose. It tells whether
the check can see an early free: the memory was reused while both streams
waited, or the control is inconclusive. It is not a pass or a fail.

Then, if 1 to 4 passed, and not a check itself: the warmed time of the group against the members one
after another at 20,000 and 262,144 rows (CUDA events, median of 7 rounds in
alternating order, after 2 s of untimed work to raise the clocks).
"""

from __future__ import annotations

import gc
import statistics
import sys
import time
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src" / "unifyweaver" / "targets"))
sys.path.insert(0, str(REPO_ROOT / "tests"))

import torch  # noqa: E402

from wam_circuit_py import ptx_group as G  # noqa: E402
from wam_circuit_py import ptx_methods as PM  # noqa: E402
from wam_circuit_py import ptx_rows as R  # noqa: E402
from wam_circuit_py import ptx_tree_distance as TD  # noqa: E402
import test_ptx_group as TG  # noqa: E402

CPU = "--cpu" in sys.argv[1:]
DEV = "cpu" if CPU else "cuda"
GOALS = ("near(a, b, k, _)", "weighted_distance(a, b, w, _)", "via(a, b, c, _)")


def columns(cols, repeat=1):
    return {c: torch.tensor(v, dtype=torch.int64, device=DEV).repeat(repeat)
            for c, v in cols.items()}


def stacked(g, goal, t):
    return torch.stack([t[c] for c in g.inputs[goal]], dim=1)


def simulated(g, cols):
    """Each member's device method on the simulator: outputs, bad, status."""
    out = {}
    for goal in g.members:
        rows = [list(r) for r in zip(*(cols[c] for c in g.inputs[goal]))]
        rs = g.predicates[goal].run_cpu(rows)
        out[goal] = [[r["outputs"] for r in rs], [r["bad"] for r in rs],
                     [R.STATUS_CODES[r["status"]] for r in rs]]
    return out


def matches(name, got, want) -> bool:
    ok = got == want
    if not ok:
        for goal in want:
            if got[goal] != want[goal]:
                print(f"  {name} {goal}: {got[goal]} != {want[goal]}")
    return ok


def check1(g, op, cols) -> bool:
    t = columns(cols)
    op.preload(DEV)
    before = kept(op)
    log = []
    with TG.counted(TD.TreeDistanceOp, "forward_rows", log):
        got = TG.as_lists(op(t))
    after = kept(op)
    loaded = after.keys() == before.keys() and all(after[k] is before[k] for k in after)
    if not loaded:
        print(f"  loaded after preload: {sorted(after.keys() - before.keys())}")
    alone = {goal: PM.MethodChainOp(g.chains[goal])(stacked(g, goal, t)) for goal in g.members}
    if len(log) != 2:
        print(f"  {len(log)} prior launches, not 2")
    return (matches("simulator", got, simulated(g, cols))
            and matches("alone", got, TG.as_lists(alone)) and len(log) == 2 and loaded)


def check2(g, op, cols) -> bool:
    t = columns(cols)
    op(t)
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        r = op(t)
    finally:
        torch.cuda.set_sync_debug_mode("default")
    return matches("no sync", TG.as_lists(r), simulated(g, cols))


def check3(g, op, cols) -> bool:
    t = columns(cols)
    torch.cuda.synchronize()
    with torch.cuda.stream(torch.cuda.Stream()):
        torch.cuda._sleep(1_000_000)
        r = op(t)
    torch.cuda.synchronize()
    return matches("other stream", TG.as_lists(r), simulated(g, cols))


def check4() -> bool:
    g, cols = TG.group("climb(a, b, _)", "near(a, b, k, _)")
    op, t = G.MethodGroupOp(g), columns(cols)
    log = []
    with TG.counted(TD.TreeDistanceOp, "forward_rows", log):
        r = op.checked(t)
    want = g.run_cpu(cols)
    ok = len(log) == 1
    for goal in g.members:
        n = g.predicates[goal].n_out
        names = op.ops[goal].method_names
        got = [(R.STATUS_NAMES[int(s)], int(b), o, names[int(m)]) for o, b, s, m in zip(
            *(r[goal][k].tolist() for k in ("outputs", "bad", "status", "method")))]
        exp = [(w["status"], int(w["bad"]),
                w["outputs"] if w["status"] == "ok" and not w["bad"] else [0] * n, w["method"])
               for w in want[goal]]
        if got != exp:
            print(f"  {goal}: {got} != {exp}")
            ok = False
    return ok and any(w["method"] == "host(swi)" for w in want[g.members[0]])


def kept(op):
    """The op's kernels and uploaded tensors, by cache and key."""
    out = {}
    for goal, o in op.ops.items():
        caches = {"tables": o.op._tables, "kernels": o.op._kernels, "maps": o.op._maps}
        for k, pr in enumerate(o.op.rp.priors):
            caches[f"prior {k} tables"] = pr.torch_op()._tables
            caches[f"prior {k} kernels"] = pr.torch_op()._kernels
        out.update({(goal, c, key): v for c, d in caches.items() for key, v in d.items()})
    return out


def dropped_early(cols, want):
    """Two streams' results when everything the launches read is freed while
    they wait. Allocating is host work, so the tables' memory can be seen to
    be handed out again, or not, while both streams still wait, even if the
    card runs streams one after another."""
    g, _ = TG.group(*GOALS)
    op = G.MethodGroupOp(g)
    op.preload(DEV)                                  # tables on the default stream
    # Addresses and sizes only: a reference would keep the tensors.
    spans = sorted({(v.data_ptr(), v.nbytes) for (_g, cache, _k), v in kept(op).items()
                    if "kernels" not in cache})
    streams = [torch.cuda.Stream(), torch.cuda.Stream()]
    inputs, results, sleeps, seen = [], [], [], {}

    def waiting(when):
        # Behind each stream's sleep and before its first launch: while this
        # event is pending, no launch has read a table.
        seen[when] = [not e.query() for e in sleeps]

    def allocate():
        return [torch.empty((n,), dtype=torch.uint8, device=DEV)
                for _ in range(200) for n in sorted({n for _a, n in spans})]

    for s in streams:
        with torch.cuda.stream(s):
            inputs.append(columns(cols))
            op(inputs[-1])                           # warm
    churn = allocate()                               # so that the next one finds free memory
    del churn
    torch.cuda.synchronize()
    for s, t in zip(streams, inputs):
        with torch.cuda.stream(s):
            torch.cuda._sleep(600_000_000)           # about 0.3 s or more
            sleeps.append(s.record_event())
            results.append(op(t))
    waiting("queued")
    del op, g, t
    inputs.clear()
    gc.collect()
    waiting("dropped")
    churn = allocate()
    reused = any(c.data_ptr() < a + n and a < c.data_ptr() + c.nbytes
                 for c in churn for a, n in spans)
    waiting("allocated")
    for c in churn:
        c.fill_(0x7f)
    waiting("overwriting queued")
    torch.cuda.current_stream().synchronize()
    waiting("overwritten")
    torch.cuda.synchronize()
    ok = [TG.as_lists(r) == want for r in results]
    print(f"  results equal {ok}; table memory handed out again {reused}; streams waiting "
          + ", ".join(f"{k} {v}" for k, v in seen.items()))
    return all(ok), all(seen["allocated"]), reused


def check5(g, cols):
    """None when a launch may have read its tables before the look: then the
    check says nothing about an early free."""
    ok, waited, reused = dropped_early(cols, simulated(g, cols))
    return False if not ok else None if not waited else not reused


def control(g, cols) -> int:
    with mock.patch.object(TD, "on_current_stream", lambda t: t):
        ok, waited, reused = dropped_early(cols, simulated(g, cols))
    print("PTX_GROUP_CONTROL " + (
        "INCONCLUSIVE" if not (waited and reused) else
        "EARLY REUSE AND WRONG RESULTS SEEN" if not ok else "EARLY REUSE SEEN, RESULTS UNCHANGED"))
    return 0


def timing(g, op, cols) -> None:
    alone = {goal: PM.MethodChainOp(g.chains[goal]) for goal in g.members}

    def group_call(t):
        op(t)

    def members(t):
        for goal in g.members:
            alone[goal](stacked(g, goal, t))

    n = len(cols["a"])
    for rows in (20_000, 262_144):
        t = {c: v[:rows] for c, v in columns(cols, rows // n + 1).items()}
        for f in (group_call, members):
            f(t)
        end = time.time() + 2.0
        while time.time() < end:
            members(t)
            torch.cuda.synchronize()
        ms = {group_call: [], members: []}
        for i in range(7):
            for f in ((group_call, members) if i % 2 else (members, group_call)):
                a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                a.record()
                f(t)
                b.record()
                torch.cuda.synchronize()
                ms[f].append(a.elapsed_time(b))
        gm, mm = (statistics.median(ms[f]) for f in (group_call, members))
        print(f"  {rows} rows: group {gm:.3f} ms ({min(ms[group_call]):.3f} to "
              f"{max(ms[group_call]):.3f}), members one by one {mm:.3f} ms "
              f"({min(ms[members]):.3f} to {max(ms[members]):.3f})")


def main() -> int:
    if CPU and "--control" in sys.argv[1:]:
        print("--control needs the GPU")
        return 2
    if not CPU and not torch.cuda.is_available():
        print("no CUDA device")
        return 2
    g, cols = TG.group(*GOALS)
    if "--control" in sys.argv[1:]:
        return control(g, cols)
    op = G.MethodGroupOp(g)
    checks = [("shared launch, parity", lambda: check1(g, op, cols))]
    if not CPU:
        checks += [("no sync", lambda: check2(g, op, cols)),
                   ("non-default stream", lambda: check3(g, op, cols))]
    checks.append(("host tier", check4))
    if not CPU:
        checks.append(("dropped while pending", lambda: check5(g, cols)))
    passed = []
    for i, (name, f) in enumerate(checks, 1):
        ok = f()
        passed.append(ok)
        print(f"{'INCONCLUSIVE' if ok is None else 'PASS' if ok else 'FAIL'} {i} {name}",
              flush=True)
    if not CPU and all(passed[:4]):
        timing(g, op, cols)
    verdict = "FAIL" if False in passed else "INCONCLUSIVE" if None in passed else "PASS"
    print(f"PTX_GROUP_{'CPU' if CPU else 'GPU'} {verdict} {passed.count(True)}/{len(checks)}")
    return 0 if all(passed) else 1


if __name__ == "__main__":
    sys.exit(main())
