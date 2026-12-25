#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""GPU smoke for a group's shared prior launch (PTX_PREDICATE_BODIES.md §12).

Run on a CUDA machine from the repo root:

    pip install numpy torch cuda-python
    python3 examples/ptx_rows/gpu_check_group.py

``--cpu`` runs the same script on CPU tensors (the simulator), without the
sync check, the streams or the timing: it checks the script, not the GPU.

Checks, each printed as PASS / FAIL, on ``near(a, b, k, _)``,
``weighted_distance(a, b, w, _)`` and ``via(a, b, c, _)`` (whose second
prior launch is on b and c), with bad IDs and values past exact mode:

1. after ``preload``, a call matches the simulator row for row and each
   member's op alone, with 2 prior launches in place of 4;
2. a warmed call runs with no host sync;
3. the same on a non-default stream with other work queued on it first;
4. ``checked`` with a member whose own recursion passes its bound: its rows
   go to SWI, the others stay, all from one prior launch.

Then, not a check: the warmed time of the group against the members one
after another at 20,000 and 262,144 rows (CUDA events, median of 7 rounds in
alternating order, after 2 s of untimed work to raise the clocks).
"""

from __future__ import annotations

import statistics
import sys
import time
from pathlib import Path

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
    log = []
    with TG.counted(TD.TreeDistanceOp, "forward_rows", log):
        got = TG.as_lists(op(t))
    alone = {goal: PM.MethodChainOp(g.chains[goal])(stacked(g, goal, t)) for goal in g.members}
    if len(log) != 2:
        print(f"  {len(log)} prior launches, not 2")
    return (matches("simulator", got, simulated(g, cols))
            and matches("alone", got, TG.as_lists(alone)) and len(log) == 2)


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
    if not CPU and not torch.cuda.is_available():
        print("no CUDA device")
        return 2
    g, cols = TG.group(*GOALS)
    op = G.MethodGroupOp(g)
    checks = [("shared launch, parity", lambda: check1(g, op, cols))]
    if not CPU:
        checks += [("no sync", lambda: check2(g, op, cols)),
                   ("non-default stream", lambda: check3(g, op, cols))]
    checks.append(("host tier", check4))
    passed = 0
    for i, (name, f) in enumerate(checks, 1):
        ok = f()
        passed += ok
        print(f"{'PASS' if ok else 'FAIL'} {i} {name}", flush=True)
    if not CPU and passed == len(checks):
        timing(g, op, cols)
    print(f"PTX_GROUP_{'CPU' if CPU else 'GPU'} {'PASS' if passed == len(checks) else 'FAIL'} "
          f"{passed}/{len(checks)}")
    return 0 if passed == len(checks) else 1


if __name__ == "__main__":
    sys.exit(main())
