#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""GPU checks for ``RowPredicateOp(rows_per_launch=N)``: what happens where one
launch ends and the next begins (PTX_PREDICATE_BODIES.md §10.8, [dot] on #4661).

Run on a CUDA machine from the repo root:

    pip install numpy torch cuda-python
    python3 examples/ptx_rows/gpu_check_rows_per_launch.py

``capped/4`` gives all five kinds of row (an answer, a failure, an unknown ID,
a failed check, a recursion past its bound), next to each other at every seam.
Launch lengths are read from the launches themselves. Checks, each printed as
PASS / FAIL:

1. 0, 1, 96, 97, 98 and 195 rows in launches of 97: the raw columns and
   statuses equal those of one launch and of the simulator, and the op's
   results equal ``run_cpu``.
2. Launches of 1 and 2 rows, for host passes whose retries run on the rows
   still resumable, and for the in-kernel loop.
3. The last, short launch into poisoned buffers writes its own row and nothing
   else, scratch included; then all launches together leave the rows past the
   batch alone.
4. The same op on two non-default streams with work queued on both: right rows,
   one scratch buffer a call, never shared by the streams, and no host sync.

``--cpu`` runs checks 1 to 3 on the simulator. Exit 2 means no CUDA device.
"""

from __future__ import annotations

import sys
import traceback
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src" / "unifyweaver" / "targets"))
sys.path.insert(0, str(REPO_ROOT / "tests"))

import torch  # noqa: E402

from wam_circuit_py import ptx_rows as R  # noqa: E402
import test_ptx_rows as T  # noqa: E402

N, SIZES = 97, (0, 1, 96, 97, 98, 195)
CHAIN = [0] + list(range(1, 12))                       # 12 nodes, depth 11
TEXT = T.walk_text(8) + """
:- mode(capped(+, +, +, -)).
:- ptx_id_inputs(capped/4, [1, 2]).
capped(A, B, W, S) :- walk_distance(A, B, D), D < 7, S is D * W.
"""
# ok, past the bound, fail, check_failed, bad, ok, fail, bad, ok, past the bound, check_failed
KINDS = [[3, 1, 2], [12, 1, 1], [8, 1, 5], [6, 1, 4000000], [0, 1, 1], [5, 5, 9], [9, 2, 3], [4, 0, 2],
         [7, 2, -3], [11, 1, 7], [1, 7, -3000000]]


def export(**options):
    return R.lower([], "capped/4", T.tree_facts(CHAIN), program_text=TEXT, options=options)


def rows_of(n, start=0):
    return [KINDS[(i + start) % len(KINDS)] for i in range(n)]


def lengths(n, size):
    return [min(size, n - i) for i in range(0, n, size)]


def recorded(op, dev):
    """Every launch of the op's own kernel: (rows, scratch address, stream)."""
    seen = []
    if dev.type == "cuda":
        kernel = op._kernel(dev)
        real = kernel.launch
        kernel.launch = lambda x, out, status, viol, bad, tables, batch, stream: (
            seen.append((batch, viol.data_ptr(), stream)),
            real(x, out, status, viol, bad, tables, batch, stream))[1]
    else:
        one = op._launch_rows
        op._launch_rows = lambda *a: (seen.append((len(a[0]), a[3].data_ptr(), None)), one(*a))[1]
    return seen


def results(r):
    return [(R.STATUS_NAMES[int(s)], int(b), o) for o, b, s in
            zip(r["outputs"].tolist(), r["bad"].tolist(), r["status"].tolist())]


def simulated(op, rows, **passes):
    return [(g["status"], int(g["bad"]), [int(v) for v in g["outputs"]]) for g in op.rp.run_cpu(rows, **passes)]


def same(label, got, want):
    diff = [(i, g, w) for i, (g, w) in enumerate(zip(got, want)) if g != w]
    assert len(got) == len(want) and not diff, (label, len(got), len(want), diff[:3])


def raw(pair):
    out, status = (t.cpu() for t in pair)
    return list(zip(out.tolist(), status.tolist()))


def check_seams(dev):
    e = export()
    split, whole = R.RowPredicateOp(e, rows_per_launch=N), R.RowPredicateOp(e)
    seen, kinds = recorded(split, dev), set()
    for n in SIZES:
        rows = rows_of(n)
        x = torch.tensor(rows, dtype=torch.int64, device=dev).reshape(n, 3)
        kin = x.to(torch.float32)
        del seen[:]
        got = raw(split._launch(kin))
        assert [s[0] for s in seen] == lengths(n, N), (n, seen)
        same(f"{n} rows, raw, against one launch", got, raw(whole._launch(kin)))
        same(f"{n} rows, raw, against the simulator", got, raw(whole._launch(kin.cpu())))
        del seen[:]
        got = results(split.run(x))
        assert [s[0] for s in seen] == lengths(n, N), (n, seen)
        same(f"{n} rows", got, simulated(split, rows))
        kinds |= {(s, b > 0) for s, b, _o in got}
        if n > N:                                      # one kind of row on each side of the seam
            assert got[N - 1][:2] != got[N][:2], got[N - 1:N + 1]
    assert kinds == {("ok", False), ("ok", True), ("fail", False), ("check_failed", False),
                     ("incomplete", False)}, kinds


def check_small_caps(dev):
    rows = rows_of(21)
    x = torch.tensor(rows, dtype=torch.int64, device=dev)
    for options, cap in (({"passes": 4}, 6), ({"passes": 4, "in_kernel": True}, None)):
        e = export(**options)
        kw = {} if cap is None else {"passes": 1, "max_passes": cap}
        whole = results(R.RowPredicateOp(e).checked(x, **kw))
        for size in (1, 2):
            op = R.RowPredicateOp(e, rows_per_launch=size)
            seen = recorded(op, dev)
            got = results(op.checked(x, **kw))
            batches = [len(rows)] + ([] if cap is None else op.last_retried)
            # Odd groups of retries, so that launches of 2 leave a short one.
            assert cap is None or sum(n % 2 for n in op.last_retried) > 1, op.last_retried
            assert [s[0] for s in seen] == [m for n in batches for m in lengths(n, size)], (batches, seen)
            same(f"{options}, launches of {size}", got, whole)
            same(f"{options}, launches of {size}, simulator", got,
                 simulated(op, rows, **({} if cap is None else {"passes": cap})))


def check_tail(dev):
    n, guard = SIZES[-1], N
    op = R.RowPredicateOp(export(), rows_per_launch=N)
    kin = torch.tensor(rows_of(n), dtype=torch.float32, device=dev)
    want = raw(op._launch(kin))
    out = torch.full((n + guard, len(op.rp.kernel_outputs)), float("nan"), device=dev)
    status = torch.full((n + guard,), -9, dtype=torch.int32, device=dev)
    viol = torch.full((N,), -7, dtype=torch.int32, device=dev)
    badv = torch.full((N,), float("nan"), dtype=torch.float64, device=dev)

    def launch(i):
        op._launch_rows(kin[i:i + N], out[i:min(i + N, n)], status[i:min(i + N, n)], viol, badv)

    def untouched(keep):
        return bool(out[keep].isnan().all()) and bool((status[keep] == -9).all())

    last = n - 1
    assert lengths(n, N)[-1] == 1
    launch(last)
    keep = torch.arange(n + guard, device=dev) != last
    assert untouched(keep), "the last launch wrote to another launch's rows"
    assert bool((viol[1:] == -7).all()) and bool(badv[1:].isnan().all()), "it wrote past its own scratch"
    assert dev.type == "cpu" or int(viol[0]) != -7, "the scratch was not used"
    for i in range(0, n, N):
        launch(i)
    assert untouched(torch.arange(n + guard, device=dev) >= n), "rows past the batch were written"
    same("poisoned buffers", raw((out[:n], status[:n])), want)


def check_streams(dev):
    op = R.RowPredicateOp(export(), rows_per_launch=N)
    batches = [rows_of(195), rows_of(195, 4), rows_of(98, 7)]
    xs = [torch.tensor(b, dtype=torch.int64, device=dev) for b in batches]
    op(xs[0])                                          # warm: the kernel and the tables
    torch.cuda.synchronize()
    seen = recorded(op, dev)
    here, streams, got, calls = torch.cuda.current_stream(dev), [torch.cuda.Stream(device=dev) for _ in range(2)], [], []
    junk = [torch.randn((2048, 2048), device=dev) for _ in streams]
    torch.cuda.set_sync_debug_mode("error")
    try:
        for x, k in zip(xs, (0, 1, 0)):
            with torch.cuda.stream(streams[k]):
                streams[k].wait_stream(here)           # the inputs were made there
                for _ in range(4):
                    junk[k] = junk[k] @ junk[k]
                    junk[k] = junk[k] / junk[k].norm()
                del seen[:]
                got.append(op.run(x))
                calls.append(list(seen))
    finally:
        torch.cuda.set_sync_debug_mode("default")
    for s in streams:
        s.synchronize()
    for rows, r, call, k in zip(batches, got, calls, (0, 1, 0)):
        same(f"stream {k}", results(r), simulated(op, rows))
        assert [c[0] for c in call] == lengths(len(rows), N), call
        assert {c[2] for c in call} == {streams[k].cuda_stream} and len({c[1] for c in call}) == 1, call
    assert calls[0][0][1] != calls[1][0][1], "two streams shared a scratch buffer"


def main(argv) -> int:
    cpu = argv == ["--cpu"]
    if not cpu and not torch.cuda.is_available():
        print("no CUDA device")
        return 2
    dev = torch.device("cpu") if cpu else torch.device("cuda", torch.cuda.current_device())
    checks = [check_seams, check_small_caps, check_tail] + ([] if cpu else [check_streams])
    passed = 0
    for fn in checks:
        try:
            fn(dev)
            passed += 1
            print(f"PASS {fn.__name__}")
        except Exception:  # noqa: BLE001 - report every check
            print(f"FAIL {fn.__name__}")
            traceback.print_exc()
    ok = passed == len(checks)
    print(f"ROWS_PER_LAUNCH_{'CPU' if cpu else 'GPU'} {'PASS' if ok else 'FAIL'} {passed}/{len(checks)}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
