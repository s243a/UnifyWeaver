#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""GPU smoke for the method policy's checked wrapper (PTX_PREDICATE_BODIES.md §4).

Run on a CUDA machine from the repo root:

    pip install numpy torch cuda-python
    python3 examples/ptx_rows/gpu_check_methods.py

Checks, each printed as PASS / FAIL ([dot] on #4561):

1. ``recursion_first/1`` (the bounded recursions of tests/test_ptx_rows.py,
   bound 3) on CUDA: a warmed ``op(x)`` runs with no host sync and matches
   the row kernel on the simulator; ``op.checked(x)`` matches
   ``MethodChain.run_cpu`` row for row (outputs, bad, status, method): rows
   the device answers (ok, fail, bad) are untouched, rows past the bound
   are recovered by SWI;
2. ``root_path/2`` with its ID domain only in ``lowered(rows, [ids(9)])``:
   the recovered row of node 7 answers 1, not bad;
3. ``root_path/2`` with ``host(swi, [inference_limit(20)])``: rows past the
   bound stay ``incomplete`` (method host), the rest are untouched;
4. 1 again with the op warmed first, then on a non-default stream with
   other work queued on it first;
5. the list hand-off (#4562, [dot]'s ``ups/2``): ``op.checked(x)`` on CUDA
   packs SWI's lists in the list columns (length, elements, zero padding)
   and matches ``MethodChain.run_cpu`` row for row; node 4's row (depth 3,
   past the bound) stays ``incomplete`` with ``max_length(3)`` and reads
   ``[4, 4, 3, 2, 1]`` with ``max_length(4)``; and with the list between
   two scalar outputs (``ups_tag/4``), node 4 reads ``[14, 4, 4, 3, 2, 1, 24]``.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src" / "unifyweaver" / "targets"))
sys.path.insert(0, str(REPO_ROOT / "tests"))

import torch  # noqa: E402

from wam_circuit_py import ptx_methods as PM  # noqa: E402
from wam_circuit_py import ptx_rows as R  # noqa: E402
import test_ptx_rows as T  # noqa: E402
import test_ptx_method_policy as MP  # noqa: E402

XS = MP.XS
LIMITED = T.INCOMPLETE + (":- ptx_predicate(root_path/2, [methods([lowered(rows), "
                          "host(swi, [inference_limit(20)])])]).\n")


def chain(predicate, text):
    return MP.chain_for(predicate, T.INCOMPLETE_FACTS, program_text=text)[1]


def as_rows(r, names):
    return [(R.STATUS_NAMES[int(s)], int(b), o.tolist(), names[int(m)])
            for o, b, s, m in zip(r["outputs"].cpu(), r["bad"].cpu(), r["status"].cpu(),
                                  r["method"].cpu())]


def want_rows(results, n_out):
    out = []
    for g in results:
        good = g["status"] == "ok" and int(g["bad"]) == 0
        outs = [int(v) for v in g["outputs"]] if good else [0] * n_out
        out.append((g["status"], int(g["bad"]), outs, g["method"]))
    return out


def checked_matches(ch, stream=None, op=None) -> bool:
    op = op or PM.MethodChainOp(ch)
    x = torch.tensor([[v] for v in XS], dtype=torch.int64, device="cuda")
    ctx = torch.cuda.stream(stream) if stream is not None else torch.cuda.stream(
        torch.cuda.current_stream())
    with ctx:
        if stream is not None:
            torch.cuda._sleep(1_000_000)
        r = op.checked(x)
    torch.cuda.synchronize()
    got = as_rows(r, op.method_names)
    want = want_rows(ch.run_cpu([[v] for v in XS]), op.op.rp.n_out)
    for v, g, w in zip(XS, got, want):
        if g != w:
            print(f"  row {v}: gpu {g} != cpu {w}")
    return got == want


def check1() -> bool:
    ch = chain("recursion_first/1", T.INCOMPLETE)
    op = PM.MethodChainOp(ch)
    x = torch.tensor([[v] for v in XS], dtype=torch.int64, device="cuda")
    op(x)                                   # first call: kernels and tables
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        _o, _b, status = op(x)
    finally:
        torch.cuda.set_sync_debug_mode("default")
    dev = [R.STATUS_NAMES[int(s)] for s in status.cpu()]
    sim = [g["status"] for g in ch.row_predicates["lowered(rows)"].run_cpu([[v] for v in XS])]
    ok = dev == sim and "incomplete" in dev
    if not ok:
        print(f"  no-sync op {dev} != simulator {sim}")
    return checked_matches(ch) and ok


def check2() -> bool:
    ch = chain("root_path/2", MP.IDS_IN_METHOD)
    op = PM.MethodChainOp(ch)
    r = op.checked(torch.tensor([[7]], dtype=torch.int64, device="cuda"))
    got = as_rows(r, op.method_names)[0]
    print(f"  node 7: {got}")
    return got == ("ok", 0, [1], "host(swi)") and checked_matches(ch)


def check3() -> bool:
    ch = chain("root_path/2", LIMITED)
    ok = checked_matches(ch)
    got = {v: g for v, g in zip(XS, ch.run_cpu([[v] for v in XS]))}
    return ok and all(got[v]["status"] == "incomplete" for v in (5, 6, 7))


def check4() -> bool:
    # Warm the same op (kernels, tables, maps) on the default stream first,
    # so first-use loading can't hide a stream-ordering problem ([dot]).
    ch = chain("recursion_first/1", T.INCOMPLETE)
    op = PM.MethodChainOp(ch)
    op.checked(torch.tensor([[v] for v in XS], dtype=torch.int64, device="cuda"))
    torch.cuda.synchronize()
    return checked_matches(ch, torch.cuda.Stream(), op=op)


def check5() -> bool:
    rows = MP.UPS_ROWS
    ok = True
    for text, maximum in ((T.FINDALL, 3), (MP.UPS_4, 4)):
        ch = MP.chain_for("ups/2", T.AGG_FACTS, program_text=text)[1]
        op = PM.MethodChainOp(ch)
        rp = op.op.rp
        r = op.checked(torch.tensor(rows, dtype=torch.int64, device="cuda"))
        torch.cuda.synchronize()
        got = as_rows(r, op.method_names)
        want = [(g["status"], int(g["bad"]),
                 rp.flat_outputs(g["outputs"]) if g["status"] == "ok" and int(g["bad"]) == 0
                 else [0] * rp.n_out, g["method"]) for g in ch.run_cpu(rows)]
        for v, g, w in zip(rows, got, want):
            if g != w:
                print(f"  max_length({maximum}) row {v}: gpu {g} != cpu {w}")
        node4 = got[rows.index([4])]
        print(f"  max_length({maximum}) node 4: {node4}")
        expect = (("incomplete", 0, [0] * 4, "host(swi)") if maximum == 3
                  else ("ok", 0, [4, 4, 3, 2, 1], "host(swi)"))
        ok = ok and got == want and node4 == expect
    ch = MP.chain_for("ups_tag/4", T.AGG_FACTS, program_text=MP.UPS_TAG)[1]
    op = PM.MethodChainOp(ch)
    r = op.checked(torch.tensor(rows, dtype=torch.int64, device="cuda"))
    torch.cuda.synchronize()
    node4 = as_rows(r, op.method_names)[rows.index([4])]
    print(f"  ups_tag/4 node 4: {node4}")
    return ok and node4 == ("ok", 0, [14, 4, 4, 3, 2, 1, 24], "host(swi)")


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
