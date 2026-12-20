#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""GPU checks for row kernels compiled from clauses (slice 2, GTX 1660 SUPER).

Run on a CUDA machine from the repo root (see README.md):

    pip install numpy torch cuda-python
    python3 examples/ptx_rows/gpu_check.py

Checks, each printed as PASS / FAIL:

1. near/4 (tree_distance/3 as a prior launch, then ``D =< K``) on the
   7-node tree: every row, unknown IDs and out-of-range inputs included,
   matches SWI (``ptx_row_oracle.pl``), on the default stream;
2. the same on the two depth-64 leaves (distance 128) and a 255-node
   random tree;
3. the same rows on a **non-default** stream, with other work queued on
   it first, give identical results;
4. a mixed batch through the composed launch, on a non-default stream:
   weighted_distance/4 (tree_distance/3 first, then ``S is D * W``) with
   answers, bad IDs and failed exactness checks in the same batch, plus
   the input boundaries (huge and negative IDs and numbers) ([dot] on
   #4528);
5. no host synchronisation inside a warmed call (after a first call has
   built the kernels, tables and maps; first-use setup may sync): it runs under
   ``torch.cuda.set_sync_debug_mode("error")``, outputs stay on the GPU;
6. every edge case of tests/test_ptx_rows.py (dot's cases: negation of a
   fail, of a bad and of an arithmetic error; a missing key; masked
   branches; if-then-else statuses; exclusive clauses; products; 2-D keys)
   matches SWI on the GPU;
   In 1, 4 and 6, the GPU and the CPU simulator also agree row for row.

Prints ``PTX_ROWS_GPU PASS n/n`` (exit 0) or ``... FAIL`` (exit 1).
Exit 2 means no CUDA device.
"""

from __future__ import annotations

import random
import sys
import traceback
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src" / "unifyweaver" / "targets"))
sys.path.insert(0, str(REPO_ROOT / "tests"))

import torch  # noqa: E402

from wam_circuit_py import ptx_rows as R  # noqa: E402
from wam_circuit_py.ptx_codegen import ROW_OK  # noqa: E402
import test_ptx_rows as T  # noqa: E402

NEAR_PROGRAM = [T.DEFINITION, T.NEAR]
M = 2 ** 24


def gpu_results(op, rows, device, stream=None):
    x = torch.tensor(rows, dtype=torch.int64, device=device)
    if stream is None:
        outs, bad, status = op(x)
    else:
        with torch.cuda.stream(stream):
            outs, bad, status = op(x)
        stream.synchronize()
    names = R.STATUS_NAMES
    return [{"status": names[int(s)], "outputs": o, "bad": int(b)}
            for o, b, s in zip(outs.cpu().tolist(), bad.cpu().tolist(), status.cpu().tolist())]


def compare(label, got, want):
    diffs = [(i, g, w) for i, (g, w) in enumerate(zip(got, want)) if not R.same_result(g, w)]
    if diffs:
        raise AssertionError(f"{label}: {len(diffs)} of {len(got)} rows differ, first {diffs[:3]}")


def near_case(parents, rows):
    facts = T.tree_facts(parents)
    export = R.lower(NEAR_PROGRAM, "near/4", facts)
    want = R.oracle(NEAR_PROGRAM, "near/4", facts, rows)
    return export, want


def main() -> int:
    if not torch.cuda.is_available():
        print("no CUDA device")
        return 2
    dev = torch.device("cuda")
    checks = []

    def check(name):
        def deco(fn):
            checks.append((name, fn))
            return fn
        return deco

    ids = list(range(-1, 10))
    decl_rows = [[a, b, k] for a in ids for b in ids for k in (-1, 0, 1, 2, 3, 5)]
    decl_rows += [[1, 2, M + 1], [-M - 5, 1, 1], [1, M, 2]]
    state = {}

    @check("near/4 on the 7-node tree matches SWI (default stream)")
    def _1():
        export, want = near_case(T.DECL_TREE, decl_rows)
        op = R.RowPredicateOp(export)
        got = gpu_results(op, decl_rows, dev)
        compare("near/4 decl tree", got, want)
        compare("GPU vs simulator", got, op.rp.run_cpu(decl_rows))
        state["op"], state["want"] = op, want

    @check("near/4 on depth-64 leaves and a 255-node tree matches SWI")
    def _2():
        parents, left, right = T.two_leaves(64)
        rows = [[left, right, 127], [left, right, 128], [right, left, 128], [left, left, 0],
                [1, right, 64], [left, len(parents) + 1, 1]]
        export, want = near_case(parents, rows)
        got = gpu_results(R.RowPredicateOp(export), rows, dev)
        compare("depth-64 leaves", got, want)
        assert [g["outputs"] for g in got[:2]] == [[0], [1]], got[:2]
        parents = T.random_tree(255, 7)
        rng = random.Random(11)
        rows = [[rng.randint(-2, 258), rng.randint(-2, 258), rng.randint(-1, 20)]
                for _ in range(4000)]
        export, want = near_case(parents, rows)
        compare("255-node tree", gpu_results(R.RowPredicateOp(export), rows, dev), want)

    @check("a non-default stream with queued work gives the same rows")
    def _3():
        s = torch.cuda.Stream(device=dev)
        with torch.cuda.stream(s):
            junk = torch.randn((2048, 2048), device=dev)
            for _ in range(4):
                junk = junk @ junk
                junk = junk / junk.norm()
        got = gpu_results(state["op"], decl_rows, dev, stream=s)
        compare("non-default stream", got, state["want"])

    @check("a mixed batch (answers, bad, check_failed) on a non-default stream")
    def _3b():
        facts = T.tree_facts(T.DECL_TREE)
        rows = [[4, 5, 3], [4, 7, -2], [9, 5, 1], [4, 0, 1], [4, 7, 4000000],
                [7, 7, M], [2, 3, M + 1], [4, 5, 0], [2 ** 62, 3, 1], [3, -(2 ** 62), 1],
                [2, 3, -M]] * 50
        export = R.lower(NEAR_PROGRAM, "weighted_distance/4", facts)
        want = R.oracle(NEAR_PROGRAM, "weighted_distance/4", facts, rows)
        op = R.RowPredicateOp(export)
        s = torch.cuda.Stream(device=dev)
        with torch.cuda.stream(s):
            junk = torch.randn((2048, 2048), device=dev)
            for _ in range(4):
                junk = junk @ junk
                junk = junk / junk.norm()
        got = gpu_results(op, rows, dev, stream=s)
        compare("weighted_distance/4 mixed batch", got, want)
        compare("weighted_distance/4 GPU vs simulator", got, op.rp.run_cpu(rows))
        kinds = {(g["status"], g["bad"] > 0) for g in got}
        assert {("ok", False), ("ok", True), ("check_failed", False)} <= kinds, kinds

    @check("no host synchronisation inside a warmed call")
    def _4():
        op = state["op"]
        x = torch.tensor(decl_rows, dtype=torch.int64, device=dev)
        op(x)                                    # warm caches (kernels, tables)
        torch.cuda.synchronize()
        torch.cuda.set_sync_debug_mode("error")
        try:
            outs, bad, status = op(x)
        finally:
            torch.cuda.set_sync_debug_mode("default")
        assert outs.is_cuda and bad.is_cuda and status.is_cuda
        assert int((status == ROW_OK).sum()) > 0

    @check("dot's edge cases and the other S1-S3 shapes match SWI on the GPU")
    def _5():
        cases = {
            "not_root/2": [[x] for x in T.ID_RANGE],
            "not_positive_product/3": [[4000, 4000], [5000, 5000], [-5000, 5000], [0, 9], [-1, 2]],
            "weight/3": [[u, v] for u in T.ID_RANGE for v in T.ID_RANGE],
            "adjacent/3": [[u, v] for u in T.ID_RANGE for v in T.ID_RANGE],
            "has_weight/4": [[u, v, w] for u in (1, 2, 3, 5, 7) for v in (1, 2, 3) for w in (-2, 0, 5, 7)],
            "masked/3": [[-5000, 10000], [5000, 10000], [3, -4], [0, M], [1, M], [-1, M]],
            "cond_label/2": [[x] for x in T.ID_RANGE],
            "cond_product/3": [[5000, 5000], [2, 3], [-2, 3]],
            "then_fails/2": [[5], [20], [-3]],
            "sgn/2": [[x] for x in (-M, -7, -1, 0, 1, 9, M)],
            "by_tag/3": [[t, y] for t in (-1, 0, 1, 2) for y in (-3, 0, 5, M // 2, M)],
            "mixed/3": [[x, y] for x in (-M, -4097, -1, 0, 1, 7, 4096, M)
                        for y in (-M, -4097, -1, 0, 1, 7, 4096, M)],
            "product3/4": [[4096, 4096, 1], [4096, 4097, 1], [-4096, 4096, 1], [64, 64, 4097],
                           [0, M, M], [-3, -5, -7], [M, 1, 1]],
            "doubled_label/2": [[x] for x in T.ID_RANGE],
            "small/2": [[x] for x in (-5, 2, 3, 50, 100, 101, M)],
            "label_or_tag/3": [[x, t] for x in T.ID_RANGE for t in (0, 1, -4)],
        }
        for pred, rows in cases.items():
            export = R.lower([], pred, T.CASE_FACTS, program_text=T.CASES, options=T.IDS)
            want = R.oracle([], pred, T.CASE_FACTS, rows, program_text=T.CASES, options=T.IDS)
            op = R.RowPredicateOp(export)
            got = gpu_results(op, rows, dev)
            compare(pred, got, want)
            compare(f"{pred} GPU vs simulator", got, op.rp.run_cpu(rows))

    passed = 0
    for name, fn in checks:
        try:
            fn()
            print(f"PASS {name}")
            passed += 1
        except Exception:  # noqa: BLE001 - report every check
            print(f"FAIL {name}")
            traceback.print_exc()
    ok = passed == len(checks)
    print(f"PTX_ROWS_GPU {'PASS' if ok else 'FAIL'} {passed}/{len(checks)}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
