#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""GPU checks for row kernels compiled from clauses (slices 2 to 4, GTX 1660 SUPER).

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
   In 1, 4 and 6, the GPU and the CPU simulator also agree row for row;
7. slice 3: walk_distance/3 (examples/ptx_rows/tree_walk.pl, the parent
   walk written as clauses, both recursions unrolled to max_depth 64) on
   the 7-node tree, the depth-64 leaves and a 255-node tree matches SWI,
   the addendum's tree_distance_row/3 and the simulator; with the bound at
   63 the depth-64 rows are incomplete. The kernel (about 5,700 ops) is
   loaded through the driver's JIT at level 1; the cold first call (JIT
   and table upload) and a warmed call are timed separately;
8. slice 3, [dot] on #4528 and #4531: negation and if-then-else over an
   incomplete recursion pass the status through, an untaken branch is
   masked, and overlapping clauses in both orders give the first answer
   within the bound;
9. a mixed walk_distance/3 batch (answers, bad IDs, incomplete rows) on a
   non-default stream with queued work matches SWI ([dot] on #4531);
10. no host synchronisation inside a warmed walk_distance/3 call;
11. looped passes (note §8): walk_distance/3 compiled with
    ``passes: 2`` (33 levels per site per pass) on the 7-node tree, the
    depth-64 leaves and a 255-node tree: the no-sync call (2 passes) and
    the checked wrapper (3, then 4 passes) match the simulator row for row,
    ``resumable`` included, every decided row matches SWI, and dot's
    fixture (two depth-64 leaves under the root) is resumable after 3
    passes and 128 after 4;
12. no host synchronisation inside a warmed looped (no-sync) call, on the
    default and on a non-default stream, matching the simulator;
13. a mixed looped batch (answers, bad IDs, rows past the bound, resumable
    rows) on a non-default stream with queued work matches the simulator;
14. measurements for dot, against slice 3's single pass at JIT level 1:
    cold first call of the pass kernel at the driver's default JIT level
    and at level 1, warmed end-to-end times (fixed 2 passes, checked up to
    3 and 4) and the single pass, the state traffic per pass, and the
    fraction of rows still resumable after 2 and 3 passes by the pair's
    deeper node.
15. a kernel size limit (note §9): walk_distance/3 lowered with
    ``max_ops`` 2,000 and 1,000 (4 and 9 passes for the walk) on a
    255-node tree: the no-sync call makes no host sync and matches the
    simulator, and the checked wrapper at its default cap
    (``max_passes_needed``) leaves no row resumable and matches SWI on a
    sample of 300 rows;
16. measurements for dot (note §9.3): in a child process with
    ``CUDA_CACHE_DISABLE=1``, so no compile is a cache hit, the cold first
    call of the single pass (JIT level 1) and of the pass kernels for 2
    passes and for ``max_ops`` 2,000 and 1,000, at the default JIT level
    and at level 1; then warmed times of the fixed passes and the checked
    wrapper for each limit, against the single pass;
17. slice 4 (note §10): every aggregate of tests/test_ptx_rows.py
    (``AggregateTest``: count, sum, max, min, a bound result, padded joins,
    every proof counted, control inside, errors in SWI's order) matches
    SWI and the simulator on the GPU, with ok, bad, fail, incomplete and
    check_failed rows;
18. the generic tree_distance/3 lowered from the addendum's clauses on
    the 7-node tree (bound 3), the depth-16 leaves and a
    60-node random tree matches SWI, the simulator and the three named
    lowerings (builder, ancestry and bsearch, which has no simulator) row
    for row; cold and warmed times are printed;
19. no host synchronisation inside a warmed aggregate call and a warmed
    generic tree_distance/3 call, on a non-default stream;
20. the in-kernel loop (note §11): walk_distance/3 lowered with
    ``in_kernel`` (and ``trips``) for the bodies ``passes: 2`` (L = 33),
    ``max_ops`` 2,000 (L = 17) and 1,000 (L = 8) on a 255-node tree: a
    warmed call makes no host sync and matches the simulator row for row
    (trips included), a sample of 300 rows matches SWI, no row is
    resumable, and dot's fixture is 128 in 4 trips at L = 33; then, with
    the cap forced to 3, a warmed batch on a non-default stream with
    queued work mixes a row that finishes on the cap, one still pending
    there (``incomplete``, not resumable) and a bad ID ([dot]);
21. measurements for dot (note §11.6): the cold first call of each
    in-kernel kernel with ``CUDA_CACHE_DISABLE=1`` at both JIT levels (a
    child process); then, on one batch of 20,000 rows, CUDA-event times of
    the single pass, the checked wrapper at ``max_passes_needed`` and the
    in-kernel loop for each body, in a rotated order per round, with every
    mode's outputs checked against the single pass outside the timed
    region; and trips per row, with the warp's maximum against its mean;
22. slice 4 follow-up (note §10.4): every findall/3 list of
    tests/test_ptx_rows.py (``FINDALL_CASES``) matches SWI and the
    simulator, read back with ``RowPredicate.head_values``, with ok, bad,
    incomplete (more answers than the declared maximum) and check_failed
    rows;
23. note §10.5: liked_walk/2, a count guard inside a looped site, through
    the checked wrapper at one level per pass and at 2 passes, and with the
    in-kernel loop (note §11) at both, a warmed call with no host sync,
    matches SWI and the simulator;
24. note §10.5: a count as the addend after the recursive call (its range
    from the classifier's cap), fan_addend/2, fan_twice/2, fan_fit/2 (the
    total exactly 2^24), fan_mixed/2 (caps 1 and 3) and fan_error/2 (an
    error inside the counted goal) resumed through the checked wrapper and
    the in-kernel loop, and fan_overflow/2 unrolled with its check_failed
    rows, match SWI and the simulator.
25. note §10.5, findall design-space note §5A: sum, max and min results as
    the addend after the recursive call (signed bounds, the template's range
    from the loaded column), fan_wsum/2, fan_ssum/2, fan_ssub/2 (signed),
    fan_nsum_top/2 (negative sums from 2^24), fan_nsum_fit/2 (the total
    exactly -2^24), fan_max/2 and fan_min/2 (row 11 fails: no proof),
    fan_cancel/2 and fan_sum_error/2 (an error inside the summed goal)
    resumed through the checked wrapper and the in-kernel loop, and
    fan_cc_top/2 (net 0, but D0 + C leaves the grid), fan_sum_overflow/2
    (a sum addend past 2^24) and fan_sum_back/2 (the aggregate's running
    sum past 2^24 before a negative value) unrolled with their check_failed
    rows, match SWI and the simulator.
26. note §10.7: stable list packing. Every list of ``PACK_CASES`` and
    ``FINDALL_CASES`` with the answers stored at their positions
    (``list_pack(store)``) and with the select form, against SWI and the
    simulator; then the kernel's raw output columns, launched into a buffer
    filled with NaN, its status and its first error equal the simulator's:
    0 in every list column past the length, and in all of them on a row
    with no answer (more than M answers, a late error, a guard that fails
    after the list). [dot]'s case, a clause that collects [7,8,9] and then
    fails before one that succeeds with [0], gives 1,0,0,0,0. The same raw
    columns for a list beside a resumed recursion: every host pass, with
    the carried state fed back, and the in-kernel loop's one launch.
    Both forms run with guarded value reads (``list_reads(guarded)``) and
    with every cell read; guarded, a NaN in every cell of a slot with no
    fact changes no column, status or first error, and one bad value past
    the width alone gives check_failed with that value.
27. note §10.8: length/2, nth0/3 and nth1/3 on a list the row built
    (``LIST_READ_CASES``), against SWI, with raw columns against the
    simulator for each packing and read option.
28. note §10.9: lists of flat terms such as Y-D and foldl/4
    (``PAIR_CASES``), the same way: pairs stored a column block per field,
    totals, the nearest pair, steps that fail or leave the f32 grid in the
    middle; a fold's result as the next key of a resumed recursion; one bad
    field in the last pair alone; and lists of width 0.
29. note §10.10: member/2 and memberchk/2 (``ITEM_CASES``, ``FIND_CASES``),
    the same way: every item that fits, two lists, the first that fits, an
    error before or after it; both in a resumed recursion's clauses; one bad
    field in the last item alone.
30. note §10.11: the first fact, or clause, that fits (``SEARCH_CASES``), the
    same way: a filter after the scan, joins, a key's first fact alone, rules
    whose clauses overlap, errors before or after the one found, and a search
    in a resumed recursion's clauses.
31. note §10.12: lists passed between predicates (``HELPER_CASES``), the same
    way: built by one helper and read by others, by clauses and branches that
    exclude each other, handed out as the row's own list, under aggregates,
    and in a resumed recursion's clauses; one bad field in the last pair
    alone, in a list that a helper builds and another reads.
32. note §10.13: a list that a recursion hands on (``CARRIED_CASES``), the same
    way: one answer, yes or no and every answer, lists built at each level as
    well, past the bound, errors at a deep level, a list output that is
    handed on, and between two recursions that passes resume; junk in the
    slots with no fact. The device's own state goes from pass to pass, in
    buffers that are poisoned and used again for other rows.
33. note §10.14: lists written in the program (``WRITTEN_CASES``), the same
    way: read in the goal, by L = [...] or by a helper, empty beside another,
    as the row's own list (its stores are of constants, some past its width),
    as keys, and in the clauses of a recursion that passes resume.

Prints ``PTX_ROWS_GPU PASS n/n`` (exit 0) or ``... FAIL`` (exit 1).
Exit 2 means no CUDA device.

``--rows-per-launch N`` runs the same checks with every row op splitting its
batches into launches of at most ``N`` rows.
"""

from __future__ import annotations

import functools
import itertools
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

    @check("slice 3: walk_distance/3 matches SWI, the definition and the simulator")
    def _7():
        import time

        cases = [(T.DECL_TREE, [[a, b] for a in range(-1, 10) for b in range(-1, 10)], 64)]
        parents, left, right = T.two_leaves(64)
        leaf_rows = [[left, right], [right, left], [left, left], [1, right], [left, 2],
                     [left, len(parents) + 1]] * 20
        cases += [(parents, leaf_rows, 64), (parents, leaf_rows, 63)]
        parents = T.random_tree(255, 7)
        rng = random.Random(11)
        cases.append((parents, [[rng.randint(-2, 258), rng.randint(-2, 258)]
                                for _ in range(2000)], 64))
        incomplete = 0
        for parents, rows, k in cases:
            facts = T.tree_facts(parents)
            text = T.walk_text(k)
            export = R.lower([], "walk_distance/3", facts, program_text=text)
            want = R.oracle([], "walk_distance/3", facts, rows, program_text=text)
            op = R.RowPredicateOp(export)
            x = torch.tensor(rows, dtype=torch.int64, device=dev)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            op(x)
            torch.cuda.synchronize()
            cold = time.perf_counter() - t0
            t0 = time.perf_counter()
            op(x)
            torch.cuda.synchronize()
            warm = time.perf_counter() - t0
            got = gpu_results(op, rows, dev)
            print(f"  walk_distance/3, {len(parents)} nodes, max_depth {k}: "
                  f"{len(export['case']['ops'])} ops, JIT level {op.jit_opt_level}, "
                  f"cold first call {cold:.2f} s, warmed call {warm * 1000:.2f} ms "
                  f"({len(rows)} rows)")
            compare(f"walk_distance/3 {len(parents)} nodes", got, want)
            compare("walk_distance/3 GPU vs simulator", got[:200], op.rp.run_cpu(rows[:200]))
            valid, defn = T.definition_rows(facts, rows)
            assert valid
            depth = T.depths(parents)
            n = len(parents)
            for r, g, w in zip(rows, got, defn):
                deep = all(1 <= x <= n for x in r) and any(depth[x - 1] > k for x in r)
                if deep:
                    assert g["status"] == "incomplete", (r, g)
                    incomplete += 1
                else:
                    assert T.as_definition(g) == w, (r, g, w)
            state.setdefault("walk_op", op)
        assert incomplete > 0

    @check("slice 3: incomplete through negation and if-then-else ([dot] on #4528)")
    def _8():
        rows = [[x] for x in range(0, 11)] * 10
        seen = set()
        for pred in ("no_root_path/2", "root_path/2", "guarded/2", "reached/1",
                     "success_first/1", "recursion_first/1"):
            export = R.lower([], pred, T.INCOMPLETE_FACTS, program_text=T.INCOMPLETE)
            want = R.oracle([], pred, T.INCOMPLETE_FACTS, rows, program_text=T.INCOMPLETE)
            op = R.RowPredicateOp(export)
            got = gpu_results(op, rows, dev)
            compare(pred, got, want)
            compare(f"{pred} GPU vs simulator", got, op.rp.run_cpu(rows))
            seen |= {g["status"] for g in got}
        assert {"ok", "fail", "incomplete"} <= seen, seen

    @check("slice 3: a mixed walk_distance/3 batch on a non-default stream")
    def _8b():
        facts = T.tree_facts(T.DECL_TREE)
        text = T.walk_text(2)                  # node 7 (depth 3) is past the bound
        rows = [[4, 5], [7, 1], [0, 3], [3, 9], [6, 6], [7, 7], [2, 3], [1, 8]] * 64
        export = R.lower([], "walk_distance/3", facts, program_text=text)
        want = R.oracle([], "walk_distance/3", facts, rows, program_text=text)
        op = R.RowPredicateOp(export)
        s = torch.cuda.Stream(device=dev)
        with torch.cuda.stream(s):
            junk = torch.randn((2048, 2048), device=dev)
            for _ in range(4):
                junk = junk @ junk
                junk = junk / junk.norm()
        got = gpu_results(op, rows, dev, stream=s)
        compare("walk_distance/3 mixed batch", got, want)
        compare("walk_distance/3 mixed batch GPU vs simulator", got, op.rp.run_cpu(rows))
        kinds = {(g["status"], g["bad"] > 0) for g in got}
        assert {("ok", False), ("ok", True), ("incomplete", False)} <= kinds, kinds

    @check("slice 3: no host synchronisation inside a warmed walk_distance/3 call")
    def _9():
        op = state["walk_op"]
        x = torch.tensor([[a, b] for a in range(-1, 10) for b in range(-1, 10)],
                         dtype=torch.int64, device=dev)
        op(x)
        torch.cuda.synchronize()
        torch.cuda.set_sync_debug_mode("error")
        try:
            outs, bad, status = op(x)
        finally:
            torch.cuda.set_sync_debug_mode("default")
        assert outs.is_cuda and bad.is_cuda and status.is_cuda
        assert int((status == ROW_OK).sum()) > 0

    def loop_results(r):
        names = R.STATUS_NAMES
        return [{"status": names[int(st)], "outputs": o, "bad": int(b), "resumable": bool(res)}
                for o, b, st, res in zip(r["outputs"].cpu().tolist(), r["bad"].cpu().tolist(),
                                         r["status"].cpu().tolist(),
                                         r["resumable"].cpu().tolist())]

    def loop_cpu(rp, rows, passes):
        out = []
        for g in rp.run_cpu(rows, passes=passes):
            g = dict(g)
            g.pop("passes", None)
            g.setdefault("resumable", False)
            out.append(g)
        return out

    def loop_case(parents, rows, k=64):
        facts = T.tree_facts(parents)
        text = T.walk_text(k)
        export = R.lower([], "walk_distance/3", facts, program_text=text, options={"passes": 2})
        want = R.oracle([], "walk_distance/3", facts, rows, program_text=text)
        return export, want

    @check("looped passes: walk_distance/3 no-sync and checked match the simulator and SWI")
    def _11():
        parents, left, right = T.two_leaves(64)
        leaf_rows = [[left, right], [right, left], [left, left], [1, right], [left, 2],
                     [left, len(parents) + 1]] * 10
        rng = random.Random(11)
        tree = T.random_tree(255, 7)
        cases = [(T.DECL_TREE, [[a, b] for a in range(-1, 10) for b in range(-1, 10)]),
                 (parents, leaf_rows),
                 (tree, [[rng.randint(-2, 258), rng.randint(-2, 258)] for _ in range(600)])]
        for parents_, rows in cases:
            export, want = loop_case(parents_, rows)
            op = R.RowPredicateOp(export)
            x = torch.tensor(rows, dtype=torch.int64, device=dev)
            sample = rows[:150]
            for label, r, passes in (("no-sync", op.run(x), 2),
                                     ("checked 3", op.checked(x, max_passes=3), 3),
                                     ("checked 4", op.checked(x, max_passes=4), 4)):
                got = loop_results(r)
                cpu = loop_cpu(op.rp, sample, passes)
                assert got[:150] == cpu, (label, [(i, g, c) for i, (g, c) in
                                                  enumerate(zip(got, cpu)) if g != c][:3])
                decided = [(g, w) for g, w in zip(got, want) if not g["resumable"]]
                compare(f"looped {label}", [g for g, _ in decided], [w for _, w in decided])
            state.setdefault("loop_op", op)
        export, _ = loop_case(parents, [[left, right]])
        op = R.RowPredicateOp(export)
        x = torch.tensor([[left, right]], dtype=torch.int64, device=dev)
        three = op.checked(x, max_passes=3)
        assert bool(three["resumable"][0]) and int(three["status"][0]) == R.ROW_INCOMPLETE
        four = op.checked(x, max_passes=4)
        assert four["outputs"].cpu().tolist() == [[128]], four["outputs"]

    @check("looped passes: no host synchronisation inside a warmed no-sync call "
           "(default and non-default stream)")
    def _12():
        op = state["loop_op"]
        x = torch.tensor([[a, b] for a in range(-2, 258, 7) for b in range(-2, 258, 9)],
                         dtype=torch.int64, device=dev)
        op(x)
        torch.cuda.synchronize()
        s = torch.cuda.Stream(device=dev)
        for stream in (None, s):
            torch.cuda.set_sync_debug_mode("error")
            try:
                if stream is None:
                    r = op.run(x)
                else:
                    with torch.cuda.stream(stream):
                        r = op.run(x)
            finally:
                torch.cuda.set_sync_debug_mode("default")
            if stream is not None:
                stream.synchronize()
            assert r["outputs"].is_cuda and r["resumable"].is_cuda and r["status"].is_cuda
            assert int((r["status"] == ROW_OK).sum()) > 0
            got = loop_results(r)[:100]
            assert got == loop_cpu(op.rp, x.cpu().tolist()[:100], 2), "differs from the simulator"

    @check("looped passes: a mixed batch on a non-default stream")
    def _13():
        parents = [0] + list(range(1, 12))          # a chain: node 12 at depth 11
        facts = T.tree_facts(parents)
        text = T.walk_text(8)                       # L = 5 per pass
        export = R.lower([], "walk_distance/3", facts, program_text=text, options={"passes": 2})
        rows = [[1, 2], [6, 1], [10, 1], [12, 1], [0, 3], [3, 13], [9, 9]] * 64
        op = R.RowPredicateOp(export)
        s = torch.cuda.Stream(device=dev)
        with torch.cuda.stream(s):
            junk = torch.randn((2048, 2048), device=dev)
            for _ in range(4):
                junk = junk @ junk
                junk = junk / junk.norm()
            r = op.run(torch.tensor(rows, dtype=torch.int64, device=dev))
        s.synchronize()
        got = loop_results(r)
        assert got == loop_cpu(op.rp, rows, 2)
        kinds = {(g["status"], g["bad"] > 0, g["resumable"]) for g in got}
        assert {("ok", False, False), ("ok", True, False), ("incomplete", False, True),
                ("incomplete", False, False)} <= kinds, kinds

    @check("looped passes: measurements against the single pass ([dot] on #4532)")
    def _14():
        import time

        tree = T.random_tree(255, 7)
        rng = random.Random(5)
        rows = [[rng.randint(1, 255), rng.randint(1, 255)] for _ in range(20000)]
        facts = T.tree_facts(tree)
        text = T.walk_text(64)
        single = R.lower([], "walk_distance/3", facts, program_text=text)
        looped = R.lower([], "walk_distance/3", facts, program_text=text, options={"passes": 2})
        x = torch.tensor(rows, dtype=torch.int64, device=dev)

        def timed(fn):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            out = fn()
            torch.cuda.synchronize()
            return time.perf_counter() - t0, out

        lines = []
        for level in (None, 1):
            op = R.RowPredicateOp(looped, jit_opt_level=level)
            cold, _ = timed(lambda: op(x))
            lines.append(f"pass kernel {len(looped['case']['ops'])} ops, JIT level "
                         f"{'default' if level is None else level}: cold first call {cold:.2f} s")
        op1 = R.RowPredicateOp(single, jit_opt_level=1)
        cold1, _ = timed(lambda: op1(x))
        lines.append(f"single pass {len(single['case']['ops'])} ops, JIT level 1: "
                     f"cold first call {cold1:.2f} s")
        # An idle GPU sits at low clocks, and the earlier checks are mostly
        # CPU work, so whatever is timed first would read several times slow
        # (John's PC, #4542 comment). Spin the GPU up for about 2 s of
        # untimed work first (clocks were up after 2 s on the PC), then
        # time the four modes in rotated order.
        modes = [lambda: op1(x), lambda: op.run(x),
                 lambda: op.checked(x, max_passes=3), lambda: op.checked(x, max_passes=4)]
        t_end = time.perf_counter() + 2.0
        while time.perf_counter() < t_end:
            for fn in modes:
                fn()
            torch.cuda.synchronize()
        rounds = 5
        ts = [[] for _ in modes]
        for k in range(rounds):
            for i in [(k + j) % len(modes) for j in range(len(modes))]:
                ts[i].append(timed(modes[i])[0])
        t_single, t_two, t_c3, t_c4 = (sorted(t)[rounds // 2] for t in ts)
        n = len(rows)
        lines.append(f"warmed (GPU spun up, median of {rounds} rotated rounds), {n} rows: "
                     f"single pass {t_single * 1e3:.2f} ms; "
                     f"2 passes {t_two * 1e3:.2f} ms; checked 3 {t_c3 * 1e3:.2f} ms; "
                     f"checked 4 {t_c4 * 1e3:.2f} ms")
        ns = len(looped["state_inputs"])
        lines.append(f"state: {ns} floats = {4 * ns} B per row each way per pass, "
                     f"{8 * ns * n / 1e6:.1f} MB per pass for {n} rows")
        r2 = op.run(x)
        r3 = op.checked(x, max_passes=3)
        depth = T.depths(tree)
        buckets = {}
        for row, a, b in zip(rows, r2["resumable"].tolist(), r3["resumable"].tolist()):
            d = max(depth[row[0] - 1], depth[row[1] - 1])
            key = "0-32" if d <= 32 else ("33-48" if d <= 48 else "49-64" if d <= 64 else ">64")
            c = buckets.setdefault(key, [0, 0, 0])
            c[0] += 1
            c[1] += a
            c[2] += b
        for key in ("0-32", "33-48", "49-64", ">64"):
            if key in buckets:
                c = buckets[key]
                lines.append(f"deeper node at depth {key}: {c[0]} rows, resumable after 2 "
                             f"passes {c[1] / c[0]:.1%}, after 3 {c[2] / c[0]:.1%}")
        for line in lines:
            print("  " + line)

    def budget_export(facts, text, limit):
        # Host passes: under max_ops the in-kernel loop is the default
        # (note §11.10), so these checks ask for host passes.
        return R.lower([], "walk_distance/3", facts, program_text=text,
                       options={"max_ops": limit, "in_kernel": False})

    @check("kernel size limit: no sync, simulator and SWI (note §9)")
    def _15():
        tree = T.random_tree(255, 7)
        facts = T.tree_facts(tree)
        text = T.walk_text(64)
        rng = random.Random(9)
        rows = [[rng.randint(1, 255), rng.randint(1, 255)] for _ in range(2000)]
        rows += [[0, 3], [256, 2]]
        sample = rows[:298] + rows[-2:]
        want = R.oracle([], "walk_distance/3", facts, sample, program_text=text)
        for limit, passes in ((2000, 4), (1000, 9)):
            export = budget_export(facts, text, limit)
            b = export["budget"]
            assert b["passes"] == passes and b["ops"] <= limit, b
            op = R.RowPredicateOp(export)
            x = torch.tensor(rows, dtype=torch.int64, device=dev)
            op.run(x)                                   # first use may sync
            torch.cuda.set_sync_debug_mode("error")
            try:
                r = op.run(x)
            finally:
                torch.cuda.set_sync_debug_mode("default")
            got = loop_results(r)[:100]
            assert got == loop_cpu(op.rp, rows[:100], passes), f"{limit}: differs from the simulator"
            c = op.checked(torch.tensor(sample, dtype=torch.int64, device=dev))
            assert not bool(c["resumable"].any()), f"{limit}: rows still resumable"
            compare(f"max_ops {limit}", loop_results(c), want)
            print(f"  max_ops {limit}: {passes} passes, {b['ops']} ops, "
                  f"default cap {op.rp.default_max_passes}")

    @check("kernel size limit: cold compiles and warmed times ([dot] on #4541)")
    def _16():
        import os
        import subprocess
        import time

        env = dict(os.environ, CUDA_CACHE_DISABLE="1")
        done = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--cold-compiles"],
                              env=env, capture_output=True, text=True, timeout=1800)
        if done.returncode != 0:
            raise AssertionError(f"cold compile child failed: {done.stderr[-2000:]}")
        for line in done.stdout.splitlines():
            print("  " + line)

        tree = T.random_tree(255, 7)
        facts = T.tree_facts(tree)
        text = T.walk_text(64)
        rng = random.Random(5)
        rows = [[rng.randint(1, 255), rng.randint(1, 255)] for _ in range(20000)]
        x = torch.tensor(rows, dtype=torch.int64, device=dev)

        def warm(fn, n=5):
            fn()
            ts = []
            for _ in range(n):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                fn()
                torch.cuda.synchronize()
                ts.append(time.perf_counter() - t0)
            return sorted(ts)[n // 2]

        single = R.RowPredicateOp(R.lower([], "walk_distance/3", facts, program_text=text),
                                  jit_opt_level=1)
        t_end = time.perf_counter() + 2.0           # spin the GPU up first, as in check 14
        while time.perf_counter() < t_end:
            single(x)
            torch.cuda.synchronize()
        line = [f"warmed, {len(rows)} rows: single pass {warm(lambda: single(x)) * 1e3:.2f} ms"]
        for limit in (2000, 1000):
            op = R.RowPredicateOp(budget_export(facts, text, limit))
            line.append(f"max_ops {limit} ({op.passes} passes) {warm(lambda: op.run(x)) * 1e3:.2f} ms, "
                        f"checked to {op.rp.default_max_passes} "
                        f"{warm(lambda: op.checked(x)) * 1e3:.2f} ms")
        print("  " + "; ".join(line))

    # ---------------------------------------------------------------
    # Slice 4: aggregates (note §10)
    agg_cases = {
        "liked/2": [[x] for x in T.AGG_IDS],
        "total/2": [[x] for x in T.AGG_IDS],
        "best/2": [[x] for x in T.AGG_IDS],
        "worst/2": [[x] for x in T.AGG_IDS],
        "likes_n/3": [[x, n] for x in (1, 2, 5) for n in (-1, 0, 1, 2, 3, M + 1)],
        "common/3": [[x, y] for x in T.AGG_IDS for y in T.AGG_IDS],
        "mutual/2": [[x] for x in T.AGG_IDS],
        "proofs/2": [[x] for x in T.AGG_IDS],
        "control/2": [[x] for x in T.AGG_IDS],
        "popular/2": [[x] for x in T.AGG_IDS],
        "reach_bad/3": [[x, z] for x in T.AGG_IDS for z in T.AGG_IDS],
        "above/2": [[x] for x in T.AGG_IDS],
        "root_then/3": [[x, z] for x in T.AGG_IDS for z in T.AGG_IDS],
        "big_total/2": [[x] for x in T.AGG_IDS],
        "walk_first/2": [[x] for x in T.AGG_IDS],
        "pairs_first/2": [[x] for x in T.AGG_IDS],
        # [dot] on 83712ff: constant intermediates past 2^24, unconditional,
        # and taken and untaken in a branch.
        "cancel_top/2": [[x] for x in (-3, 0, 1, 7)],
        "cancel/2": [[x] for x in (-3, 0, 1, 7)],
        "folded/2": [[x] for x in (-3, 0, 1, 7)],
        "two/2": [[x] for x in T.AGG_IDS],
        # [dot] on e9bd5bd: proofs after an error are masked.
        "total_after/2": [[1], [2]],
        "scan_after/2": [[1], [2]],
    }

    @check("slice 4: aggregates match SWI and the simulator (default stream)")
    def _17():
        kinds = set()
        for pred, rows in agg_cases.items():
            export = R.lower([], pred, T.AGG_FACTS, program_text=T.AGG)
            want = R.oracle([], pred, T.AGG_FACTS, rows, program_text=T.AGG)
            op = R.RowPredicateOp(export)
            got = gpu_results(op, rows, dev)
            compare(pred, got, want)
            compare(f"{pred} GPU vs simulator", got, op.rp.run_cpu(rows))
            kinds |= {(g["status"], g["bad"] > 0) for g in got}
            state.setdefault("agg_op", (op, rows))
        assert {("ok", False), ("ok", True), ("fail", False), ("incomplete", False),
                ("check_failed", False)} <= kinds, kinds

    @check("slice 4: generic tree_distance/3 matches SWI and the three named lowerings")
    def _18():
        import time

        from wam_circuit_py.ptx_tree_distance import TreeDistanceOp

        cases = [(T.DECL_TREE, [[a, b] for a in range(-1, 10) for b in range(-1, 10)], 3)]
        # Bound 16 only: the bound-32 kernel (53,255 ops) needs more than
        # 6 GB of host RAM for the driver's JIT at level 1 (#4543, on the
        # GTX 1660 SUPER machine); dot: 16 or 32 is enough for this slice.
        for k in (16,):
            parents, left, right = T.two_leaves(k)
            cases.append((parents, [[left, right], [right, left], [left, left], [1, right],
                                    [left, 2], [left, len(parents) + 1]] * 50, k))
        parents = T.random_tree(60, 7)
        rng = random.Random(5)
        cases.append((parents, [[rng.randint(-1, 62), rng.randint(-1, 62)]
                                for _ in range(2000)], max(T.depths(parents))))
        for parents, rows, k in cases:
            facts = T.tree_facts(parents)
            text = T.generic_td_text(k)
            export = R.lower([T.DEFINITION], "tree_distance/3", facts, program_text=text)
            want = R.oracle([T.DEFINITION], "tree_distance/3", facts, rows, program_text=text)
            op = R.RowPredicateOp(export)
            x = torch.tensor(rows, dtype=torch.int64, device=dev)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            op(x)
            torch.cuda.synchronize()
            cold = time.perf_counter() - t0
            t0 = time.perf_counter()
            op(x)
            torch.cuda.synchronize()
            warm = time.perf_counter() - t0
            got = gpu_results(op, rows, dev)
            print(f"  generic tree_distance/3, {len(parents)} nodes, max_depth {k}: "
                  f"{len(export['case']['ops'])} ops, JIT level {op.jit_opt_level}, "
                  f"cold first call {cold:.2f} s, warmed call {warm * 1000:.2f} ms "
                  f"({len(rows)} rows)")
            compare(f"generic tree_distance/3 {len(parents)} nodes", got, want)
            compare("generic tree_distance/3 GPU vs simulator", got[:100],
                    op.rp.run_cpu(rows[:100]))
            mine = [T.as_definition(g) for g in got]
            for lowering in ("builder", "ancestry", "bsearch"):
                named = TreeDistanceOp(parents, max_depth=k, lowering=lowering)
                dist, bad, status = named(x)
                theirs = [f"bad({int(b)})" if int(b) else f"dist({int(d)})"
                          for d, b in zip(dist.cpu().tolist(), bad.cpu().tolist())]
                diffs = [(r, a, b) for r, a, b in zip(rows, mine, theirs) if a != b]
                assert not diffs, (lowering, len(diffs), diffs[:3])
            state.setdefault("td_op", (op, rows))

    @check("slice 4: no host synchronisation inside a warmed aggregate call "
           "(non-default stream)")
    def _19():
        s = torch.cuda.Stream()
        for key in ("agg_op", "td_op"):
            op, rows = state[key]
            x = torch.tensor(rows, dtype=torch.int64, device=dev)
            with torch.cuda.stream(s):
                op(x)
            s.synchronize()
            torch.cuda.set_sync_debug_mode("error")
            try:
                with torch.cuda.stream(s):
                    outs, bad, status = op(x)
            finally:
                torch.cuda.set_sync_debug_mode("default")
            s.synchronize()
            assert outs.is_cuda and bad.is_cuda and status.is_cuda
            want = op.rp.run_cpu(rows[:100])
            got = [{"status": R.STATUS_NAMES[int(st)], "outputs": o, "bad": int(b)}
                   for o, b, st in zip(outs[:100].cpu().tolist(), bad[:100].cpu().tolist(),
                                       status[:100].cpu().tolist())]
            compare(f"{key} non-default stream", got, want)
    def in_kernel_export(facts, text, body):
        return R.lower([], "walk_distance/3", facts, program_text=text,
                       options={"in_kernel": True, "trips": True, **body})

    IN_KERNEL_BODIES = (("L = 33", {"passes": 2}), ("max_ops 2000", {"max_ops": 2000}),
                        ("max_ops 1000", {"max_ops": 1000}))

    def ik_results(op, r):
        trips = op.last_trips.cpu().tolist()
        return [dict(g, trips=t) for g, t in zip(loop_results(r), trips)]

    def ik_cpu(rp, rows):
        out = []
        for g in rp.run_cpu(rows):
            g = dict(g)
            g["trips"] = g.pop("passes", None)
            g.setdefault("resumable", False)
            out.append(g)
        return out

    @check("in-kernel loop: no sync, simulator, SWI and dot's fixture (note §11)")
    def _17():
        tree = T.random_tree(255, 7)
        facts = T.tree_facts(tree)
        text = T.walk_text(64)
        rng = random.Random(13)
        rows = [[rng.randint(1, 255), rng.randint(1, 255)] for _ in range(2000)]
        rows += [[0, 3], [256, 2]]
        sample = rows[:298] + rows[-2:]
        want = R.oracle([], "walk_distance/3", facts, sample, program_text=text)
        x = torch.tensor(rows, dtype=torch.int64, device=dev)
        for name, body in IN_KERNEL_BODIES:
            op = R.RowPredicateOp(in_kernel_export(facts, text, body))
            op.run(x)                                   # first use may sync
            torch.cuda.synchronize()
            torch.cuda.set_sync_debug_mode("error")
            try:
                r = op.run(x)
            finally:
                torch.cuda.set_sync_debug_mode("default")
            assert r["outputs"].is_cuda and r["status"].is_cuda
            assert not bool(r["resumable"].any()), f"{name}: a row is resumable"
            got = ik_results(op, r)
            cpu = ik_cpu(op.rp, rows[:150] + rows[-2:])
            sub = got[:150] + got[-2:]
            # Rows the input check decides have no trips on the simulator.
            diffs = [(i, g, c) for i, (g, c) in enumerate(zip(sub, cpu))
                     if dict(g, trips=None) != dict(c, trips=None)
                     or (c["trips"] is not None and g["trips"] != c["trips"])]
            assert not diffs, (name, diffs[:3])
            compare(f"in-kernel {name}", [g for g in got[:298] + got[-2:]], want)
            print(f"  {name}: {len(op.rp.case['ops'])} ops, max_trips "
                  f"{op.rp.in_kernel['max_trips']}, most trips {max(g['trips'] for g in got)}")
        parents, left, right = T.two_leaves(64)
        op = R.RowPredicateOp(in_kernel_export(T.tree_facts(parents), text, {"passes": 2}))
        r = op.run(torch.tensor([[left, right]], dtype=torch.int64, device=dev))
        assert r["outputs"].cpu().tolist() == [[128]], r["outputs"]
        assert op.last_trips.cpu().tolist() == [4], op.last_trips
        # [dot] on 8a9ab81: the branch path on the device, warmed, on a
        # non-default stream with queued work: with the cap at 3, a row that
        # finishes on the cap, one still pending there, and a bad ID.
        export = in_kernel_export(T.tree_facts(parents), text, {"passes": 2})
        export["loop"]["in_kernel"]["max_trips"] = 3
        op = R.RowPredicateOp(export)
        rows = [[left, 1], [left, right], [0, 1], [2, 1]] * 64
        x = torch.tensor(rows, dtype=torch.int64, device=dev)
        op.run(x)
        torch.cuda.synchronize()
        s = torch.cuda.Stream(device=dev)
        with torch.cuda.stream(s):
            junk = torch.randn((2048, 2048), device=dev)
            for _ in range(4):
                junk = junk @ junk
                junk = junk / junk.norm()
            r = op.run(x)
        s.synchronize()
        got = ik_results(op, r)
        cpu = ik_cpu(op.rp, rows[:4])
        assert [dict(g, trips=None) for g in got[:4]] == [dict(c, trips=None) for c in cpu], \
            (got[:4], cpu)
        assert [g["trips"] for g in got[:2]] == [3, 3], got[:2]
        assert [(g["status"], g["outputs"], g["bad"]) for g in got[:4]] == [
            ("ok", [64], 0), ("incomplete", [0], 0), ("ok", [0], 1), ("ok", [1], 0)], got[:4]
        assert got == got[:4] * 64, "rows differ across the batch"

    @check("in-kernel loop: cold compiles, warmed times and trips ([dot] on #4551)")
    def _18():
        import os
        import subprocess

        env = dict(os.environ, CUDA_CACHE_DISABLE="1")
        done = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--cold-in-kernel"],
                              env=env, capture_output=True, text=True, timeout=1800)
        if done.returncode != 0:
            raise AssertionError(f"cold compile child failed: {done.stderr[-2000:]}")
        for line in done.stdout.splitlines():
            print("  " + line)

        tree = T.random_tree(255, 7)
        facts = T.tree_facts(tree)
        text = T.walk_text(64)
        rng = random.Random(5)
        rows = [[rng.randint(1, 255), rng.randint(1, 255)] for _ in range(20000)]
        x = torch.tensor(rows, dtype=torch.int64, device=dev)
        modes = [("single pass", R.RowPredicateOp(
            R.lower([], "walk_distance/3", facts, program_text=text), jit_opt_level=1), "call")]
        caps = {}
        for name, body in IN_KERNEL_BODIES:
            ik = R.RowPredicateOp(in_kernel_export(facts, text, body))
            host_body = dict(body, in_kernel=False) if "max_ops" in body else body
            host = R.RowPredicateOp(R.lower([], "walk_distance/3", facts, program_text=text,
                                            options=host_body))
            caps[id(host)] = ik.rp.in_kernel["max_trips"]   # max_passes_needed
            modes.append((f"checked {name}", host, "checked"))
            modes.append((f"in-kernel {name}", ik, "run"))

        def call(op, how):
            if how == "checked":
                return op.checked(x, max_passes=caps[id(op)])
            return op.run(x)

        ref = None
        for name, op, how in modes:                 # warm, and check outputs untimed
            r = call(op, how)
            torch.cuda.synchronize()
            key = (r["outputs"].cpu(), r["bad"].cpu(), r["status"].cpu())
            if ref is None:
                ref = key
            else:
                assert all(torch.equal(a, b) for a, b in zip(key, ref)), f"{name} differs"
        times = {name: [] for name, _op, _how in modes}
        rounds = 7
        for k in range(rounds):
            order = modes[k % len(modes):] + modes[:k % len(modes)]
            for name, op, how in order:
                torch.cuda.synchronize()
                t0 = torch.cuda.Event(enable_timing=True)
                t1 = torch.cuda.Event(enable_timing=True)
                t0.record()
                call(op, how)
                t1.record()
                t1.synchronize()
                times[name].append(t0.elapsed_time(t1))
        print("  warmed, 20000 rows, median of %d rotated rounds (CUDA events): " % rounds
              + "; ".join(f"{n} {sorted(ts)[len(ts) // 2]:.2f} ms" for n, ts in times.items()))
        for name, op, how in modes:
            if how != "run":
                continue
            op.run(x)
            trips = op.last_trips.cpu()
            warps = trips[: (len(trips) // 32) * 32].view(-1, 32).to(torch.float32)
            wmax, wmean = warps.max(dim=1).values, warps.mean(dim=1)
            print(f"  {name}: trips per row mean {float(trips.float().mean()):.2f}, "
                  f"max {int(trips.max())}; per warp max/mean {float((wmax / wmean).mean()):.2f}, "
                  f"warp max mean {float(wmax.mean()):.2f}")

    # ---------------------------------------------------------------
    # Slice 4 follow-up: findall/3 lists (note §10.4), aggregates inside a
    # looped site (note §10.5)
    @check("slice 4 follow-up: findall/3 lists match SWI and the simulator")
    def _22():
        kinds = set()
        for pred, rows in T.FINDALL_CASES.items():
            export = R.lower([], pred, T.AGG_FACTS, program_text=T.FINDALL)
            want = R.oracle([], pred, T.AGG_FACTS, rows, program_text=T.FINDALL)
            op = R.RowPredicateOp(export)
            got = gpu_results(op, rows, dev)
            for g in got:                      # kernel columns -> head values
                g["outputs"] = op.rp.head_values(g["outputs"])
            compare(pred, got, want)
            compare(f"{pred} GPU vs simulator", got, op.rp.run_cpu(rows))
            kinds |= {(g["status"], g["bad"] > 0) for g in got}
        assert {("ok", False), ("ok", True), ("incomplete", False),
                ("check_failed", False)} <= kinds, kinds

    @check("slice 4 follow-up: an aggregate inside a looped site, fixed and checked passes")
    def _23():
        rows = T.LoopAggregateTest.ROWS * 20
        want = R.oracle([], "liked_walk/2", T.LOOP_AGG_FACTS, rows, program_text=T.LOOP_AGG)
        for opts in ({"levels_per_pass": 1}, {"passes": 2}):
            export = R.lower([], "liked_walk/2", T.LOOP_AGG_FACTS, program_text=T.LOOP_AGG,
                             options=opts)
            assert export["loop"]["sites"][0]["resumed"], opts
            op = R.RowPredicateOp(export)
            x = torch.tensor(rows, dtype=torch.int64, device=dev)
            r = op.checked(x, max_passes=10)
            got = [{"status": R.STATUS_NAMES[int(st)], "outputs": o, "bad": int(b)}
                   for o, b, st in zip(r["outputs"].cpu().tolist(), r["bad"].cpu().tolist(),
                                       r["status"].cpu().tolist())]
            compare(f"liked_walk/2 {opts}", got, want)
            compare(f"liked_walk/2 {opts} GPU vs simulator", got, op.rp.run_cpu(rows, passes=10))
        # [dot] on f6bef91: the same site looped inside one launch (note §11),
        # a warmed call with no host sync, against SWI and the simulator.
        for opts in ({"levels_per_pass": 1, "in_kernel": True}, {"passes": 2, "in_kernel": True}):
            export = R.lower([], "liked_walk/2", T.LOOP_AGG_FACTS, program_text=T.LOOP_AGG,
                             options=opts)
            assert export["loop"]["sites"][0]["resumed"], opts
            op = R.RowPredicateOp(export)
            x = torch.tensor(rows, dtype=torch.int64, device=dev)
            op(x)                                       # first use may sync
            torch.cuda.synchronize()
            torch.cuda.set_sync_debug_mode("error")
            try:
                outs, bad, status = op(x)
            finally:
                torch.cuda.set_sync_debug_mode("default")
            assert outs.is_cuda and bad.is_cuda and status.is_cuda
            got = [{"status": R.STATUS_NAMES[int(st)], "outputs": o, "bad": int(b)}
                   for o, b, st in zip(outs.cpu().tolist(), bad.cpu().tolist(),
                                       status.cpu().tolist())]
            compare(f"liked_walk/2 {opts}", got, want)
            compare(f"liked_walk/2 {opts} GPU vs simulator", got, op.rp.run_cpu(rows))

    @check("note 10.5: a count as the addend after the recursive call")
    def _24():
        # Row 12 too ([dot] on 0b83800): fan_error/2's count error before
        # its failing guard.
        rows = (T.CountAddendTest.ROWS + [[12]]) * 20
        text, facts = T.COUNT_ADDEND, T.COUNT_ADDEND_FACTS
        for pred in ("fan_addend/2", "fan_twice/2", "fan_fit/2", "fan_mixed/2",
                     "fan_error/2"):
            want = R.oracle([], pred, facts, rows, program_text=text)
            for opts in ({"levels_per_pass": 1}, {"passes": 2}):
                export = R.lower([], pred, facts, program_text=text, options=opts)
                assert export["loop"]["sites"][0]["resumed"], (pred, opts)
                op = R.RowPredicateOp(export)
                x = torch.tensor(rows, dtype=torch.int64, device=dev)
                r = op.checked(x, max_passes=10)
                got = [{"status": R.STATUS_NAMES[int(st)], "outputs": o, "bad": int(b)}
                       for o, b, st in zip(r["outputs"].cpu().tolist(), r["bad"].cpu().tolist(),
                                           r["status"].cpu().tolist())]
                compare(f"{pred} {opts}", got, want)
                compare(f"{pred} {opts} GPU vs simulator", got, op.rp.run_cpu(rows, passes=10))
            for opts in ({"levels_per_pass": 1, "in_kernel": True},
                         {"passes": 2, "in_kernel": True}):
                export = R.lower([], pred, facts, program_text=text, options=opts)
                assert export["loop"]["sites"][0]["resumed"], (pred, opts)
                op = R.RowPredicateOp(export)
                x = torch.tensor(rows, dtype=torch.int64, device=dev)
                outs, bad, status = op(x)
                got = [{"status": R.STATUS_NAMES[int(st)], "outputs": o, "bad": int(b)}
                       for o, b, st in zip(outs.cpu().tolist(), bad.cpu().tolist(),
                                           status.cpu().tolist())]
                compare(f"{pred} {opts}", got, want)
                compare(f"{pred} {opts} GPU vs simulator", got, op.rp.run_cpu(rows))
        # The actual overflow: unrolled (the total is not bounded), each
        # evaluated sum checked as SWI evaluates it.
        pred = "fan_overflow/2"
        want = R.oracle([], pred, facts, rows, program_text=text)
        export = R.lower([], pred, facts, program_text=text, options={"passes": 2})
        assert not export["loop"]["sites"][0]["resumed"]
        op = R.RowPredicateOp(export)
        x = torch.tensor(rows, dtype=torch.int64, device=dev)
        r = op.checked(x, max_passes=10)
        got = [{"status": R.STATUS_NAMES[int(st)], "outputs": o, "bad": int(b)}
               for o, b, st in zip(r["outputs"].cpu().tolist(), r["bad"].cpu().tolist(),
                                   r["status"].cpu().tolist())]
        compare(pred, got, want)
        assert "check_failed" in {g["status"] for g in got}

    @check("note 10.5 / 5A: sum, max and min as the addend after the recursive call")
    def _25():
        rows = T.SumAddendTest.ROWS * 20
        text, facts = T.SUM_ADDEND, T.SUM_ADDEND_FACTS

        def statuses(r):
            return [{"status": R.STATUS_NAMES[int(st)], "outputs": o, "bad": int(b)}
                    for o, b, st in zip(r[0].cpu().tolist(), r[1].cpu().tolist(),
                                        r[2].cpu().tolist())]

        for pred in ("fan_wsum/2", "fan_ssum/2", "fan_ssub/2", "fan_nsum_top/2",
                     "fan_nsum_fit/2", "fan_max/2", "fan_min/2", "fan_cancel/2",
                     "fan_sum_error/2"):
            want = R.oracle([], pred, facts, rows, program_text=text)
            for opts in ({"levels_per_pass": 1}, {"passes": 2}):
                export = R.lower([], pred, facts, program_text=text, options=opts)
                assert export["loop"]["sites"][0]["resumed"], (pred, opts)
                op = R.RowPredicateOp(export)
                x = torch.tensor(rows, dtype=torch.int64, device=dev)
                r = op.checked(x, max_passes=10)
                got = statuses((r["outputs"], r["bad"], r["status"]))
                compare(f"{pred} {opts}", got, want)
                compare(f"{pred} {opts} GPU vs simulator", got, op.rp.run_cpu(rows, passes=10))
            for opts in ({"levels_per_pass": 1, "in_kernel": True},
                         {"passes": 2, "in_kernel": True}):
                export = R.lower([], pred, facts, program_text=text, options=opts)
                assert export["loop"]["sites"][0]["resumed"], (pred, opts)
                op = R.RowPredicateOp(export)
                x = torch.tensor(rows, dtype=torch.int64, device=dev)
                got = statuses(op(x))
                compare(f"{pred} {opts}", got, want)
                compare(f"{pred} {opts} GPU vs simulator", got, op.rp.run_cpu(rows))
        # [dot]: unrolled, each evaluated sum checked as SWI evaluates it:
        # net 0 a level but D0 + C leaves 2^24 first; an actual overflow of a
        # sum addend; a running aggregate sum past 2^24 before a negative.
        for pred in ("fan_cc_top/2", "fan_sum_overflow/2", "fan_sum_back/2"):
            want = R.oracle([], pred, facts, rows, program_text=text)
            export = R.lower([], pred, facts, program_text=text, options={"passes": 2})
            assert not export["loop"]["sites"][0]["resumed"], pred
            op = R.RowPredicateOp(export)
            x = torch.tensor(rows, dtype=torch.int64, device=dev)
            r = op.checked(x, max_passes=10)
            got = statuses((r["outputs"], r["bad"], r["status"]))
            compare(pred, got, want)
            assert "check_failed" in {g["status"] for g in got}, pred

    def launch(op, kins):
        # The own kernel alone, into buffers that start as NaN:
        # [(columns, status, viol, bad)] per row, all read back.
        rp = op.rp
        kin = torch.tensor(kins, dtype=torch.float32, device=dev)
        n = len(kins)
        out = torch.full((n, len(rp.kernel_outputs)), float("nan"), device=dev)
        status = torch.full((n,), -1, dtype=torch.int32, device=dev)
        viol = torch.empty((n,), dtype=torch.int32, device=dev)
        badv = torch.empty((n,), dtype=torch.float64, device=dev)
        d = kin.device
        op._kernel(d).launch(kin, out, status, viol, badv, op._tables_on(d), n,
                             torch.cuda.current_stream(d).cuda_stream)
        torch.cuda.synchronize()
        return list(zip(out.cpu().tolist(), status.cpu().tolist(),
                        [v & 0xFFFFFFFF for v in viol.cpu().tolist()], badv.cpu().tolist()))

    def raw_check(label, op, rows):
        # Every launch the rows need, resumed passes included: every
        # column, status and first error equal to the simulator's.
        rp = op.rp
        steps = [s for r in rows if not rp.input_bad(r) for s in T.raw_steps(rp, r)]
        got = launch(op, [k for k, _r in steps])
        elems = T.list_elem_columns(rp)
        for (kin, want), g in zip(steps, got):
            assert g == tuple(want), (label, kin, g, want)
            if g[1] != R.ROW_OK:
                assert not any(g[0][i] for i in elems), (label, kin, g)
        return steps, got

    @check("stable list packing: stores against SWI, the select form and raw columns")
    def _26():
        kinds, poisoned = set(), 0
        cases = [(p, T.PACK_FACTS, T.PACK, r) for p, r in T.PACK_CASES.items()]
        cases += [(p, T.AGG_FACTS, T.FINDALL, r) for p, r in T.FINDALL_CASES.items()]
        for pred, facts, text, rows in cases:
            want = R.oracle([], pred, facts, rows, program_text=text)
            for pack, reads in itertools.product(("store", "select"), ("guarded", "all")):
                export = R.lower([], pred, facts, program_text=text,
                                 options={"list_pack": pack, "list_reads": reads})
                op = R.RowPredicateOp(export)
                got = gpu_results(op, rows, dev)
                for g in got:
                    g["outputs"] = op.rp.head_values(g["outputs"])
                compare(f"{pred} {pack} {reads}", got, want)
                kinds |= {(g["status"], g["bad"] > 0) for g in got}
                if op.rp.prog.lists:
                    _s, clean = raw_check(f"{pred} {reads}", op, rows)
                    if T.guarded_loads(op.rp):
                        # Guarded reads: a NaN in every cell of a slot with
                        # no fact changes no column, status or first error.
                        op = R.RowPredicateOp(export)
                        op.rp.host_tables, n = T.poison(op.rp, export, False)
                        poisoned += n
                        _s, got = raw_check(f"{pred} poisoned", op, rows)
                        assert got == clean, (pred, got, clean)
        assert {("ok", False), ("ok", True), ("fail", False), ("incomplete", False),
                ("check_failed", False)} <= kinds, kinds
        assert poisoned > 0
        # [dot]: only the value past the width is bad, a finite one off the
        # f32 grid. It is read, and its error wins over the width.
        for pack, reads in itertools.product(("store", "select"), ("guarded", "all")):
            export = R.lower([], "narrow/2", T.NARROW_FACTS, program_text=T.PACK_NARROW,
                             options={"list_pack": pack, "list_reads": reads})
            for late, status, bad in ((False, R.ROW_INCOMPLETE, None),
                                      (True, R.ROW_CHECK_FAILED, T.LATE)):
                op = R.RowPredicateOp(export, paranoid=True)
                if late:
                    op.rp.host_tables = T.poison_late(op.rp, export)
                _s, got = raw_check(f"narrow/2 {pack} {reads} late={late}", op, [[4], [2]])
                assert got[0][1] == status and bad in (None, got[0][3]), (pack, reads, got[0])
                assert got[1][1] == R.ROW_OK, got[1]
                outs, _bad, st = op(torch.tensor([[4]], dtype=torch.int64, device=dev))
                assert st.tolist() == [status] and not outs.any(), (pack, reads, outs, st)
        op = R.RowPredicateOp(T.lower_unchecked("over/3", "over(+, +, -)", "store"))
        _s, got = raw_check("over/3", op, [[t, x] for t in (0, 1) for x in range(1, 6)])
        assert got[0][:2] == ([1, 0, 0, 0, 0, 0], R.ROW_OK), got[0]
        assert got[5][:2] == ([3, 7, 8, 9, 0, 0], R.ROW_OK), got[5]
        # The op alone, written by hand: positions -1, 0, M - 1, M and an
        # inactive store. The length is 3 whatever was stored, so a column
        # with no store must still hold the buffer's NaN.
        from wam_circuit_py.ptx_tree_distance import _CudaRowKernel
        cols = ["n", "e1", "e2", "e3"]
        store = {"op": "list_store", "list": "l", "at": "at", "value": "v", "when": "w"}
        prog = T.C.lower_circuit(T.store_case([T.ListStoreTest.L], [store, T.ListStoreTest.COUNT]))
        ker = _CudaRowKernel(T.C.emit_row_ptx(prog, inputs=["at", "v", "w"], outputs=cols, init={},
                                              kernel_name="hand"), dev, kernel_name="hand")
        kins = [[at, 7, w] for at in (-M, -1, 0, 1, 2, 3, M) for w in (0, 1)]
        kin = torch.tensor(kins, dtype=torch.float32, device=dev)
        out = torch.full((len(kins), 4), float("nan"), device=dev)
        st = torch.full((len(kins),), -1, dtype=torch.int32, device=dev)
        ker.launch(kin, out, st, torch.empty_like(st),
                   torch.empty((len(kins),), dtype=torch.float64, device=dev),
                   torch.zeros(1, device=dev), len(kins),
                   torch.cuda.current_stream(kin.device).cuda_stream)
        torch.cuda.synchronize()
        for (at, v, w), g in zip(kins, out.cpu().tolist()):
            hit = [3] + [v if w and at == j else None for j in range(3)]
            assert [None if x != x else x for x in g] == hit, (at, w, g)
        # A late error keeps its first violation's value, with no list left.
        op = R.RowPredicateOp(R.lower([], "three/3", T.PACK_FACTS, program_text=T.PACK))
        _s, got = raw_check("three/3", op, [[2, 4]])
        assert got[0][1] == R.ROW_CHECK_FAILED and got[0][3] == 18000000.0, got[0]
        assert got[0][0][1:5] == [0, 0, 0, 0], got[0]
        # Beside a resumed recursion: the raw columns of every host pass, the
        # carried state fed back, and of the in-kernel loop's one launch.
        for pred in ("list_depth/3", "depth_list/3"):
            rows = T.PACK_CASES[pred]
            want = R.oracle([], pred, T.PACK_FACTS, rows, program_text=T.PACK)
            for opts in ({"passes": 5}, {"passes": 2, "in_kernel": True},
                         {"passes": 5, "in_kernel": True, "trips": True}):
                op = R.RowPredicateOp(R.lower([], pred, T.PACK_FACTS,
                                              program_text=T.PACK, options=opts))
                steps, got = raw_check(f"{pred} {opts}", op, rows)
                if "in_kernel" not in opts:
                    assert len(steps) > len([r for r in rows if not op.rp.input_bad(r)]), opts
                if opts.get("trips"):
                    assert max(g[0][-1] for g in got) > 1, got       # some row went round
                # The checked wrapper's default cap (3) is below 5 fixed passes.
                cap = {} if "in_kernel" in opts else {"max_passes": opts["passes"]}
                r = op.checked(torch.tensor(rows, dtype=torch.int64, device=dev), **cap)
                res = [{"status": R.STATUS_NAMES[int(st)], "outputs": op.rp.head_values(o),
                        "bad": int(b)}
                       for o, b, st in zip(r["outputs"].cpu().tolist(), r["bad"].cpu().tolist(),
                                           r["status"].cpu().tolist())]
                compare(f"{pred} {opts}", res, want)

    @check("lists read in the row: length, nth0, nth1 (note §10.8)")
    def _27():
        # Every predicate of the CPU suite against SWI, and every launch's raw
        # columns (into NaN buffers), status and first error against the
        # simulator's, with each packing and read option.
        kinds = set()
        four = [{"list_pack": p, "list_reads": r}
                for p, r in itertools.product(("store", "select"), ("guarded", "all"))]
        for pred, rows in T.LIST_READ_CASES.items():
            want = R.oracle([], pred, T.AGG_FACTS, rows, program_text=T.LIST_READS)
            for opts in four:
                op = R.RowPredicateOp(R.lower([], pred, T.AGG_FACTS,
                                              program_text=T.LIST_READS, options=opts))
                got = gpu_results(op, rows, dev)
                for g in got:
                    g["outputs"] = op.rp.head_values(g["outputs"])
                compare(f"{pred} {opts}", got, want)
                # (An index past 2^24 is decided before the kernel, which
                # would see it rounded to f32.)
                raw_check(f"{pred} {opts}", op, [r for r in rows if all(map(R.exact_input, r))])
                kinds |= {(g["status"], g["bad"] > 0) for g in got}
        assert {("ok", False), ("ok", True), ("fail", False), ("incomplete", False),
                ("check_failed", False)} <= kinds, kinds
        # An element as the next key of a resumed recursion: the raw columns
        # of every host pass, the deciding one included, and of the loop.
        rows = T.LIST_READ_CASES["steps/2"]
        want = R.oracle([], "steps/2", T.AGG_FACTS, rows, program_text=T.LIST_READS)
        for opts in ({"passes": 2}, {"passes": 5}, {"passes": 2, "in_kernel": True},
                     {"passes": 5, "in_kernel": True}):
            op = R.RowPredicateOp(R.lower([], "steps/2", T.AGG_FACTS,
                                          program_text=T.LIST_READS, options=opts))
            compare(f"steps/2 {opts}", gpu_results(op, rows, dev), want)
            steps, _got = raw_check(f"steps/2 {opts}", op, rows)
            if "in_kernel" not in opts:
                assert len(steps) > len([r for r in rows if not op.rp.input_bad(r)]), opts
        # A first item that is a real 0 (X = 2), and an error in the last
        # answer alone (X = 4), which no read of the first may hide ([dot]).
        for pred, opts in itertools.product(("wit_ends/3", "wit_out/3"), four):
            export = R.lower([], pred, T.NARROW_FACTS, program_text=T.WIT_READS, options=opts)
            for late in (False, True):
                op = R.RowPredicateOp(export, paranoid=True)
                if late:
                    op.rp.host_tables = T.poison_late(op.rp, export)
                _s, got = raw_check(f"{pred} {opts} late={late}", op, [[4], [2]])
                first = op.rp.kernel_outputs.index("out_3" if pred == "wit_out/3" else "out_2")
                assert got[1][:2] == (got[1][0], R.ROW_OK) and got[1][0][first] == 0, got[1]
                if late:
                    assert got[0][1] == R.ROW_CHECK_FAILED and got[0][3] == T.LATE, got[0]
                else:
                    assert got[0][1] == R.ROW_OK and got[0][0][first] == 3, got[0]

    @check("lists of pairs and folds over them (note §10.9)")
    def _28():
        kinds = set()
        four = [{"list_pack": p, "list_reads": r}
                for p, r in itertools.product(("store", "select"), ("guarded", "all"))]
        for pred, rows in T.PAIR_CASES.items():
            want = R.oracle([], pred, T.PAIR_FACTS, rows, program_text=T.PAIRS)
            for opts in four:
                op = R.RowPredicateOp(T.pair_lower(pred, opts))
                got = gpu_results(op, rows, dev)
                for g in got:
                    g["outputs"] = op.rp.head_values(g["outputs"])
                compare(f"{pred} {opts}", got, want)
                raw_check(f"{pred} {opts}", op, [r for r in rows if all(map(R.exact_input, r))])
                kinds |= {(g["status"], g["bad"] > 0) for g in got}
        assert {("ok", False), ("ok", True), ("fail", False), ("incomplete", False),
                ("check_failed", False)} <= kinds, kinds
        # The nearest pair's ID as the next key of a resumed recursion.
        rows = T.PAIR_CASES["chase/2"]
        want = R.oracle([], "chase/2", T.PAIR_FACTS, rows, program_text=T.PAIRS)
        for opts in ({"passes": 2}, {"passes": 5}, {"passes": 2, "in_kernel": True},
                     {"passes": 5, "in_kernel": True}):
            op = R.RowPredicateOp(T.pair_lower("chase/2", opts))
            compare(f"chase/2 {opts}", gpu_results(op, rows, dev), want)
            steps, _got = raw_check(f"chase/2 {opts}", op, rows)
            if "in_kernel" not in opts:
                assert len(steps) > len([r for r in rows if not op.rp.input_bad(r)]), opts
        # Either field of the last pair alone off the grid, past the width:
        # its error wins, and neither column block keeps a value.
        for opts, col in itertools.product(four, ("c2", "c3")):
            export = R.lower([], "late_field/4", T.LATE_FIELD_FACTS, program_text=T.LATE_FIELD,
                             options=opts)
            op = R.RowPredicateOp(export, paranoid=True)
            _s, got = raw_check(f"late_field/4 {opts}", op, [[4], [2]])
            assert [g[1] for g in got] == [R.ROW_INCOMPLETE, R.ROW_OK], got
            op = R.RowPredicateOp(export, paranoid=True)
            op.rp.host_tables = T.late_field(op.rp, col)
            _s, got = raw_check(f"late_field/4 {opts} {col}", op, [[4], [2]])
            assert got[0][1] == R.ROW_CHECK_FAILED and got[0][3] == T.LATE, got[0]
            assert got[1][1] == R.ROW_OK and got[1][0][0] == 1, got[1]
        # Width 0, integers and pairs ([dot] on #4623): only a length. X = 4
        # has no answers; any answer is incomplete, and an answer's error wins
        # over that, also where only a later one has it (X = 2).
        rows = [[x] for x in range(1, 7)]
        for pred, opts in itertools.product(T.WIDTH_ZERO, four):
            op = R.RowPredicateOp(T.pair_lower(pred, opts))
            want = R.oracle([], pred, T.PAIR_FACTS, rows, program_text=T.PAIRS)
            got = gpu_results(op, rows, dev)
            for g in got:
                g["outputs"] = op.rp.head_values(g["outputs"])
            compare(f"{pred} {opts}", got, want)
            _s, raw = raw_check(f"{pred} {opts}", op, rows)
            assert raw[3][1] == R.ROW_OK and raw[3][0][0] == 0, raw[3]
            two = R.ROW_INCOMPLETE if pred == "no_pairs/2" else R.ROW_CHECK_FAILED
            assert [raw[2][1], raw[1][1]] == [R.ROW_INCOMPLETE, two], raw

    @check("a list's items, tried in turn (note §10.10)")
    def _29():
        kinds = set()
        both = [{}, {"list_pack": "select", "list_reads": "all"}]
        for pred, rows in {**T.ITEM_CASES, **T.FIND_CASES}.items():
            want = R.oracle([], pred, T.PAIR_FACTS, rows, program_text=T.ITEMS)
            for opts in both:
                op = R.RowPredicateOp(T.item_lower(pred, opts))
                got = gpu_results(op, rows, dev)
                for g in got:
                    g["outputs"] = op.rp.head_values(g["outputs"])
                compare(f"{pred} {opts}", got, want)
                raw_check(f"{pred} {opts}", op, [r for r in rows if all(map(R.exact_input, r))])
                kinds |= {(g["status"], g["bad"] > 0) for g in got}
        assert {("ok", False), ("ok", True), ("fail", False), ("incomplete", False),
                ("check_failed", False)} <= kinds, kinds
        # At every level of a resumed recursion: all that fit, and the first.
        for pred, opts in itertools.product(("low_path/2", "climb_first/2"), (
                {"passes": 2}, {"passes": 5}, {"passes": 2, "in_kernel": True},
                {"passes": 5, "in_kernel": True})):
            rows = {**T.ITEM_CASES, **T.FIND_CASES}[pred]
            want = R.oracle([], pred, T.PAIR_FACTS, rows, program_text=T.ITEMS)
            op = R.RowPredicateOp(T.item_lower(pred, opts))
            compare(f"{pred} {opts}", gpu_results(op, rows, dev), want)
            raw_check(f"{pred} {opts}", op, rows)
        # The list's last item alone off the grid: no item before it, and no
        # first match, hides that.
        for pred, (opts, col) in itertools.product(("late_item_sum/2", "late_item_chk/2"),
                                                   itertools.product(both, ("c2", "c3"))):
            export = R.lower([], pred, T.LATE_FIELD_FACTS, program_text=T.LATE_ITEMS, options=opts)
            op = R.RowPredicateOp(export, paranoid=True)
            _s, got = raw_check(f"{pred} {opts}", op, [[4], [2]])
            assert [g[1] for g in got] == [R.ROW_OK, R.ROW_OK], got
            op = R.RowPredicateOp(export, paranoid=True)
            op.rp.host_tables = T.late_field(op.rp, col)
            _s, got = raw_check(f"{pred} {opts} {col}", op, [[4], [2]])
            assert [g[1] for g in got] == [R.ROW_CHECK_FAILED, R.ROW_OK], got

    @check("the first fact or clause that fits (note §10.11)")
    def _30():
        kinds = set()
        loops = [{"passes": 2}, {"passes": 5}, {"passes": 2, "in_kernel": True}, {"passes": 5, "in_kernel": True}]
        for pred, rows in T.SEARCH_CASES.items():
            want = R.oracle([], pred, T.PAIR_FACTS, rows, program_text=T.SEARCHES)
            for opts in [{}] + (loops if pred == "climb_far/2" else []):
                op = R.RowPredicateOp(T.search_lower(pred, opts))
                got = gpu_results(op, rows, dev)
                compare(f"{pred} {opts}", got, want)
                raw_check(f"{pred} {opts}", op, rows)
                kinds |= {(g["status"], g["bad"] > 0) for g in got}
        assert {("ok", False), ("ok", True), ("fail", False), ("incomplete", False),
                ("check_failed", False)} <= kinds, kinds

    @check("lists passed between predicates (note §10.12)")
    def _31():
        kinds = set()
        both = [{}, {"list_pack": "select", "list_reads": "all"}]
        loops = [{"passes": 2}, {"passes": 5}, {"passes": 2, "in_kernel": True}, {"passes": 5, "in_kernel": True}]
        for pred, rows in T.HELPER_CASES.items():
            want = R.oracle([], pred, T.PAIR_FACTS, rows, program_text=T.HELPERS)
            for opts in both + (loops if pred == "downhill/2" else []):
                op = R.RowPredicateOp(T.helper_lower(pred, opts))
                got = gpu_results(op, rows, dev)
                for g in got:
                    g["outputs"] = op.rp.head_values(g["outputs"])
                compare(f"{pred} {opts}", got, want)
                raw_check(f"{pred} {opts}", op, rows)
                kinds |= {(g["status"], g["bad"] > 0) for g in got}
        assert {("ok", False), ("ok", True), ("fail", False), ("incomplete", False),
                ("check_failed", False)} <= kinds, kinds
        # The last pair alone off the grid: neither the list's width nor a
        # reader that fails hides that.
        for pred, status in (("late_help_out/3", R.ROW_INCOMPLETE), ("late_help_none/2", R.ROW_FAIL)):
            for opts, col in itertools.product(both, ("c2", "c3")):
                export = R.lower([], pred, T.LATE_FIELD_FACTS, program_text=T.LATE_HELPERS, options=opts)
                op = R.RowPredicateOp(export, paranoid=True)
                _s, got = raw_check(f"{pred} {opts}", op, [[4], [2]])
                assert [g[1] for g in got] == [status, R.ROW_FAIL], got
                op = R.RowPredicateOp(export, paranoid=True)
                op.rp.host_tables = T.late_field(op.rp, col)
                _s, got = raw_check(f"{pred} {opts} {col}", op, [[4], [2]])
                assert [g[1] for g in got] == [R.ROW_CHECK_FAILED, R.ROW_FAIL], got

    def chained(op, batches):
        # Host passes by hand ([dot] on #4653): each launch takes the state
        # that the device wrote in the one before, for the rows it left to be
        # resumed, and is held against the simulator's own chain. One set of
        # buffers for every launch, poisoned before each batch. Returns the
        # rows of each launch, by batch, and the sites each row suspended at.
        rp = op.rp
        n, ns, rows_max = len(rp.outputs), len(rp.state_out), max(map(len, batches))
        out = torch.empty((rows_max, len(rp.kernel_outputs)), device=dev)
        status = torch.empty((rows_max,), dtype=torch.int32, device=dev)
        viol = torch.empty((rows_max,), dtype=torch.int32, device=dev)
        badv = torch.empty((rows_max,), dtype=torch.float64, device=dev)
        phases = [n + rp.state_out.index(f"s{s}_phase_out") for s in (1, 2)]
        sizes, suspended = [], {}
        for rows in batches:
            for buf, junk in ((out, float("nan")), (status, -7), (viol, -7), (badv, float("nan"))):
                buf.fill_(junk)
            want = [T.raw_steps(rp, r, max_passes=12) for r in rows]
            live, x = list(range(len(rows))), torch.tensor(rows, dtype=torch.float32, device=dev)
            state = torch.zeros((len(rows), ns), device=dev)
            sizes.append([])
            for k in range(12):
                m = len(live)
                sizes[-1].append(m)
                kin = torch.cat([x, state], dim=1).contiguous()
                op._kernel(kin.device).launch(kin, out[:m], status[:m], viol[:m], badv[:m],
                                              op._tables_on(kin.device), m,
                                              torch.cuda.current_stream(kin.device).cuda_stream)
                torch.cuda.synchronize()
                got = list(zip(kin.cpu().tolist(), out[:m].cpu().tolist(), status[:m].cpu().tolist(),
                               [v & 0xFFFFFFFF for v in viol[:m].cpu().tolist()], badv[:m].cpu().tolist()))
                for i, (g_kin, *g) in zip(live, got):
                    w_kin, w = want[i][k]
                    assert g_kin == w_kin and tuple(g) == tuple(w), (rows[i], k, g_kin, w_kin, g, w)
                    suspended.setdefault(tuple(rows[i]), set()).update(
                        s for s, at in enumerate(phases, 1) if g[0][at] == 1)
                again = [j for j, (_k, o, st, *_r) in enumerate(got) if st == R.ROW_INCOMPLETE and o[-1] == 1]
                assert [live[j] for j in again] == [i for i in live if len(want[i]) > k + 1], (k, again)
                if not again:
                    break
                live, at = [live[j] for j in again], torch.tensor(again, device=dev)
                x, state = x[at], out[at, n:n + ns]             # copies, from the device's buffers
        return sizes, suspended

    @check("a list handed on by a recursion (note §10.13)")
    def _32():
        kinds = set()
        both = [{}, {"list_pack": "select", "list_reads": "all"}]
        loops = [{"passes": 2}, {"passes": 5}, {"passes": 2, "in_kernel": True}, {"passes": 5, "in_kernel": True}]
        for pred, rows in T.CARRIED_CASES.items():
            want = R.oracle([], pred, T.PAIR_FACTS, rows, program_text=T.CARRIED)
            for opts in both + (loops if pred == "between_sites/5" else []):
                export = T.carried_lower(pred, opts)
                op = R.RowPredicateOp(export)
                if opts in loops and "in_kernel" not in opts:
                    # Two sites that resume, one after the other.
                    r = op.checked(torch.tensor(rows, dtype=torch.int64, device=dev), max_passes=2 * opts["passes"])
                    got = [{"status": R.STATUS_NAMES[int(s)], "outputs": o, "bad": int(b)} for o, b, s in
                           zip(*(r[k].cpu().tolist() for k in ("outputs", "bad", "status")))]
                else:
                    got = gpu_results(op, rows, dev)
                for g in got:
                    g["outputs"] = op.rp.head_values(g["outputs"])
                compare(f"{pred} {opts}", got, want)
                _s, clean = raw_check(f"{pred} {opts}", op, rows)
                kinds |= {(g["status"], g["bad"] > 0) for g in got}
                if T.guarded_loads(op.rp):
                    op = R.RowPredicateOp(export)
                    op.rp.host_tables, n = T.poison(op.rp, export, False)
                    _s, got = raw_check(f"{pred} {opts} poisoned", op, rows)
                    assert n > 0 and got == clean, (pred, opts)
        for opts in loops[:2]:
            op = R.RowPredicateOp(T.carried_lower("between_sites/5", opts))
            rows = [r for r in T.CARRIED_CASES["between_sites/5"] if not op.rp.input_bad(r)]
            sizes, suspended = chained(op, [rows, rows[::-1][:20], [[1, 4], [2, 2], [4, 4]]])
            assert [s[0] for s in sizes] == [36, 20, 3], sizes
            assert all(len(s) >= 3 for s in sizes) and suspended[(1, 4)] == {1, 2}, (opts, sizes)
        assert {("ok", False), ("ok", True), ("fail", False), ("incomplete", False),
                ("check_failed", False)} <= kinds, kinds

    @check("lists written in the program (note §10.14)")
    def _33():
        kinds = set()
        loops = [{"passes": 2}, {"passes": 5, "in_kernel": True}]
        for pred, rows in T.WRITTEN_CASES.items():
            want = R.oracle([], pred, T.PAIR_FACTS, rows, program_text=T.WRITTEN)
            for opts in [{}, {"list_pack": "select", "list_reads": "all"}] + (loops if pred == "level_list/2" else []):
                export = T.written_lower(pred, opts)
                op = R.RowPredicateOp(export)
                got = gpu_results(op, rows, dev)
                if opts != loops[0]:             # two passes may leave a row to be resumed
                    for g in got:
                        g["outputs"] = op.rp.head_values(g["outputs"])
                    compare(f"{pred} {opts}", got, want)
                    kinds |= {(g["status"], g["bad"] > 0) for g in got}
                _s, clean = raw_check(f"{pred} {opts}", op, rows)
                if T.guarded_loads(op.rp):
                    op = R.RowPredicateOp(export)
                    op.rp.host_tables, n = T.poison(op.rp, export, False)
                    _s, got = raw_check(f"{pred} {opts} poisoned", op, rows)
                    assert n > 0 and got == clean, (pred, opts)
        assert {("ok", False), ("ok", True), ("fail", False), ("incomplete", False),
                ("check_failed", False)} <= kinds, kinds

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


def cold_compiles() -> int:
    """Check 16's child (run with CUDA_CACHE_DISABLE=1): the cold first call
    of each kernel, one fresh op per kernel and JIT level."""
    import time

    dev = torch.device("cuda")
    tree = T.random_tree(255, 7)
    facts = T.tree_facts(tree)
    text = T.walk_text(64)
    x = torch.tensor([[1, 2], [3, 4]], dtype=torch.int64, device=dev)
    kernels = [("single pass", R.lower([], "walk_distance/3", facts, program_text=text), (1,)),
               ("2 passes", R.lower([], "walk_distance/3", facts, program_text=text,
                                    options={"passes": 2}), (None, 1))]
    for limit in (2000, 1000):
        e = R.lower([], "walk_distance/3", facts, program_text=text,
                    options={"max_ops": limit, "in_kernel": False})     # host passes (§11.10)
        kernels.append((f"max_ops {limit} ({e['budget']['passes']} passes)", e, (None, 1)))
    torch.zeros(1, device=dev)
    torch.cuda.synchronize()
    for name, export, levels in kernels:
        for level in levels:
            op = R.RowPredicateOp(export, jit_opt_level=level)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            op(x)
            torch.cuda.synchronize()
            cold = time.perf_counter() - t0
            print(f"{name}, {len(export['case']['ops'])} ops, JIT level "
                  f"{'default' if level is None else level}, no cache: cold first call {cold:.2f} s")
    return 0


def cold_in_kernel() -> int:
    """Check 18's child (run with CUDA_CACHE_DISABLE=1): the cold first call
    of each in-kernel loop kernel, one fresh op per kernel and JIT level."""
    import time

    dev = torch.device("cuda")
    facts = T.tree_facts(T.random_tree(255, 7))
    text = T.walk_text(64)
    x = torch.tensor([[1, 2], [3, 4]], dtype=torch.int64, device=dev)
    torch.zeros(1, device=dev)
    torch.cuda.synchronize()
    for name, body in (("L = 33", {"passes": 2}), ("max_ops 2000", {"max_ops": 2000}),
                       ("max_ops 1000", {"max_ops": 1000})):
        export = R.lower([], "walk_distance/3", facts, program_text=text,
                         options={"in_kernel": True, **body})
        for level in (None, 1):
            op = R.RowPredicateOp(export, jit_opt_level=level)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            op(x)
            torch.cuda.synchronize()
            cold = time.perf_counter() - t0
            print(f"in-kernel {name}, {len(export['case']['ops'])} ops, max_trips "
                  f"{export['loop']['in_kernel']['max_trips']}, JIT level "
                  f"{'default' if level is None else level}, no cache: cold first call {cold:.2f} s")
    return 0


if __name__ == "__main__":
    if sys.argv[1:] == ["--cold-compiles"]:
        sys.exit(cold_compiles())
    if sys.argv[1:] == ["--cold-in-kernel"]:
        sys.exit(cold_in_kernel())
    if sys.argv[1:2] == ["--rows-per-launch"]:
        R.RowPredicateOp = functools.partial(R.RowPredicateOp, rows_per_launch=int(sys.argv[2]))
    sys.exit(main())
