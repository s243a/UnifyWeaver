#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""The method policy of PTX_PREDICATE_BODIES.md §4 (``ptx_predicate_plan/5``,
``wam_circuit_py/ptx_methods.py``).

* the plan: ``lowered(rows)`` available for a predicate whose clauses
  lower, ``host(swi)`` last, ``wam([])`` (when listed) skipped with the
  WAM circuit's reason; refused before anything runs when no GPU method is available;
* the chain on the PTX simulator: only ``incomplete`` rows move on, and
  the host tier (SWI with the bounds lifted) gives the answer the row
  kernel gives with a larger bound, on the bounded recursions of
  ``test_ptx_rows.py`` and on the parent walk, unrolled, in looped
  passes and in the in-kernel loop (§11); without ``host(swi)``, or past its inference limit, those rows
  stay ``incomplete``;
* list outputs (``ptx_list_output/3``): the host's lists packed in the
  device method's list columns, a list past the maximum still
  ``incomplete`` (dot's ups/2), and a list between two scalars;
* the PyTorch op on CPU tensors: ``op(x)`` is the device method alone,
  ``op.checked(x)`` agrees with ``run_cpu``.

The declaration and plan refusals are in ``tests/test_ptx_method_policy.pl``.

    python3 -m unittest tests/test_ptx_method_policy.py -v
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src" / "unifyweaver" / "targets"))
sys.path.insert(0, str(REPO_ROOT / "tests"))

from wam_circuit_py import ptx_methods as PM  # noqa: E402
from wam_circuit_py import ptx_rows as R  # noqa: E402
import test_ptx_rows as T  # noqa: E402

XS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]


def chain_for(predicate, facts, *, program=(), program_text="", options=None):
    p = PM.plan(list(program), predicate, facts, program_text=program_text, options=options)
    return p, PM.MethodChain(p, program=list(program), facts=facts,
                             program_text=program_text, options=options)


def by_method(plan):
    return {m["method"]: m for m in plan["methods"]}


@unittest.skipUnless(T.HAVE_SWIPL, "needs swipl")
class PlanTest(unittest.TestCase):

    def test_default_methods(self):
        p = PM.plan([T.DEFINITION, T.NEAR], "near/4", T.tree_facts(T.DECL_TREE))
        self.assertEqual([m["method"] for m in p["methods"]], ["lowered(rows)", "host(swi)"])
        text = ":- ptx_predicate(near/4, [methods([lowered(rows), wam([]), host(swi)])]).\n"
        p = PM.plan([T.DEFINITION, T.NEAR], "near/4", T.tree_facts(T.DECL_TREE),
                    program_text=text)
        m = by_method(p)
        self.assertEqual(m["lowered(rows)"]["status"], "available")
        self.assertIn("case", m["lowered(rows)"]["export"])
        self.assertEqual(m["wam([])"]["status"], "skipped")
        self.assertIn("wam_circuit_unsupported", m["wam([])"]["reason"])
        self.assertEqual(m["host(swi)"]["status"], "available")

    def test_declared_methods(self):
        text = T.INCOMPLETE + """
:- ptx_predicate(root_path/2, [inputs([x-node]), outputs([t-int]),
                               methods([lowered(rows), host(swi, [inference_limit(500)])])]).
"""
        p = PM.plan([], "root_path/2", T.INCOMPLETE_FACTS, program_text=text)
        self.assertEqual([m["method"] for m in p["methods"]],
                         ["lowered(rows)", "host(swi,[inference_limit(500)])"])
        self.assertEqual(p["methods"][1]["inference_limit"], 500)

    def test_no_gpu_method_is_refused(self):
        # No mode: the classifier refuses it, and the WAM circuit rejects
        # its two clauses, so nothing would run on the GPU.
        with self.assertRaises(R.Refused) as cm:
            PM.plan([], "reaches_root/1", T.INCOMPLETE_FACTS, program_text=T.INCOMPLETE)
        self.assertIn("ptx_no_gpu_method", str(cm.exception))
        self.assertIn("no_mode", str(cm.exception))

    def test_failed_load_check_skips_lowered(self):
        # A second parent for node 2 breaks the key of parent/2: the load
        # check refuses the row lowering, and only the host is left.
        with self.assertRaises(R.Refused) as cm:
            PM.plan([], "root_path/2", T.INCOMPLETE_FACTS + " parent(2, 3).",
                    program_text=T.INCOMPLETE)
        self.assertIn("ptx_no_gpu_method", str(cm.exception))
        self.assertIn("parent/2", str(cm.exception))

    def test_named_method_is_a_parity_check(self):
        # tree_distance/3 lowered from its clauses with a named method:
        # never a production tier ([dot], note §4).
        text = T.INCOMPLETE.replace(":- ptx_id_domain(9).",
                                    ":- ptx_id_domain(9).\n:- ptx_named(root_path/2).")
        with self.assertRaises(R.Refused) as cm:
            PM.plan([], "root_path/2", T.INCOMPLETE_FACTS, program_text=text)
        self.assertIn("parity_check_only", str(cm.exception))

    def test_named_builder_plan(self):
        # tree_distance/3 has its own method list (ptx_named_methods.py,
        # tests/test_ptx_tree_distance_methods.py); it needs a bound.
        with self.assertRaises(R.Refused) as cm:
            PM.plan([T.DEFINITION], "tree_distance/3", T.tree_facts(T.DECL_TREE))
        self.assertIn("ptx_named_bound", str(cm.exception))
        p = PM.plan([T.DEFINITION], "tree_distance/3", T.tree_facts(T.DECL_TREE),
                    options={"max_depth": 64})
        self.assertEqual([m["method"] for m in p["methods"]],
                         ["named(builder)", "parent_walk([])", "host(swi)"])


@unittest.skipUnless(T.HAVE_SWIPL, "needs swipl")
class ChainTest(unittest.TestCase):
    """Rows that end incomplete move on; the host finishes them."""

    def compare_with_larger_bound(self, predicate, text, facts, rows, bound_from, bound_to,
                                  options=None):
        _p, chain = chain_for(predicate, facts, program_text=text, options=options)
        got = chain.run_cpu(rows)
        rp = chain.row_predicates["lowered(rows)"]
        # The checked wrapper's cap for host passes; the in-kernel loop
        # takes none, its trips compiled in (note §11.10).
        host_passes = rp.loop and not rp.in_kernel
        device = rp.run_cpu(rows, passes=rp.default_max_passes if host_passes else None)
        big = text.replace(f"max_depth({bound_from})", f"max_depth({bound_to})")
        want = R.oracle([], predicate, facts, rows, program_text=big, options=options)
        for r, g, d, w in zip(rows, got, device, want):
            self.assertTrue(R.same_result(g, w), (r, g, w))
            if d["status"] == "incomplete":
                self.assertEqual(g["method"], "host(swi)", r)
            else:
                # Everything else is final where it first appears.
                self.assertEqual(g["method"], "lowered(rows)", r)
                self.assertTrue(R.same_result(g, d), (r, g, d))
        return got, device

    def test_bounded_recursions(self):
        rows = [[x] for x in XS]
        for pred in ("no_root_path/2", "root_path/2", "guarded/2", "reached/1",
                     "success_first/1", "recursion_first/1"):
            with self.subTest(predicate=pred):
                got, device = self.compare_with_larger_bound(
                    pred, T.INCOMPLETE, T.INCOMPLETE_FACTS, rows, 3, 20)
                if pred != "guarded/2":
                    self.assertIn("incomplete", {d["status"] for d in device})
                self.assertNotIn("incomplete", {g["status"] for g in got})

    def test_recursion_first_finds_the_later_clause(self):
        # The row kernel stops at the bound; the host walks on and finds
        # mark(1) at the top of the chain.
        _p, chain = chain_for("recursion_first/1", T.INCOMPLETE_FACTS,
                              program_text=T.INCOMPLETE)
        by = {x: g for x, g in zip(XS, chain.run_cpu([[x] for x in XS]))}
        for x in (5, 6, 7):
            self.assertEqual((by[x]["status"], by[x]["method"]), ("ok", "host(swi)"))
        self.assertEqual((by[9]["status"], by[9]["method"]), ("fail", "lowered(rows)"))
        self.assertEqual((int(by[0]["bad"]), by[0]["method"]), (1, "lowered(rows)"))

    def test_walk_against_definition(self):
        # Node 7 of the declaration tree has depth 3; with the bound at 2
        # its rows are incomplete on the GPU and finished by the host.
        facts = T.tree_facts(T.DECL_TREE)
        ids = list(range(0, 9))
        rows = [[a, b] for a in ids for b in ids]
        # A size limit just below the single pass forces passes: by
        # default the in-kernel loop, with in_kernel false host passes
        # (note §11.10).
        single = len(R.lower([], "walk_distance/3", facts,
                             program_text=T.walk_text(2))["case"]["ops"])
        for options in (None, {"levels_per_pass": 1},
                        {"levels_per_pass": 1, "in_kernel": True},
                        {"max_ops": single - 1},
                        {"max_ops": single - 1, "in_kernel": False}):
            with self.subTest(options=options):
                got, device = self.compare_with_larger_bound(
                    "walk_distance/3", T.walk_text(2), facts, rows, 2, 64, options=options)
                self.assertIn("incomplete", {d["status"] for d in device})
                if options and "max_ops" in options:
                    _p, chain = chain_for("walk_distance/3", facts, program_text=T.walk_text(2),
                                          options=options)
                    rp = chain.row_predicates["lowered(rows)"]
                    self.assertGreater(rp.budget["passes"], 1)
                    self.assertEqual(bool(rp.in_kernel), "in_kernel" not in options)
                    self.assertEqual(rp.passes, 1 if rp.in_kernel else rp.budget["passes"])
                valid, want = T.definition_rows(facts, rows)
                self.assertTrue(valid)
                self.assertEqual([T.as_definition(g) for g in got], want)

    def test_without_host_rows_stay_incomplete(self):
        text = T.INCOMPLETE + ":- ptx_predicate(root_path/2, [methods([lowered(rows)])]).\n"
        _p, chain = chain_for("root_path/2", T.INCOMPLETE_FACTS, program_text=text)
        by = {x: g for x, g in zip(XS, chain.run_cpu([[x] for x in XS]))}
        for x in (5, 6, 7):
            self.assertEqual((by[x]["status"], by[x]["method"]), ("incomplete", "lowered(rows)"))

    def test_inference_limit_keeps_rows_incomplete(self):
        text = T.INCOMPLETE + (":- ptx_predicate(root_path/2, [methods([lowered(rows), "
                               "host(swi, [inference_limit(20)])])]).\n")
        _p, chain = chain_for("root_path/2", T.INCOMPLETE_FACTS, program_text=text)
        by = {x: g for x, g in zip(XS, chain.run_cpu([[x] for x in XS]))}
        for x in (5, 6, 7):
            self.assertEqual((by[x]["status"], by[x]["method"]),
                             ("incomplete", "host(swi,[inference_limit(20)])"))
        self.assertEqual(by[1]["status"], "ok")


# [dot]'s ups/2 (#4562): findall over anc2/2, bounded at depth 2. Node 4
# is at depth 3, so its row is incomplete on the device. With the bound
# lifted SWI finds its four ancestors: past max_length(3) the row stays
# incomplete, at max_length(4) the host finishes it.
UPS_4 = T.FINDALL.replace("ptx_list_output(ups/2, 2, max_length(3))",
                          "ptx_list_output(ups/2, 2, max_length(4))")
UPS_ROWS = [[x] for x in T.AGG_IDS]
# [dot] on 817e1be: the host's list between two scalar head outputs, so
# the column order is pinned, not only the packing against itself.
UPS_TAG = T.FINDALL + r"""
:- mode(ups_tag(+, -, -, -)).
:- ptx_id_inputs(ups_tag/4, [1]).
:- ptx_list_output(ups_tag/4, 3, max_length(4)).
ups_tag(X, S, L, T) :- S is X + 10, findall(A, anc2(X, A), L), T is X + 20.
"""

UPS_READ = T.FINDALL + r"""
:- mode(ups_read(+, -, -)).
:- ptx_id_inputs(ups_read/3, [1]).
ups_read(X, N, A) :- findall(B, anc2(X, B), L), length(L, N), nth1(N, L, A).
"""

# Note §10.9: a list of pairs between scalars, and a fold over it.
UPS_PAIRS = T.FINDALL + r"""
:- mode(ups_pairs(+, -, -, -)).
:- ptx_id_inputs(ups_pairs/4, [1]).
:- ptx_list_output(ups_pairs/4, 3, max_length(4)).
ups_pairs(X, S, L, T) :-
    S is X + 10, findall(B-V, ( anc2(X, B), V is B * 7 ), L), foldl(add_second, L, 0, T).
add_second(_-V, A0, A) :- A is A0 + V.
"""

# Note §10.10: the list's items, counted and searched.
UPS_ITEMS = T.FINDALL + r"""
:- mode(ups_items(+, +, -, -)).
:- ptx_id_inputs(ups_items/4, [1]).
ups_items(X, K, N, F) :-
    findall(B, anc2(X, B), L), aggregate_all(count, ( member(B1, L), B1 < K ), N),
    ( member(B2, L), B2 < K -> F = B2 ; F = 0 ).
"""


@unittest.skipUnless(T.HAVE_SWIPL, "needs swipl")
class ListHandOffTest(unittest.TestCase):
    """The host finishes list outputs in the device method's list columns."""

    def test_ups_against_a_larger_bound(self):
        for text, maximum in ((T.FINDALL, 3), (UPS_4, 4)):
            with self.subTest(max_length=maximum):
                self.assertIn(f"ptx_list_output(ups/2, 2, max_length({maximum}))", text)
                got, device = ChainTest.compare_with_larger_bound(
                    self, "ups/2", text, T.AGG_FACTS, UPS_ROWS, 2, 20)
                by = {r[0]: (g, d) for r, g, d in zip(UPS_ROWS, got, device)}
                g, d = by[4]
                self.assertEqual((d["status"], g["method"]), ("incomplete", "host(swi)"))
                if maximum == 3:
                    self.assertEqual(g["status"], "incomplete")
                else:
                    self.assertEqual((g["status"], g["outputs"]), ("ok", [[4, 3, 2, 1]]))
                self.assertEqual((by[3][0]["outputs"], by[3][0]["method"]),
                                 ([[3, 2, 1]], "lowered(rows)"))

    def test_over_cap_row_stays_incomplete(self):
        # The design-space note's §7 step 1 fixture: 7 -> 4 added, so row 7
        # has five answers (7, 4, 3, 2, 1) under a cap of 4. The host's
        # deeper bound recovers row 4 but leaves row 7 incomplete, never a
        # truncated list.
        text = UPS_4.replace(":- ptx_id_domain(6).", ":- ptx_id_domain(7).")
        self.assertIn(":- ptx_id_domain(7).", text)
        facts = T.AGG_FACTS + " parent(7, 4)."
        got, device = ChainTest.compare_with_larger_bound(
            self, "ups/2", text, facts, UPS_ROWS, 2, 20)
        by = {r[0]: (g, d) for r, g, d in zip(UPS_ROWS, got, device)}
        g, d = by[7]
        self.assertEqual((d["status"], g["status"], g["method"]),
                         ("incomplete", "incomplete", "host(swi)"))
        self.assertNotEqual(g["outputs"], [[7, 4, 3, 2]])
        g, d = by[4]
        self.assertEqual((d["status"], g["status"], g["method"], g["outputs"]),
                         ("incomplete", "ok", "host(swi)", [[4, 3, 2, 1]]))
        g, _d = by[1]
        self.assertEqual((g["status"], g["method"], g["outputs"]), ("ok", "lowered(rows)", [[1]]))

    def test_list_between_scalars(self):
        got, device = ChainTest.compare_with_larger_bound(
            self, "ups_tag/4", UPS_TAG, T.AGG_FACTS, UPS_ROWS, 2, 20)
        g, d = got[UPS_ROWS.index([4])], device[UPS_ROWS.index([4])]
        self.assertEqual((d["status"], g["status"], g["method"], g["outputs"]),
                         ("incomplete", "ok", "host(swi)", [14, [4, 3, 2, 1], 24]))
        g = got[UPS_ROWS.index([3])]
        self.assertEqual((g["method"], g["outputs"]), ("lowered(rows)", [13, [3, 2, 1], 23]))

    def test_list_read_in_the_row(self):
        # Note §10.8: the walk under the list runs past the device's bound,
        # so neither the length nor an item may be answered there; the host
        # finishes the row.
        got, device = ChainTest.compare_with_larger_bound(
            self, "ups_read/3", UPS_READ, T.AGG_FACTS, UPS_ROWS, 2, 20)
        g, d = got[UPS_ROWS.index([4])], device[UPS_ROWS.index([4])]
        self.assertEqual((d["status"], g["status"], g["method"], g["outputs"]),
                         ("incomplete", "ok", "host(swi)", [4, 1]))
        g = got[UPS_ROWS.index([3])]
        self.assertEqual((g["method"], g["outputs"]), ("lowered(rows)", [3, 1]))

    def test_items_tried_in_the_row(self):
        # Note §10.10: on the device neither a count nor a first item may come
        # from the part of the list that its bound reaches.
        rows = [[x, k] for (x,) in UPS_ROWS for k in (1, 3, 9)]
        got, device = ChainTest.compare_with_larger_bound(
            self, "ups_items/4", UPS_ITEMS, T.AGG_FACTS, rows, 2, 20)
        for k, want in ((1, [0, 0]), (3, [2, 2]), (9, [4, 4])):
            i = rows.index([4, k])
            self.assertEqual((device[i]["status"], got[i]["status"], got[i]["method"], got[i]["outputs"]),
                             ("incomplete", "ok", "host(swi)", want))
        g = got[rows.index([3, 3])]
        self.assertEqual((g["method"], g["outputs"]), ("lowered(rows)", [2, 2]))

    def test_pairs_between_scalars(self):
        got, device = ChainTest.compare_with_larger_bound(
            self, "ups_pairs/4", UPS_PAIRS, T.AGG_FACTS, UPS_ROWS, 2, 20)
        g, d = got[UPS_ROWS.index([4])], device[UPS_ROWS.index([4])]
        self.assertEqual((d["status"], g["status"], g["method"], g["outputs"]),
                         ("incomplete", "ok", "host(swi)",
                          [14, [[4, 28], [3, 21], [2, 14], [1, 7]], 70]))
        g = got[UPS_ROWS.index([3])]
        self.assertEqual((g["method"], g["outputs"]),
                         ("lowered(rows)", [13, [[3, 21], [2, 14], [1, 7]], 42]))

    def test_flat_outputs_round_trip(self):
        _p, chain = chain_for("ups/2", T.AGG_FACTS, program_text=UPS_4)
        rp = chain.row_predicates["lowered(rows)"]
        self.assertEqual(rp.flat_outputs([[4, 3, 2, 1]]), [4, 4, 3, 2, 1])
        self.assertEqual(rp.flat_outputs([[5]]), [1, 5, 0, 0, 0])
        self.assertEqual(rp.head_values(rp.flat_outputs([[2, 1]])), [[2, 1]])
        with self.assertRaises(ValueError):
            rp.flat_outputs([[1, 2, 3, 4, 5]])


# [dot] on #4561: the ID domain only in the method's own options.
IDS_IN_METHOD = T.INCOMPLETE.replace(":- ptx_id_domain(9).\n", "") + (
    ":- ptx_predicate(root_path/2, [methods([lowered(rows, [ids(9)]), host(swi)])]).\n")
TARGET_80 = T.INCOMPLETE + ":- ptx_predicate(root_path/2, [target(sm_80)]).\n"


@unittest.skipUnless(T.HAVE_SWIPL, "needs swipl")
class HostInputsTest(unittest.TestCase):
    """The host reads the device method's ID domain and the plan's target."""

    def test_id_domain_from_the_method(self):
        _p, chain = chain_for("root_path/2", T.INCOMPLETE_FACTS, program_text=IDS_IN_METHOD)
        self.assertEqual(chain.host_ids, 9)
        by = {x: g for x, g in zip(XS, chain.run_cpu([[x] for x in XS]))}
        self.assertEqual((by[7]["status"], int(by[7]["bad"]), by[7]["outputs"], by[7]["method"]),
                         ("ok", 0, [1], "host(swi)"))
        self.assertEqual((int(by[10]["bad"]), by[10]["method"]), (1, "lowered(rows,[ids(9)])"))

    def test_other_ids_in_options_refused(self):
        p = PM.plan([], "root_path/2", T.INCOMPLETE_FACTS, program_text=IDS_IN_METHOD)
        with self.assertRaises(R.Refused):
            PM.MethodChain(p, program=[], facts=T.INCOMPLETE_FACTS,
                           program_text=IDS_IN_METHOD, options={"ids": 8})

    def test_target_from_the_plan(self):
        p, chain = chain_for("root_path/2", T.INCOMPLETE_FACTS, program_text=TARGET_80)
        self.assertEqual((p["target"], chain.target), ("sm_80", "sm_80"))
        self.assertIn(".target sm_80", chain.row_predicates["lowered(rows)"].ptx)
        with self.assertRaises(ValueError):
            PM.MethodChain(p, program=[], facts=T.INCOMPLETE_FACTS,
                           program_text=TARGET_80, target="sm_75")


@unittest.skipUnless(T.HAVE_SWIPL and T.HAVE_TORCH, "needs swipl and torch")
class TorchChainTest(unittest.TestCase):

    def test_checked_id_domain_from_the_method(self):
        import torch
        _p, chain = chain_for("root_path/2", T.INCOMPLETE_FACTS, program_text=IDS_IN_METHOD)
        op = PM.MethodChainOp(chain)
        r = op.checked(torch.tensor([[x] for x in XS], dtype=torch.int64))
        i = XS.index(7)
        self.assertEqual((R.STATUS_NAMES[int(r["status"][i])], int(r["bad"][i]),
                          r["outputs"][i].tolist(), op.method_names[int(r["method"][i])]),
                         ("ok", 0, [1], "host(swi)"))

    def test_op_target_from_the_chain(self):
        _p, chain = chain_for("root_path/2", T.INCOMPLETE_FACTS, program_text=TARGET_80)
        self.assertIn(".target sm_80", PM.MethodChainOp(chain).op.rp.ptx)
        with self.assertRaises(ValueError):
            PM.MethodChainOp(chain, target="sm_75")

    def test_checked_matches_run_cpu(self):
        import torch
        _p, chain = chain_for("recursion_first/1", T.INCOMPLETE_FACTS,
                              program_text=T.INCOMPLETE)
        op = PM.MethodChainOp(chain)
        rows = [[x] for x in XS]
        x = torch.tensor(rows, dtype=torch.int64)
        _outs, _bad, status = op(x)
        self.assertEqual(int((status == R.ROW_INCOMPLETE).sum()), 3)   # nodes 5, 6, 7
        r = op.checked(x)
        split = PM.MethodChainOp(chain, rows_per_launch=2)
        self.assertEqual(split.op.rows_per_launch, 2)
        self.assertTrue(all(torch.equal(v, r[k]) for k, v in split.checked(x).items()))
        want = chain.run_cpu(rows)
        for i, w in enumerate(want):
            if w["status"] == "ok" and int(w["bad"]) == 0:
                self.assertEqual(r["outputs"][i].tolist(), [int(v) for v in w["outputs"]], rows[i])
            self.assertEqual(R.STATUS_NAMES[int(r["status"][i])], w["status"], rows[i])
            self.assertEqual(int(r["bad"][i]), int(w["bad"]), rows[i])
            self.assertEqual(op.method_names[int(r["method"][i])], w["method"], rows[i])

    def test_in_kernel_default_one_launch(self):
        # Note §11.10: under a size limit that forces passes, the chain's
        # op is the in-kernel loop: one row-kernel launch (counted), the
        # same rows as run_cpu, rows answered on the device untouched and
        # rows past the bound finished by the host. A pass cap is refused,
        # since the trips are compiled in.
        import torch
        facts = T.tree_facts(T.DECL_TREE)
        text = T.walk_text(2)
        single = len(R.lower([], "walk_distance/3", facts, program_text=text)["case"]["ops"])
        options = {"max_ops": single - 1}
        _p, chain = chain_for("walk_distance/3", facts, program_text=text, options=options)
        op = PM.MethodChainOp(chain)
        self.assertTrue(op.op.rp.in_kernel)
        launches = []
        real = op.op._launch
        op.op._launch = lambda kin: (launches.append(int(kin.shape[0])), real(kin))[1]
        ids = list(range(0, 9))
        rows = [[a, b] for a in ids for b in ids]
        x = torch.tensor(rows, dtype=torch.int64)
        r = op.checked(x)
        self.assertEqual(launches, [len(rows)])            # one launch, every row
        want = chain.run_cpu(rows)
        for i, w in enumerate(want):
            if w["status"] == "ok" and int(w["bad"]) == 0:
                self.assertEqual(r["outputs"][i].tolist(), [int(v) for v in w["outputs"]], rows[i])
            self.assertEqual(R.STATUS_NAMES[int(r["status"][i])], w["status"], rows[i])
            self.assertEqual(int(r["bad"][i]), int(w["bad"]), rows[i])
            self.assertEqual(op.method_names[int(r["method"][i])], w["method"], rows[i])
        got = {tuple(row): (R.STATUS_NAMES[int(r["status"][i])], int(r["bad"][i]),
                            op.method_names[int(r["method"][i])]) for i, row in enumerate(rows)}
        self.assertEqual(got[(0, 1)][1:], (1, "lowered(rows)"))     # bad ID: device-terminal
        self.assertEqual(got[(1, 1)], ("ok", 0, "lowered(rows)"))   # answered on the device
        self.assertEqual(got[(7, 1)], ("ok", 0, "host(swi)"))      # depth 3: past the bound
        with self.assertRaises(ValueError):
            op.checked(x, max_passes=2)

    def test_checked_packs_host_lists(self):
        import torch
        for text, maximum in ((T.FINDALL, 3), (UPS_4, 4)):
            with self.subTest(max_length=maximum):
                _p, chain = chain_for("ups/2", T.AGG_FACTS, program_text=text)
                op = PM.MethodChainOp(chain)
                rp = op.op.rp
                r = op.checked(torch.tensor(UPS_ROWS, dtype=torch.int64))
                self.assertEqual(r["outputs"].shape[1], 1 + maximum)
                for i, w in enumerate(chain.run_cpu(UPS_ROWS)):
                    st = R.STATUS_NAMES[int(r["status"][i])]
                    self.assertEqual((st, int(r["bad"][i]), op.method_names[int(r["method"][i])]),
                                     (w["status"], int(w["bad"]), w["method"]), UPS_ROWS[i])
                    if st == "ok" and int(w["bad"]) == 0:
                        self.assertEqual(r["outputs"][i].tolist(), rp.flat_outputs(w["outputs"]))
                        self.assertEqual(rp.head_values(r["outputs"][i].tolist()), w["outputs"])
                i = UPS_ROWS.index([4])
                if maximum == 4:
                    self.assertEqual(op.method_names[int(r["method"][i])], "host(swi)")
                    self.assertEqual(r["outputs"][i].tolist(), [4, 4, 3, 2, 1])
                else:
                    self.assertEqual(R.STATUS_NAMES[int(r["status"][i])], "incomplete")

    def test_checked_packs_host_pairs(self):
        import torch
        _p, chain = chain_for("ups_pairs/4", T.AGG_FACTS, program_text=UPS_PAIRS)
        op = PM.MethodChainOp(chain)
        r = op.checked(torch.tensor(UPS_ROWS, dtype=torch.int64))
        for x, flat, method in ((4, [14, 4, 4, 3, 2, 1, 28, 21, 14, 7, 70], "host(swi)"),
                                (3, [13, 3, 3, 2, 1, 0, 21, 14, 7, 0, 42], "lowered(rows)")):
            i = UPS_ROWS.index([x])
            self.assertEqual((R.STATUS_NAMES[int(r["status"][i])], r["outputs"][i].tolist(),
                              op.method_names[int(r["method"][i])]), ("ok", flat, method))

    def test_checked_list_between_scalars(self):
        import torch
        _p, chain = chain_for("ups_tag/4", T.AGG_FACTS, program_text=UPS_TAG)
        op = PM.MethodChainOp(chain)
        r = op.checked(torch.tensor(UPS_ROWS, dtype=torch.int64))
        i = UPS_ROWS.index([4])
        self.assertEqual((R.STATUS_NAMES[int(r["status"][i])], int(r["bad"][i]),
                          r["outputs"][i].tolist(), op.method_names[int(r["method"][i])]),
                         ("ok", 0, [14, 4, 4, 3, 2, 1, 24], "host(swi)"))
        i = UPS_ROWS.index([3])
        self.assertEqual((r["outputs"][i].tolist(), op.method_names[int(r["method"][i])]),
                         ([13, 3, 3, 2, 1, 0, 23], "lowered(rows)"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
