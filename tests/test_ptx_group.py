#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""A group's shared prior launches (PTX_PREDICATE_BODIES.md §12,
``wam_circuit_py/ptx_group.py``).

Every test holds a member's results in the group to the ones it gives
alone, on the PTX simulator and on CPU tensors, and counts the launches:

* the same columns give one launch, other columns or another argument order
  one each, and members without a prior none;
* each member keeps its own order of failures and its own positions for bad
  IDs, with a prior that fails on some rows (made to fail here, since a
  valid tree never does);
* other tables or another ID domain are never shared, and a plan changed
  after the match is refused;
* rows the device leaves incomplete go to each member's own host tier;
* nothing is kept from one call to the next.

    python3 -m unittest tests/test_ptx_group.py -v
"""

from __future__ import annotations

import copy
import sys
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src" / "unifyweaver" / "targets"))
sys.path.insert(0, str(REPO_ROOT / "tests"))

from wam_circuit_py import ptx_group as G  # noqa: E402
from wam_circuit_py import ptx_methods as PM  # noqa: E402
from wam_circuit_py import ptx_rows as R  # noqa: E402
from wam_circuit_py import ptx_tree_distance as TD  # noqa: E402
import test_ptx_rows as T  # noqa: E402

if R.HAVE_TORCH:
    import torch

PROGRAM = [T.DEFINITION, T.NEAR]
# The tree again under names of its own, for climb/3's recursion: near.pl
# declares parent/2 without its ID column.
FACTS = T.tree_facts(T.DECL_TREE) + " top(1). " + " ".join(
    f"above({i}, {p})." for i, p in enumerate(T.DECL_TREE, 1) if p)

# More consumers of tree_distance/3: its IDs at other head positions, two
# launches in either order, a bounded recursion of its own that can end
# incomplete, and one with no prior.
MORE = """
:- mode(far(+, +, +, -)).
:- ptx_id_inputs(far/4, [2, 3]).
far(K, B, A, T) :- tree_distance(A, B, D), ( D > K -> T = 1 ; T = 0 ).

:- mode(via(+, +, +, -)).
:- ptx_id_inputs(via/4, [1, 2, 3]).
via(A, B, C, S) :- tree_distance(A, B, D1), tree_distance(B, C, D2), S is D1 + D2.

:- mode(back(+, +, +, -)).
:- ptx_id_inputs(back/4, [1, 2, 3]).
back(A, B, C, S) :- tree_distance(B, C, D2), tree_distance(A, B, D1), S is D1 - D2.

:- ptx_bound(steps/2, max_depth(1)).
:- ptx_table(top/1, [key([1])]).
:- ptx_table(above/2, [key([1]), ids([2])]).
steps(X, D) :- ( top(X) -> D = 0 ; above(X, P), steps(P, D0), D is D0 + 1 ).
:- mode(climb(+, +, -)).
:- ptx_id_inputs(climb/3, [1, 2]).
climb(A, B, S) :- tree_distance(A, B, D), steps(A, H), S is D + H.

:- mode(double(+, -)).
double(X, Y) :- Y is X * 2.
"""

BIG = 2 ** 24 + 1       # past exact float32: check_failed, or a bad ID
COLUMNS = {
    "a": [4, 1, 9, 7, 0, 2, 6, 5, 3],
    "b": [5, 7, 2, 7, 3, 9, 1, 4, 8],
    "c": [7, 0, 3, 1, 1, 2, 9, 4, 5],
    "k": [2, 1, 3, BIG, 0, 1, 5, 0, BIG],
    "w": [3, BIG, 5, 1, 2, 2 ** 23, 4, BIG, 1],
}


def group(*goals, columns=COLUMNS, text=MORE, facts=FACTS, program=PROGRAM, options=None,
          edit=None):
    """The MethodGroup of ``goals``, and the columns it takes."""
    text = text + f":- ptx_group(g, [{', '.join(goals)}], []).\n"
    p = G.plan(program, "g", facts, program_text=text, options=options)
    if edit:
        edit(p)
    g = G.MethodGroup(p, program=program, facts=facts, program_text=text, options=options)
    return g, {c: list(columns[c]) for c in g.columns}


def counted(owner, name, log, change=None):
    """Patch a prior launch to log each call, and to change its result."""
    real = getattr(owner, name)

    def call(self, *args):
        log.append(self)
        out = real(self, *args)
        return out if change is None else change(args[0], out)
    return mock.patch.object(owner, name, call)


def alone_cpu(g, cols):
    return {goal: g.chains[goal].run_cpu([list(r) for r in zip(*(cols[c] for c in g.inputs[goal]))])
            for goal in g.members}


def tensors(cols, dtype=None):
    return {c: torch.tensor(v, dtype=dtype or torch.int64) for c, v in cols.items()}


def as_lists(result):
    return {goal: [t.tolist() for t in r] for goal, r in result.items()}


def alone_op(g, cols):
    out = {}
    for goal in g.members:
        op = PM.MethodChainOp(g.chains[goal])
        out[goal] = op(torch.stack([cols[c] for c in g.inputs[goal]], dim=1))
    return out


@unittest.skipUnless(T.HAVE_SWIPL, "needs swipl")
class GroupTest(unittest.TestCase):

    def check(self, g, cols, launches, *, cpu_change=None, op_change=None):
        """Same results as each member alone, and ``launches`` of the prior."""
        self.assertEqual(len(g.launches), launches)
        log = []
        with counted(R._Prior, "run_cpu", log, cpu_change):
            want = alone_cpu(g, cols)
            alone = len(log)
            log.clear()
            got = g.run_cpu(cols)
        self.assertEqual(got, want)
        self.assertLessEqual(len(log), launches * len(cols[g.columns[0]]))
        self.assertLessEqual(len(log), alone)
        if R.HAVE_TORCH:
            op = G.MethodGroupOp(g)
            t = tensors(cols)
            log = []
            with counted(TD.TreeDistanceOp, "forward_rows", log, op_change):
                want_t = as_lists(alone_op(g, t))
                self.assertEqual(len(log), sum(len(l["members"]) for l in g.launches))
                log.clear()
                got_t = as_lists(op(t))
                self.assertEqual(len(log), launches)
            self.assertEqual(got_t, want_t)
            for goal in g.members:                  # and the two engines agree
                outs, bad, status = got_t[goal]
                sim = g.predicates[goal]
                rows = [list(r) for r in zip(*(cols[c] for c in g.inputs[goal]))]
                if cpu_change is None:
                    for r, o, b, s in zip(sim.run_cpu(rows), outs, bad, status):
                        self.assertEqual((r["status"], r["bad"], r["outputs"]),
                                         (R.STATUS_NAMES[s], b, o))
        return got

    # -- which launches are shared -------------------------------------------
    def test_same_columns_one_launch(self):
        g, cols = group("near(a, b, k, _)", "weighted_distance(a, b, w, _)")
        got = self.check(g, cols, 1)
        self.assertEqual(g.launches, [
            {"predicate": "tree_distance/3", "kernel": 0, "columns": ["a", "b"],
             "members": [("near(a,b,k,_)", 0), ("weighted_distance(a,b,w,_)", 0)]}])
        # One batch mixes good rows, bad IDs and each member's own failure.
        self.assertEqual({r["status"] for r in got["near(a,b,k,_)"]}, {"ok", "check_failed"})
        self.assertEqual({r["bad"] for r in got["near(a,b,k,_)"]}, {0, 1, 2})

    def test_other_columns_their_own_launch(self):
        g, cols = group("near(a, b, k, _)", "weighted_distance(b, c, w, _)")
        self.check(g, cols, 2)
        self.assertEqual([l["kernel"] for l in g.launches], [0, 0])

    def test_argument_order_matters(self):
        # The distance is symmetric; the bad ID's position is not.
        g, cols = group("near(a, b, k, _)", "weighted_distance(b, a, w, _)")
        self.check(g, cols, 2)

    def test_head_positions_differ(self):
        # far/4 has B and A at head inputs 2 and 3, near/4 at 2 and 1.
        g, cols = group("near(a, b, k, _)", "far(k, b, a, _)")
        got = self.check(g, cols, 1)
        self.assertEqual([r["bad"] for r in got["near(a,b,k,_)"]], [0, 0, 1, 0, 1, 2, 0, 0, 2])
        self.assertEqual([r["bad"] for r in got["far(k,b,a,_)"]], [0, 0, 3, 0, 3, 2, 0, 0, 2])

    def test_one_column_in_two_places(self):
        g, cols = group("near(a, a, k, _)", "weighted_distance(a, a, w, _)", "near(a, b, a, _)")
        self.check(g, cols, 2)

    def test_several_priors_each(self):
        g, cols = group("via(a, b, c, _)", "back(a, b, c, _)", "near(b, c, k, _)")
        self.check(g, cols, 2)
        self.assertEqual([l["columns"] for l in g.launches], [["a", "b"], ["b", "c"]])
        self.assertEqual(g.launches[1]["members"],
                         [("via(a,b,c,_)", 1), ("back(a,b,c,_)", 0), ("near(b,c,k,_)", 0)])

    def test_no_prior_no_launch(self):
        g, cols = group("double(k, _)", "double(w, _)")
        self.check(g, cols, 0)
        g, cols = group("double(k, _)", "near(a, b, k, _)")
        self.check(g, cols, 1)

    def test_only_rows_that_need_it_on_the_simulator(self):
        # Every row is decided by its inputs: no member asks for the prior.
        g, cols = group("near(a, b, k, _)", "weighted_distance(a, b, w, _)",
                        columns=dict(COLUMNS, a=[0] * 9))
        log = []
        with counted(R._Prior, "run_cpu", log):
            g.run_cpu(cols)
        self.assertEqual(log, [])

    # -- a prior that fails ---------------------------------------------------
    # The change depends on the launch's own IDs, so that a launch gives the
    # same result to every member, alone or in the group.
    @staticmethod
    def fail_cpu(row, out):
        vals, bad, st = out
        a = row[0]
        return {4: (vals, bad, R.ROW_INCOMPLETE), 7: (vals, bad, R.ROW_CHECK_FAILED),
                6: (vals, 2, st), 5: ([0.0], 1, st)}.get(a, out)

    @staticmethod
    def fail_op(ids, out):
        vals, status, viol, bad = out
        vals, status = vals.clone(), status.clone()
        a = ids[:, 0]
        status[a == 4] = R.ROW_INCOMPLETE
        status[a == 7] = R.ROW_CHECK_FAILED
        vals[a == 6, 1] = 2
        vals[a == 5, 1] = 1
        vals[a == 5, 0] = 0
        return vals, status, viol, bad

    def test_failing_prior(self):
        if not R.HAVE_TORCH:
            self.skipTest("the comparison of both engines needs torch")
        rows = range(9)
        cols = {"a": [4, 7, 6, 5, 1, 4, 7, 6, 2], "b": [1, 2, 3, 4, 5, 6, 7, 8, 7],
                "c": [1, 7, 4, 5, 6, 7, 0, 1, 4],
                "k": [1, BIG, 1, BIG, 1, BIG, 1, 1, 1], "w": [BIG, 1, 1, 1, 1, 1, BIG, 2, BIG]}
        # near/4's inputs fail before the prior on some of the rows where
        # the prior fails, and weighted_distance/4's on others.
        g, c = group("near(a, b, k, _)", "weighted_distance(a, b, w, _)", columns=cols)
        self.check_op_only(g, c, 1)
        near, far = (as_lists(self.last)[m] for m in g.members)
        names = [[R.STATUS_NAMES[s] for s in r[2]] for r in (near, far)]
        self.assertEqual(names[0][:4], ["incomplete", "check_failed", "ok", "check_failed"])
        self.assertEqual(names[1][:4], ["check_failed", "check_failed", "ok", "ok"])
        self.assertEqual([near[1][i] for i in rows][:4], [0, 0, 2, 0])
        self.assertEqual([far[1][i] for i in rows][:4], [0, 0, 2, 1])
        # Two priors in either order: the first failure decides, per member.
        g, c = group("via(a, b, c, _)", "back(a, b, c, _)", columns=cols)
        self.check_op_only(g, c, 2)
        via, back = (as_lists(self.last)[m] for m in g.members)
        self.assertNotEqual((via[1], via[2]), (back[1], back[2]))

    def check_op_only(self, g, cols, launches):
        t = tensors(cols)
        log = []
        with counted(TD.TreeDistanceOp, "forward_rows", log, self.fail_op):
            want = as_lists(alone_op(g, t))
            log.clear()
            self.last = G.MethodGroupOp(g)(t)
            self.assertEqual(len(log), launches)
        self.assertEqual(as_lists(self.last), want)

    def test_failing_prior_on_the_simulator(self):
        def change(row, out):
            return self.fail_cpu(row, out)
        for goals, n in ((("near(a, b, k, _)", "weighted_distance(a, b, w, _)"), 1),
                         (("via(a, b, c, _)", "back(a, b, c, _)"), 2)):
            g, cols = group(*goals, text=MORE + "".join(
                f":- ptx_predicate({p}, [methods([lowered(rows)])]).\n"
                for p in ("near/4", "weighted_distance/4", "via/4", "back/4")))
            log = []
            with counted(R._Prior, "run_cpu", log, change):
                want = alone_cpu(g, cols)
                self.assertEqual(g.run_cpu(cols), want)
            self.assertTrue({"incomplete", "check_failed"} <=
                            {r["status"] for rs in want.values() for r in rs})
            self.assertEqual(len(g.launches), n)

    # -- what must not be shared ----------------------------------------------
    def test_other_table_not_shared(self):
        def other_tree(p):
            data = p["members"][1]["plan"]["methods"][0]["export"]["priors"][0]["data"]
            data["parents"] = [0, 1, 1, 1, 1, 1, 1]
        cols = {k: v[:4] for k, v in dict(COLUMNS, w=[1, 1, 1, 1]).items()}
        goals = ("near(a, b, k, _)", "weighted_distance(a, b, w, _)")
        g, c = group(*goals, columns=cols, edit=other_tree)
        got = self.check(g, c, 2)
        self.assertEqual([l["kernel"] for l in g.launches], [0, 1])
        g0, _ = group(*goals, columns=cols)
        self.assertNotEqual(got[g.members[1]], g0.run_cpu(c)[g.members[1]])

    def test_other_id_domain_not_shared(self):
        # The op replaces an ID outside the domain before the launch, so the
        # launches differ even on the same column.
        def smaller_domain(p):
            p["members"][1]["plan"]["methods"][0]["export"]["ids"] = 4
        g, c = group("near(a, b, k, _)", "weighted_distance(a, b, w, _)", edit=smaller_domain)
        self.check(g, c, 2)
        self.assertEqual([l["kernel"] for l in g.launches], [0, 0])

    @unittest.skipUnless(R.HAVE_TORCH, "needs torch")
    def test_plan_changed_after_the_match(self):
        g, _ = group("near(a, b, k, _)", "weighted_distance(a, b, w, _)")
        export = g.chains[g.members[1]].device["export"]
        export["priors"][0]["data"]["parents"][-1] = 1
        with self.assertRaisesRegex(ValueError, "changed"):
            G.MethodGroupOp(g)

    def test_tables_frozen(self):
        g, _ = group("near(a, b, k, _)")
        pr = g.predicates["near(a,b,k,_)"].priors[0]
        with self.assertRaises(TypeError):
            pr.src["host_tables"][0] = 5.0

    # -- the host tier --------------------------------------------------------
    def test_host_fallback(self):
        # climb/3's own recursion passes its bound on nodes deeper than 1:
        # those rows go to SWI, near/4's don't, and both read one launch.
        g, cols = group("climb(a, b, _)", "near(a, b, k, _)")
        got = self.check(g, cols, 1)
        methods = [r["method"] for r in got["climb(a,b,_)"]]
        self.assertEqual(set(methods), {"lowered(rows)", "host(swi)"})
        self.assertEqual({r["method"] for r in got["near(a,b,k,_)"]}, {"lowered(rows)"})
        if not R.HAVE_TORCH:
            return
        log = []
        op, t = G.MethodGroupOp(g), tensors(cols)
        with counted(TD.TreeDistanceOp, "forward_rows", log):
            r = op.checked(t)
        self.assertEqual(len(log), 1)
        for goal in g.members:
            want = PM.MethodChainOp(g.chains[goal]).checked(
                torch.stack([t[c] for c in g.inputs[goal]], dim=1))
            for k in ("outputs", "bad", "status", "method"):
                self.assertTrue(torch.equal(r[goal][k], want[k]), (goal, k))

    # -- calls ----------------------------------------------------------------
    @unittest.skipUnless(R.HAVE_TORCH, "needs torch")
    def test_nothing_kept_between_calls(self):
        g, cols = group("near(a, b, k, _)", "weighted_distance(a, b, w, _)")
        op, t = G.MethodGroupOp(g), tensors(cols)
        first = as_lists(op(t))
        t["a"].copy_(torch.tensor([1, 2, 3, 4, 5, 6, 7, 1, 2]))      # in place
        t["k"].fill_(1)
        log = []
        with counted(TD.TreeDistanceOp, "forward_rows", log):
            second = as_lists(op(t))
        self.assertEqual(len(log), 1)
        self.assertEqual(second, as_lists(alone_op(g, t)))
        self.assertNotEqual(second, first)

    @unittest.skipUnless(R.HAVE_TORCH, "needs torch")
    def test_shared_tensors_not_written(self):
        g, cols = group("near(a, b, k, _)", "climb(a, b, _)", "weighted_distance(a, b, w, _)")
        seen = []

        def keep(_ids, out):
            seen.append((out, [t.clone() for t in out[:2]]))
            return out
        with counted(TD.TreeDistanceOp, "forward_rows", [], keep):
            G.MethodGroupOp(g).checked(tensors(cols))
        [(out, before)] = seen
        for now, then in zip(out[:2], before):
            self.assertTrue(torch.equal(now, then))

    @unittest.skipUnless(R.HAVE_TORCH, "needs torch")
    def test_one_kernel_object_and_table_copy(self):
        g, _ = group("near(a, b, k, _)", "weighted_distance(b, c, w, _)", "near(c, a, w, _)")
        op = G.MethodGroupOp(g)
        ops = [op.ops[m].op for m in g.members]
        self.assertEqual(len(g.launches), 3)
        self.assertEqual(len({id(o.rp.priors[0].torch_op()) for o in ops}), 1)
        self.assertIs(ops[0]._kernels, ops[2]._kernels)           # near/4 twice
        self.assertIsNot(ops[0]._kernels, ops[1]._kernels)
        op.preload("cpu")
        self.assertEqual(list(ops[0].rp.priors[0].torch_op()._tables), ["cpu"])

    @unittest.skipUnless(R.HAVE_TORCH, "needs torch")
    def test_column_errors(self):
        g, cols = group("near(a, b, k, _)", "weighted_distance(a, b, w, _)")
        op, t = G.MethodGroupOp(g), tensors(cols)
        for change, err in (({"w": None}, "takes the columns"), ({"z": t["a"]}, "takes the columns"),
                            ({"w": t["w"][:1]}, "column w"),               # no broadcast
                            ({"w": t["w"].unsqueeze(1)}, "column w"),
                            ({"a": t["a"].float()}, "integer inputs")):
            bad = {k: v for k, v in {**t, **change}.items() if v is not None}
            with self.assertRaisesRegex((ValueError, TypeError), err):
                op(bad)
        with self.assertRaisesRegex(ValueError, "differ in length"):
            g.run_cpu(dict(cols, w=[1]))
        with self.assertRaisesRegex(ValueError, "takes the columns"):
            g.run_cpu({"a": [1]})
        narrow = {c: v.to(torch.int32) if c in "ab" else v for c, v in t.items()}
        self.assertEqual(as_lists(op(narrow)), as_lists(op(t)))
        empty = as_lists(op({c: v[:0] for c, v in t.items()}))
        self.assertEqual(empty["near(a,b,k,_)"], [[], [], []])

    def test_refused_member(self):
        with self.assertRaisesRegex(R.Refused, "ptx_group_member_refused"):
            group("near(a, b, k, _)", text=":- ptx_predicate(near/4, [methods([rows])]).\n")
        with self.assertRaisesRegex(R.Refused, "ptx_group_option"):
            G.plan(PROGRAM, "g", FACTS,
                   program_text=":- ptx_group(g, [near(a, b, k, _)], [max_ops(9)]).\n")


if __name__ == "__main__":
    unittest.main()
