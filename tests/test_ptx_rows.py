#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Slice 2 of PTX_PREDICATE_BODIES.md: row kernels compiled from clauses.

Every case compiles a predicate with ``ptx_row_lower.pl``, runs the row
kernel on the PTX-semantics simulator (``RowPredicate.run_cpu``) and
compares every row with SWI-Prolog (``ptx_row_oracle.pl``): the answer,
``fail``, ``bad`` (the head position of an unknown ID) or
``check_failed`` (a value outside ±2^24).

* ``near/4`` with ``tree_distance/3`` as a prior launch, on the 7-node
  tree, a 64-deep two-leaf tree (distance 128) and a 255-node tree,
  unknown IDs included;
* the cases dot asked the first parity suite to pin (note §6 item 2):
  ``\\+`` of a logical fail succeeds, ``\\+`` of a bad or of an arithmetic
  error passes the status through; a missing key between valid IDs is
  ``fail``, not ``bad``; a check that would fail in an untaken branch is
  masked; the if-then-else cases (the condition succeeds, fails, ends bad
  or with a failed check, and succeeds with a Then that fails);
* exclusive clauses (guards, head constants), inlined callees, products,
  ``min``/``max``/``abs``/``sign``, 2-D keys, bound value columns;
* the PTX assembles with ``ptxas`` (when available).

GPU checks are in ``examples/ptx_rows/gpu_check.py``.

    python3 -m unittest tests/test_ptx_rows.py -v
"""

from __future__ import annotations

import random
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src" / "unifyweaver" / "targets"))

from wam_circuit_py import ptx_rows as R  # noqa: E402

DEFINITION = REPO_ROOT / "examples" / "ptx_tree_distance" / "tree_distance_definition.pl"
NEAR = REPO_ROOT / "examples" / "ptx_rows" / "near.pl"
M = 2 ** 24
HAVE_SWIPL = shutil.which("swipl") is not None


def tree_facts(parents):
    """root/1 and parent/2 facts for parents[i] = parent of node i + 1."""
    out = []
    for node, p in enumerate(parents, 1):
        out.append(f"root({node})." if p == 0 else f"parent({node}, {p}).")
    return " ".join(out)


DECL_TREE = [0, 1, 1, 2, 2, 3, 6]


def two_leaves(depth):
    """Two chains of `depth` below the root: leaves at distance 2 * depth."""
    parents, prev = [0], 1
    for _ in range(depth):
        parents.append(prev)
        prev = len(parents)
    left, prev = prev, 1
    for _ in range(depth):
        parents.append(prev)
        prev = len(parents)
    return parents, left, prev


def random_tree(n, seed):
    rng = random.Random(seed)
    return [0] + [rng.randint(max(1, i - 8), i) for i in range(1, n)]


def check(case, program, predicate, facts, rows, program_text="", options=None):
    """Lower, run on the simulator and compare every row with SWI."""
    export = R.lower(program, predicate, facts, program_text=program_text, options=options)
    rp = R.RowPredicate(export)
    got = rp.run_cpu(rows)
    want = R.oracle(program, predicate, facts, rows, program_text=program_text, options=options)
    diffs = [(r, g, w) for r, g, w in zip(rows, got, want) if not R.same_result(g, w)]
    case.assertEqual(diffs, [], f"{predicate}: {len(diffs)} of {len(rows)} rows differ")
    return rp, got, want


def statuses(results):
    return {(r["status"], int(r["bad"])) for r in results}


# Tables and predicates for the edge cases. IDs are 1..5.
CASES = """
:- ptx_id_domain(5).
:- ptx_table(root/1, [key([1])]).
:- ptx_table(label/2, [key([1])]).
:- ptx_table(edge_weight/3, [key([1, 2])]).

:- mode(not_root(+, -)).
:- ptx_id_inputs(not_root/2, [1]).
not_root(X, T) :- ( \\+ root(X) -> T = 1 ; T = 0 ).

:- mode(not_positive_product(+, +, -)).
not_positive_product(X, Y, T) :- ( \\+ ( Z is X * Y, Z > 0 ) -> T = 1 ; T = 0 ).

:- mode(weight(+, +, -)).
:- ptx_id_inputs(weight/3, [1, 2]).
weight(U, V, W) :- edge_weight(U, V, W).

:- mode(adjacent(+, +, -)).
:- ptx_id_inputs(adjacent/3, [1, 2]).
adjacent(U, V, T) :- ( edge_weight(U, V, _) -> T = 1 ; T = 0 ).

:- mode(has_weight(+, +, +, -)).
:- ptx_id_inputs(has_weight/4, [1, 2]).
has_weight(U, V, W, T) :- ( edge_weight(U, V, W) -> T = 1 ; T = 0 ).

:- mode(masked(+, +, -)).
masked(X, Y, R) :- ( X > 0 -> R is X * Y ; R = 0 ).

:- mode(cond_label(+, -)).
:- ptx_id_inputs(cond_label/2, [1]).
cond_label(X, T) :- ( label(X, L), L > 2 -> T = L ; T = 0 ).

:- mode(cond_product(+, +, -)).
cond_product(X, Y, T) :- ( X * Y > 0 -> T = 1 ; T = 0 ).

:- mode(then_fails(+, -)).
then_fails(X, T) :- ( X > 0 -> X > 10, T = 1 ; T = 0 ).

:- mode(sgn(+, -)).
sgn(X, S) :- X < 0, S = -1.
sgn(X, 0) :- X =:= 0.
sgn(X, 1) :- X > 0.

:- mode(by_tag(+, +, -)).
by_tag(0, Y, R) :- R is Y + 1.
by_tag(1, Y, R) :- R is Y * 2.

:- mode(mixed(+, +, -)).
mixed(X, Y, Z) :- Z is max(X, Y) - min(X, Y) + abs(X - Y) * sign(Y) - 3 * X.

:- mode(product3(+, +, +, -)).
product3(X, Y, W, Z) :- Z is X * Y * W.

:- mode(doubled_label(+, -)).
:- ptx_id_inputs(doubled_label/2, [1]).
doubled_label(X, D) :- label(X, L), twice(L, D).
twice(A, B) :- B is 2 * A.

:- mode(small(+, -)).
small(X, T) :- ( is_small(X) -> T = 1 ; T = 0 ).
is_small(X) :- X < 3.
is_small(X) :- X > 100.

:- mode(label_or_tag(+, +, -)).
:- ptx_id_inputs(label_or_tag/3, [1]).
label_or_tag(X, Tag, R) :- ( Tag =:= 0 -> label(X, R) ; R is Tag + 0 ).
"""

CASE_FACTS = ("root(1). label(1, 5). label(2, 1). label(4, 3). "
              "edge_weight(1, 2, 5). edge_weight(2, 3, 7). edge_weight(3, 3, -2). "
              "edge_weight(5, 1, 0).")
IDS = {}
ID_RANGE = [-1, 0, 1, 2, 3, 4, 5, 6, M + 1]


@unittest.skipUnless(HAVE_SWIPL, "needs swipl")
class NearTest(unittest.TestCase):
    """near/4: tree_distance/3 as a prior launch, then D =< K."""

    program = [DEFINITION, NEAR]

    def test_decl_tree(self):
        ids = list(range(-1, 10))
        rows = [[a, b, k] for a in ids for b in ids for k in (-1, 0, 1, 2, 3, 5)]
        rows += [[1, 2, M + 1], [-M - 5, 1, 1], [1, M, 2]]
        _rp, got, want = check(self, self.program, "near/4", tree_facts(DECL_TREE), rows)
        self.assertEqual(statuses(want), {("ok", 0), ("ok", 1), ("ok", 2), ("check_failed", 0)})
        # [dot] on #4528: an out-of-range ID is bad (its position), an
        # out-of-range number is check_failed.
        self.assertEqual([(g["status"], g["bad"]) for g in got[-3:]],
                         [("check_failed", 0), ("ok", 1), ("ok", 2)])

    def test_input_boundaries(self):
        # Checked on the values as given: a fractional or huge ID is bad,
        # a fractional or huge number is check_failed; IDs first.
        rows = [[2.5, 3, 1], [3, 2.0, 1], [2, 3, 1.5], [2, 3, M + 1], [2 ** 63, 3, 1],
                [-(2 ** 64), 3, 1], [9, 3, 2.5], [2, 3, -M]]
        _rp, got, _ = check(self, self.program, "near/4", tree_facts(DECL_TREE), rows)
        self.assertEqual([(g["status"], g["bad"]) for g in got],
                         [("ok", 1), ("ok", 2), ("check_failed", 0), ("check_failed", 0),
                          ("ok", 1), ("ok", 1), ("ok", 1), ("ok", 0)])

    def test_mixed_batch_through_prior_launch(self):
        # weighted_distance/4: tree_distance/3 first, then S is D * W.
        rows = [[4, 5, 3], [4, 7, -2], [9, 5, 1], [4, 0, 1], [4, 7, 4000000],
                [7, 7, M], [2, 3, M + 1], [4, 5, 0]]
        _rp, got, _ = check(self, self.program, "weighted_distance/4",
                            tree_facts(DECL_TREE), rows)
        self.assertEqual([(g["status"], g["bad"], g["outputs"]) for g in got],
                         [("ok", 0, [6]), ("ok", 0, [-10]), ("ok", 1, [0]), ("ok", 2, [0]),
                          ("check_failed", 0, [0]), ("ok", 0, [0]),
                          ("check_failed", 0, [0]), ("ok", 0, [0])])

    def test_depth_64_leaves(self):
        parents, left, right = two_leaves(64)
        rows = [[left, right, 127], [left, right, 128], [right, left, 128], [left, left, 0],
                [1, right, 64], [left, len(parents) + 1, 1]]
        _rp, got, want = check(self, self.program, "near/4", tree_facts(parents), rows)
        self.assertEqual([g["outputs"] for g in got[:4]], [[0], [1], [1], [1]])
        self.assertEqual(got[5]["bad"], 2)

    def test_random_tree(self):
        parents = random_tree(255, 7)
        rng = random.Random(11)
        rows = [[rng.randint(-2, 258), rng.randint(-2, 258), rng.randint(-1, 20)]
                for _ in range(400)]
        check(self, self.program, "near/4", tree_facts(parents), rows)

    def test_load_check_refuses_two_parents(self):
        facts = tree_facts(DECL_TREE) + " parent(5, 3)."
        with self.assertRaises(R.Refused) as cm:
            R.lower(self.program, "near/4", facts)
        self.assertIn("at_most_one(parent/2", str(cm.exception))

    def test_load_check_refuses_root_with_parent(self):
        facts = tree_facts(DECL_TREE) + " root(4)."
        with self.assertRaises(R.Refused) as cm:
            R.lower(self.program, "near/4", facts)
        self.assertIn("disjoint_keys(root/1,parent/2)", str(cm.exception))

    def test_named_op_refuses_two_roots(self):
        # Passes the listed checks (each key once, keys disjoint), but
        # tree_distance/3's op needs one tree: its own data check refuses.
        facts = tree_facts(DECL_TREE) + " root(8)."
        with self.assertRaises(R.Refused) as cm:
            R.lower(self.program, "near/4", facts)
        self.assertIn("named_op_data(tree_distance/3", str(cm.exception))

    def test_kernel_shape(self):
        export = R.lower(self.program, "near/4", tree_facts(DECL_TREE))
        self.assertEqual(export["inputs"], ["in_1", "in_2", "in_3", "p1_out3", "prior_ok"])
        self.assertEqual(export["outputs"], ["out_4", "bad"])
        self.assertEqual([p["predicate"] for p in export["priors"]], ["tree_distance/3"])
        self.assertEqual(export["case"]["decls"]["tables"], [])
        self.assertIn("load_check(at_most_one(parent/2,key([1])))", export["checked"])


@unittest.skipUnless(HAVE_SWIPL, "needs swipl")
class EdgeCaseTest(unittest.TestCase):
    """dot's cases, and the other S1-S3 shapes."""

    def run_case(self, predicate, rows):
        return check(self, [], predicate, CASE_FACTS, rows, program_text=CASES, options=IDS)

    def test_negation_of_fail_and_of_bad(self):
        _rp, got, _ = self.run_case("not_root/2", [[x] for x in ID_RANGE[:-1]])
        by_x = dict(zip(ID_RANGE, got))
        self.assertEqual(by_x[1]["outputs"], [0])      # root(1) holds
        self.assertEqual(by_x[2]["outputs"], [1])      # \+ of a logical fail
        self.assertEqual(by_x[6]["bad"], 1)            # \+ of bad: passes through
        self.assertEqual(by_x[0]["bad"], 1)

    def test_negation_of_check_failed(self):
        rows = [[4000, 4000], [5000, 5000], [-5000, 5000], [0, 9], [-1, 2]]
        _rp, got, _ = self.run_case("not_positive_product/3", rows)
        self.assertEqual([g["status"] for g in got],
                         ["ok", "check_failed", "check_failed", "ok", "ok"])
        self.assertEqual(got[0]["outputs"], [0])
        self.assertEqual(got[4]["outputs"], [1])

    def test_missing_key_is_fail_not_bad(self):
        rows = [[u, v] for u in ID_RANGE for v in ID_RANGE]
        _rp, got, _ = self.run_case("weight/3", rows)
        by = {tuple(r): g for r, g in zip(rows, got)}
        self.assertEqual(by[(1, 2)]["outputs"], [5])
        self.assertEqual(by[(3, 3)]["outputs"], [-2])
        self.assertEqual(by[(2, 1)]["status"], "fail")       # valid IDs, no fact
        self.assertEqual(by[(6, 1)]["bad"], 1)
        self.assertEqual(by[(1, 0)]["bad"], 2)
        self.assertEqual(by[(0, 0)]["bad"], 1)               # the first key wins

    def test_two_key_membership_and_bound_column(self):
        rows = [[u, v] for u in ID_RANGE for v in ID_RANGE]
        self.run_case("adjacent/3", rows)
        rows3 = [[u, v, w] for u in (1, 2, 3, 5, 7) for v in (1, 2, 3) for w in (-2, 0, 5, 7)]
        self.run_case("has_weight/4", rows3)

    def test_untaken_branch_is_masked(self):
        rows = [[-5000, 10000], [5000, 10000], [3, -4], [0, M], [1, M], [-1, M]]
        _rp, got, _ = self.run_case("masked/3", rows)
        self.assertEqual([g["status"] for g in got],
                         ["ok", "check_failed", "ok", "ok", "ok", "ok"])
        self.assertEqual(got[0]["outputs"], [0])
        self.assertEqual(got[2]["outputs"], [-12])
        self.assertEqual(got[4]["outputs"], [M])

    def test_if_then_else_condition_statuses(self):
        # The condition succeeds, fails (no label, or a label =< 2), or is bad.
        _rp, got, _ = self.run_case("cond_label/2", [[x] for x in ID_RANGE])
        by_x = dict(zip(ID_RANGE, got))
        self.assertEqual(by_x[1]["outputs"], [5])      # Then
        self.assertEqual(by_x[2]["outputs"], [0])      # Else (label 1 =< 2)
        self.assertEqual(by_x[3]["outputs"], [0])      # Else (no label)
        self.assertEqual(by_x[6]["bad"], 1)            # neither: bad
        self.assertEqual(by_x[M + 1]["bad"], 1)        # a declared ID, out of range
        # The condition ends with a failed check: neither branch.
        _rp, got, _ = self.run_case("cond_product/3", [[5000, 5000], [2, 3], [-2, 3]])
        self.assertEqual([g["status"] for g in got], ["check_failed", "ok", "ok"])
        # The condition succeeds and Then fails: the row fails; Else never runs.
        _rp, got, _ = self.run_case("then_fails/2", [[5], [20], [-3]])
        self.assertEqual([g["status"] for g in got], ["fail", "ok", "ok"])
        self.assertEqual(got[2]["outputs"], [0])

    def test_exclusive_clauses(self):
        _rp, got, _ = self.run_case("sgn/2", [[x] for x in (-M, -7, -1, 0, 1, 9, M)])
        self.assertEqual([g["outputs"][0] for g in got], [-1, -1, -1, 0, 1, 1, 1])
        rows = [[t, y] for t in (-1, 0, 1, 2) for y in (-3, 0, 5, M // 2, M)]
        _rp, got, _ = self.run_case("by_tag/3", rows)
        self.assertIn("fail", {g["status"] for g in got})
        self.assertIn("check_failed", {g["status"] for g in got})

    def test_arithmetic(self):
        vals = [-M, -4097, -1, 0, 1, 7, 4096, M]
        self.run_case("mixed/3", [[x, y] for x in vals for y in vals])
        rows = [[4096, 4096, 1], [4096, 4097, 1], [-4096, 4096, 1], [4096, 4096, -1],
                [64, 64, 4096], [64, 64, 4097], [0, M, M], [-3, -5, -7], [M, 1, 1]]
        _rp, got, _ = self.run_case("product3/4", rows)
        self.assertEqual([g["status"] for g in got],
                         ["ok", "check_failed", "ok", "ok", "ok", "check_failed", "ok", "ok", "ok"])
        self.assertEqual(got[0]["outputs"], [M])
        self.assertEqual(got[7]["outputs"], [-105])

    def test_inlined_callees(self):
        self.run_case("doubled_label/2", [[x] for x in ID_RANGE])
        self.run_case("small/2", [[x] for x in (-5, 2, 3, 50, 100, 101, M)])
        rows = [[x, t] for x in ID_RANGE for t in (0, 1, -4)]
        self.run_case("label_or_tag/3", rows)


@unittest.skipUnless(HAVE_SWIPL, "needs swipl")
class RefusalTest(unittest.TestCase):
    """What this slice does not lower is refused, with the reason."""

    def refused(self, predicate, text, facts=CASE_FACTS):
        with self.assertRaises(R.Refused) as cm:
            R.lower([], predicate, facts, program_text=CASES + text, options=IDS)
        return str(cm.exception)

    def test_key_not_an_input(self):
        msg = self.refused("chain/2", ":- mode(chain(+, -)).\n"
                           ":- ptx_id_inputs(chain/2, [1]).\n"
                           "chain(X, Y) :- label(X, L), label(L, Y).\n")
        self.assertIn("key_not_a_declared_id_input(label/2,1)", msg)

    def test_key_must_be_a_declared_id(self):
        msg = self.refused("lab/2", ":- mode(lab(+, -)).\nlab(X, Y) :- label(X, Y).\n")
        self.assertIn("key_not_a_declared_id_input(label/2,1)", msg)

    def test_id_domain_sources_must_agree(self):
        with self.assertRaises(R.Refused) as cm:
            R.lower([], "weight/3", CASE_FACTS, program_text=CASES, options={"ids": 6})
        self.assertIn("id_domains_disagree", str(cm.exception))

    def test_no_id_domain(self):
        text = CASES.replace(":- ptx_id_domain(5).", "")
        with self.assertRaises(R.Refused) as cm:
            R.lower([], "weight/3", CASE_FACTS, program_text=text)
        self.assertIn("no_id_domain", str(cm.exception))

    def test_recursion_and_aggregate(self):
        # Without the named method, tree_distance/3 would be inlined: refused.
        text = (NEAR.read_text().replace(":- ptx_named(tree_distance/3).", ""))
        with self.assertRaises(R.Refused) as cm:
            R.lower([DEFINITION], "near/4", tree_facts(DECL_TREE), program_text=text,
                    options={"ids": 7})
        self.assertIn("not_in_this_slice", str(cm.exception))

    def test_classifier_refusal(self):
        msg = self.refused("overlap/2", ":- mode(overlap(+, -)).\n"
                           "overlap(X, 1) :- X > 0.\noverlap(X, 2) :- X > 5.\n")
        self.assertIn("classifier(refused(", msg)

    def test_not_exact_fact(self):
        msg = self.refused("weight/3", "", facts=CASE_FACTS + f" edge_weight(4, 4, {M + 1}).")
        self.assertIn("not_exact", msg)


try:
    import torch

    HAVE_TORCH = True
except ImportError:
    HAVE_TORCH = False


@unittest.skipUnless(HAVE_SWIPL and HAVE_TORCH, "needs swipl and torch")
class TorchOpTest(unittest.TestCase):
    """RowPredicateOp on CPU tensors: the same composition as run_cpu, in
    tensor ops (the CUDA path runs these on the device)."""

    def same_as_run_cpu(self, export, rows):
        op = R.RowPredicateOp(export)
        outs, bad, status = op(torch.tensor(rows, dtype=torch.int64))
        got = [{"status": R.STATUS_NAMES[int(s)], "outputs": o, "bad": int(b)}
               for o, b, s in zip(outs.tolist(), bad.tolist(), status.tolist())]
        want = op.rp.run_cpu(rows)
        self.assertEqual(got, want)
        self.assertEqual(outs.dtype, torch.int32)

    def test_near(self):
        export = R.lower([DEFINITION, NEAR], "near/4", tree_facts(DECL_TREE))
        rows = [[a, b, k] for a in (-1, 0, 1, 4, 7, 8) for b in (0, 2, 5, 9) for k in (0, 2)]
        rows += [[1, 2, M + 1], [-M - 5, 1, 1]]
        self.same_as_run_cpu(export, rows)

    def test_edge_cases(self):
        for pred, rows in (("weight/3", [[u, v] for u in ID_RANGE for v in ID_RANGE]),
                           ("masked/3", [[-5000, 10000], [5000, 10000], [3, -4]]),
                           ("cond_label/2", [[x] for x in ID_RANGE])):
            export = R.lower([], pred, CASE_FACTS, program_text=CASES, options=IDS)
            self.same_as_run_cpu(export, rows)

    def test_float_inputs_refused(self):
        export = R.lower([], "weight/3", CASE_FACTS, program_text=CASES, options=IDS)
        with self.assertRaises(TypeError):
            R.RowPredicateOp(export)(torch.zeros((1, 2)))

    def test_wide_unsigned_refused(self):
        # A uint64 2^64 - 1 would wrap to -1 if narrowed to int64 first.
        if not hasattr(torch, "uint64"):
            self.skipTest("this torch has no uint64")
        export = R.lower([], "weight/3", CASE_FACTS, program_text=CASES, options=IDS)
        with self.assertRaises(TypeError):
            R.RowPredicateOp(export)(torch.zeros((1, 2), dtype=torch.uint64))

    def test_input_boundaries(self):
        export = R.lower([DEFINITION, NEAR], "near/4", tree_facts(DECL_TREE))
        self.same_as_run_cpu(export, [[2 ** 63 - 1, 3, 1], [-(2 ** 63), 3, 1], [2, 3, M + 1],
                                      [2, 3, -M], [9, 0, 1], [3, 0, M + 9]])
        export = R.lower([DEFINITION, NEAR], "weighted_distance/4", tree_facts(DECL_TREE))
        self.same_as_run_cpu(export, [[4, 5, 3], [9, 5, 1], [4, 7, 4000000], [2, 3, M + 1]])


@unittest.skipUnless(HAVE_SWIPL and shutil.which("ptxas"), "needs swipl and ptxas")
class PtxasTest(unittest.TestCase):
    def test_assembles(self):
        export = R.lower([DEFINITION, NEAR], "near/4", tree_facts(DECL_TREE))
        for exp in (export, R.lower([], "weight/3", CASE_FACTS, program_text=CASES, options=IDS)):
            ptx = R.RowPredicate(exp).ptx
            with tempfile.TemporaryDirectory() as d:
                src = Path(d) / "k.ptx"
                src.write_text(ptx)
                subprocess.run(["ptxas", "-arch=sm_75", str(src), "-o", str(Path(d) / "k.cubin")],
                               check=True)


if __name__ == "__main__":
    unittest.main()
