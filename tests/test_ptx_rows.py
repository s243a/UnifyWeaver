#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Slices 2 to 4 of PTX_PREDICATE_BODIES.md: row kernels compiled from clauses.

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
* slice 3, bounded linear recursion unrolled to its bound: the parent
  walk of ``examples/ptx_rows/tree_walk.pl`` (``depth_of/2`` and
  ``walk/5``) against SWI and against the addendum's definition
  (``tree_distance_row/3``), on the 7-node tree, a 255-node tree and the
  depth-64 leaves, with ``incomplete`` exactly for the rows whose nodes
  are deeper than the bound; trees that fail ``valid_tree/0`` are refused
  when they load; dot's pin from #4528: ``\\+`` of ``incomplete`` (and an
  if-then-else whose condition ends ``incomplete``) passes the status
  through, and a recursion in an untaken branch is masked;
* looped passes (note §8): the walk as passes of ``L`` levels with a
  carried state, against SWI and a pass model, [dot]'s four-pass fixture,
  the recursions §8.2 leaves unrolled, the op's fixed passes and its
  checked wrapper;
* slice 4, aggregates (note §10): ``count``, ``sum``, ``max`` and ``min``
  over table scans, joins padded on both sides, overlapping clauses (every
  proof counts), control inside the goal and errors in SWI's order; the
  addendum's ``tree_distance/3`` lowered from its clauses against SWI, the
  definition and the builder and ancestry kernels, and ``near/4`` with
  and without its named method;
* lists that stay in the row (notes §10.8 to §10.10): ``length/2``, ``nth0/3``
  and ``nth1/3``, lists of flat terms such as ``Y-D``, ``foldl/4``, and
  ``member/2`` and ``memberchk/2`` (note §10.10);
* lists passed between predicates (note §10.12): a helper that builds one, one
  that is given one, clauses and branches that each build one;
* the PTX assembles with ``ptxas`` (when available).

GPU checks are in ``examples/ptx_rows/gpu_check.py``.

    python3 -m unittest tests/test_ptx_rows.py -v
"""

from __future__ import annotations

import json
import math
import random
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src" / "unifyweaver" / "targets"))

from wam_circuit_py import ptx_codegen as C  # noqa: E402
from wam_circuit_py import ptx_rows as R  # noqa: E402

DEFINITION = REPO_ROOT / "examples" / "ptx_tree_distance" / "tree_distance_definition.pl"
NEAR = REPO_ROOT / "examples" / "ptx_rows" / "near.pl"
WALK = REPO_ROOT / "examples" / "ptx_rows" / "tree_walk.pl"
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


def walk_text(max_depth=64):
    """tree_walk.pl with both recursions bounded by max_depth."""
    return WALK.read_text().replace("max_depth(64)", f"max_depth({max_depth})")


def depths(parents):
    """depth[i] of node i + 1, for parents[i] = parent of node i + 1 (0: root)."""
    out = []
    for i in range(len(parents)):
        d, p = 0, parents[i]
        while p:
            d, p = d + 1, parents[p - 1]
        out.append(d)
    return out


def definition_rows(facts, rows):
    """The addendum's tree_distance_row/3 in SWI, and valid_tree/0, per row:
    {"bad": p} or {"dist": d}."""
    pairs = ",".join(f"[{a},{b}]" for a, b in rows)
    goal = (
        f"consult('{DEFINITION}'), "
        f"forall(member(F, [{facts.replace('. ', ', ').rstrip('.')}]), assertz(F)), "
        f"( valid_tree -> writeln(valid) ; writeln(invalid) ), "
        f"forall(member([A, B], [{pairs}]), "
        f"( tree_distance_row(A, B, R) -> print(R), nl ; writeln(none) ))"
    )
    done = subprocess.run(["swipl", "-q", "-g", goal, "-t", "halt"],
                          capture_output=True, text=True, check=True)
    lines = done.stdout.split()
    return lines[0] == "valid", lines[1:]


def as_definition(result):
    """A row result in the definition's terms: bad(P), dist(D) or the status."""
    if result["status"] == "ok" and int(result["bad"]):
        return f"bad({int(result['bad'])})"
    if result["status"] == "ok":
        return f"dist({int(result['outputs'][0])})"
    return result["status"]


@unittest.skipUnless(HAVE_SWIPL, "needs swipl")
class WalkTest(unittest.TestCase):
    """Slice 3: the parent-walk tier of tree_distance/3, written as clauses
    (examples/ptx_rows/tree_walk.pl) and unrolled to its declared bound."""

    def against_definition(self, parents, rows, max_depth=64):
        facts = tree_facts(parents)
        _rp, got, _want = check(self, [], "walk_distance/3", facts, rows,
                                program_text=walk_text(max_depth))
        valid, want = definition_rows(facts, rows)
        self.assertTrue(valid)
        d = depths(parents)
        n = len(parents)
        for r, g, w in zip(rows, got, want):
            deep = any(1 <= x <= n and d[x - 1] > max_depth for x in r) and \
                all(1 <= x <= n for x in r)
            if deep:
                # A node deeper than the bound: the walk can't finish.
                self.assertEqual(g["status"], "incomplete", (r, g, w))
            else:
                self.assertEqual(as_definition(g), w, r)
        return got

    def test_decl_tree(self):
        ids = list(range(-1, 10))
        got = self.against_definition(DECL_TREE, [[a, b] for a in ids for b in ids])
        self.assertEqual({as_definition(g) for g in got} - {"bad(1)", "bad(2)"},
                         {f"dist({k})" for k in range(6)})

    def test_bound_cuts_deep_rows(self):
        # Node 7 has depth 3: with the bound at 2, every row with node 7
        # is incomplete, and only those.
        ids = list(range(0, 9))
        got = self.against_definition(DECL_TREE, [[a, b] for a in ids for b in ids],
                                      max_depth=2)
        self.assertIn("incomplete", {g["status"] for g in got})

    def test_bound_zero(self):
        # max_depth(0): only the root's own rows finish.
        got = self.against_definition(DECL_TREE, [[a, b] for a in range(1, 8)
                                                  for b in range(1, 8)], max_depth=0)
        self.assertEqual(sum(g["status"] == "ok" for g in got), 1)

    def test_random_tree(self):
        parents = random_tree(255, 7)
        rng = random.Random(11)
        rows = [[rng.randint(-2, 258), rng.randint(-2, 258)] for _ in range(300)]
        rows += [[a, b] for a in (1, 2, 128, 255) for b in (1, 77, 254, 255)]
        self.against_definition(parents, rows)

    def test_depth_64_leaves(self):
        parents, left, right = two_leaves(64)
        rows = [[left, right], [right, left], [left, left], [1, right], [left, 2],
                [left, len(parents) + 1]]
        got = self.against_definition(parents, rows)
        self.assertEqual([as_definition(g) for g in got],
                         ["dist(128)", "dist(128)", "dist(0)", "dist(64)", "dist(63)", "bad(2)"])
        # One level less: the leaves no longer fit.
        got = self.against_definition(parents, rows, max_depth=63)
        self.assertEqual([g["status"] for g in got[:4]], ["incomplete"] * 4)

    def test_invalid_trees_refused_when_loaded(self):
        # Each fails valid_tree/0 in SWI and is refused when it loads: by
        # the tree check, or first by parent/2's key check.
        tree = "tree(root/1,parent/2)"
        cases = [
            ("root(1). root(2). parent(3, 1).", tree, "roots([1,2])"),
            ("root(1). parent(1, 2). parent(2, 1).", tree, "root_has_parent(parent(1,2))"),
            ("root(1). parent(2, 1). parent(3, 1). parent(3, 2).",
             "at_most_one(parent/2,key([1]))", ""),
            ("root(1). parent(2, 1). parent(3, 3).", tree, "own_parent(parent(3,3))"),
            ("root(1). parent(2, 1). parent(3, 4).", tree, "not_a_node(parent(3,4))"),
            ("root(1). parent(2, 1). parent(3, 4). parent(4, 3).", tree, "cycle([3,4])"),
        ]
        for facts, check_name, witness in cases:
            valid, _ = definition_rows(facts, [])
            self.assertFalse(valid, facts)
            with self.assertRaises(R.Refused, msg=facts) as cm:
                R.lower([], "walk_distance/3", facts, program_text=walk_text())
            self.assertIn(check_name, str(cm.exception))
            self.assertIn(witness, str(cm.exception))
        # A valid tree whose nodes are not the rows 1..N: refused too, as
        # the ID domain is its node count (addendum section 3.2).
        with self.assertRaises(R.Refused) as cm:
            R.lower([], "walk_distance/3", "root(1). parent(2, 1). parent(4, 2).",
                    program_text=walk_text())
        self.assertIn("not_dense(4)", str(cm.exception))

    def test_duplicate_root_fact_refused(self):
        # [dot] on #4531: one root fact, so a root(1) in the program and
        # another in the loaded facts is refused, not counted as one root.
        with self.assertRaises(R.Refused) as cm:
            R.lower([], "walk_distance/3", tree_facts(DECL_TREE),
                    program_text=walk_text() + "\nroot(1).\n")
        self.assertIn("roots([1,1])", str(cm.exception))

    def test_kernel_shape(self):
        export = R.lower([], "walk_distance/3", tree_facts(DECL_TREE),
                         program_text=walk_text(2))
        self.assertEqual(export["ids"], 7)
        self.assertIn("load_check(tree(root/1,parent/2))", export["checked"])
        inc = [op for op in export["case"]["ops"] if op.get("out") == "incomplete"]
        self.assertEqual(len(inc), 1)
        self.assertTrue(inc[0]["terms"])          # raised by the calls past the bound


# dot's pin on #4528: \+ of incomplete, with this first incomplete producer.
INCOMPLETE = """
:- ptx_id_domain(9).
:- ptx_table(root/1, [key([1])]).
:- ptx_table(parent/2, [key([1]), ids([2])]).
:- ptx_bound(reaches_root/1, max_depth(3)).

reaches_root(X) :- root(X).
reaches_root(X) :- parent(X, P), reaches_root(P).

:- mode(no_root_path(+, -)).
:- ptx_id_inputs(no_root_path/2, [1]).
no_root_path(X, T) :- ( \\+ reaches_root(X) -> T = 1 ; T = 0 ).

:- mode(root_path(+, -)).
:- ptx_id_inputs(root_path/2, [1]).
root_path(X, T) :- ( reaches_root(X) -> T = 1 ; T = 0 ).

:- mode(guarded(+, -)).
:- ptx_id_inputs(guarded/2, [1]).
guarded(X, T) :- ( X > 3 -> T = 0 ; reaches_root(X) -> T = 1 ; T = 2 ).

:- mode(reached(+)).
:- ptx_id_inputs(reached/1, [1]).
reached(X) :- reaches_root(X).

% [dot] on #4531: overlapping all-bound tests in both clause orders.
:- ptx_table(mark/1, [key([1])]).
:- ptx_bound(marked_up/1, max_depth(3)).
:- ptx_bound(up_marked/1, max_depth(3)).

marked_up(X) :- mark(X).                         % success first
marked_up(X) :- parent(X, P), marked_up(P).

up_marked(X) :- parent(X, P), up_marked(P).      % recursion first
up_marked(X) :- mark(X).

:- mode(success_first(+)).
:- ptx_id_inputs(success_first/1, [1]).
success_first(X) :- marked_up(X).

:- mode(recursion_first(+)).
:- ptx_id_inputs(recursion_first/1, [1]).
recursion_first(X) :- up_marked(X).
"""
# A chain 1 <- 2 <- ... <- 7 (node k has depth k - 1), and node 9 whose
# parent 8 has neither a parent nor a root fact.
INCOMPLETE_FACTS = ("root(1). parent(2, 1). parent(3, 2). parent(4, 3). parent(5, 4). "
                    "parent(6, 5). parent(7, 6). parent(9, 8). mark(1). mark(7).")


@unittest.skipUnless(HAVE_SWIPL, "needs swipl")
class IncompleteTest(unittest.TestCase):
    """incomplete through negation and if-then-else ([dot] on #4528)."""

    xs = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]

    def run_case(self, predicate):
        _rp, got, _ = check(self, [], predicate, INCOMPLETE_FACTS,
                            [[x] for x in self.xs], program_text=INCOMPLETE)
        return {x: (g["status"], int(g["bad"]), g["outputs"]) for x, g in zip(self.xs, got)}

    def test_negation_passes_incomplete_through(self):
        by = self.run_case("no_root_path/2")
        self.assertEqual(by[4], ("ok", 0, [0]))            # depth 3: reaches the root
        for x in (5, 6, 7):                                # deeper than the bound
            self.assertEqual(by[x][0], "incomplete")       # never turned into T = 1
        self.assertEqual(by[8], ("ok", 0, [1]))            # \+ of a logical fail
        self.assertEqual(by[9], ("ok", 0, [1]))
        self.assertEqual(by[0][1], 1)                      # bad passes through too
        self.assertEqual(by[10][1], 1)

    def test_condition_incomplete_takes_neither_branch(self):
        by = self.run_case("root_path/2")
        self.assertEqual([by[x][0] for x in (5, 6, 7)], ["incomplete"] * 3)
        self.assertEqual(by[1], ("ok", 0, [1]))
        self.assertEqual(by[8], ("ok", 0, [0]))

    def test_untaken_branch_is_masked(self):
        by = self.run_case("guarded/2")
        self.assertEqual([by[x] for x in (5, 6, 7)], [("ok", 0, [0])] * 3)
        self.assertEqual(by[3], ("ok", 0, [1]))

    def test_clause_order_success_first(self):
        # A marked node answers before its recursion; past the bound
        # otherwise. Node k has depth k - 1; nodes 1 and 7 are marked.
        by = self.run_case("success_first/1")
        self.assertEqual([by[x][0] for x in range(1, 8)],
                         ["ok", "ok", "ok", "ok", "incomplete", "incomplete", "ok"])

    def test_clause_order_recursion_first(self):
        # A live recursion past the bound is incomplete even where the later
        # clause, mark(7), would succeed: the row contract is first answer
        # within the bound, not SWI's unbounded search (which says yes).
        by = self.run_case("recursion_first/1")
        self.assertEqual([by[x][0] for x in range(1, 8)],
                         ["ok", "ok", "ok", "ok", "incomplete", "incomplete", "incomplete"])
        self.assertEqual(by[9][0], "fail")             # 9 -> 8: no parent, no mark

    def test_test_predicate(self):
        by = self.run_case("reached/1")
        self.assertEqual([by[x][0] for x in self.xs],
                         ["ok", "ok", "ok", "ok", "ok", "incomplete", "incomplete",
                          "incomplete", "fail", "fail", "ok"])


@unittest.skipUnless(HAVE_SWIPL, "needs swipl")
class IdColumnTest(unittest.TestCase):
    """ids(Ps): a column of IDs may be a key; its values are checked."""

    text = CASES + (":- ptx_table(next/2, [key([1]), ids([2])]).\n"
                    ":- mode(hop2(+, -)).\n:- ptx_id_inputs(hop2/2, [1]).\n"
                    "hop2(X, Y) :- next(X, Z), next(Z, Y).\n")

    def test_two_hops(self):
        facts = CASE_FACTS + " next(1, 2). next(2, 3). next(3, 3). next(5, 4)."
        _rp, got, _ = check(self, [], "hop2/2", facts, [[x] for x in ID_RANGE],
                            program_text=self.text, options=IDS)
        by = dict(zip(ID_RANGE, got))
        self.assertEqual(by[1]["outputs"], [3])
        self.assertEqual(by[5]["status"], "fail")          # next(4, _) is missing
        self.assertEqual(by[6]["bad"], 1)

    def test_value_outside_ids_refused(self):
        facts = CASE_FACTS + " next(1, 2). next(2, 6)."
        with self.assertRaises(R.Refused) as cm:
            R.lower([], "hop2/2", facts, program_text=self.text, options=IDS)
        self.assertIn("id_column_outside_ids(next/2,next(2,6),5)", str(cm.exception))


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

    def test_generic_tree_distance_needs_id_column(self):
        # Without the named method, tree_distance/3 is inlined (slice 4);
        # its walk's keys come from parent/2's second column, which must
        # be declared to hold IDs.
        text = (NEAR.read_text().replace(":- ptx_named(tree_distance/3).", ""))
        with self.assertRaises(R.Refused) as cm:
            R.lower([DEFINITION], "near/4", tree_facts(DECL_TREE), program_text=text,
                    options={"ids": 7})
        self.assertIn("key_not_a_declared_id_input(root/1,1)", str(cm.exception))

    def test_classifier_refusal(self):
        msg = self.refused("overlap/2", ":- mode(overlap(+, -)).\n"
                           "overlap(X, 1) :- X > 0.\noverlap(X, 2) :- X > 5.\n")
        self.assertIn("classifier(refused(", msg)

    def test_not_exact_fact(self):
        msg = self.refused("weight/3", "", facts=CASE_FACTS + f" edge_weight(4, 4, {M + 1}).")
        self.assertIn("not_exact", msg)


# Slice 4 (note S5): aggregates over an enumeration bounded per row. IDs
# are 1..6; likes/3 holds up to three facts per person, in this order.
AGG = """
:- ptx_id_domain(6).
:- ptx_table(likes/3, [max_answers(3), ids([2])]).
:- ptx_table(root/1, [key([1])]).
:- ptx_table(parent/2, [key([1]), ids([2])]).

:- mode(liked(+, -)).
:- ptx_id_inputs(liked/2, [1]).
liked(X, C) :- aggregate_all(count, likes(X, _, _), C).

:- mode(total(+, -)).
:- ptx_id_inputs(total/2, [1]).
total(X, S) :- aggregate_all(sum(W * 2 + 1), likes(X, _, W), S).

:- mode(best(+, -)).
:- ptx_id_inputs(best/2, [1]).
best(X, M) :- aggregate_all(max(W), likes(X, _, W), M).

:- mode(worst(+, -)).
:- ptx_id_inputs(worst/2, [1]).
worst(X, M) :- aggregate_all(min(V), ( likes(X, _, W), V is W - 1 ), M).

:- mode(likes_n(+, +, -)).
:- ptx_id_inputs(likes_n/3, [1]).
likes_n(X, N, T) :- ( aggregate_all(count, likes(X, _, _), N) -> T = 1 ; T = 0 ).

% Both sides of the join are padded: people with fewer than three facts
% must not match each other's missing slots ([dot], note S5).
:- mode(common(+, +, -)).
:- ptx_id_inputs(common/3, [1, 2]).
common(X, Y, C) :- aggregate_all(count, ( likes(X, Z, _), likes(Y, Z, _) ), C).

:- mode(mutual(+, -)).
:- ptx_id_inputs(mutual/2, [1]).
mutual(X, C) :- aggregate_all(count, ( likes(X, Y, _), likes(Y, X, _) ), C).

% Every proof counts: two clauses that both hold count twice.
:- mode(proofs(+, -)).
:- ptx_id_inputs(proofs/2, [1]).
proofs(X, C) :- aggregate_all(count, fond(X, _), C).
fond(X, Y) :- likes(X, Y, W), W > 0.
fond(X, Y) :- likes(X, Y, _), Y =:= X.

% if-then-else, negation and a nested aggregate inside the goal.
:- mode(control(+, -)).
:- ptx_id_inputs(control/2, [1]).
control(X, S) :-
    aggregate_all(sum(V),
                  ( likes(X, Y, W),
                    ( W > 2 -> V = W ; \\+ root(Y) -> V = 100 ; V = -1 ) ),
                  S).

:- mode(popular(+, -)).
:- ptx_id_inputs(popular/2, [1]).
popular(X, C) :-
    aggregate_all(count, ( likes(X, Y, _), aggregate_all(count, likes(Y, _, _), K), K >= 2 ), C).

% Declared ID inputs are checked before anything runs, so an unknown Z
% is bad even when no fact of X reaches Z's key.
:- mode(reach_bad(+, +, -)).
:- ptx_id_inputs(reach_bad/3, [1, 2]).
reach_bad(X, Z, C) :- aggregate_all(count, ( likes(X, Y, _), likes(Z, Y, _) ), C).

% A bounded walk inside the count: incomplete past the bound, before
% any answer; bad only for rows whose walk reaches the key.
:- ptx_bound(up/2, max_depth(2)).
up(X, A) :- root(X), A = X.
up(X, A) :- parent(X, P), up(P, A).

:- mode(above(+, -)).
:- ptx_id_inputs(above/2, [1]).
above(X, C) :- aggregate_all(count, anc2(X, _), C).
:- ptx_bound(anc2/2, max_depth(2)).
anc2(X, X).
anc2(X, A) :- parent(X, P), anc2(P, A).

:- mode(root_then(+, +, -)).
:- ptx_id_inputs(root_then/3, [1, 2]).
root_then(X, Z, C) :- aggregate_all(count, ( up(X, A), likes(Z, A, _) ), C).

% Running sums are checked, as SWI's are: each term is exact, but a
% third 6,000,000 takes the sum past 2^24, which is check_failed.
:- mode(big_total(+, -)).
:- ptx_id_inputs(big_total/2, [1]).
big_total(X, S) :- aggregate_all(sum(6000000), likes(X, _, _), S).

% The first error in SWI's order wins: for person 4 the walk passes its
% bound before (walk_first) or after (pairs_first) the running sum passes
% 2^24.
:- mode(walk_first(+, -)).
:- ptx_id_inputs(walk_first/2, [1]).
walk_first(X, S) :- aggregate_all(sum(9000000), wf(X), S).
wf(X) :- up(X, _).
wf(X) :- likes(X, _, _), likes(X, _, _).

:- mode(pairs_first(+, -)).
:- ptx_id_inputs(pairs_first/2, [1]).
pairs_first(X, S) :- aggregate_all(sum(9000000), pf(X), S).
pf(X) :- likes(X, _, _), likes(X, _, _).
pf(X) :- up(X, _).

% [dot] on e9bd5bd: a proof that reaches the sum after the walk has
% passed its bound must not count, even a bare fact with no goal of its
% own (the row is incomplete, not check_failed). And a scan's later slots
% after an earlier slot's proof ended the aggregate.
late(W) :- up(4, _), W = 1.
late(9000000).
late(8000000).

:- mode(total_after(+, -)).
total_after(_, S) :- aggregate_all(sum(W), late(W), S).

:- ptx_table(bigw/2, [max_answers(2)]).
tail(W, V) :- W > 8500000, up(4, _), V = W.
tail(W, W) :- W < 8500000.

:- mode(scan_after(+, -)).
scan_after(_, S) :- aggregate_all(sum(V), ( bigw(1, W), tail(W, V) ), S).

% [dot] on #4543: an intermediate built from constants only is still
% checked, when it runs (in a branch: only for the rows that take it).
w3(X) :- X = 9000000.
w3(X) :- X = 8000000.
w3(X) :- X = -8000000.

:- mode(cancel_top(+, -)).
cancel_top(_, S) :- aggregate_all(sum(W), w3(W), S).

:- mode(cancel(+, -)).
cancel(X, S) :- ( X > 0 -> aggregate_all(sum(W), w3(W), S) ; S = 0 ).

:- mode(folded(+, -)).
folded(X, Y) :- ( X > 0 -> Y is 9000000 + 8000000 - 8000000 ; Y = 0 ).

% The result unifies: an integer constant is compared as a term.
:- mode(two(+, -)).
:- ptx_id_inputs(two/2, [1]).
two(X, T) :- ( aggregate_all(count, likes(X, _, _), 2) -> T = 1 ; T = 0 ).
"""
# 1 likes 2, 3, 4; 2 likes 1, 2 (twice: a duplicate fact counts twice);
# 3 likes 3; 4 likes 1, 2; 5 likes nobody. A chain 1 <- 2 <- 3 <- 4 for the
# walks (4 is deeper than the bound 2), with 5 and 6 under the root.
AGG_FACTS = ("likes(1, 2, 5). likes(1, 3, -2). likes(1, 4, 7). likes(2, 1, 3). "
             "likes(2, 2, 1). likes(2, 2, 1). likes(3, 3, 1). likes(4, 1, 0). "
             "likes(4, 2, 2). likes(6, 1, 1). bigw(1, 9000000). bigw(1, 8000000). "
             "root(1). parent(2, 1). parent(3, 2). parent(4, 3). parent(5, 1). parent(6, 1).")
AGG_IDS = [-1, 0, 1, 2, 3, 4, 5, 6, 7]


@unittest.skipUnless(HAVE_SWIPL, "needs swipl")
class AggregateTest(unittest.TestCase):
    """Slice 4: aggregate_all/3 inside a row, against SWI on the simulator."""

    def run_pred(self, predicate, rows):
        return check(self, [], predicate, AGG_FACTS, rows, program_text=AGG)

    def outputs(self, got):
        return [None if g["status"] != "ok" or int(g["bad"]) else int(g["outputs"][0])
                for g in got]

    def test_count_sum_max_min(self):
        rows = [[x] for x in AGG_IDS]
        _rp, got, _ = self.run_pred("liked/2", rows)
        self.assertEqual(self.outputs(got), [None, None, 3, 3, 1, 2, 0, 1, None])
        _rp, got, _ = self.run_pred("total/2", rows)
        self.assertEqual(self.outputs(got)[2:7], [23, 13, 3, 6, 0])
        _rp, got, _ = self.run_pred("best/2", rows)
        self.assertEqual(self.outputs(got)[2:7], [7, 3, 1, 2, None])
        self.assertEqual(got[6]["status"], "fail")      # max of nothing fails
        _rp, got, _ = self.run_pred("worst/2", rows)
        self.assertEqual(self.outputs(got)[2:7], [-3, 0, 0, -1, None])
        self.assertEqual(statuses(got), {("ok", 1), ("ok", 0), ("fail", 0)})

    def test_bound_result(self):
        rows = [[x, n] for x in (1, 2, 5) for n in (-1, 0, 1, 2, 3, M + 1)]
        self.run_pred("likes_n/3", rows)

    def test_padding_masked_on_both_sides(self):
        rows = [[x, y] for x in AGG_IDS for y in AGG_IDS]
        _rp, got, _ = self.run_pred("common/3", rows)
        by = {tuple(r): o for r, o in zip(rows, self.outputs(got))}
        self.assertEqual(by[(5, 5)], 0)       # no facts on either side: 0, not 9
        self.assertEqual(by[(3, 5)], 0)
        self.assertEqual(by[(2, 2)], 5)       # 1, then 2 twice on both sides
        self.run_pred("mutual/2", [[x] for x in AGG_IDS])

    def test_every_proof_counts(self):
        _rp, got, _ = self.run_pred("proofs/2", [[x] for x in AGG_IDS])
        self.assertEqual(self.outputs(got)[2:7], [2, 5, 2, 1, 0])

    def test_control_inside(self):
        self.run_pred("control/2", [[x] for x in AGG_IDS])
        self.run_pred("popular/2", [[x] for x in AGG_IDS])

    def test_errors_in_swi_order(self):
        rows = [[x, z] for x in AGG_IDS for z in AGG_IDS]
        _rp, got, want = self.run_pred("reach_bad/3", rows)
        by = {tuple(r): (g["status"], int(g["bad"])) for r, g in zip(rows, got)}
        self.assertEqual(by[(5, 0)], ("ok", 2))   # checked first, as SWI's rule
        self.assertEqual(by[(1, 0)], ("ok", 2))
        _rp, got, _ = self.run_pred("above/2", [[x] for x in AGG_IDS])
        self.assertEqual([g["status"] for g in got[2:8]],
                         ["ok", "ok", "ok", "incomplete", "ok", "ok"])
        _rp, got, _ = self.run_pred("root_then/3", rows)
        by = {tuple(r): (g["status"], int(g["bad"])) for r, g in zip(rows, got)}
        self.assertEqual(by[(4, 1)], ("incomplete", 0))   # past the bound
        self.assertEqual(by[(3, 1)], ("ok", 0))
        self.assertEqual(by[(4, 0)], ("ok", 2))           # the input check wins
        _rp, got, _ = self.run_pred("big_total/2", [[x] for x in AGG_IDS])
        self.assertEqual([g["status"] for g in got[2:7]],
                         ["check_failed", "check_failed", "ok", "ok", "ok"])
        _rp, got, _ = self.run_pred("walk_first/2", [[4]])
        self.assertEqual(got[0]["status"], "incomplete")
        _rp, got, _ = self.run_pred("pairs_first/2", [[4]])
        self.assertEqual(got[0]["status"], "check_failed")
        self.run_pred("walk_first/2", [[x] for x in AGG_IDS])
        self.run_pred("pairs_first/2", [[x] for x in AGG_IDS])

    def test_error_masks_later_proofs(self):
        # [dot] on e9bd5bd: the walk passes its bound first, so SWI's row
        # is incomplete; the later facts' 17,000,000 must not run.
        for pred in ("total_after/2", "scan_after/2"):
            _rp, got, want = self.run_pred(pred, [[1], [2]])
            self.assertEqual([w["status"] for w in want], ["incomplete"] * 2, pred)
            self.assertEqual([g["status"] for g in got], ["incomplete"] * 2, pred)

    def test_constant_intermediates_checked(self):
        # [dot] on #4543: 9000000 + 8000000 must not fold away unchecked.
        rows = [[x] for x in (-3, 0, 1, 7)]
        _rp, got, _ = self.run_pred("cancel_top/2", rows)
        self.assertEqual({g["status"] for g in got}, {"check_failed"})
        for pred in ("cancel/2", "folded/2"):
            _rp, got, _ = self.run_pred(pred, rows)
            self.assertEqual([g["status"] for g in got],
                             ["ok", "ok", "check_failed", "check_failed"], pred)

    def test_result_unifies(self):
        # [dot] on #4543: SWI unifies the result, so 1+0 is not 1 (refused
        # here), and an integer constant is compared.
        _rp, got, _ = self.run_pred("two/2", [[x] for x in AGG_IDS])
        self.assertEqual(self.outputs(got)[2:7], [0, 0, 0, 1, 0])
        text = (":- mode(sum_term(+, -)).\n"
                "sum_term(_, T) :- ( aggregate_all(count, true, 1+0) -> T = 1 ; T = 0 ).\n")
        with self.assertRaises(R.Refused) as cm:
            R.lower([], "sum_term/2", AGG_FACTS, program_text=AGG + text)
        self.assertIn("non_integer_constant(1+0)", str(cm.exception))
        self.assertEqual(swi_direct(text, "", "sum_term(1, O)"), ["0"])

    def test_bound_template_refused(self):
        # [dot] on 83712ff: SWI seeds min's state with the template, so a
        # template bound on entry is the answer when nothing is proved.
        text = (":- mode(seeded(+, -)).\n"
                "seeded(X, R) :- aggregate_all(min(X), X < 0, R).\n")
        self.assertEqual(swi_direct(text, "", "seeded(7, O)"), ["7"])
        with self.assertRaises(R.Refused) as cm:
            R.lower([], "seeded/2", AGG_FACTS, program_text=AGG + text)
        self.assertIn("aggregate_template_bound(min(", str(cm.exception))

    def test_oracle_matches_swi_itself(self):
        # The row oracle against SWI's own aggregate_all/3 on the same
        # clauses ([dot] on #4543), on every row the oracle answers.
        for pred, rows in [("liked/2", [[x] for x in range(1, 7)]),
                           ("total/2", [[x] for x in range(1, 7)]),
                           ("best/2", [[x] for x in range(1, 7)]),
                           ("worst/2", [[x] for x in range(1, 7)]),
                           ("common/3", [[x, y] for x in range(1, 7) for y in range(1, 7)]),
                           ("proofs/2", [[x] for x in range(1, 7)]),
                           ("control/2", [[x] for x in range(1, 7)]),
                           ("popular/2", [[x] for x in range(1, 7)]),
                           ("likes_n/3", [[x, n] for x in range(1, 7) for n in range(4)]),
                           ("two/2", [[x] for x in range(1, 7)])]:
            want = R.oracle([], pred, AGG_FACTS, rows, program_text=AGG)
            name, arity = pred.split("/")
            goals = []
            for r in rows:
                args = [str(v) for v in r] + ["O"] * (int(arity) - len(r))
                goals.append(f"{name}({', '.join(args)})")
            direct = swi_direct(AGG, AGG_FACTS, *goals)
            for r, w, d in zip(rows, want, direct):
                expect = "fail" if w["status"] == "fail" else str(w["outputs"][0])
                self.assertEqual(d, expect, (pred, r))

    def test_kernel_slots(self):
        export = R.lower([], "common/3", AGG_FACTS, program_text=AGG)
        names = sorted(t["name"] for t in export["case"]["decls"]["tables"])
        # likes(X, Z, _): up to 3 slots by X; likes(Y, Z, _) with Y and Z
        # bound: keyed by both, 2 slots (the duplicate fact of person 2).
        self.assertEqual(names, [f"t_likes_3_k1_2_s{j}_{c}" for j in (1, 2)
                                 for c in ("c3", "present")]
                         + [f"t_likes_3_k1_s{j}_{c}" for j in (1, 2, 3)
                            for c in ("c2", "c3", "present")])

    def test_refusals(self):
        for text, why in [
            (":- mode(bag(+, -)).\nbag(X, L) :- aggregate_all(bag(Y), likes(X, Y, _), L).\n",
             "variable_length_output"),
            (":- mode(tmpl(+, -)).\n:- ptx_id_inputs(tmpl/2, [1]).\n"
             "tmpl(X, M) :- aggregate_all(min(W - 1), likes(X, _, W), M).\n",
             "aggregate_template_not_a_variable"),
            (":- mode(named(+, -)).\n:- ptx_id_inputs(named/2, [1]).\n"
             ":- ptx_named(tree_distance/3).\n:- ptx_bound(anc/2, max_depth(4)).\n"
             "named(X, C) :- aggregate_all(count, tree_distance(X, X, _), C).\n",
             "named_call_in_aggregate"),
        ]:
            with self.assertRaises(R.Refused) as cm:
                R.lower([DEFINITION], text.split("(")[1].split(",")[0] + "/2",
                        AGG_FACTS, program_text=AGG + text)
            self.assertIn(why, str(cm.exception))


# findall/3 with a declared maximum length (note §10.4), on AGG's tables.
FINDALL = AGG + r"""
:- mode(liked_list(+, -)).
:- ptx_id_inputs(liked_list/2, [1]).
:- ptx_list_output(liked_list/2, 2, max_length(3)).
liked_list(X, L) :- findall(Y, likes(X, Y, _), L).

% Two clauses, each with its own findall: the list output merges.
:- mode(tagged(+, +, -)).
:- ptx_id_inputs(tagged/3, [2]).
:- ptx_list_output(tagged/3, 3, max_length(3)).
tagged(0, X, L) :- findall(Y, likes(X, Y, _), L).
tagged(1, X, L) :- findall(W, likes(X, _, W), L).

% Templates: an integer, and a variable bound before the findall.
:- mode(ones(+, -)).
:- ptx_id_inputs(ones/2, [1]).
:- ptx_list_output(ones/2, 2, max_length(3)).
ones(X, L) :- findall(1, likes(X, _, _), L).

:- mode(selves(+, -)).
:- ptx_id_inputs(selves/2, [1]).
:- ptx_list_output(selves/2, 2, max_length(3)).
selves(X, L) :- findall(X, likes(X, _, _), L).

% Every proof is an element, in SWI's order (both clauses of fond/2).
:- mode(fonds(+, -)).
:- ptx_id_inputs(fonds/2, [1]).
:- ptx_list_output(fonds/2, 2, max_length(5)).
fonds(X, L) :- findall(Y, fond(X, Y), L).

% A bounded walk inside: the ancestors in order, incomplete past the bound.
:- mode(ups(+, -)).
:- ptx_id_inputs(ups/2, [1]).
:- ptx_list_output(ups/2, 2, max_length(3)).
ups(X, L) :- findall(A, anc2(X, A), L).

% An element past 2^24 is check_failed; more proofs than the maximum is
% incomplete. An error ends findall/3 before it has counted the rest.
:- mode(err_or_over(+, -)).
:- ptx_id_inputs(err_or_over/2, [1]).
:- ptx_list_output(err_or_over/2, 2, max_length(1)).
err_or_over(X, L) :- findall(Z, ( likes(X, Y, _), Z is Y * 6000000 ), L).

:- mode(none_allowed(+, -)).
:- ptx_id_inputs(none_allowed/2, [1]).
:- ptx_list_output(none_allowed/2, 2, max_length(0)).
none_allowed(X, L) :- findall(Y, likes(X, Y, _), L).

% A list beside a scalar output, and goals after the findall.
:- mode(then_scale(+, -, -)).
:- ptx_id_inputs(then_scale/3, [1]).
:- ptx_list_output(then_scale/3, 2, max_length(2)).
then_scale(X, L, S) :- findall(W, ( likes(X, _, W), W > 0 ), L), S is X * 9000000.

:- mode(gated(+, -)).
:- ptx_id_inputs(gated/2, [1]).
:- ptx_list_output(gated/2, 2, max_length(3)).
gated(X, L) :- X > 2, findall(Y, likes(X, Y, _), L).

% [dot] on 9cff8d7: M bounds the list, not the enumeration. Every proof is
% still found, so for person 1 the third element (20,000,000) is
% check_failed although two proofs already passed M = 1, as in SWI's
% findall/3; person 2's elements all fit, so the row is incomplete.
:- mode(late_err(+, -)).
:- ptx_id_inputs(late_err/2, [1]).
:- ptx_list_output(late_err/2, 2, max_length(1)).
late_err(X, L) :- findall(Z, ( likes(X, Y, _), Z is Y * 5000000 ), L).
"""

FINDALL_CASES = {
    "liked_list/2": [[x] for x in AGG_IDS],
    "tagged/3": [[t, x] for t in (0, 1, 2) for x in AGG_IDS],
    "ones/2": [[x] for x in AGG_IDS],
    "selves/2": [[x] for x in AGG_IDS],
    "fonds/2": [[x] for x in AGG_IDS],
    "ups/2": [[x] for x in AGG_IDS],
    "err_or_over/2": [[x] for x in AGG_IDS],
    "none_allowed/2": [[x] for x in AGG_IDS],
    "then_scale/3": [[x] for x in AGG_IDS],
    "gated/2": [[x] for x in AGG_IDS],
    "late_err/2": [[x] for x in AGG_IDS],
}


@unittest.skipUnless(HAVE_SWIPL, "needs swipl")
class FindallTest(unittest.TestCase):
    """Note §10.4: findall/3 into a head output of declared maximum length."""

    def run_pred(self, predicate, rows):
        return check(self, [], predicate, AGG_FACTS, rows, program_text=FINDALL)

    def test_against_swi(self):
        for pred, rows in FINDALL_CASES.items():
            self.run_pred(pred, rows)

    def test_lists(self):
        _rp, got, _ = self.run_pred("liked_list/2", [[x] for x in AGG_IDS])
        self.assertEqual([g["outputs"] for g in got[2:8]],
                         [[[2, 3, 4]], [[1, 2, 2]], [[3]], [[1, 2]], [[]], [[1]]])
        _rp, got, _ = self.run_pred("fonds/2", [[x] for x in range(1, 5)])
        self.assertEqual([g["outputs"] for g in got], [[[2, 4]], [[1, 2, 2, 2, 2]], [[3, 3]], [[2]]])
        # 1: two positive weights, then 1 * 9e6; 2: three (too many);
        # 6: one, but 6 * 9e6 is past 2^24.
        _rp, got, _ = self.run_pred("then_scale/3", [[1], [2], [6]])
        self.assertEqual([(g["status"], g["outputs"]) for g in got[:1]],
                         [("ok", [[5, 7], 9000000])])
        self.assertEqual([g["status"] for g in got[1:]], ["incomplete", "check_failed"])

    def test_statuses(self):
        _rp, got, _ = self.run_pred("ups/2", [[x] for x in range(1, 7)])
        self.assertEqual([g["status"] for g in got], ["ok", "ok", "ok", "incomplete", "ok", "ok"])
        self.assertEqual(got[2]["outputs"], [[3, 2, 1]])
        _rp, got, _ = self.run_pred("err_or_over/2", [[x] for x in range(1, 7)])
        # 1: 2 * 6e6 is fine, 3 * 6e6 is not, before the second proof is
        # counted; 2: 1 * 6e6, then a second proof (too many); 6: one proof.
        self.assertEqual([g["status"] for g in got],
                         ["check_failed", "incomplete", "check_failed", "incomplete", "ok", "ok"])
        _rp, got, want = self.run_pred("late_err/2", [[1], [2], [3]])
        self.assertEqual([w["status"] for w in want], ["check_failed", "incomplete", "ok"])
        self.assertEqual([g["status"] for g in got], ["check_failed", "incomplete", "ok"])
        _rp, got, _ = self.run_pred("none_allowed/2", [[x] for x in range(1, 7)])
        self.assertEqual([g["status"] for g in got],
                         ["incomplete"] * 4 + ["ok", "incomplete"])

    def test_export_and_kernel_columns(self):
        export = R.lower([], "then_scale/3", AGG_FACTS, program_text=FINDALL)
        self.assertEqual(export["lists"], [{"position": 2, "max_length": 2, "length": "out_2_len",
                                            "elements": ["out_2_e1", "out_2_e2"],
                                            "pack": "store"}])
        self.assertEqual(export["outputs"], ["out_2_len", "out_2_e1", "out_2_e2", "out_3", "bad"])
        rp = R.RowPredicate(export)
        self.assertEqual(rp.n_out, 4)
        self.assertEqual(rp.head_values([2, 5, 7, 9]), [[5, 7], 9])

    def test_refusals(self):
        for text, pred, why in [
            ("nodecl(X, L) :- findall(Y, likes(X, Y, _), L).\n", "nodecl/2",
             "variable_length_output(findall/3)"),
            (":- ptx_list_output(used/3, 2, max_length(3)).\n"
             "used(X, L, N) :- findall(Y, likes(X, Y, _), L), N = L.\n", "used/3",
             "findall_list_used(2)"),
            (":- ptx_list_output(pairs/2, 2, max_length(3)).\n"
             "pairs(X, L) :- findall(Y-(W-X), likes(X, Y, W), L).\n", "pairs/2", "findall_template"),
            (":- ptx_list_output(unb/2, 2, max_length(3)).\n"
             "unb(X, L) :- findall(Z, likes(X, _, _), L).\n", "unb/2", "findall_template"),
            ("viacallee(X, L) :- inner(X, L).\ninner(X, L) :- findall(Y, likes(X, Y, _), L).\n",
             "viacallee/2", "variable_length_output(inner/2)"),
            (":- ptx_list_output(given/2, 2, max_length(3)).\n"
             "given(X, L) :- findall(Y, likes(X, Y, _), L).\n", "given/2",
             "findall_list_not_fresh"),
            # [dot] on 9cff8d7: two maxima for one output.
            (":- ptx_list_output(twice/2, 2, max_length(3)).\n"
             ":- ptx_list_output(twice/2, 2, max_length(1)).\n"
             "twice(X, L) :- findall(Y, likes(X, Y, _), L).\n", "twice/2",
             "one_ptx_list_output_per_position"),
        ]:
            name, arity = pred.split("/")
            mode = ", ".join(["+"] + ["-"] * (int(arity) - 1)) if name != "given" else "+, +"
            head = (f":- mode({name}({mode})).\n"
                    f":- ptx_id_inputs({pred}, [1]).\n")
            with self.assertRaises(R.Refused, msg=pred) as cm:
                R.lower([], pred, AGG_FACTS, program_text=AGG + head + text)
            self.assertIn(why, str(cm.exception), pred)


# Stable packing (note §10.7): every answer stored at its position. wit/2
# has three witnesses at 1 and five at 4 (one repeated); nil/2 a real 0.
PACK_FACTS = ("wit(1, 7). wit(1, 8). wit(1, 9). wit(2, 0). wit(2, 5). "
              "wit(4, 3). wit(4, 3). wit(4, 0). wit(4, -2). wit(4, 6). "
              "nil(1, 0). nil(2, 4). nil(4, 1). "
              "root(1). parent(2, 1). parent(3, 2). parent(4, 3). parent(5, 4).")
PACK = """
:- ptx_id_domain(5).
:- ptx_table(wit/2, [max_answers(5)]).
:- ptx_table(nil/2, [max_answers(1)]).

% The first clause collects a list and then, at T = 1, fails an ordinary
% guard; the second is excluded by the first guards, so the row fails.
:- mode(guarded(+, +, -)).
:- ptx_id_inputs(guarded/3, [2]).
:- ptx_list_output(guarded/3, 3, max_length(4)).
guarded(T, X, L) :- T > 0, findall(Y, wit(X, Y), L), T > 1.
guarded(T, X, L) :- T =< 0, findall(Z, nil(X, Z), L).

% Three clauses; the middle one's list ends in a check failure at X = 4
% (6 * 3000000 is past 2^24), after it has stored four answers.
:- mode(three(+, +, -)).
:- ptx_id_inputs(three/3, [2]).
:- ptx_list_output(three/3, 3, max_length(4)).
three(1, X, L) :- findall(Y, ( wit(X, Y), Y > 0 ), L).
three(2, X, L) :- findall(Z, ( wit(X, Y), Z is Y * 3000000 ), L).
three(3, X, L) :- findall(X, nil(X, _), L).

% Two list outputs with a scalar between them.
:- mode(two_lists(+, -, -, -)).
:- ptx_id_inputs(two_lists/4, [1]).
:- ptx_list_output(two_lists/4, 2, max_length(4)).
:- ptx_list_output(two_lists/4, 4, max_length(2)).
two_lists(X, A, S, B) :-
    findall(Y, wit(X, Y), A), S is X * 10, findall(Z, nil(X, Z), B).

% A list, then a goal that can fail.
:- mode(late_fail(+, -)).
:- ptx_id_inputs(late_fail/2, [1]).
:- ptx_list_output(late_fail/2, 2, max_length(5)).
late_fail(X, L) :- findall(Y, wit(X, Y), L), X < 4.

% A list beside a recursion that can be resumed (looped passes, §8, §11).
:- ptx_table(parent/2, [key([1]), ids([2])]).
:- ptx_table(root/1, [key([1])]).
:- ptx_bound(depth_of/2, max_depth(4)).
depth_of(X, D) :- ( root(X) -> D = 0 ; parent(X, P), depth_of(P, D0), D is D0 + 1 ).
:- mode(list_depth(+, -, -)).
:- ptx_id_inputs(list_depth/3, [1]).
:- ptx_list_output(list_depth/3, 2, max_length(4)).
list_depth(X, L, D) :- findall(Y, wit(X, Y), L), depth_of(X, D).
:- mode(depth_list(+, -, -)).
:- ptx_id_inputs(depth_list/3, [1]).
:- ptx_list_output(depth_list/3, 3, max_length(4)).
depth_list(X, D, L) :- depth_of(X, D), findall(Y, wit(X, Y), L).
"""

# Clauses that overlap, which the classifier refuses: only the unchecked
# helper lowers them. over/3 is [dot]'s case at T = 0 (the first clause
# collects a list, then fails an ordinary guard; the second succeeds with
# another list for the same input) and its control at T = 1.
PACK_OVERLAP = """
:- ptx_id_domain(5).
:- ptx_table(wit/2, [max_answers(5)]).
:- ptx_table(nil/2, [max_answers(1)]).
:- mode(over(+, +, -)).
:- ptx_id_inputs(over/3, [2]).
:- ptx_list_output(over/3, 3, max_length(4)).
over(T, X, L) :- findall(Y, wit(X, Y), L), T > 0.
over(_, X, L) :- findall(Z, nil(X, Z), L).

% The same with written lists (§10.14), made by the clause and by its helper.
:- mode(over_w(+, +, -)).
:- ptx_id_inputs(over_w/3, [2]).
:- ptx_list_output(over_w/3, 3, max_length(4)).
over_w(T, X, L) :- L = [7, X, 9], T > 0.
over_w(_, X, L) :- ( X =:= 3 -> L = [] ; L = [X] ).
:- mode(over_h(+, +, -)).
:- ptx_id_inputs(over_h/3, [2]).
:- ptx_list_output(over_h/3, 3, max_length(4)).
over_h(T, X, L) :- three_w(T, X, L).
over_h(_, X, L) :- ( X =:= 3 -> L = [] ; L = [X] ).
three_w(T, X, L) :- L = [7, X, 9], T > 0.

:- mode(over3(+, +, -)).
:- ptx_id_inputs(over3/3, [2]).
:- ptx_list_output(over3/3, 3, max_length(5)).
over3(T, X, L) :- findall(Y, wit(X, Y), L), T > 1.
over3(T, X, L) :- findall(Y, ( wit(X, Y), Y > 0 ), L), T > 0.
over3(T, X, L) :- findall(Z, nil(X, Z), L), T > -1.
"""
# Five wit/2 slots, a list of four: X = 4 has five answers.
PACK_NARROW = """
:- ptx_id_domain(5).
:- ptx_table(wit/2, [max_answers(5)]).
:- mode(narrow(+, -)).
:- ptx_id_inputs(narrow/2, [1]).
:- ptx_list_output(narrow/2, 2, max_length(4)).
narrow(X, L) :- findall(Y, wit(X, Y), L).
"""
NARROW_FACTS = " ".join(re.findall(r"wit\([^)]*\)\.", PACK_FACTS))
PACK_IDS = [0, 1, 2, 3, 4, 5, 6]
PACK_CASES = {
    "guarded/3": [[t, x] for t in (0, 1, 2) for x in PACK_IDS],
    "three/3": [[t, x] for t in (1, 2, 3) for x in PACK_IDS],
    "two_lists/4": [[x] for x in PACK_IDS],
    "late_fail/2": [[x] for x in PACK_IDS],
    "list_depth/3": [[x] for x in PACK_IDS],
    "depth_list/3": [[x] for x in PACK_IDS],
}


def lower_unchecked(pred, mode, pack):
    """PACK_OVERLAP's export from the lowering without the classifier."""
    req = {"program_text": PACK_OVERLAP, "facts": PACK_FACTS, "predicate": pred, "mode": mode,
           "tables": ["wit/2", "nil/2"], "ids": 5, "list_pack": pack}
    done = subprocess.run(["swipl", str(REPO_ROOT / "tests" / "ptx_row_lower_unchecked.pl")],
                          input=json.dumps(req), capture_output=True, text=True)
    if done.returncode != 0:
        raise RuntimeError(done.stderr[-2000:])
    return json.loads(done.stdout)


def raw_kernel(rp, kin):
    """One launch of the own kernel on one row of kernel inputs (head
    inputs, then the state or ``go``): (output columns, status, viol, bad),
    before the op zeroes or decodes anything. A column that the kernel
    leaves unwritten is NaN."""
    vals, st, viol, bad = C.simulate_row(
        rp.prog, inputs=dict(zip(rp.kernel_inputs, map(float, kin))), outputs=rp.kernel_outputs,
        init=rp.init, tables=rp.host_tables)
    return vals, st, viol, bad


def raw_row(rp, row):
    """(output columns, status) of a single-pass kernel on one row."""
    return raw_kernel(rp, row)[:2]


def guarded_loads(rp):
    return [i for i in rp.prog.ir if i[0] == "ld_tab_if"]


def poison(rp, export, present):
    """The kernel's resident tables with a NaN in every value cell of a
    guarded read whose flag is 0 (``present`` False) or 1 (True): (tables,
    how many cells)."""
    case = export["case"]
    reads = {o["out"]: o for o in case["ops"] if o["op"] == "index_read"}
    pairs = {(reads[o["when"]]["table"], o["table"]) for o in reads.values() if "when" in o}
    cells, n = list(rp.host_tables), 0
    for flags, values in pairs:
        at = rp.prog.table_offset[values]
        for i, f in enumerate(case["state0"]["tables"][flags]):
            if bool(f) == present:
                cells[at + i], n = math.nan, n + 1
    return cells, n


LATE = 16777218.0                              # an integer past the f32 grid


def poison_late(rp, export):
    """The kernel's tables with LATE as the value of X = 4's fifth wit/2
    fact alone, the first answer past a width of 4 ([dot])."""
    assert export["case"]["state0"]["tables"]["t_wit_2_k1_s5_present"][3] == 1
    cells = list(rp.host_tables)
    cells[rp.prog.table_offset["t_wit_2_k1_s5_c2"] + 3] = LATE
    return cells


def list_elem_columns(rp):
    return [rp.kernel_outputs.index(e) for _w, es in rp.prog.lists.values() for e in es]


def raw_steps(rp, row, launch=raw_kernel, max_passes=6):
    """Every launch a row needs, raw: ``[(kernel inputs, launch result)]``.
    With host passes, each launch's state outputs are the next one's inputs,
    and the last launch is the pass that decides the row."""
    kin = [float(x) for x in row]
    if rp.in_kernel:
        kin.append(1.0)                                    # go
        return [(kin, launch(rp, kin))]
    if not rp.loop:
        return [(kin, launch(rp, kin))]
    n, ns, steps = len(rp.outputs), len(rp.state_out), []
    state = [0.0] * ns
    for _ in range(max_passes):
        k = kin + state
        r = launch(rp, k)
        steps.append((k, r))
        if not (r[1] == R.ROW_INCOMPLETE and r[0][-1] == 1.0):
            break
        state = r[0][n:n + ns]
    return steps


@unittest.skipUnless(HAVE_SWIPL, "needs swipl")
class StablePackTest(unittest.TestCase):
    """Note §10.7: answers stored at their stable positions
    (``list_pack(store)``), against SWI and against ``list_pack(select)``."""

    def both(self, pred, facts, rows, text, options=None):
        """Both packings against SWI, and their raw columns side by side:
        equal on a decided ok row, list columns all 0 on any other."""
        opts = dict(options or {})
        store, got, _ = check(self, [], pred, facts, rows, program_text=text, options=opts)
        select, _, _ = check(self, [], pred, facts, rows, program_text=text,
                             options=dict(opts, list_pack="select"))
        self.assertTrue(store.prog.lists)
        self.assertFalse(select.prog.lists)
        elems = list_elem_columns(store)
        for row in rows:
            if store.input_bad(row):
                continue                           # decided before the kernel's result
            # Every launch, resumed passes included, writes every column.
            steps, base = raw_steps(store, row), raw_steps(select, row)
            self.assertEqual(len(steps), len(base), (pred, row))
            for (kin, (vals, st, viol, bad)), (kin2, r2) in zip(steps, base):
                self.assertEqual(kin, kin2, (pred, row))
                self.assertFalse([v for v in vals if v != v], (pred, row))      # no NaN
                self.assertEqual(st, r2[1], (pred, row))
                if st == R.ROW_OK:
                    self.assertEqual(vals, r2[0], (pred, row))
                else:
                    self.assertEqual([vals[i] for i in elems], [0.0] * len(elems), (pred, row))
                if st == R.ROW_CHECK_FAILED:       # the same first error, not only the status
                    # (the two forms number their wires differently)
                    msgs = [re.sub(r"\bv\d+", "v", p.prog.checks[k].render(b))
                            for p, k, b in ((store, viol, bad), (select, r2[2], r2[3]))]
                    self.assertEqual((msgs[0], bad), (msgs[1], r2[3]), (pred, row))
        return store, select, got

    def test_existing_cases(self):
        for pred, rows in FINDALL_CASES.items():
            if pred != "none_allowed/2":           # M = 0: no column to store in
                self.both(pred, AGG_FACTS, rows, FINDALL)
        e = R.lower([], "none_allowed/2", AGG_FACTS, program_text=FINDALL)
        self.assertEqual(e["lists"][0]["pack"], "select")

    def test_clauses_against_swi(self):
        for pred, rows in PACK_CASES.items():
            self.both(pred, PACK_FACTS, rows, PACK)

    def test_failed_clause_leaves_nothing(self):
        # [dot]: [7,8,9] then a failing guard, then [0] for the same input
        # gives ok and raw columns 1,0,0,0,0, not only a decoded [0].
        with self.assertRaisesRegex(R.Refused, "overlapping_clauses"):
            R.lower([], "over/3", PACK_FACTS, program_text=PACK_OVERLAP)
        rp = R.RowPredicate(lower_unchecked("over/3", "over(+, +, -)", "store"))
        self.assertEqual(raw_row(rp, [0, 1]), ([1, 0, 0, 0, 0, 0], R.ROW_OK))
        self.assertEqual(rp.run_cpu([[0, 1]])[0]["outputs"], [[0]])
        # Control: the first clause wins and keeps its list.
        self.assertEqual(raw_row(rp, [1, 1]), ([3, 7, 8, 9, 0, 0], R.ROW_OK))
        # The second clause has no proof: the empty list, nothing left over.
        self.assertEqual(raw_row(rp, [0, 3]), ([0, 0, 0, 0, 0, 0], R.ROW_OK))
        for pred in ("over_w", "over_h"):
            rp = R.RowPredicate(lower_unchecked(f"{pred}/3", f"{pred}(+, +, -)", "store"))
            self.assertEqual([raw_row(rp, row) for row in ([0, 1], [0, 3], [1, 1])],
                             [([1, 1, 0, 0, 0, 0], R.ROW_OK), ([0] * 6, R.ROW_OK), ([3, 7, 1, 9, 0, 0], R.ROW_OK)], pred)
        # Every row of each predicate: SWI's first answer, and the raw
        # columns of the select form.
        for pred, ts in (("over/3", (0, 1)), ("over3/3", (-1, 0, 1, 2)), ("over_w/3", (0, 1)), ("over_h/3", (0, 1))):
            rows = [[t, x] for t in ts for x in PACK_IDS]
            mode = pred.split("/")[0] + "(+, +, -)"
            store, select = (R.RowPredicate(lower_unchecked(pred, mode, p))
                             for p in ("store", "select"))
            want = R.oracle([], pred, PACK_FACTS, rows, program_text=PACK_OVERLAP)
            for row, g, w in zip(rows, store.run_cpu(rows), want):
                self.assertTrue(R.same_result(g, w), (pred, row, g, w))
                if not store.input_bad(row) and w["status"] == "ok":
                    self.assertEqual(raw_row(store, row), raw_row(select, row), (pred, row))

    def test_over_width_and_late_errors(self):
        # five answers, M = 4: incomplete, with four stores to undo; and an
        # error after four stores, in a clause whose guard would fail.
        store, _select, got = self.both("guarded/3", PACK_FACTS, [[1, 4], [1, 1], [2, 1]], PACK)
        self.assertEqual([g["status"] for g in got], ["incomplete", "fail", "ok"])
        self.assertEqual(raw_row(store, [1, 4]), ([0] * 6, R.ROW_INCOMPLETE))
        self.assertEqual(raw_row(store, [1, 1]), ([0] * 6, R.ROW_FAIL))
        store, _select, got = self.both("three/3", PACK_FACTS, [[1, 4], [2, 4], [3, 4], [3, 1]], PACK)
        self.assertEqual([g["status"] for g in got], ["ok", "check_failed", "ok", "ok"])
        self.assertEqual(got[0]["outputs"], [[3, 3, 6]])
        vals, st, viol, bad = raw_kernel(store, [2, 4])
        self.assertEqual((vals[1:5], st, bad), ([0, 0, 0, 0], R.ROW_CHECK_FAILED, 18000000.0))
        self.assertIn("violated by 18000000", store.prog.checks[viol].render(bad))
        # [dot] on 9cff8d7: an exact-mode error after M answers wins over the width.
        _s, _, got = self.both("late_err/2", AGG_FACTS, [[1], [2], [3]], FINDALL)
        self.assertEqual([g["status"] for g in got], ["check_failed", "incomplete", "ok"])

    def test_zero_answers_and_padding(self):
        store, _select, got = self.both("two_lists/4", PACK_FACTS, [[1], [2], [3], [5]], PACK)
        self.assertEqual([g["outputs"] for g in got],
                         [[[7, 8, 9], 10, [0]], [[0, 5], 20, [4]], [[], 30, []], [[], 50, []]])
        self.assertEqual(raw_row(store, [2])[0], [2, 0, 5, 0, 0, 20, 1, 4, 0, 0])

    def test_looped_passes(self):
        rows = [[x] for x in range(1, 6)]
        for options in ({"passes": 2}, {"passes": 5}, {"passes": 2, "in_kernel": True},
                        {"passes": 5, "in_kernel": True, "trips": True}):
            for pred in ("list_depth/3", "depth_list/3"):
                store, _select, got = self.both(pred, PACK_FACTS, rows, PACK, options)
                self.assertTrue(store.loop, options)
                self.assertEqual([g["status"] for g in got[:3]], ["ok"] * 3, options)
                if options == {"passes": 5}:
                    # Resumed rows: the pass that decides stores the whole list.
                    self.assertEqual([len(raw_steps(store, [x])) for x in (1, 2, 5)], [1, 2, 5])
                    j = store.kernel_outputs.index(next(iter(store.prog.lists.values()))[0])
                    self.assertEqual(raw_steps(store, [2])[-1][1][0][j:j + 5], [2, 0, 5, 0, 0])
        # A kernel size limit counts the stores (§9): one that a pass kernel
        # with stores fits and the select form can't reach.
        rp, _got, _ = check(self, [], "list_depth/3", PACK_FACTS, rows, program_text=PACK,
                            options={"max_ops": 110})
        self.assertTrue(rp.loop)
        with self.assertRaisesRegex(R.Refused, "kernel_too_large"):
            R.lower([], "list_depth/3", PACK_FACTS, program_text=PACK,
                    options={"max_ops": 110, "list_pack": "select"})

    def test_guarded_reads(self):
        # list_reads(guarded), the default: no load of a value cell whose
        # slot has no fact, and the same row in every column as with
        # list_reads(all), first errors included.
        for pack in ("store", "select"):
            for pred, facts, text, rows in (
                    [(p, PACK_FACTS, PACK, r) for p, r in PACK_CASES.items()]
                    + [(p, AGG_FACTS, FINDALL, r) for p, r in FINDALL_CASES.items()]):
                on, off = (R.RowPredicate(R.lower([], pred, facts, program_text=text,
                                                  options=dict(o, list_pack=pack)))
                           for o in ({}, {"list_reads": "all"}))
                self.assertFalse(guarded_loads(off))
                for row in rows:
                    if not on.input_bad(row):
                        self.assertEqual(raw_steps(on, row), raw_steps(off, row), (pred, pack, row))
        # wit/2 has five slots, each with one value table; X = 2 has two
        # facts, the first with value 0 (present, and read), X = 4 five, X = 5
        # none. Every present value is read, past max_length(4) too.
        for pack in ("store", "select"):
            export = R.lower([], "narrow/2", NARROW_FACTS, program_text=PACK_NARROW,
                             options={"list_pack": pack})
            rp = R.RowPredicate(export)
            loads = guarded_loads(rp)
            self.assertEqual(len(loads), 5)
            self.assertEqual(sum(i[0] == "ld_tab" for i in rp.prog.ir), 5)     # the flags
            self.assertEqual([g["outputs"][0] for g in rp.run_cpu([[1], [2], [5]])],
                             [[7, 8, 9], [0, 5], []])
            self.assertEqual(raw_row(rp, [4])[1], R.ROW_INCOMPLETE)
            # A NaN in every absent cell changes nothing; one in every
            # present cell ends each row that has a fact, over the width
            # too (paranoid: a check of every value that is read).
            par = R.RowPredicate(export, paranoid=True)
            clean = [raw_row(par, [x]) for x in range(1, 6)]
            par.host_tables, n = poison(par, export, False)
            self.assertEqual(n, 25 - 10)
            self.assertEqual([raw_row(par, [x]) for x in range(1, 6)], clean)
            par.host_tables, n = poison(par, export, True)
            self.assertEqual(n, 10)
            bad = R.ROW_CHECK_FAILED
            self.assertEqual([raw_row(par, [x])[1] for x in range(1, 6)],
                             [bad, bad, R.ROW_OK, bad, R.ROW_OK])
            # Only the value after the first four is bad ([dot]): it is read,
            # its error wins over the width, and no list column survives.
            par = R.RowPredicate(export, paranoid=True)
            self.assertEqual(raw_kernel(par, [4])[1], R.ROW_INCOMPLETE)
            par.host_tables = poison_late(par, export)
            vals, st, viol, value = raw_kernel(par, [4])
            self.assertEqual((st, value), (R.ROW_CHECK_FAILED, LATE))
            self.assertRegex(par.prog.checks[viol].render(value),
                             r"index_read_value\(t_wit_2_k1_s5_c2\).*violated by 16777218")
            if pack == "store":
                self.assertEqual([vals[i] for i in list_elem_columns(par)], [0] * 4)
            self.assertEqual(par.run_cpu([[4]])[0]["status"], "check_failed")
            # In PTX each is a predicated load after a zero, and nothing else
            # loads that cell.
            for ins in loads:
                self.assertIn(f"    mov.f32 {ins[1]}, 0f00000000;\n    shl.b64 %ix, {ins[3]}, 2;\n"
                              f"    add.u64 %ax, %pt, %ix;\n    @{ins[4]} ld.global.f32 {ins[1]}, "
                              f"[%ax+{4 * ins[2]}];\n", rp.ptx)
        # Only a list's scan is guarded: a count beside none.
        rp = R.RowPredicate(R.lower([], "common/3", AGG_FACTS, program_text=AGG))
        self.assertFalse(guarded_loads(rp))
        with self.assertRaisesRegex(R.Refused, "list_reads"):
            R.lower([], "fonds/2", AGG_FACTS, program_text=FINDALL, options={"list_reads": "some"})

    def test_guarded_cells_are_zero(self):
        # What `when` promises: the cell is 0 wherever the flag is 0.
        for pred in PACK_CASES:
            case = R.lower([], pred, PACK_FACTS, program_text=PACK)["case"]
            reads = {o["out"]: o for o in case["ops"] if o["op"] == "index_read"}
            tables = case["state0"]["tables"]
            hit = [(tables[reads[o["when"]]["table"]], tables[o["table"]], reads[o["when"]]["index"],
                    o["index"]) for o in reads.values() if "when" in o]
            self.assertTrue(hit)
            for flags, cells, i, j in hit:
                self.assertEqual((len(flags), i), (len(cells), j))
                self.assertFalse([c for f, c in zip(flags, cells) if not f and c])

    def test_paranoid(self):
        for pred, text, facts, rows in [("three/3", PACK, PACK_FACTS, PACK_CASES["three/3"]),
                                        ("fonds/2", FINDALL, AGG_FACTS, [[x] for x in AGG_IDS])]:
            e = R.lower([], pred, facts, program_text=text)
            self.assertEqual(R.RowPredicate(e, paranoid=True).run_cpu(rows),
                             R.RowPredicate(e).run_cpu(rows))

    def test_random_relations(self):
        rng = random.Random(4574)
        for m in (1, 2, 5):
            facts, n = [], 6
            for x in range(1, n + 1):
                for _ in range(rng.choice([0, 0, 1, m, m + 1, 7])):
                    facts.append(f"r({x}, {rng.choice([0, 0, 1, -3, 4, 16777216])}).")
            rng.shuffle(facts)
            text = f"""
:- ptx_id_domain({n}).
:- ptx_table(r/2, [max_answers(9)]).
:- mode(sel(+, +, -)).
:- ptx_id_inputs(sel/3, [2]).
:- ptx_list_output(sel/3, 3, max_length({m})).
sel(T, X, L) :- T > 0, findall(Y, ( r(X, Y), Y =\\= 4 ), L).
sel(T, X, L) :- T =< 0, findall(Y, ( r(X, Y), Y < 5 ), L).
"""
            self.both("sel/3", " ".join(facts), [[t, x] for t in (0, 1) for x in range(1, n + 1)],
                      text)

    def test_size_does_not_grow_with_width(self):
        facts = " ".join(f"r({1 + k % 3}, {k})." for k in range(36))
        ops, ptx = {}, {}
        for m in (2, 12):
            text = f"""
:- ptx_id_domain(3).
:- ptx_table(r/2, [max_answers(12)]).
:- mode(all_r(+, -)).
:- ptx_id_inputs(all_r/2, [1]).
:- ptx_list_output(all_r/2, 2, max_length({m})).
all_r(X, L) :- findall(Y, r(X, Y), L).
"""
            for pack in ("store", "select"):
                e = R.lower([], "all_r/2", facts, program_text=text, options={"list_pack": pack})
                rp = R.RowPredicate(e)
                ops[pack, m] = len(e["case"]["ops"])
                ptx[pack, m] = rp.ptx
                self.assertEqual(sum(o["op"] == "list_store" for o in e["case"]["ops"]),
                                 12 if pack == "store" else 0)
        # M = 12 needs no over-width test (S = M), so it is smaller, not larger.
        self.assertLessEqual(ops["store", 12], ops["store", 2])
        self.assertGreater(ops["select", 12], ops["select", 2] + 200)
        self.assertLess(ops["store", 12] * 3, ops["select", 12])
        # One launch does it all: guarded stores, then one zero-fill loop.
        body = ptx["store", 12]
        self.assertEqual(body.count("@%q st.global.f32 [%la+"), 12)
        self.assertEqual(body.count("$FILL_0:"), 1)
        self.assertFalse("%la," in ptx["select", 12])

    def test_option(self):
        with self.assertRaisesRegex(R.Refused, "list_pack"):
            R.lower([], "fonds/2", AGG_FACTS, program_text=FINDALL, options={"list_pack": "sort"})
        rp = R.RowPredicate(R.lower([], "fonds/2", AGG_FACTS, program_text=FINDALL))
        with self.assertRaisesRegex(ValueError, "only for row kernels"):
            C.emit_ptx(rp.prog)
        # The generated counters are proved non-negative: no extra test.
        at = {i[2] for i in rp.prog.ir if i[0] == "st_list"}
        self.assertGreater(len(at), 1)
        self.assertFalse([i for i in rp.prog.ir if i[:3] == ("setp", "ge", "f32") and i[4] in at])


# Reading a list inside the row (note §10.8), on AGG's tables. No predicate
# here declares a maximum but the ones whose list is a head output.
LIST_READS = AGG + r"""
:- mode(n_likes(+, -)).
:- ptx_id_inputs(n_likes/2, [1]).
n_likes(X, N) :- findall(Y, likes(X, Y, _), L), length(L, N).

:- mode(item0(+, +, -)).
:- ptx_id_inputs(item0/3, [1]).
item0(X, I, W) :- findall(V, likes(X, _, V), L), nth0(I, L, W).
:- mode(item1(+, +, -)).
:- ptx_id_inputs(item1/3, [1]).
item1(X, I, W) :- findall(V, likes(X, _, V), L), nth1(I, L, W).

% Constant indexes: one before the list, the first, one only X = 1 has.
:- mode(fixed(+, -, -)).
:- ptx_id_inputs(fixed/3, [1]).
fixed(X, A, B) :-
    findall(V, likes(X, _, V), L), nth0(0, L, A), ( nth1(3, L, B) -> true ; B = -1 ).
:- mode(before(+, -)).
:- ptx_id_inputs(before/2, [1]).
before(X, T) :-
    findall(V, likes(X, _, V), L),
    ( nth0(-1, L, _) -> T = 1 ; nth1(0, L, _) -> T = 2 ; T = 0 ).

% The last answer, and none of an empty list.
:- mode(newest(+, -)).
:- ptx_id_inputs(newest/2, [1]).
newest(X, W) :- findall(V, likes(X, _, V), L), length(L, N), nth1(N, L, W).

% A head output that is read too. X = 1 has three answers, over the
% maximum, so no read may give an answer there, not even of the first item.
:- mode(listed(+, +, -, -, -)).
:- ptx_id_inputs(listed/5, [1]).
:- ptx_list_output(listed/5, 3, max_length(2)).
listed(X, I, L, N, T) :-
    findall(V, likes(X, _, V), L), length(L, N), ( nth1(I, L, W) -> T = W ; T = 99 ).
:- mode(capped(+, -, -)).
:- ptx_id_inputs(capped/3, [1]).
:- ptx_list_output(capped/3, 2, max_length(0)).
capped(X, L, T) :- findall(V, likes(X, _, V), L), ( \+ nth0(0, L, _) -> T = 1 ; T = 0 ).
% Nothing runs on a list over its maximum: at X = 1 the third item would be
% 7 * 9,000,000, past 2^24, and the row is incomplete, not check_failed.
:- mode(after_cap(+, -, -)).
:- ptx_id_inputs(after_cap/3, [1]).
:- ptx_list_output(after_cap/3, 2, max_length(2)).
after_cap(X, L, Z) :-
    findall(V, likes(X, _, V), L), length(L, N), nth1(N, L, W), Z is W * 9000000.

% Bound results: a length to test (negative: SWI raises) and an element.
:- mode(len_is(+, +, -)).
:- ptx_id_inputs(len_is/3, [1]).
len_is(X, N, T) :- findall(V, likes(X, _, V), L), ( length(L, N) -> T = 1 ; T = 0 ).
:- mode(not_len(+, +, -)).
:- ptx_id_inputs(not_len/3, [1]).
not_len(X, N, T) :- ( X > 3, findall(V, likes(X, _, V), L), \+ length(L, N) -> T = 1 ; T = 0 ).
:- mode(len_neg(+, -)).
:- ptx_id_inputs(len_neg/2, [1]).
len_neg(X, T) :- ( X > 3 -> findall(V, likes(X, _, V), L), length(L, -2), T = 1 ; T = 0 ).
:- mode(item_is(+, +, +, -)).
:- ptx_id_inputs(item_is/4, [1]).
item_is(X, I, W, T) :- findall(V, likes(X, _, V), L), ( nth1(I, L, W) -> T = 1 ; T = 0 ).
:- mode(no_item(+, +, -)).
:- ptx_id_inputs(no_item/3, [1]).
no_item(X, I, T) :- findall(V, likes(X, _, V), L), ( \+ nth0(I, L, _) -> T = 1 ; T = 0 ).

% An element of an ID column keys the next lookup; so does the head input
% itself as the template, whose unknown IDs are caught by the first scan.
:- mode(friend_count(+, +, -)).
:- ptx_id_inputs(friend_count/3, [1]).
friend_count(X, I, C) :-
    findall(Y, likes(X, Y, _), L), nth1(I, L, F), aggregate_all(count, likes(F, _, _), C).
:- mode(self_item(+, -)).
:- ptx_id_inputs(self_item/2, [1]).
self_item(X, P) :- findall(X, likes(X, _, _), L), nth0(0, L, S), parent(S, P).

% In a callee (called twice), in an aggregate's goal, and read inside
% another enumeration.
:- mode(busier(+, +, -)).
:- ptx_id_inputs(busier/3, [1, 2]).
busier(X, Y, T) :- degree(X, A), degree(Y, B), ( A > B -> T = 1 ; T = 0 ).
degree(X, N) :- findall(Y, likes(X, Y, _), L), length(L, N).
:- mode(well_liked(+, -)).
:- ptx_id_inputs(well_liked/2, [1]).
well_liked(X, C) :-
    aggregate_all(count, ( likes(X, Y, _), findall(Z, likes(Y, Z, _), L), length(L, N), N >= 2 ), C).
:- mode(picked(+, -)).
:- ptx_id_inputs(picked/2, [1]).
:- ptx_list_output(picked/2, 2, max_length(3)).
picked(X, Ws) :-
    findall(V, likes(X, _, V), L), findall(W, ( likes(X, I, _), nth1(I, L, W) ), Ws).
:- mode(best_first(+, -)).
:- ptx_id_inputs(best_first/2, [1]).
best_first(X, M) :-
    aggregate_all(max(W), ( likes(X, Y, _), findall(V, likes(Y, _, V), L), nth0(0, L, W) ), M).

% A list that nothing reads: findall/3 succeeds once, whatever it finds.
:- mode(unread(+, -)).
:- ptx_id_inputs(unread/2, [1]).
unread(X, C) :- aggregate_all(count, findall(Y, likes(X, Y, _), _), C).

% Errors inside findall/3 end the row before any read.
:- mode(scaled_item(+, +, -)).
:- ptx_id_inputs(scaled_item/3, [1]).
scaled_item(X, I, Z) :-
    findall(V, ( likes(X, Y, _), V is Y * 5000000 ), L), ( nth0(I, L, Z) -> true ; Z = 0 ).
:- mode(ups_len(+, +, -, -)).
:- ptx_id_inputs(ups_len/4, [1]).
ups_len(X, I, N, A) :- findall(B, anc2(X, B), L), length(L, N), nth0(I, L, A).
% A read that does not run (the untaken branch, or after a failed goal)
% raises nothing: length(L, N) at a negative N.
:- mode(untaken(+, +, -)).
:- ptx_id_inputs(untaken/3, [1]).
untaken(X, N, T) :-
    findall(V, likes(X, _, V), L), ( N >= 0 -> ( length(L, N) -> T = 1 ; T = 0 ) ; T = 7 ).

% [dot] on #4612: a negative length after a failure, after a list over its
% maximum, after an overflow, and reached or not inside an aggregate's goal.
:- mode(neg_after_fail(+, -)).
:- ptx_id_inputs(neg_after_fail/2, [1]).
neg_after_fail(X, 1) :- findall(V, likes(X, _, V), L), nth0(1, L, _), length(L, -1).
:- mode(neg_after_cap(+, +, -)).
:- ptx_id_inputs(neg_after_cap/3, [1]).
:- ptx_list_output(neg_after_cap/3, 3, max_length(2)).
neg_after_cap(X, N, L) :- findall(V, likes(X, _, V), L), length(L, N).
:- mode(neg_after_overflow(+, +, -)).
:- ptx_id_inputs(neg_after_overflow/3, [1]).
neg_after_overflow(X, N, 1) :-
    findall(V, ( likes(X, Y, _), V is Y * 5000000 ), L), length(L, N).
:- mode(neg_nested(+, -)).
:- ptx_id_inputs(neg_nested/2, [1]).
neg_nested(X, C) :-
    aggregate_all(count, ( likes(X, Y, W), findall(Z, likes(Y, Z, _), L),
                           ( W > 1 -> length(L, -1) ; length(L, N), N > 0 ) ), C).

% Two lists at once, and a list of each level of a recursion that is read
% after the inner levels have built and read theirs.
:- mode(two_reads(+, +, -, -)).
:- ptx_id_inputs(two_reads/4, [1]).
two_reads(X, I, A, B) :-
    findall(Y, likes(X, Y, _), Ys), findall(W, likes(X, _, W), Ws),
    ( nth1(I, Ys, A0) -> A = A0 ; A = -9 ), ( nth1(I, Ws, B0) -> B = B0 ; B = -9 ).
:- ptx_bound(trail/2, max_depth(4)).
:- mode(trail(+, -)).
:- ptx_id_inputs(trail/2, [1]).
trail(X, S) :-
    findall(W, likes(X, _, W), L),
    ( root(X) -> S0 = 0 ; parent(X, P), trail(P, S0) ),
    length(L, N), ( nth1(N, L, V) -> S is S0 * 10 + V ; S is S0 * 10 + 9 ).

% A key that is one of an ID column's values or a declared head input.
:- mode(mixed_key(+, +, +, -)).
:- ptx_id_inputs(mixed_key/4, [1, 2]).
mixed_key(X, Y, I, P) :- findall(V, candidate(X, Y, V), L), nth0(I, L, K), parent(K, P).
candidate(X, _, V) :- likes(X, V, _).
candidate(_, Y, Y).

% Control: a clause each, a branch, an integer template, no answers at all.
:- mode(tagged_item(+, +, -)).
:- ptx_id_inputs(tagged_item/3, [2]).
tagged_item(0, X, A) :- findall(Y, likes(X, Y, _), L), nth0(1, L, A).
tagged_item(1, X, A) :- findall(W, likes(X, _, W), L), length(L, A).
:- mode(in_branch(+, -)).
:- ptx_id_inputs(in_branch/2, [1]).
in_branch(X, N) :- ( X > 2 -> findall(9, likes(X, _, _), L), length(L, C), N is C + 10 ; N = 0 ).
:- mode(nothing(+, -, -)).
:- ptx_id_inputs(nothing/3, [1]).
nothing(X, N, T) :-
    X > 0, findall(Y, ( likes(X, Y, _), fail ), L), length(L, N), ( nth0(N, L, _) -> T = 1 ; T = 0 ).

% A walk along the first parent of a list: the element is the next key.
:- ptx_bound(steps/2, max_depth(4)).
:- mode(steps(+, -)).
:- ptx_id_inputs(steps/2, [1]).
steps(X, D) :-
    ( root(X) -> D = 0
    ; findall(P, parent(X, P), L), nth1(1, L, Q), steps(Q, D0), D is D0 + 1 ).
% A length as the addend: unrolled, with the reason (no range is proved).
:- ptx_bound(sum_len/2, max_depth(4)).
:- mode(sum_len(+, -)).
:- ptx_id_inputs(sum_len/2, [1]).
sum_len(X, D) :-
    ( root(X) -> D = 0
    ; parent(X, P), findall(Y, likes(X, Y, _), L), length(L, N), sum_len(P, D0), D is D0 + N ).
"""
LIST_INDEXES = [-M, -2, -1, 0, 1, 2, 3, 4, M, M + 1]
_XS = [[x] for x in AGG_IDS]
_XIS = [[x, i] for x in AGG_IDS for i in LIST_INDEXES]
LIST_READ_CASES = {
    "n_likes/2": _XS, "item0/3": _XIS, "item1/3": _XIS, "fixed/3": _XS, "before/2": _XS,
    "newest/2": _XS, "listed/5": _XIS, "capped/3": _XS, "after_cap/3": _XS,
    "len_is/3": _XIS, "not_len/3": _XIS,
    "len_neg/2": _XS,
    "item_is/4": [[x, i, w] for x in (1, 2, 4, 5) for i in (0, 1, 2, 3, 4) for w in (0, 1, 2, 5, 7)],
    "no_item/3": _XIS, "friend_count/3": _XIS, "self_item/2": _XS,
    "busier/3": [[x, y] for x in AGG_IDS for y in AGG_IDS], "well_liked/2": _XS, "picked/2": _XS,
    "best_first/2": _XS, "unread/2": _XS, "scaled_item/3": _XIS, "ups_len/4": _XIS, "untaken/3": _XIS,
    "tagged_item/3": [[t, x] for t in (0, 1, 2) for x in AGG_IDS], "in_branch/2": _XS,
    "neg_after_fail/2": _XS, "neg_after_cap/3": _XIS, "neg_after_overflow/3": _XIS,
    "neg_nested/2": _XS, "two_reads/4": _XIS, "trail/2": _XS,
    "mixed_key/4": [[x, y, i] for x in AGG_IDS for y in AGG_IDS for i in (-1, 0, 1, 2, 3)],
    "nothing/3": _XS, "steps/2": _XS, "sum_len/2": _XS,
}

NEGATIVE_LENGTH = -M - 1          # the value a negative length's failed check reports: not N

# Reads of wit/2's lists (PACK_FACTS): X = 4 has five answers, X = 2 starts
# with a real 0.
WIT_READS = PACK_NARROW + """
:- mode(wit_ends(+, -, -)).
:- ptx_id_inputs(wit_ends/3, [1]).
wit_ends(X, A, N) :- findall(Y, wit(X, Y), L), nth0(0, L, A), length(L, N).
:- mode(wit_out(+, -, -)).
:- ptx_id_inputs(wit_out/3, [1]).
:- ptx_list_output(wit_out/3, 2, max_length(5)).
wit_out(X, L, A) :- findall(Y, wit(X, Y), L), nth0(0, L, A).
"""


@unittest.skipUnless(HAVE_SWIPL, "needs swipl")
class ListReadTest(unittest.TestCase):
    """Note §10.8: length/2, nth0/3 and nth1/3 on a list the row built."""

    def run_pred(self, predicate, rows, options=None):
        return check(self, [], predicate, AGG_FACTS, rows, program_text=LIST_READS, options=options)

    def answers(self, predicate, rows, options=None):
        _rp, got, _ = self.run_pred(predicate, rows, options)
        return [g["outputs"] if g["status"] == "ok" and not int(g["bad"]) else g["status"]
                for g in got]

    def test_against_swi(self):
        for pred, rows in LIST_READ_CASES.items():
            self.run_pred(pred, rows)

    def test_options_agree(self):
        # The way the list is stored, and the guard on the slots' loads,
        # change no read; nor does a check of every value (paranoid).
        for pred in ("listed/5", "capped/3", "picked/2", "item1/3", "friend_count/3"):
            rows = LIST_READ_CASES[pred]
            base = None
            for options in ({}, {"list_pack": "select"}, {"list_reads": "all"}):
                e = R.lower([], pred, AGG_FACTS, program_text=LIST_READS, options=options)
                got = R.RowPredicate(e).run_cpu(rows)
                base = base or got
                self.assertEqual(got, base, (pred, options))
                self.assertEqual(R.RowPredicate(e, paranoid=True).run_cpu(rows), base, pred)

    def test_values(self):
        self.assertEqual(self.answers("n_likes/2", [[x] for x in range(1, 7)]),
                         [[3], [3], [1], [2], [0], [1]])
        # likes(4, 1, 0): a real 0 is an answer; past the end is a failure.
        self.assertEqual(self.answers("item0/3", [[4, 0], [4, 1], [4, 2], [5, 0], [1, 2], [1, -1]]),
                         [[0], [2], "fail", "fail", [7], "fail"])
        self.assertEqual(self.answers("item1/3", [[1, 0], [1, 1], [1, 3], [1, 4], [2, 3], [1, -M]]),
                         ["fail", [5], [7], "fail", [1], "fail"])
        self.assertEqual(self.answers("newest/2", [[1], [2], [4], [5]]), [[7], [1], [2], "fail"])
        self.assertEqual(self.answers("steps/2", [[1], [4], [5]]), [[0], [3], [1]])

    def test_documented_example(self):
        text = AGG + """
:- ptx_table(depth/2, [key([1])]).
:- mode(last_like(+, -, -)).
:- ptx_id_inputs(last_like/3, [1]).
last_like(X, N, D) :-
    findall(Y, likes(X, Y, _), L),
    length(L, N),
    nth1(N, L, Y),
    depth(Y, D).
"""
        facts = AGG_FACTS + " depth(1, 0). depth(2, 1). depth(3, 2). depth(4, 3)."
        _rp, got, _ = check(self, [], "last_like/3", facts, _XS, program_text=text)
        self.assertEqual([g["outputs"] if g["status"] == "ok" else g["status"] for g in got[2:8]],
                         [[3, 3], [3, 1], [1, 2], [2, 1], "fail", [1, 0]])

    def test_a_capped_list_gives_no_answer(self):
        # Three answers, max_length(2): incomplete at every index, the ones
        # that fit included, and for the length.
        self.assertEqual(set(self.answers("listed/5", [[1, i] for i in range(-1, 5)])),
                         {"incomplete"})
        self.assertEqual(self.answers("listed/5", [[4, 1], [4, 2], [4, 3], [5, 1]]),
                         [[[0, 2], 2, 0], [[0, 2], 2, 2], [[0, 2], 2, 99], [[], 0, 99]])
        # \+ nth0(0, L, _) must not hold because the list was cut to nothing.
        self.assertEqual(self.answers("capped/3", [[1], [3], [5]]),
                         ["incomplete", "incomplete", [[], 1]])
        self.assertEqual(self.answers("after_cap/3", [[1], [4], [6]]),
                         ["incomplete", "check_failed", [[1], 9000000]])
        # The same reads of the same answers with no list output have no maximum.
        self.assertEqual(self.answers("item1/3", [[1, 3]]), [[7]])

    def test_errors_carry_through(self):
        # 4 * 5,000,000 is past 2^24 in the third answer of X = 1: no read of
        # the first two may hide it.
        self.assertEqual(self.answers("scaled_item/3", [[1, 0], [1, 5], [2, 1], [5, 0]]),
                         ["check_failed", "check_failed", [10000000], [0]])
        ups = self.answers("ups_len/4", [[x, 0] for x in range(1, 7)])
        self.assertIn("incomplete", ups)             # past the recursion's bound
        self.assertEqual(ups[0], [1, 1])
        # A negative length raises in SWI: check_failed, not a failure that
        # an else-branch or \+ would turn into an answer.
        for pred in ("len_is/3", "not_len/3"):
            self.assertEqual(self.answers(pred, [[4, -1], [4, 2], [4, 0]]),
                             ["check_failed"] + ([[1], [0]] if pred == "len_is/3" else [[0], [1]]))
        self.assertEqual(self.answers("not_len/3", [[2, -1]]), [[0]])       # it did not run
        self.assertEqual(self.answers("len_neg/2", [[2], [4]]), [[0], "check_failed"])
        self.assertEqual(self.answers("untaken/3", [[4, -1], [4, 2]]), [[7], [1]])

    def test_negative_length_is_an_error(self):
        # [dot] on #4612: SWI's domain error. The check that reports it holds
        # a sentinel, not the length asked for.
        def raw(pred, row):
            rp = R.RowPredicate(R.lower([], pred, AGG_FACTS, program_text=LIST_READS))
            _vals, st, viol, bad = raw_kernel(rp, row)
            return st, bad, rp.prog.checks[viol].render(bad) if st == R.ROW_CHECK_FAILED else ""
        for n in (-1, -2, -5, -M):
            st, bad, text = raw("len_is/3", [4, n])
            self.assertEqual((st, bad), (R.ROW_CHECK_FAILED, NEGATIVE_LENGTH), n)
            self.assertIn(f"violated by {NEGATIVE_LENGTH}", text)
        # What came first decides: a failure, a list over its maximum, and an
        # overflow in the findall/3 keep their own status and value.
        self.assertEqual(self.answers("neg_after_fail/2", [[3], [5], [4]]),
                         ["fail", "fail", "check_failed"])
        self.assertEqual(self.answers("neg_after_cap/3", [[1, -1], [1, 3], [4, -1], [4, 2]]),
                         ["incomplete", "incomplete", "check_failed", [[0, 2]]])
        self.assertEqual(raw("neg_after_cap/3", [1, -1])[0], R.ROW_INCOMPLETE)
        self.assertEqual(raw("neg_after_overflow/3", [1, -1])[:2], (R.ROW_CHECK_FAILED, 20000000.0))
        self.assertEqual(raw("neg_after_overflow/3", [2, -1])[:2],
                         (R.ROW_CHECK_FAILED, NEGATIVE_LENGTH))
        # Reached in some proof of an aggregate, or in none.
        self.assertEqual(self.answers("neg_nested/2", [[2], [4], [3], [5], [6]]),
                         ["check_failed", "check_failed", [1], [0], [1]])

    def test_lists_are_kept_apart(self):
        self.assertEqual(self.answers("two_reads/4", [[1, 1], [1, 3], [4, 2], [4, 3]]),
                         [[2, 5], [4, 7], [2, 2], [-9, -9]])
        # Each level reads its own list after the levels below it: the last
        # weights of 1, 2, 3, 4 are 7, 1, 1, 2; 5 has none (9).
        self.assertEqual(self.answers("trail/2", [[1], [2], [3], [4], [5]]),
                         [[7], [71], [711], [7112], [79]])

    def test_an_element_as_a_key_is_checked(self):
        # Candidates of X = 3, Y: [3, Y]. An unknown Y is bad(2) whatever I is.
        _rp, got, _ = self.run_pred("mixed_key/4", [[3, 4, 0], [3, 4, 1], [3, 1, 1], [3, 9, 0]])
        self.assertEqual([(g["status"], int(g["bad"])) for g in got],
                         [("ok", 0), ("ok", 0), ("fail", 0), ("ok", 2)])
        self.assertEqual([g["outputs"][0] for g in got[:2]], [2, 3])

    def test_every_value_is_read(self):
        # The last answer alone is off the grid: no read of the first item
        # hides it, guarded or not (paranoid: a check of every value read).
        for pred in ("wit_ends/3", "wit_out/3"):
            for options in ({}, {"list_reads": "all"}, {"list_pack": "select"}):
                e = R.lower([], pred, NARROW_FACTS, program_text=WIT_READS, options=options)
                rp = R.RowPredicate(e, paranoid=True)
                self.assertEqual([rp.run_cpu([[x]])[0]["outputs"][-1 if pred == "wit_out/3" else 0]
                                  for x in (1, 2, 4)], [7, 0, 3])
                rp.host_tables = poison_late(rp, e)
                vals, st, _viol, bad = raw_kernel(rp, [4])
                self.assertEqual((st, bad), (R.ROW_CHECK_FAILED, LATE), (pred, options))
                self.assertFalse([v for v in vals if v != v])
                self.assertEqual(raw_kernel(rp, [2])[1], R.ROW_OK)

    def test_a_length_costs_what_the_count_costs(self):
        # findall + length lowers to the reads and the sum of
        # aggregate_all(count), and to no op more (the slots' value loads are
        # guarded unless list_reads is all).
        def ops(pred, text):
            e = R.lower([], pred, AGG_FACTS, program_text=text, options={"list_reads": "all"})
            return e["case"]["ops"]
        length, count = ops("n_likes/2", LIST_READS), ops("liked/2", AGG)
        self.assertLessEqual(len(length), len(count))
        self.assertEqual([o["table"] for o in length if o["op"] == "index_read"],
                         [o["table"] for o in count if o["op"] == "index_read"])
        # No column and no store for a list that stays in the clause.
        for pred in ("n_likes/2", "item1/3"):
            e = R.lower([], pred, AGG_FACTS, program_text=LIST_READS)
            self.assertEqual(e["lists"], [])
            self.assertFalse([o for o in e["case"]["ops"] if o["op"] == "list_store"])

    def test_size(self):
        # An indexed read adds a few ops per slot, whatever the maximum is.
        sizes = {}
        for m in (4, 24):
            for read in ("true", "nth1(I, L, W)", "nth1(I, L, W), nth0(I, L, V), V >= W"):
                text = f"""
:- ptx_id_domain(3).
:- ptx_table(r/2, [max_answers(24)]).
:- mode(q(+, +, -)).
:- ptx_id_inputs(q/3, [1]).
:- ptx_list_output(q/3, 3, max_length({m})).
q(X, I, L) :- findall(Y, r(X, Y), L), {read}, I < 100.
"""
                facts = " ".join(f"r({1 + k % 3}, {k})." for k in range(72))
                e = R.lower([], "q/3", facts, program_text=text)
                sizes[m, read[:4], read.count("nth")] = len(e["case"]["ops"])
        for m in (4, 24):
            none, one, two = (sizes[m, "true", 0], sizes[m, "nth1", 1], sizes[m, "nth1", 2])
            self.assertLessEqual(one - none, 2 * 24 + 6)      # S = 24 slots: a match and a mask
            self.assertLessEqual(two - one, 2 * 24 + 12)
        self.assertEqual(sizes[4, "nth1", 1] - sizes[4, "true", 0],
                         sizes[24, "nth1", 1] - sizes[24, "true", 0])

    def test_looped_passes(self):
        rows = _XS
        for options in ({"passes": 2}, {"passes": 5}, {"passes": 2, "in_kernel": True},
                        {"max_ops": 60}):
            rp, _got, _ = self.run_pred("steps/2", rows, options)
            self.assertTrue(rp.loop, options)
            e = R.lower([], "steps/2", AGG_FACTS, program_text=LIST_READS, options=options)
            self.assertTrue(e["loop"]["sites"][0]["resumed"], options)
        self.run_pred("sum_len/2", rows, {"passes": 2})
        e = R.lower([], "sum_len/2", AGG_FACTS, program_text=LIST_READS, options={"passes": 2})
        self.assertEqual((e["loop"]["sites"][0]["resumed"], e["loop"]["sites"][0]["reason"]),
                         (False, "addend_not_constant"))

    def test_random_relations(self):
        rng = random.Random(1225)
        for seed in range(4):
            facts, n = [], 6
            for x in range(1, n + 1):
                for _ in range(rng.choice([0, 1, 2, 3, 5, 9])):
                    facts.append(f"r({x}, {rng.choice([0, 0, 1, -3, 4, M, -M])}, {rng.randint(1, n)}).")
            rng.shuffle(facts)
            text = f"""
:- ptx_id_domain({n}).
:- ptx_table(r/3, [max_answers(9), ids([3])]).
:- mode(rd(+, +, +, -, -, -)).
:- ptx_id_inputs(rd/6, [1]).
rd(X, I, V, N, A, B) :-
    findall(Y, ( r(X, Y, _), Y =\\= V ), L), length(L, N),
    ( nth0(I, L, A0) -> A = A0 ; A = -7 ),
    findall(K, r(X, _, K), Ks),
    ( nth1(I, Ks, K1), findall(Z, r(K1, Z, _), Zs), nth1(N, Zs, B0) -> B = B0 ; B = -7 ).
"""
            rows = [[x, i, v] for x in range(1, n + 1) for i in range(-1, 11) for v in (0, 4)]
            _rp, got, _ = check(self, [], "rd/6", " ".join(facts), rows, program_text=text)
            self.assertEqual({g["status"] for g in got}, {"ok"})
            self.assertGreater(len({tuple(g["outputs"]) for g in got}), 10, seed)

    def test_the_programs_own_predicates_win(self):
        # nth1/3 as a fact table (day, slot, room), not the library's.
        text = """
:- ptx_id_domain(4).
:- ptx_table(nth1/3, [key([1, 2])]).
:- mode(room(+, +, -)).
:- ptx_id_inputs(room/3, [1, 2]).
room(D, S, R) :- nth1(D, S, R).
"""
        rows = [[d, s] for d in range(0, 6) for s in range(1, 5)]
        _rp, got, _ = check(self, [], "room/3", "nth1(1, 2, 30). nth1(4, 4, 7).", rows,
                            program_text=text)
        self.assertEqual([g["outputs"] for g in got if g["status"] == "ok" and not int(g["bad"])],
                         [[30], [7]])

    def test_refusals(self):
        two = ":- mode(p(+, -)).\n:- ptx_id_inputs(p/2, [1]).\n"
        for text, why in [
            ("p(X, I) :- findall(Y, likes(X, Y, _), L), nth0(I, L, _).", "list_index_unbound(nth0/3)"),
            ("p(X, C) :- aggregate_all(count, ( findall(Y, likes(X, Y, _), L), nth1(_, L, _) ), C).",
             "list_index_unbound(nth1/3)"),
            ("p(X, N) :- length(L, N), findall(Y, likes(X, Y, _), L).", "list_not_built_here(length/2)"),
            ("p(X, N) :- length(X, N).", "list_not_built_here(length/2)"),
            ("p(X, N) :- findall(Y, likes(X, Y, _), L), ( X > 1 -> true ; true ), M = L, length(M, N).",
             "findall_list_used(local)"),
            ("p(X, T) :- findall(Y, likes(X, Y, _), L), ( L == 0 -> T = 1 ; T = 0 ).",
             "findall_list_used(local)"),
            ("p(X, N) :- findall(Y, likes(X, Y, _), L), length(L, L), N = 1.", "findall_list_used(local)"),
            ("p(X, N) :- findall(Y, likes(X, Y, _), L), findall(L, likes(X, _, _), K), length(K, N).",
             "findall_list_used(local)"),
            ("p(X, N) :- findall(Y, likes(X, Y, _), L), findall(W, likes(X, _, W), L), length(L, N).",
             "findall_list_not_fresh"),
            ("p(X, N) :- ( X > 1 -> findall(Y, likes(X, Y, _), L) ; true ), length(L, N).",
             "maybe_bound"),
            ("p(X, W) :- findall(Y, likes(X, Y, _), L), nth0(X + 1, L, W).", "compound_term"),
            ("p(X, L) :- findall(Y, likes(X, Y, _), L), length(L, _).",
             "variable_length_output(findall/3)"),
            # The list's variable is bound only on the path that built it.
            ("p(X, N) :- aggregate_all(count, ( likes(X, Y, _), findall(Z, likes(Y, Z, _), L) ), C), "
             "length(L, N0), N is N0 + C.", "list_not_built_here(length/2)"),
            ("p(X, N) :- \\+ ( findall(Y, likes(X, Y, _), L), fail ), length(L, N).",
             "list_not_built_here(length/2)"),
            ("p(X, N) :- ( findall(Y, likes(X, Y, _), L), X > 9 -> N = 0 ; length(L, N) ).",
             "list_not_built_here(length/2)"),
            # One candidate with no ID behind it is enough: a value column, a
            # constant, or a computed number ([dot] on #4612).
            ("p(X, P) :- findall(V, c(X, V), L), nth0(0, L, K), parent(K, P).\n"
             "c(X, V) :- likes(X, V, _).\nc(X, V) :- likes(X, _, V).", "key_not_a_declared_id_input"),
            ("p(X, P) :- findall(V, c(X, V), L), nth0(0, L, K), parent(K, P).\n"
             "c(X, V) :- likes(X, V, _).\nc(_, 2).", "key_not_a_declared_id_input"),
            ("p(X, P) :- findall(V, c(X, V), L), nth0(0, L, K), parent(K, P).\n"
             "c(X, V) :- likes(X, V, _).\nc(X, V) :- V is X + 1.", "key_not_a_declared_id_input"),
            # An element with no ID column behind it is no key.
            ("p(X, C) :- findall(W, likes(X, _, W), L), nth0(0, L, K), parent(K, C).",
             "key_not_a_declared_id_input"),
        ]:
            with self.assertRaises(R.Refused, msg=text) as cm:
                R.lower([], "p/2", AGG_FACTS, program_text=AGG + two + text + "\n")
            self.assertIn(why, str(cm.exception), text)


# Lists of flat terms and foldl/4 (note §10.9), on AGG's tables and one of
# their own: hop(X, Y, D), X's neighbours in fact order, with their distance.
PAIRS = AGG + r"""
:- ptx_table(hop/3, [max_answers(5), ids([2])]).

% A list output of pairs, read too; the order of the fields is the author's.
:- mode(near_list(+, -)).
:- ptx_id_inputs(near_list/2, [1]).
:- ptx_list_output(near_list/2, 2, max_length(4)).
near_list(X, L) :- findall(Y-D, hop(X, Y, D), L).
:- mode(near_swapped(+, -, -, -)).
:- ptx_id_inputs(near_swapped/4, [1]).
:- ptx_list_output(near_swapped/4, 3, max_length(5)).
near_swapped(X, N, L, F) :-
    findall(D-Y, hop(X, Y, D), L), length(L, N), ( nth0(0, L, _-Y0) -> F = Y0 ; F = -9 ).
% Three fields: a constant, one variable twice, and an unconditional answer.
:- mode(triples(+, -)).
:- ptx_id_inputs(triples/2, [1]).
:- ptx_list_output(triples/2, 2, max_length(5)).
triples(X, L) :- findall(t(D, 7, D), hop(X, _, D), L).
:- mode(just_one(+, -)).
:- ptx_id_inputs(just_one/2, [1]).
:- ptx_list_output(just_one/2, 2, max_length(2)).
just_one(X, L) :- findall(X-0, X > 0, L).
:- mode(no_width(+, -, -)).
:- ptx_id_inputs(no_width/3, [1]).
:- ptx_list_output(no_width/3, 2, max_length(0)).
no_width(X, L, N) :- findall(Y-D, hop(X, Y, D), L), length(L, N).
% A list from each clause; one that fails after it has collected.
:- mode(either(+, +, -)).
:- ptx_id_inputs(either/3, [2]).
:- ptx_list_output(either/3, 3, max_length(5)).
either(T, X, L) :- T > 0, findall(Y-D, hop(X, Y, D), L), T > 1.
either(T, X, L) :- T =< 0, findall(Y-W, likes(X, Y, W), L).
% The last pair past the width is off the grid: check_failed, not incomplete.
:- mode(late_pair(+, -)).
:- ptx_id_inputs(late_pair/2, [1]).
:- ptx_list_output(late_pair/2, 2, max_length(2)).
late_pair(X, L) :- findall(Y-V, ( likes(X, Y, W), V is Y * W * 700000 ), L).

% Reads: each field new, bound, a constant, or the same variable twice.
:- mode(pair_at(+, +, -, -)).
:- ptx_id_inputs(pair_at/4, [1]).
pair_at(X, I, Y, D) :- findall(Y0-D0, hop(X, Y0, D0), L), nth1(I, L, Y-D).
:- mode(pair_is(+, +, +, -)).
:- ptx_id_inputs(pair_is/4, [1]).
pair_is(X, I, D, T) :-
    findall(Y0-D0, hop(X, Y0, D0), L), ( nth0(I, L, Y-D) -> T = Y ; T = -1 ).
:- mode(zero_at(+, +, -)).
:- ptx_id_inputs(zero_at/3, [1]).
zero_at(X, I, Y) :- findall(Y0-D0, hop(X, Y0, D0), L), nth0(I, L, Y-0).
:- mode(same_at(+, +, -)).
:- ptx_id_inputs(same_at/3, [1]).
same_at(X, I, V) :- findall(Y0-D0, hop(X, Y0, D0), L), nth0(I, L, V-V).
:- mode(not_same(+, +, -)).
:- ptx_id_inputs(not_same/3, [1]).
not_same(X, I, T) :-
    findall(Y0-D0, hop(X, Y0, D0), L), ( \+ nth0(I, L, V-V) -> T = 1 ; T = 0 ).
% The ID field keys a lookup.
:- mode(parent_at(+, +, -, -)).
:- ptx_id_inputs(parent_at/4, [1]).
parent_at(X, I, P, D) :- findall(D0-Y0, hop(X, Y0, D0), L), nth0(I, L, D-Y), parent(Y, P).

% Folds. add/3 totals the second field; closer/3 keeps the nearest pair, the
% first of those that tie.
add(_-D, A0, A) :- A is A0 + D.
closer(Y-D, _-D0, Y-D) :- D < D0.
closer(_-D, Y0-D0, Y0-D0) :- D >= D0.
nearer(Y-D, B0, B) :- B0 = _-D0, ( D < D0 -> B = Y-D ; B = B0 ).
:- mode(total_near(+, -)).
:- ptx_id_inputs(total_near/2, [1]).
total_near(X, T) :- findall(Y-D, hop(X, Y, D), L), foldl(add, L, 0, T).
:- mode(total_from(+, +, -)).
:- ptx_id_inputs(total_from/3, [1]).
total_from(X, S, T) :- findall(Y-D, hop(X, Y, D), L), foldl(add, L, S, T).
:- mode(nearest(+, -, -)).
:- ptx_id_inputs(nearest/3, [1]).
nearest(X, Y, D) :-
    findall(Y1-D1, hop(X, Y1, D1), L), nth0(0, L, Y0-D0), foldl(closer, L, Y0-D0, Y-D).
:- mode(nearest2(+, -, -)).
:- ptx_id_inputs(nearest2/3, [1]).
nearest2(X, Y, D) :-
    findall(Y1-D1, hop(X, Y1, D1), L), nth0(0, L, Y0-D0), foldl(nearer, L, Y0-D0, Y-D).
% The nearest one is still an ID: its parent.
:- mode(nearest_parent(+, -)).
:- ptx_id_inputs(nearest_parent/2, [1]).
nearest_parent(X, P) :-
    findall(Y1-D1, hop(X, Y1, D1), L), nth0(0, L, Y0-D0), foldl(closer, L, Y0-D0, Y-_),
    parent(Y, P).
% The list is an output too, over its width for X = 1, and more than one fold.
:- mode(all_of_it(+, -, -, -, -)).
:- ptx_id_inputs(all_of_it/5, [1]).
:- ptx_list_output(all_of_it/5, 3, max_length(4)).
all_of_it(X, T, L, Lo, Hi) :-
    findall(Y-D, hop(X, Y, D), L), foldl(add, L, 0, T), foldl(span, L, 1000-(-1000), Lo-Hi).
span(_-D, Lo0-Hi0, Lo-Hi) :- Lo is min(Lo0, D), Hi is max(Hi0, D).
% What the closure adds, integers as elements, and order: base-10 digits.
:- mode(over(+, +, -)).
:- ptx_id_inputs(over/3, [1]).
over(X, K, N) :- findall(D, hop(X, _, D), L), foldl(count_over(K, 1), L, 0, N).
count_over(K, One, D, N0, N) :- ( D > K -> N is N0 + One ; N = N0 ).
:- mode(digits(+, -)).
:- ptx_id_inputs(digits/2, [1]).
digits(X, N) :- findall(Y, hop(X, Y, _), L), foldl(digit, L, 0, N).
digit(Y, N0, N) :- N is N0 * 10 + Y.
% Heads: one variable for both fields, constant fields, the element unused.
:- mode(heads(+, -, -)).
:- ptx_id_inputs(heads/3, [1]).
heads(X, A, B) :-
    findall(Y-D, hop(X, Y, D), L),
    ( foldl(same, L, 0, A0) -> A = A0 ; A = -1 ), ( foldl(kind, L, 0, B0) -> B = B0 ; B = -1 ).
same(Y-Y, N0, N) :- N is N0 + Y.
kind(1-0, N0, N) :- N is N0 * 10 + 1.
kind(6-D, N0, N) :- N is N0 * 10 + D.
kind(3-_, 0, 7).
:- mode(tally(+, -)).
:- ptx_id_inputs(tally/2, [1]).
tally(X, N) :- findall(Y-D, hop(X, Y, D), L), foldl(tick, L, 0, N).
tick(_, N0, N) :- N is N0 + 1.

% A step that fails: where a distance is K. The steps after it don't run
% (stop_at's would leave the grid), and none brings the fold back.
:- mode(without(+, +, -)).
:- ptx_id_inputs(without/3, [1]).
without(X, K, T) :- findall(Y-D, hop(X, Y, D), L), foldl(add_unless(K), L, 0, T).
add_unless(K, _-D, A0, A) :- D =\= K, A is A0 + D.
:- mode(stop_at(+, +, -)).
:- ptx_id_inputs(stop_at/3, [1]).
stop_at(X, K, T) :-
    ( findall(Y-D, hop(X, Y, D), L), foldl(big_unless(K), L, 1, _) -> T = 1 ; T = 0 ).
big_unless(K, _-D, A0, A) :- D =\= K, A is A0 * 4000.
% A running sum that leaves the grid in the middle and would come back; and
% a branch not taken that would leave it.
:- mode(swing(+, +, -)).
:- ptx_id_inputs(swing/3, [1]).
swing(X, K, T) :- findall(Y-D, hop(X, Y, D), L), foldl(scaled(K), L, 0, T).
scaled(K, _-D, A0, A) :- A is A0 + D * K.
:- mode(careful(+, -)).
:- ptx_id_inputs(careful/2, [1]).
careful(X, T) :- findall(Y-D, hop(X, Y, D), L), foldl(small, L, 0, T).
small(_-D, A0, A) :- ( D > 5 -> A = A0 ; A is A0 + D * 3000000 - D * 3000000 + D ).
% The findall/3 ends before the fold starts: an error in the third answer
% wins over a step that fails on the first.
:- mode(late_answer(+, -)).
:- ptx_id_inputs(late_answer/2, [1]).
late_answer(X, T) :-
    findall(Y-V, ( likes(X, Y, W), V is Y * W * 700000 ), L), foldl(never, L, 0, T).
never(Y-_, A, A) :- Y > 9.

% Steps that look things up, aggregate, recurse or fold a list of their own.
:- mode(parents_sum(+, -)).
:- ptx_id_inputs(parents_sum/2, [1]).
parents_sum(X, T) :- findall(Y-D, hop(X, Y, D), L), foldl(add_parent, L, 0, T).
add_parent(Y-_, A0, A) :- ( parent(Y, P) -> A is A0 + P ; A is A0 + 100 ).
:- mode(climb(+, -)).
:- ptx_id_inputs(climb/2, [1]).
climb(X, Y) :- findall(D, hop(X, _, D), L), foldl(up_one, L, X, Y).
up_one(_, Y0, Y) :- ( parent(Y0, P) -> Y = P ; Y = Y0 ).
:- mode(friends_total(+, -)).
:- ptx_id_inputs(friends_total/2, [1]).
friends_total(X, T) :- findall(Y-D, hop(X, Y, D), L), foldl(friend, L, 0, T).
friend(Y-D, A0, A) :-
    findall(Z-W, likes(Y, Z, W), K), foldl(add, K, D, S),
    aggregate_all(count, likes(Y, _, _), C), A is A0 + S * 10 + C.
:- ptx_bound(height/2, max_depth(3)).
height(X, H) :- ( root(X) -> H = 0 ; parent(X, P), height(P, H0), H is H0 + 1 ).
:- mode(heights(+, -)).
:- ptx_id_inputs(heights/2, [1]).
heights(X, T) :- findall(Y-D, hop(X, Y, D), L), foldl(add_height, L, 0, T).
add_height(Y-_, A0, A) :- height(Y, H), A is A0 + H.
% The same with a bound that 3 and 4 are past: the step makes the row
% incomplete, unless an earlier one has failed (at a distance of K).
:- ptx_bound(low/2, max_depth(1)).
low(X, H) :- ( root(X) -> H = 0 ; parent(X, P), low(P, H0), H is H0 + 1 ).
:- mode(lows(+, +, -)).
:- ptx_id_inputs(lows/3, [1]).
lows(X, K, T) :- findall(Y-D, hop(X, Y, D), L), foldl(add_low(K), L, 0, T).
add_low(K, Y-D, A0, A) :- D =\= K, low(Y, H), A is A0 + H.

% The fold in a callee, inside other enumerations, in a branch, under \+.
:- mode(nearer_to(+, +, -)).
:- ptx_id_inputs(nearer_to/3, [1, 2]).
nearer_to(X, Y, T) :- reach(X, A), reach(Y, B), ( A < B -> T = 1 ; T = 0 ).
reach(X, T) :- findall(Y-D, hop(X, Y, D), L), foldl(add, L, 0, T).
:- mode(most_reach(+, -)).
:- ptx_id_inputs(most_reach/2, [1]).
most_reach(X, M) :- aggregate_all(max(T), ( hop(X, Y, _), reach(Y, T) ), M).
:- mode(reaches(+, -)).
:- ptx_id_inputs(reaches/2, [1]).
:- ptx_list_output(reaches/2, 2, max_length(5)).
reaches(X, L) :-
    findall(Y-T, ( hop(X, Y, _), findall(Z-D, hop(Y, Z, D), K), foldl(add_unless(4), K, 0, T) ), L).
:- mode(none_is(+, +, -)).
:- ptx_id_inputs(none_is/3, [1]).
none_is(X, K, T) :-
    findall(Y-D, hop(X, Y, D), L),
    ( X > 1, \+ foldl(add_unless(K), L, 0, _) -> T = 0 ; T = 1 ).

% The nearest neighbour is the next key of a resumed recursion.
:- ptx_bound(chase/2, max_depth(4)).
:- mode(chase(+, -)).
:- ptx_id_inputs(chase/2, [1]).
chase(X, N) :-
    ( root(X) -> N = 0
    ; findall(Y-W, up_or(X, Y, W), L), nth0(0, L, S-V), foldl(closer, L, S-V, Q-_),
      chase(Q, N0), N is N0 + 1 ).
up_or(X, X, 5) :- X > 0.
up_or(X, P, 1) :- parent(X, P).

% A step whose element is an integer and whose accumulator is a pair, and
% accumulators of three fields and of one.
:- mode(low_high(+, -, -)).
:- ptx_id_inputs(low_high/3, [1]).
low_high(X, Lo, Hi) :-
    findall(D, hop(X, _, D), L), foldl(widen, L, 1000-(-1000), Lo-Hi).
widen(D, Lo0-Hi0, Lo-Hi) :- Lo is min(Lo0, D), Hi is max(Hi0, D).
:- mode(rises(+, -, -, -)).
:- ptx_id_inputs(rises/4, [1]).
rises(X, N, S, Last) :-
    findall(Y-D, hop(X, Y, D), L), foldl(rise, L, s(0, 0, X), s(N, S, Last)).
rise(Y-D, s(N0, S0, P), s(N, S, Y)) :- N is N0 + 1, ( D > P -> S is S0 + D ; S = S0 ).
:- mode(alternate(+, -)).
:- ptx_id_inputs(alternate/2, [1]).
alternate(X, T) :- findall(f(D), hop(X, _, D), L), foldl(twice_less, L, f(1), f(T)).
twice_less(f(D), f(A0), f(A)) :- ( D =:= 0 -> A = A0 ; A is A0 * 2 - D ).

% One variable in two of the step's arguments ([dot] on #4623): it compares.
% Between a pair, the accumulator and the result; in a pair; between a pair
% and the closure; between a field and the accumulator's; for whole pairs.
:- mode(one_key(+, -)).
:- ptx_id_inputs(one_key/2, [1]).
one_key(X, T) :- findall(Y-D, ( hop(X, Y, D), Y > 1 ), L), nth0(0, L, K-_), foldl(same_key, L, K-0, _-T).
same_key(Y-D, Y-A0, Y-A) :- A is A0 + D.
:- mode(all_loops(+, -)).
:- ptx_id_inputs(all_loops/2, [1]).
all_loops(X, T) :- findall(Y-D, hop(X, Y, D), L), foldl(loop_step, L, 0, T).
loop_step(Y-Y, A0, A) :- A is A0 + Y.
:- mode(all_at(+, +, -)).
:- ptx_id_inputs(all_at/3, [1]).
all_at(X, K, T) :- findall(Y-D, hop(X, Y, D), L), foldl(at_key(K), L, 0, T).
at_key(K, K-D, A0, A) :- A is A0 + D.
:- mode(linked(+, +, -, -)).
:- ptx_id_inputs(linked/4, [1]).
linked(X, S, Y, D) :- findall(Y1-D1, ( hop(X, Y1, D1), Y1 > 1 ), L), foldl(link, L, 0-S, Y-D).
link(Y-D, A-D, Y-D1) :- D1 is D + A * 0.
:- mode(all_same(+, -, -)).
:- ptx_id_inputs(all_same/3, [1]).
all_same(X, Y, D) :- findall(Y1-D1, ( hop(X, Y1, D1), Y1 > 1 ), L), nth0(0, L, A-B), foldl(identical, L, A-B, Y-D).
identical(E, E, E).
% No pair may be stored at all.
:- mode(no_pairs(+, -)).
:- ptx_id_inputs(no_pairs/2, [1]).
:- ptx_list_output(no_pairs/2, 2, max_length(0)).
no_pairs(X, L) :- findall(Y-D, hop(X, Y, D), L).
:- mode(no_scaled_pairs(+, -)).
:- ptx_id_inputs(no_scaled_pairs/2, [1]).
:- ptx_list_output(no_scaled_pairs/2, 2, max_length(0)).
no_scaled_pairs(X, L) :- findall(Y-Z, ( hop(X, Y, _), Z is Y * 4000000 ), L).
:- mode(no_scaled(+, -)).
:- ptx_id_inputs(no_scaled/2, [1]).
:- ptx_list_output(no_scaled/2, 2, max_length(0)).
no_scaled(X, L) :- findall(Z, ( hop(X, Y, _), Z is Y * 4000000 ), L).
"""
# 1: five neighbours, a tie for the nearest (3 and 5 at -2), 4 at 4. 2: a real
# 0 in the distance, equal pairs. 3: one, itself. 4: none. 5: a distance equal
# to the ID, falling distances. 6: large swings that cancel.
PAIR_FACTS = AGG_FACTS + (
    " hop(1, 2, 5). hop(1, 3, -2). hop(1, 4, 4). hop(1, 5, -2). hop(1, 6, 9)."
    " hop(2, 1, 0). hop(2, 6, 3). hop(2, 6, 3). hop(3, 3, 3)."
    " hop(5, 5, 5). hop(5, 2, 2). hop(5, 1, -1)."
    " hop(6, 1, 9). hop(6, 2, 8). hop(6, 3, -8). hop(6, 4, -9).")
_XKS = [[x, k] for x in AGG_IDS for k in (-2, 0, 1, 2, 3, 4, 5, 9)]
PAIR_READ_CASES = {
    "near_list/2": _XS, "near_swapped/4": _XS, "triples/2": _XS, "just_one/2": _XS,
    "no_width/3": _XS, "either/3": [[t, x] for t in (0, 1, 2) for x in AGG_IDS],
    "late_pair/2": _XS,
    "pair_at/4": _XIS, "pair_is/4": [[x, i, d] for x in (1, 2, 3, 4) for i in (-1, 0, 1, 2, 5)
                                     for d in (0, 3, 4, 5)],
    "zero_at/3": _XIS, "same_at/3": _XIS, "not_same/3": _XIS, "parent_at/4": _XIS,
}
FOLD_CASES = {
    "total_near/2": _XS, "total_from/3": [[x, s] for x in AGG_IDS for s in (0, -7, M, -M, M - 20)],
    "nearest/3": _XS, "nearest2/3": _XS, "nearest_parent/2": _XS, "all_of_it/5": _XS,
    "over/3": _XKS, "digits/2": _XS, "heads/3": _XS, "tally/2": _XS,
    "without/3": _XKS, "stop_at/3": _XKS,
    "swing/3": [[x, k] for x in AGG_IDS for k in (1, 900000, 1000000, 1800000, -1000000)],
    "careful/2": _XS, "late_answer/2": _XS,
    "parents_sum/2": _XS, "climb/2": _XS, "friends_total/2": _XS, "heights/2": _XS,
    "lows/3": _XKS,
    "nearer_to/3": [[x, y] for x in AGG_IDS for y in AGG_IDS], "most_reach/2": _XS,
    "reaches/2": _XS, "none_is/3": _XKS, "chase/2": _XS,
    "low_high/3": _XS, "rises/4": _XS, "alternate/2": _XS,
    "one_key/2": _XS, "all_loops/2": _XS, "all_at/3": _XKS, "linked/4": _XKS, "all_same/3": _XS,
}
PAIR_CASES = {**PAIR_READ_CASES, **FOLD_CASES}


WIDTH_ZERO = ("no_pairs/2", "no_scaled_pairs/2", "no_scaled/2")


def pair_lower(pred, options=None):
    return R.lower([], pred, PAIR_FACTS, program_text=PAIRS, options=options)


class PairCase(unittest.TestCase):
    """Runs PAIRS; its subclasses hold the tests."""

    def run_pred(self, predicate, rows, options=None):
        return check(self, [], predicate, PAIR_FACTS, rows, program_text=PAIRS, options=options)

    def answers(self, predicate, rows, options=None):
        _rp, got, _ = self.run_pred(predicate, rows, options)
        return [g["outputs"] if g["status"] == "ok" and not int(g["bad"]) else g["status"]
                for g in got]


# Five pairs for X = 4, one more than the width; one, of zeros, for X = 2.
LATE_FIELD = """
:- ptx_id_domain(5).
:- ptx_table(wit/3, [max_answers(5)]).
:- mode(late_field(+, -, -, -)).
:- ptx_id_inputs(late_field/4, [1]).
:- ptx_list_output(late_field/4, 2, max_length(4)).
late_field(X, L, A, T) :- findall(Y-Z, wit(X, Y, Z), L), nth0(0, L, A-_), foldl(add, L, 0, T).
add(_-D, A0, A) :- A is A0 + D.
"""
LATE_FIELD_FACTS = " ".join(f"wit(4, {k}, {-k})." for k in range(1, 6)) + " wit(2, 0, 0)."


def late_field(rp, col):
    """The kernel's tables with LATE in column ``col`` (c2 or c3) of X = 4's
    fifth pair alone."""
    cells = list(rp.host_tables)
    cells[rp.prog.table_offset[f"t_wit_3_k1_s5_{col}"] + 3] = LATE
    return cells


@unittest.skipUnless(HAVE_SWIPL, "needs swipl")
class PairListTest(PairCase):
    """Note §10.9: lists of flat terms such as Y-D, built and read."""

    def test_against_swi(self):
        for pred, rows in PAIR_READ_CASES.items():
            self.run_pred(pred, rows)

    def test_values(self):
        ids = [[x] for x in range(1, 7)]
        self.assertEqual(self.answers("near_list/2", ids),
                         ["incomplete", [[[1, 0], [6, 3], [6, 3]]], [[[3, 3]]], [[]],
                          [[[5, 5], [2, 2], [1, -1]]], [[[1, 9], [2, 8], [3, -8], [4, -9]]]])
        self.assertEqual(self.answers("near_swapped/4", [[2], [4]]),
                         [[3, [[0, 1], [3, 6], [3, 6]], 1], [0, [], -9]])
        self.assertEqual(self.answers("triples/2", [[2], [5]]),
                         [[[[0, 7, 0], [3, 7, 3], [3, 7, 3]]], [[[5, 7, 5], [2, 7, 2], [-1, 7, -1]]]])
        self.assertEqual(self.answers("just_one/2", [[3]]), [[[[3, 0]]]])
        self.assertEqual(self.answers("no_width/3", [[1], [4]]), ["incomplete", [[], 0]])
        # 1: 2*5, 3*-2, then 4*7*700,000, past 2^24, over the width of 2 too.
        # 2: three pairs, all on the grid.
        self.assertEqual(self.answers("late_pair/2", [[1], [2], [4]]),
                         ["check_failed", "incomplete", [[[1, 0], [2, 2800000]]]])
        # A field that is bound is compared; one variable twice, with itself.
        self.assertEqual(self.answers("pair_at/4", [[1, 2], [2, 1], [2, 4], [4, 1]]),
                         [[3, -2], [1, 0], "fail", "fail"])
        self.assertEqual(self.answers("pair_is/4", [[2, 1, 3], [2, 1, 0], [2, 0, 0], [2, 3, 3]]),
                         [[6], [-1], [1], [-1]])
        self.assertEqual(self.answers("zero_at/3", [[2, 0], [2, 1], [3, 0]]), [[1], "fail", "fail"])
        self.assertEqual(self.answers("same_at/3", [[5, 0], [5, 1], [5, 2], [3, 0]]),
                         [[5], [2], "fail", [3]])
        self.assertEqual(self.answers("parent_at/4", [[2, 1], [2, 0], [5, 1]]), [[1, 3], "fail", [1, 2]])

    def test_plain_swi(self):
        # The author's program in plain SWI, without the oracle.
        goals = [f"{p}({x}, O)" for p in ("near_list", "triples") for x in (2, 3, 5)]
        plain = swi_direct(PAIRS, PAIR_FACTS, *goals)
        shown = [",".join(("t(%d,%d,%d)" if len(e) == 3 else "%d-%d") % tuple(e) for e in o[0])
                 for p in ("near_list/2", "triples/2") for o in self.answers(p, [[2], [3], [5]])]
        self.assertEqual("".join(plain), "".join(f"[{s}]" for s in shown))     # 1- -1 without its space

    def test_options_agree(self):
        # Every packing and read option, and a check of every value, give the
        # same rows; every column that is not an answer's is a stored 0.
        for pred in ("near_list/2", "near_swapped/4", "triples/2", "either/3", "late_pair/2"):
            rows, base = PAIR_CASES[pred], None
            for options in ({}, {"list_pack": "select"}, {"list_reads": "all"}):
                e = pair_lower(pred, options)
                got = R.RowPredicate(e).run_cpu(rows)
                base = base or got
                self.assertEqual(got, base, (pred, options))
                rp = R.RowPredicate(e, paranoid=True)
                self.assertEqual(rp.run_cpu(rows), base, pred)
                for row in rows:
                    if rp.input_bad(row):
                        continue
                    vals, st = raw_row(rp, row)
                    self.assertFalse([v for v in vals if v != v], (pred, row))
                    if st != R.ROW_OK and rp.prog.lists:
                        self.assertFalse([vals[i] for i in list_elem_columns(rp) if vals[i]])

    def test_columns(self):
        e = pair_lower("near_swapped/4")
        self.assertEqual(e["lists"], [{
            "position": 3, "max_length": 5, "length": "out_3_len", "pack": "store",
            "functor": "-", "fields": 2,
            "elements": [f"out_3_f{k}_e{j}" for k in (1, 2) for j in range(1, 6)]}])
        self.assertEqual(e["outputs"], ["out_2", "out_3_len", *e["lists"][0]["elements"], "out_4", "bad"])
        rp = R.RowPredicate(e)
        # One field after the other, each padded with 0 from the length on.
        self.assertEqual(raw_row(rp, [2])[0], [3, 3, 0, 3, 3, 0, 0, 1, 6, 6, 0, 0, 1, 0])
        flat = [3, 3, 0, 3, 3, 0, 0, 1, 6, 6, 0, 0, 1]
        values = [3, [[0, 1], [3, 6], [3, 6]], 1]
        self.assertEqual((rp.n_out, rp.list_terms), (13, {3: ("-", 2)}))
        self.assertEqual(rp.head_values(flat), values)
        self.assertEqual(rp.flat_outputs(values), flat)
        for wrong in ([1, [[0, 1, 2]], 1], [1, [4], 1], [6, [[0, 1]] * 6, 1]):
            with self.assertRaises(ValueError):
                rp.flat_outputs(wrong)
        # A pair is stored by one op, both fields at one position under one guard.
        stores = [o for o in e["case"]["ops"] if o["op"] == "list_store"]
        self.assertEqual([len(o["values"]) for o in stores], [2] * 5)
        self.assertEqual(rp.ptx.count("cvt.rzi.u32.f32 %lu"), 5 + 1)
        for ins in [i for i in rp.prog.ir if i[0] == "st_list"]:
            # Field k goes to column 2 + 5 * k of the output, D before Y.
            self.assertIn(f"    @%q st.global.f32 [%la+8], {ins[3][0]};\n"
                          f"    @%q st.global.f32 [%la+28], {ins[3][1]};\n", rp.ptx)
        self.assertEqual(rp.ptx.count("@%q st.global.f32 [%la+"), 10)
        self.assertEqual(rp.ptx.count("$FILL_0:"), 1)

    def test_every_field_is_read(self):
        # A value off the grid in either field of the last answer alone ends
        # the row, before the width and before any read ([dot]).
        for options in ({}, {"list_reads": "all"}, {"list_pack": "select"}):
            e = R.lower([], "late_field/4", LATE_FIELD_FACTS, program_text=LATE_FIELD, options=options)
            for col in ("c2", "c3"):
                rp = R.RowPredicate(e, paranoid=True)
                self.assertEqual(raw_row(rp, [4])[1], R.ROW_INCOMPLETE)
                rp.host_tables = late_field(rp, col)
                vals, st, _viol, bad = raw_kernel(rp, [4])
                self.assertEqual((st, bad), (R.ROW_CHECK_FAILED, LATE), (options, col))
                self.assertEqual({vals[i] for i, n in enumerate(rp.kernel_outputs) if "_f" in n}, {0})
                self.assertEqual(raw_row(rp, [2]), ([1] + [0] * 11, R.ROW_OK))

    def test_random_relations(self):
        rng = random.Random(1226)
        n = 5
        for m, pack in ((2, "store"), (6, "store"), (3, "select")):
            facts = [f"r({x}, {rng.randint(1, n)}, {rng.choice([0, 0, 1, -3, 4, M, -M])})."
                     for x in range(1, n + 1) for _ in range(rng.choice([0, 1, m, m + 1, 7]))]
            rng.shuffle(facts)
            text = f"""
:- ptx_id_domain({n}).
:- ptx_table(r/3, [max_answers(7), ids([2])]).
:- mode(q(+, +, -, -, -, -)).
:- ptx_id_inputs(q/6, [1]).
:- ptx_list_output(q/6, 3, max_length({m})).
q(X, I, L, N, A, B) :-
    findall(V-K, ( r(X, K, V), V =\\= 4 ), L), length(L, N),
    ( nth1(I, L, A0-K1) -> A = A0, findall(K2-W, r(K1, K2, W), J),
                           ( nth1(N, J, B0-_) -> B = B0 ; B = -7 )
    ; A = -7, B = -8 ).
"""
            rows = [[x, i] for x in range(1, n + 1) for i in range(-1, 9)]
            _rp, got, _ = check(self, [], "q/6", " ".join(facts), rows, program_text=text,
                                options={"list_pack": pack})
            self.assertIn("ok", {g["status"] for g in got})

    def test_refusals(self):
        self.refused([
            ("p(X, N) :- findall(Y-(D-1), hop(X, Y, D), L), length(L, N).", "findall_template"),
            ("p(X, N) :- findall([Y, D], hop(X, Y, D), L), length(L, N).", "findall_template"),
            ("p(X, N) :- findall(t(Y, D, Z), hop(X, Y, D), L), length(L, N), Z = 1.",
             "findall_template"),
            ("p(X, N) :- findall(t(Y,Y,Y,Y,Y,Y,Y,Y,Y), hop(X, Y, _), L), length(L, N).",
             "findall_template"),
            ("p(X, 1) :- findall(Y-D, hop(X, Y, D), L), nth0(0, L, _).", "list_element_shape(nth0/3,(-)/2)"),
            ("p(X, 1) :- findall(Y-D, hop(X, Y, D), L), nth0(0, L, _+_).", "list_element_shape(nth0/3,(-)/2)"),
            ("p(X, 1) :- findall(Y-D, hop(X, Y, D), L), nth1(1, L, 7).", "list_element_shape(nth1/3,(-)/2)"),
            ("p(X, 1) :- findall(Y, hop(X, Y, _), L), nth0(0, L, _-_).", "compound_term"),
            # The distance is no key; nor is an ID mixed with one.
            ("p(X, P) :- findall(Y-D, hop(X, Y, D), L), nth0(0, L, _-K), parent(K, P).",
             "key_not_a_declared_id_input"),
            ("p(X, P) :- findall(A-B, c(X, A, B), L), nth0(0, L, K-_), parent(K, P).\n"
             "c(X, Y, D) :- hop(X, Y, D).\nc(X, D, Y) :- hop(X, Y, D).", "key_not_a_declared_id_input"),
        ])

    def test_list_outputs_of_one_shape(self):
        two = (":- mode(p(+, +, -)).\n:- ptx_id_inputs(p/3, [2]).\n"
               ":- ptx_list_output(p/3, 3, max_length(5)).\n"
               "p(T, X, L) :- T > 0, findall(Y-D, hop(X, Y, D), L).\n")
        for other in ("D", "D+D", "t(D, D, D)"):
            for pack in ("store", "select"):
                with self.assertRaises(R.Refused) as cm:
                    R.lower([], "p/3", PAIR_FACTS, options={"list_pack": pack}, program_text=PAIRS
                            + two + f"p(T, X, L) :- T =< 0, findall({other}, hop(X, _, D), L).\n")
                self.assertIn("list_output_not_a_list_in_every_clause", str(cm.exception))

    def test_width_zero(self):
        # [dot] on #4623: with M = 0 no kernel has a column to store in or to
        # fill, whichever packing is asked for. No answers give the empty
        # list, any answer an incomplete row, and an answer's error wins.
        ids = [[x] for x in range(1, 7)]
        for pred in WIDTH_ZERO:
            for pack in ("store", "select"):
                rp, got, _ = self.run_pred(pred, ids, {"list_pack": pack})
                self.assertEqual(rp.outputs, ["out_2_len", "bad"])
                self.assertNotIn("FILL", rp.ptx)
                self.assertEqual(got[3]["outputs"], [[]])
                self.assertEqual({g["status"] for g in got[:3] + got[4:]},
                                 {"incomplete"} if pred == "no_pairs/2"
                                 else {"incomplete", "check_failed"}, pred)

    def refused(self, cases, base=PAIRS):
        two = ":- mode(p(+, -)).\n:- ptx_id_inputs(p/2, [1]).\n"
        for text, why in cases:
            with self.assertRaises(R.Refused, msg=text) as cm:
                R.lower([], "p/2", PAIR_FACTS, program_text=base + two + text + "\n")
            self.assertIn(why, str(cm.exception), text)


@unittest.skipUnless(HAVE_SWIPL, "needs swipl")
class FoldTest(PairCase):
    """Note §10.9: foldl/4 over a list the row built."""

    def test_against_swi(self):
        for pred, rows in FOLD_CASES.items():
            self.run_pred(pred, rows)

    def test_values(self):
        ids = [[x] for x in range(1, 7)]
        self.assertEqual(self.answers("total_near/2", ids), [[14], [6], [3], [0], [6], [0]])
        # The first of 3 and 5, both at -2; none for 4, which has no neighbour.
        nearest = [[3, -2], [1, 0], [3, 3], "fail", [1, -1], [4, -9]]
        self.assertEqual(self.answers("nearest/3", ids), nearest)
        self.assertEqual(self.answers("nearest2/3", ids), nearest)
        self.assertEqual(self.answers("nearest_parent/2", ids), [[2], "fail", [2], "fail", "fail", [3]])
        # No neighbours: the seed, whatever it is.
        self.assertEqual(self.answers("total_from/3", [[4, -7], [4, M], [2, M], [2, M - 20]]),
                         [[-7], [M], "check_failed", [M - 14]])
        # Over its width of 4, the list is no answer and neither is a fold.
        self.assertEqual(self.answers("all_of_it/5", [[1], [4], [5]]),
                         ["incomplete", [0, [], 1000, -1000], [6, [[5, 5], [2, 2], [1, -1]], -1, 5]])
        self.assertEqual(self.answers("over/3", [[1, 4], [1, -3], [2, 0]]), [[2], [5], [2]])
        self.assertEqual(self.answers("digits/2", [[1], [2], [5]]), [[23456], [166], [521]])
        self.assertEqual(self.answers("heads/3", ids[:5]), [[-1, -1], [-1, 133], [3, 7], [0, 0], [-1, -1]])
        self.assertEqual(self.answers("climb/2", ids), [[1], [1], [2], [4], [1], [1]])

    def test_the_first_failure_or_error_ends_it(self):
        # X = 1's distances: 5, -2, 4, -2, 9. A step that fails at the first,
        # the middle or the last fails the fold.
        self.assertEqual(self.answers("without/3", [[1, 5], [1, 4], [1, 9], [1, 3], [4, 5]]),
                         ["fail", "fail", "fail", [14], [0]])
        # 4000^3 is past 2^24 at the third step: the failure before it wins,
        # and one after it doesn't.
        self.assertEqual(self.answers("stop_at/3", [[1, 5], [1, -2], [1, 4], [1, 9], [1, 3]]),
                         [[0], [0], [0], "check_failed", "check_failed"])
        # 9, 8, -8, -9: 17 million is past 2^24 though the total is 0.
        self.assertEqual(self.answers("swing/3", [[6, 1], [6, 900000], [6, 1000000], [6, -1000000]]),
                         [[0], [0], "check_failed", "check_failed"])
        rp = R.RowPredicate(pair_lower("swing/3"))
        self.assertEqual(raw_kernel(rp, [6, 1000000])[1::2], (R.ROW_CHECK_FAILED, 17000000.0))
        self.assertEqual(self.answers("careful/2", [[1], [5], [2]]), [[5], [6], [6]])
        # 3 is past the bound in the second step; a failure in the first wins.
        self.assertEqual(self.answers("lows/3", [[1, 9], [1, 5], [1, -2], [2, 9], [6, 9], [6, -8]]),
                         ["incomplete", "fail", "fail", [2], "fail", "fail"])
        # The third answer's error comes before the first step's failure.
        self.assertEqual(self.answers("late_answer/2", [[1], [2], [5]]), ["check_failed", "fail", [0]])

    def test_plain_swi(self):
        cases = [(p, args) for p, args in (("total_near", "{x}, O"), ("nearest", "{x}, A, B), O = [A-B"),
                                           ("digits", "{x}, O"),
                                           ("friends_total", "{x}, O"), ("climb", "{x}, O"),
                                           ("reaches", "{x}, O"), ("chase", "{x}, O"))]
        ids = [1, 2, 3, 5, 6]
        for pred, args in cases:
            arity = 3 if pred == "nearest" else 2
            plain = swi_direct(PAIRS, PAIR_FACTS, *[f"{pred}({args.format(x=x)}" + ("]" if arity == 3 else ")")
                                                          for x in ids])
            mine = []
            for o in self.answers(f"{pred}/{arity}", [[x] for x in ids]):
                if isinstance(o, str):
                    mine.append(o)
                elif arity == 3 or isinstance(o[0], list):
                    pairs = [o] if arity == 3 else o[0]
                    mine.append("[" + ",".join(f"{a}-{b}" for a, b in pairs) + "]")
                else:
                    mine.append(f"{o[0]}")
            self.assertEqual("".join(plain), "".join(mine), pred)

    def test_options_agree(self):
        for pred in ("nearest/3", "all_of_it/5", "stop_at/3", "reaches/2"):
            rows, base = PAIR_CASES[pred], None
            for options in ({}, {"list_pack": "select"}, {"list_reads": "all"}):
                e = pair_lower(pred, options)
                got = R.RowPredicate(e).run_cpu(rows)
                base = base or got
                self.assertEqual(got, base, (pred, options))
                self.assertEqual(R.RowPredicate(e, paranoid=True).run_cpu(rows), base, pred)

    def test_looped_passes(self):
        for options in ({"passes": 2}, {"passes": 5}, {"passes": 2, "in_kernel": True}):
            rp, got, _ = self.run_pred("chase/2", _XS, options)
            self.assertTrue(rp.export["loop"]["sites"][0]["resumed"], options)
            self.assertEqual([g["outputs"] for g in got[2:6]], [[0], [1], [2], [3]])
        # A bounded recursion in the step is unrolled with the fold, and one
        # around the fold isn't resumed past it.
        self.run_pred("heights/2", _XS, {"passes": 2})
        text = PAIRS + """
:- ptx_bound(outer/2, max_depth(3)).
:- mode(outer(+, -)).
:- ptx_id_inputs(outer/2, [1]).
outer(X, N) :-
    ( root(X) -> N = 0
    ; findall(Y-D, hop(X, Y, D), L), foldl(add_height, L, 0, H), H < 50,
      parent(X, P), outer(P, N0), N is N0 + 1 ).
"""
        rp, _got, _ = check(self, [], "outer/2", PAIR_FACTS, _XS, program_text=text,
                            options={"passes": 2})
        site = rp.export["loop"]["sites"][0]
        self.assertFalse(site["resumed"])
        self.assertIn("nested_recursion(", site["reason"])

    def test_budget(self):
        # The fold's ops count towards a kernel size limit; there is no
        # recursion here to split, so a limit below them refuses.
        n = len(pair_lower("nearest/3")["case"]["ops"])
        self.assertEqual(len(pair_lower("nearest/3", {"max_ops": n})["case"]["ops"]), n)
        with self.assertRaisesRegex(R.Refused, "kernel_too_large"):
            pair_lower("nearest/3", {"max_ops": n - 1})

    def test_size(self):
        # Ops grow by a fixed amount per slot and per field.
        def ops(s, body, fields=2):
            cols = ", ".join(f"C{k}" for k in range(1, fields + 1))
            t = f"t({cols})"
            text = f"""
:- ptx_id_domain(2).
:- ptx_table(r/{fields + 1}, [max_answers({s})]).
:- mode(q(+, -)).
:- ptx_id_inputs(q/2, [1]).
q(X, T) :- findall({t}, r(X, {cols}), L), {body}.
add1(E, A0, A) :- E = {t}, A is A0 + C1.
keep(E, B0, B) :- E = {t}, B0 = t({cols.replace("C", "B")}), ( C1 < B1 -> B = E ; B = B0 ).
"""
            facts = " ".join(f"r({1 + k % 2}, {', '.join(str(k + j) for j in range(fields))})."
                             for k in range(2 * s))
            return len(R.lower([], "q/2", facts, program_text=text)["case"]["ops"])

        def keep(s, n):
            a, b = (", ".join(f"{v}{k}" for k in range(1, n + 1)) for v in "SR")
            return ops(s, f"nth0(0, L, t({a})), foldl(keep, L, t({a}), t({b})), T = R1", n)
        total = [ops(s, "foldl(add1, L, 0, T)") for s in (4, 8, 16)]
        self.assertEqual(total[2] - total[1], 2 * (total[1] - total[0]))
        by_slots = [keep(s, 2) for s in (4, 8, 16)]
        self.assertEqual(by_slots[2] - by_slots[1], 2 * (by_slots[1] - by_slots[0]))
        by_fields = [keep(8, n) for n in (1, 2, 3, 4)]
        self.assertEqual(len({b - a for a, b in zip(by_fields[1:], by_fields[2:])}), 1)
        self.assertLessEqual((total[1] - total[0]) / 4, 14)

    def test_random_folds(self):
        rng = random.Random(1227)
        n = 5
        for seed in range(3):
            facts = [f"r({x}, {rng.randint(1, n)}, {rng.choice([0, 1, -3, 4, 4, 9, M, -M, M - 5])})."
                     for x in range(1, n + 1) for _ in range(rng.choice([0, 1, 3, 6]))]
            rng.shuffle(facts)
            text = f"""
:- ptx_id_domain({n}).
:- ptx_table(r/3, [max_answers(6), ids([2])]).
:- mode(q(+, +, -, -, -)).
:- ptx_id_inputs(q/5, [1]).
q(X, K, S, Y, D) :-
    findall(V-Z, r(X, Z, V), L), foldl(sum_if(K), L, 0-0, S-_),
    ( nth0(0, L, P) , foldl(best, L, P, D-Y) -> true ; Y = 0, D = 0 ).
sum_if(K, V-_, S0-N0, S-N) :- N is N0 + 1, ( V < K -> S is S0 + V ; N < 6, S = S0 ).
best(V-Z, V0-Z0, W-U) :- ( V > V0 -> W = V, U = Z ; V =:= V0, Z > Z0 -> W-U = V-Z ; W = V0, U = Z0 ).
""".replace("nth0(0, L, P) , foldl(best, L, P, D-Y)", "nth0(0, L, V1-Z1), foldl(best, L, V1-Z1, D-Y)")
            rows = [[x, k] for x in range(1, n + 1) for k in (-M, 0, 4, 5, M)]
            check(self, [], "q/5", " ".join(facts), rows, program_text=text)

    def test_the_programs_own_foldl_wins(self):
        text = AGG + """
:- mode(p(+, -)).
:- ptx_id_inputs(p/2, [1]).
p(X, T) :- foldl(X, 1, 2, T).
foldl(A, B, C, D) :- D is A * 100 + B * 10 + C.
"""
        _rp, got, _ = check(self, [], "p/2", AGG_FACTS, [[1], [2]], program_text=text)
        self.assertEqual([g["outputs"] for g in got], [[112], [212]])

    def test_refusals(self):
        lst = "findall(Y-D, hop(X, Y, D), L), "
        PairListTest.refused(self, [
            # The seed and the result: bound, unbound, and of one shape.
            ("p(X, T) :- " + lst + "foldl(add, L, _, T).", "fold_seed"),
            ("p(X, T) :- " + lst + "foldl(add, L, 0-(1-2), T).", "fold_seed"),
            ("p(X, T) :- " + lst + "T = 3, foldl(add, L, 0, T).", "fold_result"),
            ("p(X, 1) :- " + lst + "foldl(add, L, 0, 14).", "fold_result"),
            ("p(X, 1) :- " + lst + "foldl(closer, L, 0-9, _).", "fold_result"),
            ("p(X, T) :- " + lst + "foldl(closer, L, 0-9, T-T).", "fold_result"),
            # The step: one proof for each element, two equal ones refused too.
            ("p(X, T) :- " + lst + "foldl(two, L, 0, T).\ntwo(_, A, A).\ntwo(_, A, A).",
             "fold_step_nondeterministic"),
            ("p(X, T) :- " + lst + "foldl(two, L, 0, T).\ntwo(Y-Y, A, A).\ntwo(Y-D, _, D) :- Y =\\= D.",
             "fold_step_nondeterministic"),
            ("p(X, T) :- " + lst + "foldl(some, L, 0, T).\nsome(Y-_, _, W) :- likes(Y, _, W).",
             "fold_step_nondeterministic"),
            ("p(X, T) :- " + lst + "foldl(dup, L, 0, T).\ndup(Y-_, A, A) :- likes(Y, 2, 1).",
             "fold_step_nondeterministic"),
            ("p(X, T) :- " + lst + "foldl(p2, L, 0, T).\n"
             "p2(Y-_, A0, A) :- p(Y, B), A is A0 + B.", "mutual_recursion"),
            ("p(X, T) :- " + lst + "foldl(again, L, 0, T).\n"
             "again(Y-_, A0, A) :- findall(Z-D, hop(Y, Z, D), K), foldl(again, K, A0, A).",
             "mutual_recursion"),
            ("p(X, T) :- " + lst + "foldl(X, L, 0, T).", "meta_call"),
            ("p(X, T) :- " + lst + "foldl(m:add, L, 0, T).", "meta_call"),
            ("p(X, T) :- " + lst + "foldl(plus, L, 0, T).", "unknown_predicate"),
            ("p(X, T) :- findall(D, hop(X, _, D), L), foldl(plus, L, 0, T).", "no_primitive(plus/3)"),
            ("p(X, T) :- " + lst + "foldl(add_unless(_), L, 0, T).", "fold_closure_unbound"),
            # A clause of the step that no element or accumulator can match.
            ("p(X, T) :- " + lst + "foldl(odd, L, 0, T).\nodd(_+_, A, A).", "fold_step_shape"),
            ("p(X, T) :- " + lst + "foldl(odd, L, 0-0, T-_).\nodd(_, none, 0-0).", "fold_step_shape"),
            ("p(X, T) :- " + lst + "foldl(odd, L, 0, T).\nodd(_, A-_, A).", "fold_step_shape"),
            # One variable for a pair and for an integer, whichever argument
            # comes first ([dot] on #4623).
            *[("p(X, T) :- " + lst + f"foldl({odd}.", "fold_step_shape") for odd in (
                "odd, L, 0, T).\nodd(E, E, E)", "odd, L, 0, T).\nodd(E, _, E)",
                "odd, L, 0-0, T-_).\nodd(E, E-_, 1-1)", "odd, L, 0-0, T-_).\nodd(Y-_, _, Y)",
                "odd, L, 0-0, T-_).\nodd(Y-_, Y, 1-1)", "odd(X), L, 0, T).\nodd(K, K, A, A)",
                "odd(X), L, 0-0, T-_).\nodd(K, _, K, K)")],
            # The rewritten step's name is reserved, at any arity and also
            # where it is only called ([dot] on #4623).
            ("p(X, T) :- " + lst + "foldl(add, L, 0, T).\n'add/3 on (-)/2 into integers'(_, _, _, 7).",
             "fold_step_name_taken"),
            ("p(X, T) :- " + lst + "foldl(add, L, 0, T).\n'add/3 on (-)/2 into integers'(7).",
             "fold_step_name_taken"),
            ("p(X, T) :- " + lst + "foldl(add, L, 0, A), 'add/3 on (-)/2 into integers'(1, 2, A, T).",
             "fold_step_name_taken"),
            # Two proofs below the step, also inside an aggregate, and guards
            # that overlap.
            *[(start + "\n" + two, "fold_step_nondeterministic") for two in (
                "s(Y-_, A, A) :- twice(Y).\ntwice(Y) :- parent(Y, _).\ntwice(Y) :- parent(Y, _).",
                "s(Y-_, A, A) :- Y > 1.\ns(Y-_, A, A) :- Y > 2.")
              for start in ("p(X, T) :- " + lst + "foldl(s, L, 0, T).",
                            "p(X, T) :- aggregate_all(count, ( hop(X, Z, _), "
                            "findall(Y-D, hop(Z, Y, D), L), foldl(s, L, 0, _) ), T).")],
            # The step always runs here, and the seed's 0 is still no ID.
            ("p(X, P) :- findall(X-1, true, L), foldl(latest, L, 0, Q), parent(Q, P).\nlatest(Y-_, _, Y).",
             "key_not_a_declared_id_input"),
            ("p(X, T) :- " + lst + "foldl(odd, L, 0, T).\nodd(P, A, A) :- P == 1.",
             "insufficiently_instantiated"),
            # Lists it can't go over, and a list in more than the list's place.
            ("p(X, T) :- foldl(add, X, 0, T).", "list_not_built_here(foldl/4)"),
            ("p(X, T) :- foldl(add, L, 0, T), findall(Y-D, hop(X, Y, D), L).",
             "list_not_built_here(foldl/4)"),
            ("p(X, T) :- " + lst + "foldl(add_unless(L), L, 0, T).", "findall_list_used(arg(1))"),
            # The nearest one's ID status is the seed's and every step's.
            ("p(X, P) :- " + lst + "foldl(closer, L, 0-1000, Q-_), parent(Q, P).",
             "key_not_a_declared_id_input"),
            ("p(X, P) :- " + lst + "foldl(latest, L, 0, Q), parent(Q, P).\nlatest(Y-_, _, Y).",
             "key_not_a_declared_id_input"),
            ("p(X, P) :- " + lst + "nth0(0, L, A-B), foldl(mixed, L, A-B, Q-_), parent(Q, P).\n"
             "mixed(Y-D, Y0-D0, Q-D) :- ( D < D0 -> Q = Y ; D0 > 5 -> Q = D ; Q = Y0 ).",
             "key_not_a_declared_id_input"),
        ])


# member/2 on a list the row built (note §10.10), on PAIRS' tables. Here it is
# the goal of an aggregate_all/3 or a findall/3, where every match counts.
ITEMS = PAIRS + r"""
% The items that fit, in order and as often as they are there; the rest.
:- mode(items_below(+, +, -, -)).
:- ptx_id_inputs(items_below/4, [1]).
:- ptx_list_output(items_below/4, 3, max_length(5)).
items_below(X, K, L2, N) :-
    findall(Y-D, hop(X, Y, D), L), findall(D-Y, ( member(Y-D, L), D < K ), L2),
    aggregate_all(count, ( member(_-D1, L), D1 >= K ), N).
% A value that is bound already: a proof for each time it is there.
:- mode(times_there(+, +, -)).
:- ptx_id_inputs(times_there/3, [1]).
times_there(X, D, N) :- findall(D1, hop(X, _, D1), L), aggregate_all(count, member(D, L), N).
:- mode(all_times(+, -)).
:- ptx_id_inputs(all_times/2, [1]).
all_times(X, N) :-
    findall(D, hop(X, _, D), L), length(L, N0), aggregate_all(count, member(_, L), N1),
    aggregate_all(count, ( member(D, L), member(D, L) ), N2), N is ( N0 * 10 + N1 ) * 100 + N2.
% The same through a callee: it still counts twice ([dot]).
:- mode(callee_times(+, +, -)).
:- ptx_id_inputs(callee_times/3, [1]).
callee_times(X, D, N) :- aggregate_all(count, has_distance(X, D), N).
has_distance(X, D) :- findall(D1, hop(X, _, D1), L), member(D, L).
:- mode(callee_items(+, +, -)).
:- ptx_id_inputs(callee_items/3, [1]).
:- ptx_list_output(callee_items/3, 3, max_length(5)).
callee_items(X, K, L) :- findall(Y, far_from(X, K, Y), L).
far_from(X, K, Y) :- findall(Y1-D1, hop(X, Y1, D1), L), member(Y-D, L), D > K.
% Patterns: a constant field, one variable twice, a field another goal bound.
:- mode(patterns(+, +, -, -, -)).
:- ptx_id_inputs(patterns/5, [1]).
patterns(X, K, A, B, C) :-
    findall(Y-D, hop(X, Y, D), L), aggregate_all(count, member(_-0, L), A),
    aggregate_all(sum(V), member(V-V, L), B), aggregate_all(count, ( E is K + 1, member(_-E, L) ), C).
:- mode(threes(+, -, -)).
:- ptx_id_inputs(threes/3, [1]).
threes(X, A, B) :-
    findall(t(D, 7, Y), hop(X, Y, D), L), aggregate_all(sum(D1), member(t(D1, 7, _), L), A),
    aggregate_all(count, member(t(_, 8, _), L), B).
% Two lists: every pair of items in SWI's order, and those that agree.
:- mode(all_pairs(+, +, -)).
:- ptx_id_inputs(all_pairs/3, [1, 2]).
:- ptx_list_output(all_pairs/3, 3, max_length(9)).
all_pairs(X, Y, L) :-
    findall(A, hop(X, A, _), LX), findall(B, likes(Y, B, _), LY),
    findall(A1-B1, ( member(A1, LX), member(B1, LY) ), L).
:- mode(shared(+, +, -)).
:- ptx_id_inputs(shared/3, [1, 2]).
shared(X, Y, N) :-
    findall(A, hop(X, A, _), LX), findall(B, likes(Y, B, _), LY),
    aggregate_all(count, ( member(C, LX), member(C, LY) ), N).
% A list of its own for each item of another; both in scope at once.
:- mode(own_lists(+, -)).
:- ptx_id_inputs(own_lists/2, [1]).
own_lists(X, S) :-
    findall(Y, likes(X, Y, _), LX),
    aggregate_all(sum(V), ( member(Y, LX), findall(Z-D, hop(Y, Z, D), LY),
                            member(Z1-D1, LY), member(W, LX), V is D1 * 10 + W + Z1 ), S).
% An item from an ID column keys a table; one item a level up a recursion.
:- mode(item_parents(+, -)).
:- ptx_id_inputs(item_parents/2, [1]).
:- ptx_list_output(item_parents/2, 2, max_length(5)).
item_parents(X, L2) :- findall(D-Y, hop(X, Y, D), L), findall(P, ( member(_-Y, L), parent(Y, P) ), L2).
:- mode(item_likes(+, -)).
:- ptx_id_inputs(item_likes/2, [1]).
item_likes(X, S) :-
    findall(Y, hop(X, Y, _), L), aggregate_all(sum(W), ( member(Y, L), likes(Y, _, W) ), S).
:- ptx_bound(ups/2, max_depth(2)).
ups(X, N) :- ( root(X) -> N = 0 ; parent(X, P), ups(P, N0), N is N0 + 1 ).
:- mode(item_depths(+, -)).
:- ptx_id_inputs(item_depths/2, [1]).
item_depths(X, S) :- findall(Y, hop(X, Y, _), L), aggregate_all(sum(N), ( member(Y, L), ups(Y, N) ), S).
% max and min fail on no item; if-then-else, \+ and an aggregate per item.
:- mode(ends(+, +, -, -)).
:- ptx_id_inputs(ends/4, [1]).
ends(X, K, A, B) :-
    findall(Y-D, hop(X, Y, D), L), aggregate_all(max(D1), ( member(_-D1, L), D1 =\= K ), A),
    aggregate_all(min(D2), ( member(_-D2, L), D2 =\= K ), B).
:- mode(per_item(+, -)).
:- ptx_id_inputs(per_item/2, [1]).
per_item(X, S) :-
    findall(Y-D, hop(X, Y, D), L),
    aggregate_all(sum(V), ( member(Y-D, L), \+ root(Y), ( D < 0 -> A is 0 - D ; A = D ),
                            aggregate_all(count, ( member(_-D1, L), D1 < D ), R), V is A * 10 + R ), S).
% The list is an output too, over its width for X = 1: no item is tried.
:- mode(out_items(+, -, -)).
:- ptx_id_inputs(out_items/3, [1]).
:- ptx_list_output(out_items/3, 2, max_length(4)).
out_items(X, L, S) :- findall(Y-D, hop(X, Y, D), L), aggregate_all(sum(D1), member(_-D1, L), S).
:- mode(no_items(+, -, -)).
:- ptx_id_inputs(no_items/3, [1]).
:- ptx_list_output(no_items/3, 2, max_length(0)).
no_items(X, L, N) :- findall(D, hop(X, _, D), L), aggregate_all(count, member(_, L), N).
% Errors: in the last answer of the list, which wins over what an item would
% do; and in the goals after member/2, where the first in SWI's order wins.
:- mode(late_item(+, -)).
:- ptx_id_inputs(late_item/2, [1]).
late_item(X, N) :-
    findall(V, ( likes(X, Y, W), V is Y * W * 700000 ), L),
    aggregate_all(count, ( member(V, L), V < 0, ups(4, _) ), N).
:- mode(item_errors(+, +, -)).
:- ptx_id_inputs(item_errors/3, [1]).
item_errors(X, K, N) :-
    findall(Y-D, hop(X, Y, D), L),
    aggregate_all(count, ( member(Y-D, L), ( D =:= K -> ups(Y, _) ; true ), _ is D * 2000000 ), N).
% In a fold's step, and in the clauses of a looped site, before its call.
:- mode(in_step(+, -)).
:- ptx_id_inputs(in_step/2, [1]).
in_step(X, T) :- findall(Y, likes(X, Y, _), L), foldl(low_hops, L, 0, T).
low_hops(Y, A0, A) :-
    findall(D, hop(Y, _, D), L), aggregate_all(count, ( member(D, L), D < 4 ), N), A is A0 * 10 + N.
:- ptx_bound(low_path/2, max_depth(4)).
:- mode(low_path(+, -)).
:- ptx_id_inputs(low_path/2, [1]).
low_path(X, N) :-
    ( root(X) -> N = 0
    ; findall(Y-D, hop(X, Y, D), L), aggregate_all(count, ( member(Y-D, L), D > Y ), C), C < 2,
      parent(X, P), low_path(P, N0), N is N0 + 1 ).
"""
_XYS = [[x, y] for x in AGG_IDS for y in AGG_IDS]
ITEM_CASES = {
    "items_below/4": _XKS, "times_there/3": _XKS, "all_times/2": _XS, "callee_times/3": _XKS,
    "callee_items/3": _XKS, "patterns/5": _XKS, "threes/3": _XS,
    "all_pairs/3": _XYS, "shared/3": _XYS, "own_lists/2": _XS,
    "item_parents/2": _XS, "item_likes/2": _XS, "item_depths/2": _XS, "ends/4": _XKS, "per_item/2": _XS,
    "out_items/3": _XS, "no_items/3": _XS, "late_item/2": _XS, "item_errors/3": _XKS,
    "in_step/2": _XS, "low_path/2": _XS,
}


# The first item that fits (note §10.10): member/2 under once/1, \+ or a
# condition, member/2 with nothing left to bind, and memberchk/2.
ITEMS += r"""
:- mode(first_over(+, +, -, -)).
:- ptx_id_inputs(first_over/4, [1]).
first_over(X, K, Y, D) :- findall(Y1-D1, hop(X, Y1, D1), L), once(( member(Y-D, L), D > K )).
:- mode(first_or(+, +, -)).
:- ptx_id_inputs(first_or/3, [1]).
first_or(X, K, Y) :-
    findall(Y1-D1, hop(X, Y1, D1), L), ( member(Y0-D, L), D > K -> Y = Y0 ; Y = -1 ).
:- mode(none_over(+, +, -)).
:- ptx_id_inputs(none_over/3, [1]).
none_over(X, K, N) :-
    findall(Y1-D1, hop(X, Y1, D1), L), \+ ( member(_-D, L), D > K ), length(L, N).
% memberchk/2 takes the first match; once/1 goes on to one that fits too.
:- mode(distance_to(+, +, -)).
:- ptx_id_inputs(distance_to/3, [1]).
distance_to(X, Y, D) :- findall(Y1-D1, hop(X, Y1, D1), L), memberchk(Y-D, L).
:- mode(chk_or_once(+, +, -, -)).
:- ptx_id_inputs(chk_or_once/4, [1]).
chk_or_once(X, K, A, B) :-
    findall(Y1-D1, hop(X, Y1, D1), L),
    ( memberchk(Y-_, L), Y > K -> A = Y ; A = 0 ), ( once(( member(Z-_, L), Z > K )) -> B = Z ; B = 0 ).
% The condition is committed: a then-branch that fails doesn't try the next
% item, nor the else-branch.
:- mode(committed(+, +, -)).
:- ptx_id_inputs(committed/3, [1]).
committed(X, K, Y) :- findall(Y1-D1, hop(X, Y1, D1), L), ( member(Y0-D, L), D > 0 -> D < K, Y = Y0 ; Y = -1 ).
:- mode(chk_then(+, +, -)).
:- ptx_id_inputs(chk_then/3, [1]).
chk_then(X, K, D) :- findall(D1-Y1, hop(X, Y1, D1), L), memberchk(D-_, L), D < K.
% A yes/no test, bound or with only _ left: once, however often it is there.
:- mode(is_there(+, +, -, -, -)).
:- ptx_id_inputs(is_there/5, [1]).
is_there(X, D, A, B, C) :-
    findall(Y1-D1, hop(X, Y1, D1), L), ( member(_-D, L) -> A = 1 ; A = 0 ),
    ( memberchk(D-_, L) -> B = 1 ; B = 0 ), ( \+ member(_-_, L) -> C = 1 ; C = 0 ).
:- mode(has_d(+, +)).
:- ptx_id_inputs(has_d/2, [1]).
has_d(X, D) :- findall(D1, hop(X, _, D1), L), member(D, L), D < 9.
% \+ exports nothing: Y is still free after it.
:- mode(not_bound(+, +, -)).
:- ptx_id_inputs(not_bound/3, [1]).
not_bound(X, K, Y) :- findall(Y1, hop(X, Y1, _), L), \+ ( member(Y, L), Y > K ), Y = 7.
% Errors: one before the first that fits ends the row, one after it is never
% raised; the list's own come first even so. ups/2 is past its bound at 4.
:- mode(first_deep(+, +, -)).
:- ptx_id_inputs(first_deep/3, [1]).
first_deep(X, K, Y) :- findall(Y1, hop(X, Y1, _), L), once(( member(Y, L), ups(Y, N), N >= K )).
:- mode(any_big(+, +, -)).
:- ptx_id_inputs(any_big/3, [1]).
any_big(X, K, T) :-
    findall(D, hop(X, _, D), L), ( \+ ( member(D, L), D * 2000000 > K ) -> T = 0 ; T = 1 ).
:- mode(late_found(+, -)).
:- ptx_id_inputs(late_found/2, [1]).
late_found(X, T) :-
    findall(V, ( likes(X, Y, W), V is Y * W * 700000 ), L), ( member(V, L), V > 0 -> T = 1 ; T = 0 ).
:- mode(found_in_part(+, -, -)).
:- ptx_id_inputs(found_in_part/3, [1]).
:- ptx_list_output(found_in_part/3, 2, max_length(4)).
found_in_part(X, L, T) :- findall(Y, hop(X, Y, _), L), ( member(2, L) -> T = 1 ; T = 0 ).
% The one found is an ID: it keys a table, a recursion and the next search.
:- mode(first_parent(+, +, -)).
:- ptx_id_inputs(first_parent/3, [1]).
first_parent(X, K, P) :-
    findall(D1-Y1, hop(X, Y1, D1), L), once(( member(D-Y, L), D < K, Y > 1 )), parent(Y, P).
:- mode(two_steps(+, -, -)).
:- ptx_id_inputs(two_steps/3, [1]).
two_steps(X, Y, Z) :-
    findall(A, hop(X, A, _), LX), once(( member(Y, LX), Y =\= X )),
    findall(B, hop(Y, B, _), LY), once(( member(Z, LY), \+ member(Z, LX) )).
% Two lists, a table with several facts and a callee inside one search.
:- mode(first_common(+, +, -)).
:- ptx_id_inputs(first_common/3, [1, 2]).
first_common(X, Y, C) :-
    findall(A, hop(X, A, _), LX), findall(B, likes(Y, B, _), LY), once(( member(C, LX), member(C, LY) )).
:- mode(first_liker(+, +, -, -)).
:- ptx_id_inputs(first_liker/4, [1]).
first_liker(X, K, Y, W) :- findall(A, hop(X, A, _), L), once(( member(Y, L), likes(Y, _, W), W > K )).
:- mode(first_far(+, -)).
:- ptx_id_inputs(first_far/2, [1]).
first_far(X, Y) :- findall(A, hop(X, A, _), L), once(( member(Y, L), far_from(Y, 2, Z), Z > 1 )).
% Different branches inside the search bind the same variable.
:- mode(either_way(+, +, -)).
:- ptx_id_inputs(either_way/3, [1]).
either_way(X, K, V) :-
    findall(Y1-D1, hop(X, Y1, D1), L), once(( member(Y-D, L), ( D > K -> V = Y ; D < 0, V is D * 10 ) )).
% What a search binds, used only in the head of a callee that is inlined, and
% by the goals after a search inside a search ([dot] on #4627).
:- mode(callee_head(+, +, -, -)).
:- ptx_id_inputs(callee_head/4, [1]).
callee_head(X, K, S, N) :-
    ( pick(X, K, Y, D) -> S is Y * 10 + D ; S = -99 ), aggregate_all(count, ( hop(X, Z, _), pick(Z, K, _, _) ), N).
pick(X, K, Y, D) :- findall(Y1-D1, hop(X, Y1, D1), L), once(( member(Y-D, L), D > K )).
:- mode(nested_pick(+, +, -, -)).
:- ptx_id_inputs(nested_pick/4, [1]).
nested_pick(X, K, Y, Z) :-
    findall(A, hop(X, A, _), LX),
    once(( member(Y, LX), findall(B-D, hop(Y, B, D), LY), once(( member(Z-D1, LY), D1 >= K )), Z =\= Y )).
% An alias of the item, set before and after a test that some items fail, is
% as good a key as the item.
:- mode(alias_parent(+, +, -)).
:- ptx_id_inputs(alias_parent/3, [1]).
alias_parent(X, K, S) :-
    findall(Y1-D1, hop(X, Y1, D1), L),
    ( member(Y-D, L), A = Y, D < K, B = A, B > 1 -> parent(A, P), parent(B, Q), S is P * 10 + Q ; S = 0 ).
% A branch that fails leaves the other's bindings.
:- mode(fail_branch(+, +, -)).
:- ptx_id_inputs(fail_branch/3, [1]).
fail_branch(X, K, S) :-
    findall(Y1-D1, hop(X, Y1, D1), L), ( memberchk(Y-K, L) -> Z = Y ; K > 4, fail ),
    ( K < 0 -> fail ; W = Z ), Z = W, S is Z + W.
% Searches inside an enumeration, in a fold's step, and in a looped site.
:- mode(who_reaches(+, -)).
:- ptx_id_inputs(who_reaches/2, [1]).
:- ptx_list_output(who_reaches/2, 2, max_length(5)).
who_reaches(X, L) :-
    findall(Y, ( hop(X, Y, _), findall(Z-D, hop(Y, Z, D), K), once(( member(Z1-D1, K), D1 >= 2 )), Z1 < 6,
                 \+ memberchk(Y-_, K) ), L).
:- mode(chk_step(+, -)).
:- ptx_id_inputs(chk_step/2, [1]).
chk_step(X, T) :- findall(Y, hop(X, Y, _), L), foldl(second, L, 0, T).
second(Y, A0, A) :- findall(Z-D, hop(Y, Z, D), L), ( memberchk(1-D, L) -> A is A0 * 10 + D ; A = A0 ).
:- ptx_bound(climb_first/2, max_depth(4)).
:- mode(climb_first(+, -)).
:- ptx_id_inputs(climb_first/2, [1]).
climb_first(X, N) :-
    ( root(X) -> N = 0
    ; findall(D-Y, hop(X, Y, D), L), ( member(D0-_, L), D0 > 8 -> D0 < 9 ; true ),
      parent(X, P), climb_first(P, N0), N is N0 + 1 ).
"""
FIND_CASES = {
    "first_over/4": _XKS, "first_or/3": _XKS, "none_over/3": _XKS, "distance_to/3": _XKS,
    "chk_or_once/4": _XKS, "committed/3": _XKS, "chk_then/3": _XKS, "is_there/5": _XKS, "has_d/2": _XKS,
    "not_bound/3": _XKS, "first_deep/3": _XKS,
    "any_big/3": [[x, k] for x in AGG_IDS for k in (0, 7999999, 10000000, 16000000)],
    "late_found/2": _XS, "found_in_part/3": _XS, "first_parent/3": _XKS, "two_steps/3": _XS,
    "first_common/3": _XYS, "first_liker/4": _XKS, "first_far/2": _XS, "either_way/3": _XKS,
    "callee_head/4": _XKS, "nested_pick/4": _XKS, "alias_parent/3": _XKS, "fail_branch/3": _XKS,
    "who_reaches/2": _XS, "chk_step/2": _XS, "climb_first/2": _XS,
}


# The first item's second field, by a sum and by the first match, on
# late_field/4's facts.
LATE_ITEMS = LATE_FIELD + """
:- mode(late_item_sum(+, -)).
:- ptx_id_inputs(late_item_sum/2, [1]).
late_item_sum(X, S) :- findall(Y-Z, wit(X, Y, Z), L), aggregate_all(sum(Z), member(1-Z, L), S).
:- mode(late_item_chk(+, -)).
:- ptx_id_inputs(late_item_chk/2, [1]).
late_item_chk(X, S) :- findall(Y-Z, wit(X, Y, Z), L), ( memberchk(1-Z, L) -> S = Z ; S = 5 ).
"""


def item_lower(pred, options=None):
    return R.lower([], pred, PAIR_FACTS, program_text=ITEMS, options=options)


class ItemCase(PairCase):
    """Runs ITEMS; its subclasses hold the tests."""

    def run_pred(self, predicate, rows, options=None):
        return check(self, [], predicate, PAIR_FACTS, rows, program_text=ITEMS, options=options)

    def refused(self, cases):
        PairListTest.refused(self, cases, ITEMS)


@unittest.skipUnless(HAVE_SWIPL, "needs swipl")
class MemberTest(ItemCase):
    """Note §10.10: member/2 in an enumeration, one proof per item that fits."""

    def test_against_swi(self):
        for pred, rows in ITEM_CASES.items():
            self.run_pred(pred, rows)

    def test_values(self):
        ids = [[x] for x in range(1, 7)]
        # In the list's order, and as often as they are there.
        self.assertEqual(self.answers("items_below/4", [[1, 5], [2, 4], [2, 0], [4, 9]]),
                         [[[[-2, 3], [4, 4], [-2, 5]], 2], [[[0, 1], [3, 6], [3, 6]], 0], [[], 3], [[], 0]])
        # A bound item counts once for each time it is there, in the clause and
        # through a callee: -2 is there twice for X = 1, 3 twice for X = 2.
        for pred in ("times_there/3", "callee_times/3"):
            self.assertEqual(self.answers(pred, [[1, -2], [1, 5], [2, 3], [2, 1], [4, 0]]),
                             [[2], [1], [2], [0], [0]], pred)
        # 5 items; 2 * 2 + 1 + 1 + 1 pairs that agree.
        self.assertEqual(self.answers("all_times/2", ids), [[5507], [3305], [1101], [0], [3303], [4404]])
        # The left list is the outer loop.
        self.assertEqual(self.answers("all_pairs/3", [[5, 4], [2, 4], [4, 4], [1, 1]]),
                         [[[[5, 1], [5, 2], [2, 1], [2, 2], [1, 1], [1, 2]]],
                          [[[1, 1], [1, 2], [6, 1], [6, 2], [6, 1], [6, 2]]], [[]], "incomplete"])
        self.assertEqual(self.answers("shared/3", [[1, 1], [5, 2], [4, 1], [3, 5]]), [[3], [3], [0], [0]])
        self.assertEqual(self.answers("item_parents/2", [[1], [2], [6]]),
                         [[[1, 2, 3, 1, 1]], [[1, 1]], [[1, 2, 3]]])
        self.assertEqual(self.answers("ends/4", [[1, 9], [2, 3], [3, 3], [4, 0]]),
                         [[5, -2], [0, 0], "fail", "fail"])

    def test_plain_swi(self):
        cases = [("items_below({}, 4, O, _)", "items_below/4", [4]), ("callee_items({}, 2, O)", "callee_items/3", [2]),
                 ("all_times({}, O)", "all_times/2", []), ("own_lists({}, O)", "own_lists/2", []),
                 ("all_pairs({}, 4, O)", "all_pairs/3", [4]), ("item_likes({}, O)", "item_likes/2", []),
                 ("per_item({}, O)", "per_item/2", []), ("in_step({}, O)", "in_step/2", []),
                 ("low_path({}, O)", "low_path/2", [])]
        for goal, pred, rest in cases:
            xs = [2, 3, 4, 5, 6]
            plain = swi_direct(ITEMS, PAIR_FACTS, *[goal.format(x) for x in xs])
            mine = []
            for o in self.answers(pred, [[x, *rest] for x in xs]):
                o = o if isinstance(o, str) else o[0]
                mine.append("[" + ",".join("-".join(map(str, e)) if isinstance(e, list) else str(e) for e in o) + "]"
                            if isinstance(o, list) else str(o))
            self.assertEqual("".join(plain).replace("--", "- -"), "".join(mine).replace("--", "- -"), pred)

    def test_a_list_over_its_width(self):
        # Five items for X = 1, max_length(4): no sum of the first four.
        self.assertEqual(self.answers("out_items/3", [[1], [5], [4]]),
                         ["incomplete", [[[5, 5], [2, 2], [1, -1]], 6], [[], 0]])
        self.assertEqual(self.answers("no_items/3", [[1], [4]]), ["incomplete", [[], 0]])

    def test_the_first_error_wins(self):
        # The list's third answer is past 2^24; its second item would have gone
        # past the recursion's bound.
        self.assertEqual(self.answers("late_item/2", [[1], [2]]), ["check_failed", [0]])
        # X = 1: 9 * 2,000,000 at the last item. The item with distance 4 is
        # node 4, past the bound, before it; no other item is.
        self.assertEqual(self.answers("item_errors/3", [[1, 9], [1, 4], [1, 5], [2, 3], [4, 4]]),
                         ["check_failed", "incomplete", "check_failed", [3], [0]])
        # X = 6: 9 is the first item, before node 4 at -9.
        self.assertEqual(self.answers("item_errors/3", [[6, -9]]), ["check_failed"])

    def test_options_agree(self):
        for pred in ("items_below/4", "all_pairs/3", "out_items/3", "item_errors/3"):
            rows, base = ITEM_CASES[pred], None
            for options in ({}, {"list_pack": "select"}, {"list_reads": "all"}, {"max_items": 400}):
                e = item_lower(pred, options)
                got = R.RowPredicate(e).run_cpu(rows)
                base = base or got
                self.assertEqual(got, base, (pred, options))
                self.assertEqual(R.RowPredicate(e, paranoid=True).run_cpu(rows), base, pred)

    def test_every_item_is_read(self):
        # The last pair alone is off the grid: no item before it hides it.
        for pred, two in (("late_item_sum/2", 0), ("late_item_chk/2", 5)):
            for col in ("c2", "c3"):
                rp = R.RowPredicate(R.lower([], pred, LATE_FIELD_FACTS, program_text=LATE_ITEMS), paranoid=True)
                self.assertEqual([g["outputs"] for g in rp.run_cpu([[4], [2]])], [[-1], [two]])
                rp.host_tables = late_field(rp, col)
                self.assertEqual(raw_kernel(rp, [4])[1], R.ROW_CHECK_FAILED, (pred, col))

    def test_looped_passes(self):
        for options in ({"passes": 2}, {"passes": 5}, {"passes": 2, "in_kernel": True}):
            rp, got, _ = self.run_pred("low_path/2", _XS, options)
            self.assertTrue(rp.export["loop"]["sites"][0]["resumed"], options)
            self.assertEqual([g["outputs"] for g in got[2:6]], [[0], [1], [2], [3]])

    def test_random_relations(self):
        rng = random.Random(1226)
        n = 5
        for seed in range(3):
            facts = [f"r({x}, {rng.randint(1, n)}, {rng.choice([0, 1, -3, 4, 4, 9, M, -M])})."
                     for x in range(1, n + 1) for _ in range(rng.choice([0, 1, 3, 6]))]
            rng.shuffle(facts)
            text = f"""
:- ptx_id_domain({n}).
:- ptx_table(r/3, [max_answers(6), ids([2])]).
:- mode(q(+, +, -, -, -)).
:- ptx_id_inputs(q/5, [1]).
:- ptx_list_output(q/5, 3, max_length(7)).
q(X, K, L3, N, S) :-
    findall(V-Z, r(X, Z, V), L), findall(Y, r(X, Y, _), L1),
    findall(Z-W, ( member(V-Z, L), V =\\= K, member(Z, L1), r(Z, Y, W), Y > Z ), L3),
    aggregate_all(count, ( member(V1-A, L), member(V1-B, L), A < B ), N),
    aggregate_all(sum(P), ( member(K-Z2, L), member(Z3, L1), P is Z2 * Z3 ), S).
"""
            rows = [[x, k] for x in range(1, n + 1) for k in (0, 4, 9, M)]
            _rp, got, _ = check(self, [], "q/5", " ".join(facts), rows, program_text=text)
            self.assertGreater(len({str(g["outputs"]) for g in got}), 4, seed)

    def test_the_programs_own_member_wins(self):
        # member/2 as a fact table: (club, person), not the library's.
        text = """
:- ptx_id_domain(4).
:- ptx_table(member/2, [max_answers(3), ids([2])]).
:- mode(p(+, -)).
:- ptx_id_inputs(p/2, [1]).
p(X, S) :- aggregate_all(sum(Y), member(X, Y), S).
"""
        _rp, got, _ = check(self, [], "p/2", "member(1, 2). member(1, 4). member(3, 1).", [[1], [2], [3]],
                            program_text=text)
        self.assertEqual([g["outputs"] for g in got], [[6], [0], [1]])
        # As clauses it is theirs too: refused as they are, or compiled as they
        # are, never replaced ([dot]).
        two = ":- mode(p(+, -)).\n:- ptx_id_inputs(p/2, [1]).\n"
        with self.assertRaisesRegex(R.Refused, "list_argument_pattern"):
            R.lower([], "p/2", PAIR_FACTS, program_text=PAIRS + two + """
p(X, N) :- findall(Y, hop(X, Y, _), L), aggregate_all(count, member(_, L), N).
member(X, [X|_]).
member(X, [_|T]) :- member(X, T).
""")
        _rp, got, _ = check(self, [], "p/2", PAIR_FACTS, [[1], [4]], program_text=PAIRS + two + """
p(X, N) :- aggregate_all(count, member(X, 3), N).
member(X, Y) :- X < Y.
member(X, Y) :- X < Y + 2.
""")
        self.assertEqual([g["outputs"] for g in got], [[2], [1]])

    def test_size(self):
        # One op an item, whatever its test, and none for its count; a list
        # inside a list multiplies.
        def ops(s, goal):
            text = f"""
:- ptx_id_domain(2).
:- ptx_table(r/2, [max_answers({s})]).
:- mode(q(+, -)).
:- ptx_id_inputs(q/2, [1]).
q(X, N) :- findall(Y, r(X, Y), L), findall(Z, r(X, Z), K), aggregate_all(count, ( {goal} ), N).
"""
            facts = " ".join(f"r({1 + k % 2}, {k})." for k in range(2 * s))
            return len(R.lower([], "q/2", facts, program_text=text)["case"]["ops"])
        base = {s: ops(s, "member(_, L)") for s in (4, 8, 16)}
        self.assertEqual(base[16] - base[8], 2 * (base[8] - base[4]))
        for s in (4, 8, 16):
            self.assertLessEqual(ops(s, "member(Y, L), member(Y, K)") - base[s], s * s + s)

    def test_item_limit(self):
        # shared/3 goes over 5 fact slots, 3 more, 5 items and 5 * 3.
        for n in (400, 29):
            item_lower("shared/3", {"max_items": n})
        with self.assertRaisesRegex(R.Refused, r"list_items_past_limit\(\d+,max_items\(20\)\)"):
            item_lower("shared/3", {"max_items": 20})
        # The default refuses 200 * 200 before a circuit is built; without
        # member/2 there is no such limit.
        def big(goal, options=None):
            text = f"""
:- ptx_id_domain(2).
:- ptx_table(r/2, [max_answers(200)]).
:- mode(q(+, -)).
:- ptx_id_inputs(q/2, [1]).
q(X, N) :- findall(Y, r(X, Y), L), aggregate_all(count, ( {goal} ), N).
"""
            return R.lower([], "q/2", "r(1, 5).", program_text=text, options=options)
        with self.assertRaisesRegex(R.Refused, r"list_items_past_limit\(40\d\d\d,max_items\(8192\)\)"):
            big("member(Y, L), member(Y, L)")
        big("member(Y, L), member(Y, L)", {"max_items": 50000})
        big("r(X, Y), r(X, Z), Y =< Z")
        item_lower("shared/3", {"max_items": M})
        for bad in (0, -1, "many", M + 1, 2 ** 60):
            with self.assertRaisesRegex(Exception, "max_items"):
                item_lower("shared/3", {"max_items": bad})

    def test_refusals(self):
        lst = "findall(Y-D, hop(X, Y, D), L), "
        self.refused([
            # More than one answer for a row.
            ("p(X, Y) :- " + lst + "member(Y-_, L).", "nondeterministic(member/2)"),
            ("p(X, Y) :- one_of(X, Y).\none_of(X, Y) :- " + lst + "member(Y-_, L).", "nondeterministic(member/2)"),
            ("p(X, T) :- " + lst + "foldl(s(X), L, 0, T).\n"
             "s(X, Y-_, _, Z) :- findall(Z1, likes(X, Z1, _), K), member(Y, K), Z = Y.",
             "fold_step_nondeterministic"),
            # An item of another shape, or a variable for a whole pair.
            ("p(X, N) :- " + lst + "aggregate_all(count, member(_, L), N).", "list_element_shape(member/2"),
            ("p(X, N) :- " + lst + "aggregate_all(count, member(_+_, L), N).", "list_element_shape(member/2"),
            ("p(X, N) :- findall(D, hop(X, _, D), L), aggregate_all(count, member(_-_, L), N).",
             "list_element_shape(member/2"),
            ("p(X, N) :- " + lst + "aggregate_all(count, member(_-(1-2), L), N).", "list_element_shape(member/2"),
            # Not a list this clause has built, or a second use of it.
            ("p(X, N) :- aggregate_all(count, member(_, X), N).", "list_not_built_here(member/2)"),
            ("p(X, N) :- aggregate_all(count, ( member(Y, L), findall(Y, hop(X, Y, _), L) ), N).",
             "list_not_built_here(member/2)"),
            ("p(X, N) :- " + lst + "aggregate_all(count, member(L, L), N).", "findall_list_used(local)"),
            ("p(X, N) :- " + lst + "inner(L, N).\ninner(L, N) :- aggregate_all(count, member(_, L), N).",
             "list_element_shape(member/2,(-)/2)"),
            # An item that may not be an ID is no key.
            ("p(X, S) :- " + lst + "aggregate_all(sum(P), ( member(_-K, L), parent(K, P) ), S).",
             "key_not_a_declared_id_input"),
            ("p(X, S) :- findall(V, c(X, V), L), aggregate_all(sum(P), ( member(K, L), parent(K, P) ), S).\n"
             "c(X, V) :- hop(X, V, _).\nc(X, V) :- hop(X, _, V).", "key_not_a_declared_id_input"),
            # Its own recursion for every item.
            (":- ptx_bound(p/2, max_depth(2)).\np(X, N) :- " + lst + "member(Y-_, L), p(Y, N).",
             "nondeterministic(member/2)"),
        ])


@unittest.skipUnless(HAVE_SWIPL, "needs swipl")
class FirstItemTest(ItemCase):
    """Note §10.10: the first item that fits, and yes/no tests of a list."""

    def test_against_swi(self):
        for pred, rows in FIND_CASES.items():
            self.run_pred(pred, rows)

    def test_values(self):
        # X = 1's items: 2-5, 3-(-2), 4-4, 5-(-2), 6-9.
        self.assertEqual(self.answers("first_over/4", [[1, 3], [1, 5], [1, 9], [2, 0], [4, 0]]),
                         [[2, 5], [6, 9], "fail", [6, 3], "fail"])
        # memberchk/2 stops at the first match, 2; once/1 goes on to one over K.
        self.assertEqual(self.answers("chk_or_once/4", [[1, 1], [1, 2], [1, 4], [1, 9]]),
                         [[2, 2], [0, 3], [0, 5], [0, 0]])
        self.assertEqual(self.answers("chk_then/3", [[1, 9], [1, 5], [1, 0]]), [[5], "fail", "fail"])
        # X = 1: the condition holds for 2-5, which is not under 5; 4-4 would be.
        # X = 4 has no item, so the else-branch runs.
        self.assertEqual(self.answers("committed/3", [[1, 5], [1, 9], [4, 0]]), ["fail", [2], [-1]])
        # -2 is there twice for X = 1; one answer, and it is no output.
        self.assertEqual(self.answers("is_there/5", [[1, -2], [1, 2], [2, 0], [4, 0]]),
                         [[1, 0, 0], [0, 1, 0], [1, 0, 0], [0, 0, 1]])
        self.assertEqual(self.answers("has_d/2", [[1, -2], [1, 9], [1, 3]]), [[], "fail", "fail"])
        self.assertEqual(self.answers("not_bound/3", [[1, 9], [1, 0]]), [[7], "fail"])
        self.assertEqual(self.answers("either_way/3", [[1, 4], [1, 5], [1, 9]]), [[2], [-20], [-20]])
        self.assertEqual(self.answers("chk_step/2", [[1], [6]]), [[-1], [0]])

    def test_plain_swi(self):
        cases = [("first_over({}, 3, O, _)", "first_over/4", [3]), ("chk_or_once({}, 3, _, O)", "chk_or_once/4", [3]),
                 ("committed({}, 9, O)", "committed/3", [9]), ("two_steps({}, _, O)", "two_steps/3", []),
                 ("either_way({}, 5, O)", "either_way/3", [5]), ("first_far({}, O)", "first_far/2", []),
                 ("first_common({}, 1, O)", "first_common/3", [1]), ("climb_first({}, O)", "climb_first/2", []),
                 ("chk_step({}, O)", "chk_step/2", [])]
        for goal, pred, rest in cases:
            xs = [1, 2, 3, 4, 5, 6]
            at = [a.strip(" )") for a in goal.split("(")[1].split(",")].index("O") - 1 - len(rest)
            mine = [o if isinstance(o, str) else str(o[at]) for o in self.answers(pred, [[x, *rest] for x in xs])]
            self.assertEqual("".join(swi_direct(ITEMS, PAIR_FACTS, *[goal.format(x) for x in xs])).replace("--", "- -"),
                             "".join(mine).replace("--", "- -"), pred)

    def test_errors_up_to_the_first_that_fits(self):
        # Node 4 is past ups/2's bound. Found at 2 or 3 before it, or not.
        self.assertEqual(self.answers("first_deep/3", [[1, 1], [1, 2], [1, 3], [6, 3], [2, 3]]),
                         [[2], [3], "incomplete", "incomplete", "fail"])
        # 9 * 2,000,000 is past 2^24: never computed where 5's fits, and an
        # error, not "none", where nothing before it does.
        self.assertEqual(self.answers("any_big/3", [[1, 9999999], [1, 10000000], [6, 0], [2, 6000000]]),
                         [[1], "check_failed", "check_failed", [0]])
        # The list's own errors, and its width, come before the first item.
        self.assertEqual(self.answers("late_found/2", [[1], [2]]), ["check_failed", [1]])
        self.assertEqual(self.answers("found_in_part/3", [[1], [6]]), ["incomplete", [[1, 2, 3, 4], 1]])

    def test_options_agree(self):
        for pred in ("first_over/4", "first_deep/3", "who_reaches/2", "found_in_part/3"):
            rows, base = FIND_CASES[pred], None
            for options in ({}, {"list_pack": "select"}, {"list_reads": "all"}):
                e = item_lower(pred, options)
                got = R.RowPredicate(e).run_cpu(rows)
                base = base or got
                self.assertEqual(got, base, (pred, options))
                self.assertEqual(R.RowPredicate(e, paranoid=True).run_cpu(rows), base, pred)

    def test_looped_passes(self):
        for options in ({"passes": 2}, {"passes": 5}, {"passes": 2, "in_kernel": True}):
            rp, got, _ = self.run_pred("climb_first/2", _XS, options)
            self.assertTrue(rp.export["loop"]["sites"][0]["resumed"], options)
            self.assertEqual([g["outputs"] for g in got[2:6]], [[0], [1], [2], [3]])

    def test_random_searches(self):
        rng = random.Random(1228)
        n = 5
        for seed in range(3):
            facts = [f"r({x}, {rng.randint(1, n)}, {rng.choice([0, 1, -3, 4, 4, 9, M, -M])})."
                     for x in range(1, n + 1) for _ in range(rng.choice([0, 1, 3, 6]))]
            rng.shuffle(facts)
            text = f"""
:- ptx_id_domain({n}).
:- ptx_table(r/3, [max_answers(6), ids([2])]).
:- mode(q(+, +, -, -, -, -)).
:- ptx_id_inputs(q/6, [1]).
q(X, K, A, B, C, N) :-
    findall(V-Z, r(X, Z, V), L),
    ( member(V1-Z1, L), V1 >= K, r(Z1, Y1, W1), W1 =< K -> A = Z1, B is Y1 + V1 * 0 ; A = 0, B = 0 ),
    ( memberchk(K-Z2, L) -> C = Z2 ; C = -1 ),
    aggregate_all(count, ( member(V3-Z3, L), \\+ ( member(V4-Z3, L), V4 < V3 ) ), N).
"""
            rows = [[x, k] for x in range(1, n + 1) for k in (-M, 0, 4, 9, M)]
            _rp, got, _ = check(self, [], "q/6", " ".join(facts), rows, program_text=text)
            self.assertGreater(len({str(g["outputs"]) for g in got}), 2, seed)

    def test_the_programs_own_predicates_win(self):
        # member/2 is a fact table; memberchk/2 stays the library's, as in SWI.
        text = """
:- ptx_id_domain(4).
:- ptx_table(member/2, [max_answers(3), ids([2])]).
:- mode(p(+, +, -)).
:- ptx_id_inputs(p/3, [1]).
p(X, K, T) :- findall(Y, member(X, Y), L), ( memberchk(K, L) -> T = 1 ; T = 0 ).
"""
        facts = "member(1, 2). member(1, 4). member(3, 1)."
        _rp, got, _ = check(self, [], "p/3", facts, [[1, 4], [1, 3], [2, 1], [3, 1]], program_text=text)
        self.assertEqual([g["outputs"] for g in got], [[1], [0], [0], [1]])
        # Their memberchk/2 is not a list goal either.
        _rp, got, _ = check(self, [], "p/2", PAIR_FACTS, [[1], [4]], program_text=PAIRS + """
:- mode(p(+, -)).
p(X, N) :- ( memberchk(X, 3) -> N = 1 ; N = 0 ).
memberchk(X, Y) :- X < Y.
""")
        self.assertEqual([g["outputs"] for g in got], [[1], [0]])

    def test_size(self):
        # A test costs one op an item; a search three, and one more for each
        # variable that is read after it.
        def ops(s, goal):
            text = f"""
:- ptx_id_domain(2).
:- ptx_table(r/3, [max_answers({s})]).
:- mode(q(+, -)).
:- ptx_id_inputs(q/2, [1]).
q(X, N) :- findall(Y-Z, r(X, Y, Z), L), {goal}.
"""
            facts = " ".join(f"r({1 + k % 2}, {k}, {k % 3})." for k in range(2 * s))
            return len(R.lower([], "q/2", facts, program_text=text)["case"]["ops"])
        def slope(goal):
            a, b, c = (ops(s, goal) for s in (4, 8, 16))
            self.assertEqual(c - b, 2 * (b - a), goal)
            return (b - a) // 4
        test = slope("memberchk(3-_, L), N = 1")
        self.assertEqual(slope("( member(3-_, L) -> N = 1 ; N = 0 )"), test)
        self.assertEqual(slope("\\+ member(3-_, L), N = 1"), test)
        self.assertLessEqual(slope("memberchk(3-N, L)") - test, 3)
        self.assertLessEqual(slope("memberchk(A-B, L), N is A + B") - test, 4)

    def test_a_variable_that_may_be_bound(self):
        # [dot] on #4627: Z is the first item or free, and SWI tells the two
        # apart (X = 1 fails, X = 4 gives 2), so it is refused, never free.
        lst = "p(X, Y) :- findall(A, hop(X, A, _), L), "
        after = "Z = 7, Y = Z."
        plain = swi_direct(PAIRS + lst + "( member(Z, L) -> true ; true ), " + after, PAIR_FACTS,
                           "p(1, O)", "p(4, O)")
        self.assertEqual(plain, ["fail", "7"])
        self.refused([(lst + text + after, "maybe_bound") for text in (
            "( member(Z, L) -> true ; true ), ", "( memberchk(Z, L) -> true ; true ), ",
            "( X > 3 -> Z = 1 ; true ), ", "( X > 3 -> true ; Z = 1 ), ",
            "( X > 3 -> ( X > 4 -> Z = 1 ; true ) ; Z = 2 ), ",
            "( X > 3 -> Z = 1 ; true ), ( X > 4 -> true ; Z = 2 ), ",
            "once(( member(A, L), ( A > 3 -> Z = 1 ; true ) )), ")])
        self.refused([
            ("p(X, N) :- ( X > 3 -> Z = 1 ; true ), aggregate_all(count, hop(X, Z, _), N).", "maybe_bound"),
            ("p(X, N) :- ( X > 3 -> Z = 1 ; true ), findall(Z, hop(X, Z, _), L), length(L, N).", "maybe_bound"),
            ("p(X, N) :- ( X > 3 -> Z = 1 ; true ), ( hop(X, 1, Z) -> N = 1 ; N = 0 ).", "maybe_bound"),
        ])
        # Bound before a search, which is an enumeration of its own ([dot] on
        # #4627): X = 5 fails in SWI, whose Z is 1, and 1 has no hop with 2.
        lst = "p(X, Y) :- findall(A, hop(X, A, _), L), ( X > 3 -> Z = 1 ; true ), "
        first = "once(( member(Z, L), Z = 2 )), Y = Z."
        self.assertEqual(swi_direct(PAIRS + lst + first, PAIR_FACTS, "p(5, O)", "p(1, O)"), ["fail", "2"])
        self.refused([(lst + text, "maybe_bound") for text in (
            first, "\\+ ( member(Z, L), Z = 2 ), Y = 1.", "( member(Z, L), Z = 2 -> Y = 1 ; Y = 0 ).",
            "once(( member(A, L), once(( member(Z, L), Z = 2 )) )), Y = A.",
            "\\+ member(Z, L), Y = 1.", "memberchk(Z, L), Y = 1.",
            "once(( member(A, L), ( A > 3 -> A = Z ; true ) )), Y = A.")])
        # In an enumeration each branch goes on with its own bindings.
        text = ITEMS + """
:- mode(p(+, -)).
:- ptx_id_inputs(p/2, [1]).
p(X, S) :- aggregate_all(sum(V), ( hop(X, Y, D), ( D > 3 -> Z = 1 ; true ), Z = 2, V is Y + Z ), S).
"""
        _rp, got, _ = check(self, [], "p/2", PAIR_FACTS, [[x] for x in range(1, 7)], program_text=text)
        self.assertEqual([g["outputs"] for g in got][:2], [[12], [19]])
        # And in a search, for what is bound and used on one path of it.
        text = ITEMS + """
:- mode(p(+, -)).
:- ptx_id_inputs(p/2, [1]).
p(X, S) :-
    findall(Y-D, hop(X, Y, D), L), once(( member(Y1-D1, L), ( D1 > 3 -> Z = 1 ; true ), Z = 2, D1 < 9 )), S is Y1 + Z.
"""
        _rp, got, _ = check(self, [], "p/2", PAIR_FACTS, [[x] for x in range(1, 7)], program_text=text)
        self.assertEqual([g["outputs"] for g in got][:2], [[5], [3]])

    def test_refusals(self):
        lst = "findall(Y1-D1, hop(X, Y1, D1), L), "
        self.refused([
            # A recursion for each item is not one search.
            (":- ptx_bound(p/2, max_depth(2)).\np(X, N) :- " + lst + "once(( member(Y-_, L), p(Y, N) )).",
             "unbounded(p/2,fanout(member/2))"),
            # A list built in the search is gone after it, and no output.
            ("p(X, N) :- " + lst + "once(( member(Y-_, L), findall(Z, hop(Y, Z, _), K), length(K, 3) )), "
             "length(K, N).", "list_not_built_here(length/2)"),
            (":- ptx_list_output(p/2, 2, max_length(5)).\np(X, K) :- " + lst +
             "once(( member(Y-_, L), Y > 1, findall(Z, hop(Y, Z, _), K) )).", "findall_not_in_top_clause"),
            # A variable twice in the clause is not a yes/no test.
            ("p(X, N) :- " + lst + "member(V-V, L), N = 1.", "nondeterministic(member/2)"),
            ("p(X, N) :- " + lst + "member(_Y-D, L), N = D.", "nondeterministic(member/2)"),
            # Bound in one branch of the search only, and used after it.
            ("p(X, N) :- " + lst + "once(( member(Y-_, L), ( Y > 3 -> Z = 1 ; true ) )), Z = 2, N = Z.",
             "maybe_bound"),
            # The one found is an ID only if every one that may be found is.
            ("p(X, P) :- " + lst + "once(( member(Y-D, L), ( D > 4 -> K = Y ; K = D ) )), parent(K, P).",
             "key_not_a_declared_id_input"),
            ("p(X, P) :- " + lst + "memberchk(_-K, L), parent(K, P).", "key_not_a_declared_id_input"),
            ("p(X, D) :- memberchk(X-D, X).", "list_not_built_here(memberchk/2)"),
            ("p(X, D) :- " + lst + "memberchk(D, L).", "list_element_shape(memberchk/2"),
        ])


# The first fact or clause that fits (note §10.11): a goal with several
# answers under once/1, \+ or a condition, and in a rule called as a test.
SEARCHES = ITEMS + r"""
:- mode(fact_over(+, +, -, -)).
:- ptx_id_inputs(fact_over/4, [1]).
fact_over(X, K, Y, D) :- once(( hop(X, Y, D), D > K )).
:- mode(fact_or(+, +, -)).
:- ptx_id_inputs(fact_or/3, [1]).
fact_or(X, K, Y) :- ( hop(X, Y0, D), D > K -> Y = Y0 ; Y = -1 ).
:- mode(no_fact_over(+, +, -)).
:- ptx_id_inputs(no_fact_over/3, [1]).
no_fact_over(X, K, Y) :- \+ ( hop(X, Y, D), D > K ), Y = 7.
% Committed: a then-branch that fails tries no other fact, nor the else.
:- mode(fact_then(+, +, -)).
:- ptx_id_inputs(fact_then/3, [1]).
fact_then(X, K, Y) :- ( hop(X, Y0, D), D > 0 -> D < K, Y = Y0 ; Y = -1 ).
% The first fact of a key, whatever it is, and whether there is one.
:- mode(any_fact(+, -, -, -, -)).
:- ptx_id_inputs(any_fact/5, [1]).
any_fact(X, Y, N, T, S) :-
    ( once(hop(X, Y0, _)) -> Y = Y0 ; Y = 0 ), ( hop(X, _, _) -> N = 1 ; N = 0 ),
    ( \+ hop(X, _, _) -> T = 1 ; T = 0 ), ( once(hop(X, _, S0)), S0 > 3 -> S = S0 ; S = -99 ).
% Not the first fact: a variable twice, one that is bound, a goal after it.
:- mode(which_fact(+, +, -, -, -, -)).
:- ptx_id_inputs(which_fact/6, [1]).
which_fact(X, K, A, B, C, E) :-
    ( once(hop(X, Y, Y)) -> A = Y ; A = 0 ), ( \+ hop(X, V, V) -> B = 1 ; B = 0 ),
    ( hop(X, Y2, D2), D2 =:= K -> C = Y2 ; C = 0 ), ( once(( hop(X, Y3, _), Y3 > K )) -> E = Y3 ; E = 0 ).
% Two tables, joined: facts in the order SWI tries them.
:- mode(fact_join(+, +, -, -, -)).
:- ptx_id_inputs(fact_join/5, [1]).
fact_join(X, K, Y, Z, W) :- once(( hop(X, Y, _), likes(Y, Z, W), W >= K, \+ hop(Y, Z, _) )).
% Rules whose clauses overlap, as a helper with an answer and as a test.
near(_, 1).
near(X, Y) :- hop(X, Y, D), D > 3.
near(X, Y) :- X > 2, likes(X, Y, _).
has_near(X, K) :- near(X, Y), Y > K.
:- mode(clause_over(+, +, -, -, -, -)).
:- ptx_id_inputs(clause_over/6, [1]).
clause_over(X, K, A, B, C, N) :-
    ( near(X, Y), Y > K -> A = Y ; A = 0 ), ( \+ ( near(X, Z), Z > K ) -> B = 1 ; B = 0 ),
    ( has_near(X, K) -> C = 1 ; C = 0 ), aggregate_all(count, ( hop(X, V, _), \+ has_near(V, K) ), N).
:- mode(plain_test(+, +)).
:- ptx_id_inputs(plain_test/2, [1]).
plain_test(X, K) :- has_near(X, K), \+ has_near(X, 5).
% A bounded recursion with an answer at each level is searched level by level.
:- mode(first_up(+, +, -)).
:- ptx_id_inputs(first_up/3, [1]).
first_up(X, K, A) :- ( anc2(X, A0), A0 =< K -> A = A0 ; A = 0 ).
% The one found is an ID; errors before it end the row, later ones don't run.
:- mode(fact_deep(+, +, -)).
:- ptx_id_inputs(fact_deep/3, [1]).
fact_deep(X, K, P) :- once(( hop(X, Y, _), ups(Y, N), N >= K )), ( parent(Y, P0) -> P = P0 ; P = 0 ).
:- mode(fact_off(+, +, -)).
:- ptx_id_inputs(fact_off/3, [1]).
fact_off(X, K, T) :- ( hop(X, _, D), D * 2000000 > K -> T = 1 ; T = 0 ).
% Branches inside the search, and searches inside searches and enumerations.
:- mode(fact_branch(+, +, -)).
:- ptx_id_inputs(fact_branch/3, [1]).
fact_branch(X, K, V) :- once(( hop(X, Y, D), ( D > K -> V = Y ; D < 0, V is D * 10 ) )).
:- mode(fact_nested(+, +, -, -)).
:- ptx_id_inputs(fact_nested/4, [1]).
fact_nested(X, K, Y, N) :-
    ( hop(X, Y0, _), once(( hop(Y0, Z, D), D >= K )), Z =\= X -> Y = Y0 ; Y = 0 ),
    findall(Z1, ( hop(X, V, _), once(( hop(V, Z1, D1), D1 > K )) ), L), length(L, N).
% In the clauses of a recursion that may be resumed.
:- ptx_bound(climb_far/2, max_depth(4)).
:- mode(climb_far(+, -)).
:- ptx_id_inputs(climb_far/2, [1]).
climb_far(X, N) :-
    ( root(X) -> N = 0
    ; ( hop(X, _, D), D > 8 -> D < 10 ; true ), \+ ( hop(X, Y, D1), Y > 5, D1 < 0 ),
      parent(X, P), climb_far(P, N0), N is N0 + 1 ).
"""
SEARCH_CASES = {
    "fact_over/4": _XKS, "fact_or/3": _XKS, "no_fact_over/3": _XKS, "fact_then/3": _XKS,
    "any_fact/5": _XS, "which_fact/6": _XKS, "fact_join/5": _XKS, "clause_over/6": _XKS,
    "plain_test/2": _XKS, "first_up/3": _XKS, "fact_deep/3": _XKS,
    "fact_off/3": [[x, k] for x in AGG_IDS for k in (0, 7999999, 10000000, 16000000)],
    "fact_branch/3": _XKS, "fact_nested/4": _XKS, "climb_far/2": _XS,
}


def search_lower(pred, options=None):
    return R.lower([], pred, PAIR_FACTS, program_text=SEARCHES, options=options)


@unittest.skipUnless(HAVE_SWIPL, "needs swipl")
class FirstFactTest(PairCase):
    """Note §10.11: the first fact, or clause, that fits."""

    P2 = PAIRS + ":- mode(p(+, -)).\n:- ptx_id_inputs(p/2, [1]).\n"

    def run_pred(self, predicate, rows, options=None):
        return check(self, [], predicate, PAIR_FACTS, rows, program_text=SEARCHES, options=options)

    def p2(self, clauses, xs, facts=PAIR_FACTS, options=None):
        """p/2's answers on the row kernel and its export, checked against
        the oracle and against plain SWI on the author's text."""
        text = self.P2 + clauses + "\n"
        rp, got, _ = check(self, [], "p/2", facts, [[x] for x in xs], program_text=text, options=options)
        got = [g["outputs"][0] if g["status"] == "ok" else g["status"] for g in got]
        self.assertEqual([str(g) for g in got], swi_direct(text, facts, *[f"p({x}, O)" for x in xs]), clauses)
        return got, rp.export

    def test_against_swi(self):
        for pred, rows in SEARCH_CASES.items():
            self.run_pred(pred, rows)

    def test_values(self):
        # X = 1's facts: 2-5, 3-(-2), 4-4, 5-(-2), 6-9; X = 4 has none.
        self.assertEqual(self.answers("fact_over/4", [[1, 3], [1, 5], [1, 9], [2, 0], [4, 0]]),
                         [[2, 5], [6, 9], "fail", [6, 3], "fail"])
        self.assertEqual(self.answers("fact_or/3", [[1, 5], [1, 9], [4, 0]]), [[6], [-1], [-1]])
        self.assertEqual(self.answers("no_fact_over/3", [[1, 9], [1, 0], [4, 0]]), [[7], "fail", [7]])
        self.assertEqual(self.answers("fact_then/3", [[1, 5], [1, 9], [4, 0]]), ["fail", [2], [-1]])
        self.assertEqual(self.answers("any_fact/5", [[1], [2], [4]]),
                         [[2, 1, 0, 5], [1, 1, 0, -99], [0, 0, 1, -99]])
        self.assertEqual(self.answers("first_up/3", [[2, 1], [2, 2], [3, 0]]), [[1], [2], [0]])
        # 9 * 2,000,000 is off the grid; 5's fits before it, or it is reached.
        self.assertEqual(self.answers("fact_off/3", [[1, 7999999], [1, 10000000], [6, 0]]),
                         [[1], "check_failed", "check_failed"])
        # Node 4 is past ups/2's bound: found before it, or not.
        self.assertEqual(self.answers("fact_deep/3", [[1, 1], [1, 2], [1, 3]]), [[1], [2], "incomplete"])

    def test_a_later_clause(self):
        # A rule with overlapping clauses used to stop at its first clause,
        # here and in the oracle: \+ held where SWI's fails.
        rules = "ends(_, 1).\nends(_, 5).\nbig(X) :- ends(X, Y), Y > 3.\n"
        for body, want in [
            (r"\+ ( ends(X, Y), Y > 3 ), N = 1", "fail"), ("big(X), N = 1", 1), (r"\+ big(X), N = 1", "fail"),
            ("( big(X) -> N = 1 ; N = 0 )", 1), (r"( \+ \+ big(X) -> N = 1 ; N = 0 )", 1),
            ("once(( ends(X, N), N > 3 ))", 5), ("once(ends(X, N))", 1),
            (r"aggregate_all(count, ( hop(X, _, _), \+ big(X) ), N)", 0),
            ("aggregate_all(count, ( ends(X, Y), Y > 3 ), N)", 1),
        ]:
            self.assertEqual(self.p2(rules + f"p(X, N) :- {body}.", [1])[0], [want], body)

    def test_records(self):
        # None, one and many facts; equal facts; fewer than declared; the
        # first, the last or no fact fits.
        goals = ["once(( hop(X, Y, D), D > 3 )), N is Y * 10 + D", "once(hop(X, N, _))",
                 r"( \+ hop(X, _, _) -> N = 1 ; N = 0 )", "( hop(X, Y, D), D < 0 -> N = Y ; N = 0 )",
                 "( hop(X, N0, N0) -> N = N0 ; N = 0 )",
                 # The first fact's own table is not the one a search or a lookup reads.
                 "hop(X, _, _), once(( hop(X, N, D), D < 4 ))"]
        other = "root(1). parent(2, 1). likes(1, 1, 1). bigw(1, 1). hop(6, 6, 6). "
        for facts in ("", "hop(1, 2, 4).", "hop(1, 2, 4). hop(1, 2, 4).",
                      "hop(1, 3, 0). hop(1, 3, 3). hop(1, 2, -1). hop(1, 5, 9).",
                      "hop(1, 2, 4). hop(1, 3, 0). hop(1, 4, 4)."):
            for goal in goals:
                self.p2(f"p(X, N) :- {goal}.", [1, 2, 6], other + facts)
        # A bad ID is still the row's error, though only a fact's presence is asked.
        _rp, got, _ = self.run_pred("any_fact/5", [[0], [7], [1]])
        self.assertEqual([g["bad"] for g in got], [1, 1, 0])

    def test_first_fact_alone(self):
        # Nothing can turn the key's first fact down, so that is all it reads.
        def lowered(goal, facts=PAIR_FACTS):
            case = self.p2(f"p(X, N) :- {goal}.", [1, 2, 4], facts)[1]["case"]
            return len(case["ops"]), sorted(t for t in case["state0"]["tables"] if "hop" in t)
        ops, first = lowered("once(hop(X, N, _))")
        self.assertEqual(first, [f"t_hop_3_k1_first_{c}" for c in ("c2", "c3", "present")])
        self.assertLess(ops, 20)
        for goal in ("hop(X, _, _), N = 1", "( hop(X, _, _) -> N = 1 ; N = 0 )", r"\+ hop(X, _, _), N = 1"):
            self.assertEqual(lowered(goal)[1], first, goal)
        for goal in ("once(( hop(X, N, _), N > 0 ))", "once(hop(X, N, N))", "once(( hop(X, N, _), true ))",
                     r"( \+ hop(X, V, V) -> N = 1 ; N = 0 )", "V = 2, once(hop(X, V, N))"):
            self.assertNotIn(first[0], lowered(goal)[1], goal)
        # One slot needs no declared bound; a scan does ([dot] on #4638).
        wide = ":- ptx_table(wide/2, [ids([2])]).\n"
        facts = PAIR_FACTS + " wide(1, 4). wide(1, 2). wide(1, 6). wide(2, 5)."
        self.assertEqual(self.p2(wide + "p(X, N) :- once(wide(X, N)).", [1, 2, 3], facts)[0], [4, 5, "fail"])
        for goal in ("once(( wide(X, N), N < 4 ))", r"\+ ( wide(X, Y), Y < 4 ), N = 1"):
            with self.assertRaisesRegex(R.Refused, r"unbounded\(wide/2\)"):
                R.lower([], "p/2", facts, program_text=self.P2 + wide + f"p(X, N) :- {goal}.")
        # Facts with one answer a key are a lookup, whatever was declared. They
        # are part of the kernel: other facts are lowered anew ([dot]).
        one = "root(1). parent(2, 1). likes(1, 1, 1). bigw(1, 1). hop(1, 2, 4). hop(2, 3, 1)."
        goal = "once(( hop(X, N, D), D > 3 ))"
        self.assertEqual(lowered(goal, one)[1], [f"t_hop_3_k1_{c}" for c in ("c2", "c3", "present")])
        self.assertIn("t_hop_3_k1_s2_present", lowered(goal, one + " hop(1, 3, 9). hop(2, 4, 9).")[1])

    def test_limit(self):
        # max_items(N) covers these searches; an aggregate alone has no limit.
        goal = "p(X, N) :- once(( hop(X, Y, _), hop(Y, N, D), D > 3 ))."
        self.p2(goal, [1, 2], options={"max_items": 31})
        with self.assertRaisesRegex(R.Refused, r"list_items_past_limit\(31,"):
            R.lower([], "p/2", PAIR_FACTS, program_text=self.P2 + goal, options={"max_items": 30})
        # A key's first fact is no search, whether or not it is used after it
        # ([dot] on #4638); inside a search it is one slot, not five.
        for free in ("aggregate_all(count, ( hop(X, Y, _), hop(Y, _, D), D > 3 ), N)",
                     "( hop(X, _, _) -> N = 1 ; N = 0 )", "once(hop(X, N, _))",
                     "( hop(X, _, D) -> N = D ; N = 0 )"):
            self.p2(f"p(X, N) :- {free}.", [1, 2], options={"max_items": 1})

    def test_yes_no_calls_take_their_first_proof(self):
        # The contract's one exception to a retry in SWI's order ([dot] on
        # #4638): a rule called with nothing left to bind isn't tried again.
        # Its second clause is off the grid from X = 2 on.
        rules = "flag(X) :- X > 0.\nflag(X) :- Y is X * 9000000, Y > 0.\n"
        for body, want in [
            ("( flag(X), X > 5 -> N = 1 ; N = 0 )", [0, 0, 0, 1]),
            (r"( \+ ( flag(X), X > 5 ) -> N = 1 ; N = 0 )", [1, 1, 1, 0]),
            ("( hop(X, Y, _), flag(Y), Y > 5 -> N = Y ; N = 0 )", [6, 6, 0, 0]),
            ("( some_flag(X), X > 5 -> N = 1 ; N = 0 ).\nsome_flag(X) :- hop(X, Y, _), flag(Y), Y > 0", [0, 0, 0, 1]),
        ]:
            self.assertEqual(self.p2(rules + f"p(X, N) :- {body}.", [1, 2, 3, 6])[0], want, body)
        # No exception where a later proof may matter: an answer that is used,
        # an answer after an error, and every proof of an aggregate.
        off = "check_failed"
        rules += "value(X, 1) :- X > 0.\nvalue(X, Y) :- Y is X * 9000000.\nvalue(_, 9).\n"
        for body, want in [
            ("( value(X, V), V > 5 -> N = V ; N = 0 )", [9000000, off]),
            ("( value(X, V), V < 5 -> N = V ; N = 0 )", [1, 1]),
            ("( value(X, V), V =:= 9 -> N = V ; N = 0 )", [9, off]),
            ("( hop(X, Y, _), value(Y, V), V =:= 9 -> N = Y ; N = 0 )", [off, 1]),
            ("aggregate_all(count, flag(X), N)", [2, off]),
            ("( hop(X, _, _), aggregate_all(count, flag(X), C), C > 1 -> N = C ; N = 0 )", [2, off]),
        ]:
            text = self.P2 + rules + f"p(X, N) :- {body}.\n"
            _rp, got, _ = check(self, [], "p/2", PAIR_FACTS, [[1], [2]], program_text=text)
            self.assertEqual([g["outputs"][0] if g["status"] == "ok" else g["status"] for g in got], want, body)
        # A helper with one answer: SWI's retry finds its other clause's guard
        # false, so no error is lost. A bounded recursion as a test is not
        # walked again past its bound.
        self.assertEqual(self.p2("one(X, V) :- X > 2, V = 1.\none(X, V) :- X =< 2, V is X * 5000000.\n"
                                 "p(X, N) :- ( one(X, V), V > 6000000 -> N = V ; N = 0 ).", [1, 2, 3])[0],
                         [0, 10000000, 0])
        self.assertEqual(self.p2(":- ptx_bound(above/1, max_depth(1)).\nabove(X) :- X > 0.\n"
                                 "above(X) :- parent(X, P), above(P).\n"
                                 "p(X, N) :- ( above(X), X > 5 -> N = 1 ; N = 0 ).", [1, 4, 6])[0], [0, 0, 1])

    def test_deep_tests_compile_once_a_level(self):
        # A recursive test that needs a search: each level is tried as a
        # lookup once, not once for each try of the level above.
        rules = (":- ptx_bound(sour/1, max_depth(24)).\nsour(X) :- parent(X, P), sour(P).\n"
                 "sour(X) :- hop(X, _, D), D < 0.\n")
        self.assertEqual(self.p2(rules + "p(X, N) :- ( sour(X) -> N = 1 ; N = 0 ).", [1, 4, 6])[0], [1, 1, 1])

    def test_paranoid(self):
        for pred in ("fact_over/4", "clause_over/6", "fact_nested/4", "any_fact/5"):
            rows = SEARCH_CASES[pred]
            e = search_lower(pred)
            self.assertEqual(R.RowPredicate(e, paranoid=True).run_cpu(rows), R.RowPredicate(e).run_cpu(rows), pred)

    def test_looped_passes(self):
        for options in ({"passes": 2}, {"passes": 5}, {"passes": 2, "in_kernel": True}):
            rp, got, _ = self.run_pred("climb_far/2", _XS, options)
            self.assertTrue(rp.export["loop"]["sites"][0]["resumed"], options)
            self.assertEqual([g["outputs"] for g in got[2:6]], [[0], [1], [2], [3]])

    def test_random_searches(self):
        rng = random.Random(1229)
        n = 5
        for seed in range(3):
            facts = [f"r({x}, {rng.randint(1, n)}, {rng.choice([0, 1, -3, 4, 4, 9, M, -M])})."
                     for x in range(1, n + 1) for _ in range(rng.choice([0, 1, 3, 5]))]
            rng.shuffle(facts)
            text = f"""
:- ptx_id_domain({n}).
:- ptx_table(r/3, [max_answers(5), ids([2])]).
:- mode(q(+, +, -, -, -, -)).
:- ptx_id_inputs(q/6, [1]).
q(X, K, A, B, C, N) :-
    ( r(X, Z1, V1), V1 >= K, r(Z1, Y1, W1), W1 =< K -> A = Z1, B = Y1 ; A = 0, B = 0 ),
    ( some(X, K, Z2), Z2 =\\= X -> C = Z2 ; C = -1 ),
    aggregate_all(count, ( r(X, Z3, V3), \\+ ( r(X, Z3, V4), V4 < V3 ), \\+ under(Z3, V3) ), N).
some(X, K, Y) :- r(X, Y, V), V > K.
some(X, K, X) :- K > 0.
some(X, _, Y) :- r(X, Z, _), r(Z, Y, W), W =:= 4.
under(X, V) :- some(X, V, Y), r(Y, _, W), W < V.
"""
            rows = [[x, k] for x in range(1, n + 1) for k in (-M, 0, 4, 9, M)]
            _rp, got, _ = check(self, [], "q/6", " ".join(facts), rows, program_text=text)
            self.assertGreater(len({str(g["outputs"]) for g in got}), 2, seed)
            for i, out in enumerate(("O, _, _, _", "_, O, _, _", "_, _, O, _", "_, _, _, O")):
                self.assertEqual([str(g["outputs"][i]) for g in got],
                                 swi_direct(text, " ".join(facts), *[f"q({x}, {k}, {out})" for x, k in rows]))

    def test_refusals(self):
        PairListTest.refused(self, [
            # Several answers for the row, with nothing that takes the first.
            ("p(X, Y) :- hop(X, Y, D), D > 3.", "nondeterministic(hop/3)"),
            ("p(X, Y) :- X > 0, by(X, Y).\nby(_, 1).\nby(X, Y) :- X > 2, Y = 2.", "overlapping_clauses(by/2,1-2)"),
            # A recursion for each fact is not one search.
            (":- ptx_bound(p/2, max_depth(2)).\np(X, N) :- once(( hop(X, Y, _), p(Y, N) )).",
             "unbounded(p/2,fanout(hop/3))"),
            # Bound in one branch only: before the search, or in it.
            ("p(X, N) :- ( X > 3 -> Z = 1 ; true ), once(( hop(X, Z, D), D > 3 )), N = Z.", "maybe_bound"),
            (r"p(X, N) :- ( X > 3 -> Z = 1 ; true ), \+ ( hop(X, Z, D), D > 3 ), N = 1.", "maybe_bound"),
            ("p(X, N) :- ( X > 3 -> Z = 1 ; true ), once(( hop(X, N, D), D > 3, likes(N, Z, _) )).", "maybe_bound"),
            ("p(X, N) :- once(( hop(X, _, D), ( D > 3 -> Z = 1 ; true ) )), Z = 2, N = Z.", "maybe_bound"),
            # \+ binds nothing, and a distance is no ID.
            (r"p(X, N) :- \+ ( hop(X, Y, D), D > 3 ), N = Y.", "refused("),
            ("p(X, P) :- once(( hop(X, _, D), D > 0 )), parent(D, P).", "key_not_a_declared_id_input"),
            # The proofs of a fold's step are counted.
            ("p(X, T) :- findall(Y, hop(X, Y, _), L), foldl(more, L, 0, T).\nmore(Y, A, B) :- hop(Y, _, D), B is A + D.",
             "nondeterministic"),
        ], SEARCHES)


# Lists between predicates (note §10.12), on PAIRS' tables: nbrs/2 and kids/2
# build one, tot/2, siz/2 and cnt/2 are given one.
HELPERS = ITEMS + r"""
nbrs(X, L) :- findall(Y-D, hop(X, Y, D), L).
kids(X, L) :- findall(Y-W, likes(X, Y, W), L).
tot(L, T) :- foldl(add, L, 0, T).
siz(L, N) :- length(L, N).
cnt(L, N) :- foldl(tick, L, 0, N).

% Up and down; and the same by hand, in one clause.
:- mode(up_down(+, -, -)).
:- ptx_id_inputs(up_down/3, [1]).
up_down(X, T, N) :- nbrs(X, L), tot(L, T), siz(L, N).
:- mode(by_hand(+, -, -)).
:- ptx_id_inputs(by_hand/3, [1]).
by_hand(X, T, N) :- findall(Y-D, hop(X, Y, D), L), foldl(add, L, 0, T), length(L, N).
% Through more helpers, under other names, in other places, and handed back.
:- mode(far_away(+, -, -)).
:- ptx_id_inputs(far_away/3, [1]).
far_away(X, T, N) :- up1(N0, X, L), down1(0, L, T), given_back(X, L, K), siz(K, N1), N is N0 * 10 + N1.
up1(N, X, L) :- up2(L, X), siz(L, N).
up2(L, X) :- nbrs(X, L).
down1(A, K, T) :- down2(K, A, T).
down2(M, A, T) :- foldl(add, M, A, T).
given_back(X, L, L) :- X > 0.
% One helper, two shapes; one list in two places; two calls of one builder.
:- mode(two_shapes(+, -, -, -)).
:- ptx_id_inputs(two_shapes/4, [1]).
two_shapes(X, A, B, C) :-
    findall(Y, hop(X, Y, _), L), nbrs(X, K), siz(L, A0), cnt(L, A1), A is A0 * 10 + A1,
    siz(K, B0), cnt(K, B1), B is B0 * 10 + B1, matches(K, K, C).
matches(L, K, N) :- aggregate_all(count, ( member(A-_, L), member(A-_, K) ), N).
:- mode(both_near(+, +, -, -)).
:- ptx_id_inputs(both_near/4, [1, 2]).
both_near(X, Y, T, N) :- nbrs(X, L), nbrs(Y, K), tot(L, A), tot(K, B), T is A * 100 + B, matches(L, K, N).

% Clauses and branches that each build the list: one of them empty, one that
% fails after it has built one, one whose list is an error when it runs.
by_sign(K, X, L) :- K > 0, nbrs(X, L), siz(L, N), N > K.
by_sign(K, X, L) :- K =:= 0, findall(X-0, X < 0, L).
by_sign(K, X, L) :- K < 0, below(K, X, L).
below(K, X, L) :- ( K < -1 -> big_ones(X, L) ; kids(X, L) ).
big_ones(X, L) :- findall(Y-V, ( likes(X, Y, W), V is Y * W * 700000 ), L).
:- mode(clauses(+, +, -, -, -)).
:- ptx_id_inputs(clauses/5, [2]).
clauses(K, X, N, T, F) :-
    by_sign(K, X, L), siz(L, N), tot(L, T), ( nth1(2, L, Y-_) -> F = Y ; F = -1 ).
:- mode(branches(+, +, -, -)).
:- ptx_id_inputs(branches/4, [2]).
branches(K, X, N, T) :-
    ( K > 1 -> nbrs(X, L) ; K > 0 -> findall(X-0, X < 0, L) ; K < 0 -> big_ones(X, L) ; kids(X, L) ),
    siz(L, N), tot(L, T).
% The condition's list is the then-branch's; when it is too short, the else
% branch builds another.
:- mode(or_else(+, +, -, -)).
:- ptx_id_inputs(or_else/4, [2]).
or_else(K, X, N, T) :- ( nbrs(X, L), siz(L, M), M > K -> true ; kids(X, L) ), siz(L, N), tot(L, T).
:- mode(or_fail(+, +, -)).
:- ptx_id_inputs(or_fail/3, [2]).
or_fail(K, X, N) :- ( X > K -> nbrs(X, L) ; fail ), siz(L, N).

% List outputs that a helper has built: wider than the helper's own, and read.
:- ptx_list_output(narrow/2, 2, max_length(1)).
:- mode(narrow(+, -)).
:- ptx_id_inputs(narrow/2, [1]).
narrow(X, L) :- nbrs(X, L).
:- mode(wider(+, -)).
:- ptx_id_inputs(wider/2, [1]).
:- ptx_list_output(wider/2, 2, max_length(4)).
wider(X, L) :- narrow(X, L).
:- mode(not_out(+, -)).
:- ptx_id_inputs(not_out/2, [1]).
not_out(X, T) :- narrow(X, L), tot(L, T).
:- mode(handed_out(+, +, -)).
:- ptx_id_inputs(handed_out/3, [2]).
:- ptx_list_output(handed_out/3, 3, max_length(4)).
handed_out(K, X, L) :- by_sign(K, X, L).
:- mode(branched_out(+, +, -, -)).
:- ptx_id_inputs(branched_out/4, [2]).
:- ptx_list_output(branched_out/4, 3, max_length(3)).
branched_out(K, X, L, T) :- ( X > K -> nbrs(X, L) ; kids(X, L) ), foldl(times_big(1), L, 0, T).
times_big(K, _-D, A0, A) :- A is A0 + D * K * 1000000.
% By clause too, one of them with a findall/3 of its own; the first can fail
% after its list has been stored.
:- mode(clause_out(+, +, -)).
:- ptx_id_inputs(clause_out/3, [2]).
:- ptx_list_output(clause_out/3, 3, max_length(5)).
clause_out(K, X, L) :- K > 0, nbrs(X, L), siz(L, N), N > K.
clause_out(K, X, L) :- K =< 0, findall(Y-W, likes(X, Y, W), L).
% A condition stores the helper's list and then fails; what the else branch
% stores is shorter, or empty ([dot]).
:- mode(cond_out(+, +, -, -)).
:- ptx_id_inputs(cond_out/4, [2]).
:- ptx_list_output(cond_out/4, 3, max_length(5)).
cond_out(K, X, L, N) :-
    ( nbrs(X, L), siz(L, M), M > K -> true ; findall(Y-W, ( likes(X, Y, W), W > 2 ), L) ), siz(L, N).
:- mode(no_room(+, -)).
:- ptx_id_inputs(no_room/2, [1]).
:- ptx_list_output(no_room/2, 2, max_length(0)).
no_room(X, L) :- nbrs(X, L).

% The builder's findall/3 ends before a reader starts: its last answer's error
% wins over a reader that fails.
:- mode(late_help(+, -)).
:- ptx_id_inputs(late_help/2, [1]).
late_help(X, T) :- big_ones(X, L), fails_at_once(L, T).
fails_at_once(L, T) :- foldl(never, L, 0, T).
% ID status goes along: the nearest one's parent, by way of three helpers.
:- mode(near_parent(+, -)).
:- ptx_id_inputs(near_parent/2, [1]).
near_parent(X, P) :- nbrs(X, L), nearest_in(L, Y), parent(Y, P).
nearest_in(L, Y) :- nth0(0, L, Y0-D0), foldl(closer, L, Y0-D0, Y-_).

% Where every proof counts: each list by itself, also from clauses that
% overlap, which give two lists and not a longer one.
two_lists(X, L) :- nbrs(X, L).
two_lists(X, L) :- kids(X, L).
two_lists(X, L) :- X > 2, nbrs(X, L).
:- mode(list_answers(+, -, -)).
:- ptx_id_inputs(list_answers/3, [1]).
:- ptx_list_output(list_answers/3, 2, max_length(3)).
list_answers(X, Ns, C) :-
    findall(N-T, ( two_lists(X, L), siz(L, N), tot(L, T) ), Ns),
    aggregate_all(count, ( two_lists(X, L1), memberchk(6-_, L1) ), C).
:- mode(hop_lists(+, -, -)).
:- ptx_id_inputs(hop_lists/3, [1]).
hop_lists(X, S, C) :-
    aggregate_all(sum(T), ( hop(X, Y, _), ( Y > 3 -> nbrs(Y, L) ; kids(Y, L) ), tot(L, T) ), S),
    ( \+ ( nbrs(X, K), siz(K, 0) ) -> C = 1 ; C = 0 ).

% First-proof searches in a helper, over a list it is given, and one whose
% goal builds a list for each item.
:- mode(first_in(+, +, -, -)).
:- ptx_id_inputs(first_in/4, [1]).
first_in(X, K, Y, N) :-
    nbrs(X, L), ( big_in(L, K, Y0) -> Y = Y0 ; Y = -1 ), ( has_long(L, Z) -> N = Z ; N = -1 ).
big_in(L, K, Y) :- once(( member(Y-D, L), D > K )).
has_long(L, Y) :- once(( member(Y-_, L), nbrs(Y, K), siz(K, N), N > 2 )).

% A list in a step's closure, handed on by the step; two of them, of
% different shapes; and one that the step only gives to a helper's fold.
:- mode(in_closure(+, -, -)).
:- ptx_id_inputs(in_closure/3, [1]).
in_closure(X, A, B) :-
    nbrs(X, L), kids(X, K), findall(Y, hop(X, Y, _), J),
    foldl(count_in(K, J), L, 0, A), foldl(weigh(L), J, 0, B).
count_in(K, J, Y-_, N0, N) :-
    ( there(Y, K) -> N1 is N0 + 1 ; N1 = N0 ), aggregate_all(count, member(Y, J), C), N is N1 + C * 10.
there(Y, L) :- memberchk(Y-_, L).
weigh(L, Y, W0, W) :- foldl(if_key(Y), L, W0, W).
if_key(Y, Z-D, W0, W) :- ( Z =:= Y -> W is W0 + D ; W = W0 ).

% Lists handed to helpers before the recursive call of a resumed site.
:- ptx_bound(downhill/2, max_depth(4)).
:- mode(downhill(+, -)).
:- ptx_id_inputs(downhill/2, [1]).
downhill(X, N) :-
    ( root(X) -> N = 0
    ; ( X > 2 -> up_or_loop(X, L) ; findall(P-9, parent(X, P), L) ), nearest_in(L, Q),
      downhill(Q, N0), N is N0 + 1 ).
up_or_loop(X, L) :- findall(Y-W, up_or(X, Y, W), L).

% With the searches of §10.11: under \+ or a condition the next clause's list,
% and the next fact, are tried when the first one's won't do.
:- mode(any_list(+, +, -, -)).
:- ptx_id_inputs(any_list/4, [1]).
any_list(X, K, N, F) :-
    ( two_lists(X, L), siz(L, N0), N0 > K -> N = N0 ; N = -1 ),
    ( \+ ( two_lists(X, M), tot(M, T), T > K ) -> F = 1 ; F = 0 ).
% A test that is given a list, and needs its second clause or a later fact.
:- mode(tested(+, +, -)).
:- ptx_id_inputs(tested/3, [1]).
tested(X, K, N) :- nbrs(X, L), ( holds(L, X, K) -> N = 1 ; N = 0 ), ( \+ holds(L, X, 6) -> true ; K > 0 ).
holds(L, _, K) :- siz(L, K).
holds(L, _, K) :- tot(L, T), T =:= K.
holds(L, X, K) :- likes(X, Y, W), memberchk(Y-_, L), W =:= K.
"""
_KXS = [[k, x] for k in (-2, -1, 0, 1, 2, 5) for x in AGG_IDS]
HELPER_CASES = {
    "up_down/3": _XS, "by_hand/3": _XS, "far_away/3": _XS, "two_shapes/4": _XS, "both_near/4": _XYS,
    "clauses/5": _KXS, "branches/4": _KXS, "or_else/4": _KXS, "or_fail/3": _KXS,
    "narrow/2": _XS, "wider/2": _XS, "not_out/2": _XS, "handed_out/3": _KXS,
    "branched_out/4": _KXS, "clause_out/3": _KXS, "cond_out/4": _KXS, "no_room/2": _XS,
    "late_help/2": _XS, "near_parent/2": _XS, "list_answers/3": _XS, "hop_lists/3": _XS,
    "first_in/4": _XKS, "in_closure/3": _XS, "downhill/2": _XS,
    "any_list/4": _XKS, "tested/3": _XKS,
}

# One bad field in the last pair alone (as LATE_FIELD), read in a helper.
LATE_HELPERS = LATE_FIELD + """
wits(X, L) :- X > 3, findall(Y-Z, wit(X, Y, Z), L).
wits(X, L) :- X =< 3, findall(Y-Z, wit(X, Z, Y), L).
none(L, A) :- nth0(9, L, A-_).
:- mode(late_help_out(+, -, -)).
:- ptx_id_inputs(late_help_out/3, [1]).
:- ptx_list_output(late_help_out/3, 2, max_length(4)).
late_help_out(X, L, A) :- wits(X, L), none(L, A).
:- mode(late_help_none(+, -)).
:- ptx_id_inputs(late_help_none/2, [1]).
late_help_none(X, A) :- wits(X, L), none(L, A).
"""


def helper_lower(pred, options=None):
    return R.lower([], pred, PAIR_FACTS, program_text=HELPERS, options=options)


def op_kinds(export):
    """The ops of a circuit as a sorted list, wire names left out."""
    return sorted((o["op"], json.dumps(o.get("expr", {}), sort_keys=True).count("op"),
                   len(o.get("terms", ())), len(o.get("values", ()))) for o in export["case"]["ops"])


@unittest.skipUnless(HAVE_SWIPL, "needs swipl")
class HelperListTest(PairCase):
    """Note §10.12: lists that one predicate builds and another is given."""

    def run_pred(self, predicate, rows, options=None):
        return check(self, [], predicate, PAIR_FACTS, rows, program_text=HELPERS, options=options)

    def test_against_swi(self):
        for pred, rows in HELPER_CASES.items():
            self.run_pred(pred, rows)

    def test_values(self):
        ids = [[x] for x in range(1, 7)]
        self.assertEqual(self.answers("up_down/3", ids), [[14, 5], [6, 3], [3, 1], [0, 0], [6, 3], [0, 4]])
        self.assertEqual(self.answers("far_away/3", [[1], [4]]), [[14, 55], [0, 0]])
        self.assertEqual(self.answers("two_shapes/4", [[2], [4]]), [[33, 33, 5], [0, 0, 0]])
        # Exactly one clause's list is there: both its own answers and no more.
        self.assertEqual(self.answers("clauses/5", [[2, 1], [2, 3], [0, 1], [-1, 1], [-1, 4], [-2, 1], [-2, 2]]),
                         [[5, 14, 3], "fail", [0, 0, -1], [3, 10, 3], [2, 2, 2], "check_failed",
                          [3, 4900000, 2]])
        self.assertEqual(self.answers("branches/4", [[2, 1], [2, 3], [1, 1], [0, 1], [-1, 1]]),
                         [[5, 14], [1, 3], [0, 0], [3, 10], "check_failed"])
        # Five neighbours of 1 are more than K = 4, not more than 5: its likes.
        self.assertEqual(self.answers("or_else/4", [[4, 1], [5, 1], [0, 4]]), [[5, 14], [3, 10], [2, 2]])
        # A list the condition has built is let go of whole: no neighbour of 2
        # is among its likes.
        self.assertEqual(self.answers("or_else/4", [[2, 2], [3, 2]]), [[3, 6], [3, 5]])
        self.assertEqual(self.answers("first_in/4", [[1, 3], [1, 5], [4, 0]]), [[2, 2], [6, 2], [-1, -1]])
        self.assertEqual(self.answers("late_help/2", [[1], [2]]), ["check_failed", "fail"])
        self.assertEqual(self.answers("near_parent/2", ids), [[2], "fail", [2], "fail", "fail", [3]])
        # Three clauses that all succeed for 3: three lists, one after the other.
        self.assertEqual(self.answers("list_answers/3", [[1], [2], [3], [4]]),
                         [[[[5, 14], [3, 10]], 1], [[[3, 6], [3, 5]], 1],
                          [[[1, 3], [1, 1], [1, 3]], 0], [[[0, 0], [2, 2], [0, 0]], 0]])

    def test_by_hand(self):
        # With one clause a helper costs nothing: the circuit is the one of the
        # clause written out, op for op. Going through more of them adds none.
        self.assertEqual(helper_lower("up_down/3")["case"]["ops"], helper_lower("by_hand/3")["case"]["ops"])
        for pred, body in (("wider/2", None), ("wide2/2", "wide2(X, L) :- up2(L, X).")):
            for pack in ("store", "select"):
                name = pred.split("/")[0]
                text = HELPERS + (f"\n:- mode({name}(+, -)).\n:- ptx_id_inputs({pred}, [1]).\n"
                                  f":- ptx_list_output({pred}, 2, max_length(4)).\n{body}\n" if body else "")
                e = R.lower([], pred, PAIR_FACTS, program_text=text, options={"list_pack": pack})
                hand = helper_lower("near_list/2", {"list_pack": pack})
                self.assertEqual(op_kinds(e), op_kinds(hand), (pred, pack))
                self.assertEqual(e["lists"], hand["lists"])

    def test_plain_swi(self):
        ids = [1, 2, 3, 4, 5, 6]
        for pred, arity in (("up_down", 3), ("far_away", 3), ("two_shapes", 4), ("in_closure", 3),
                            ("near_parent", 2), ("hop_lists", 3)):
            outs = ", ".join(f"O{k}" for k in range(1, arity))
            plain = swi_direct(HELPERS, PAIR_FACTS, *[f"{pred}({x}, {outs}), O = [{outs}]" for x in ids])
            mine = ["fail" if isinstance(o, str) else "[" + ",".join(map(str, o)) + "]"
                    for o in self.answers(f"{pred}/{arity}", [[x] for x in ids])]
            self.assertEqual(plain, mine, pred)
        plain = swi_direct(HELPERS, PAIR_FACTS, *[f"clauses({k}, {x}, A, B, C), O = [A,B,C]"
                                                  for k in (-1, 0, 1, 2) for x in ids])
        mine = ["fail" if isinstance(o, str) else "[" + ",".join(map(str, o)) + "]"
                for o in self.answers("clauses/5", [[k, x] for k in (-1, 0, 1, 2) for x in ids])]
        self.assertEqual(plain, mine)
        rows = [[x, k] for x in ids for k in (0, 2, 4, 6)]
        for pred, outs in (("any_list", "A, B"), ("tested", "A")):
            plain = swi_direct(HELPERS, PAIR_FACTS, *[f"{pred}({x}, {k}, {outs}), O = [{outs}]" for x, k in rows])
            mine = ["fail" if isinstance(o, str) else "[" + ",".join(map(str, o)) + "]"
                    for o in self.answers(f"{pred}/{outs.count(',') + 3}", rows)]
            self.assertEqual(plain, mine, pred)

    def test_a_helpers_own_maximum(self):
        # narrow/2 holds one answer when it is the row's predicate. Called, it
        # has no columns and no maximum: its caller's holds, or none ([dot]).
        ids = [[1], [2], [3], [4]]
        self.assertEqual(self.answers("narrow/2", ids), ["incomplete", "incomplete", [[[3, 3]]], [[]]])
        self.assertEqual(self.answers("wider/2", ids),
                         ["incomplete", [[[1, 0], [6, 3], [6, 3]]], [[[3, 3]]], [[]]])
        self.assertEqual(self.answers("not_out/2", ids), [[14], [6], [3], [0]])

    def test_list_outputs(self):
        # Every column: the clause's own list from position 0, then stored 0s,
        # whichever packing; only 0s where the row has no answer.
        for options in ({}, {"list_pack": "select"}, {"list_reads": "all"}):
            for pred in ("handed_out/3", "clause_out/3", "cond_out/4", "branched_out/4", "wider/2", "no_room/2"):
                rows = HELPER_CASES[pred]
                e = helper_lower(pred, options)
                got = R.RowPredicate(e).run_cpu(rows)
                self.assertEqual(got, R.RowPredicate(helper_lower(pred)).run_cpu(rows), (pred, options))
                rp = R.RowPredicate(e, paranoid=True)
                self.assertEqual(rp.run_cpu(rows), got, (pred, options))
                for row in rows:
                    if rp.input_bad(row):
                        continue
                    vals, st = raw_row(rp, row)
                    self.assertFalse([v for v in vals if v != v], (pred, row))
                    if st != R.ROW_OK and rp.prog.lists:
                        self.assertFalse([vals[i] for i in list_elem_columns(rp) if vals[i]], (pred, row))
            # Five neighbours stored, and then two others or none.
            rp = R.RowPredicate(helper_lower("cond_out/4", options))
            self.assertEqual(raw_row(rp, [2, 1]), ([5, 2, 3, 4, 5, 6, 5, -2, 4, -2, 9, 5, 0], R.ROW_OK))
            self.assertEqual(raw_row(rp, [5, 1]), ([2, 2, 4, 0, 0, 0, 5, 7, 0, 0, 0, 2, 0], R.ROW_OK))
            self.assertEqual(raw_row(rp, [5, 3]), ([0] * 13, R.ROW_OK))
            rp = R.RowPredicate(helper_lower("handed_out/3", options))
            self.assertEqual(raw_row(rp, [-1, 1]), ([3, 2, 3, 4, 0, 5, -2, 7, 0, 0], R.ROW_OK))
            self.assertEqual(raw_row(rp, [2, 2]), ([3, 1, 6, 6, 0, 0, 3, 3, 0, 0], R.ROW_OK))
            self.assertEqual(raw_row(rp, [0, 2]), ([0] * 10, R.ROW_OK))
            self.assertEqual(raw_row(rp, [2, 1])[1], R.ROW_INCOMPLETE)
        # Over its width where the helper returns, so before what comes after:
        # 1's neighbours are five for a width of three, and their distances
        # would leave the grid in the fold.
        self.assertEqual(self.answers("branched_out/4", [[0, 1], [2, 2], [9, 5]]),
                         ["incomplete", [[[1, 3], [2, 1], [2, 1]], 5000000], [[], 0]])
        self.assertEqual(self.answers("branched_out/4", [[1, 2]]), [[[[1, 0], [6, 3], [6, 3]], 6000000]])

    def test_options_agree(self):
        for pred in ("clauses/5", "branches/4", "in_closure/3", "list_answers/3"):
            rows = HELPER_CASES[pred]
            base = R.RowPredicate(helper_lower(pred)).run_cpu(rows)
            for options in ({"list_pack": "select"}, {"list_reads": "all"}):
                e = helper_lower(pred, options)
                self.assertEqual(R.RowPredicate(e, paranoid=True).run_cpu(rows), base, (pred, options))

    def test_every_answer_is_read(self):
        # A value off the grid in the last pair alone ends the row before the
        # list is over its width and before a reader in a helper fails.
        for pred, status in (("late_help_out/3", R.ROW_INCOMPLETE), ("late_help_none/2", R.ROW_FAIL)):
            for col in ("c2", "c3"):
                e = R.lower([], pred, LATE_FIELD_FACTS, program_text=LATE_HELPERS)
                rp = R.RowPredicate(e, paranoid=True)
                self.assertEqual(raw_row(rp, [4])[1], status)
                rp.host_tables = late_field(rp, col)
                self.assertEqual(raw_kernel(rp, [4])[1], R.ROW_CHECK_FAILED, (pred, col))
                self.assertEqual(raw_row(rp, [2])[1], R.ROW_FAIL)

    def test_looped_passes(self):
        for options in ({"passes": 2}, {"passes": 5}, {"passes": 2, "in_kernel": True}):
            rp, got, _ = self.run_pred("downhill/2", _XS, options)
            self.assertTrue(rp.export["loop"]["sites"][0]["resumed"], options)
            self.assertEqual([g["outputs"] for g in got[2:6]], [[0], [1], [2], [3]])

    def test_random_programs(self):
        # Random facts, and the list by one of four ways of the same clauses.
        rng = random.Random(1229)
        n = 5
        for seed, build in enumerate((
                "pick(X, K, L) :- K > 2, one(X, L).\npick(X, K, L) :- K =< 2, two(X, L).",
                "pick(X, K, L) :- ( K > 2 -> one(X, L) ; two(X, L) ).",
                "pick(X, K, L) :- ( one(X, L), longer(L, K) -> true ; two(X, L), longer(L, 0) ).",
                "pick(X, K, L) :- K > 2, one(X, L), longer(L, K).\n"
                "pick(X, K, L) :- K =< 2, ( K > 0 -> two(X, L) ; one(X, L) ).")):
            facts = [f"r({x}, {rng.randint(1, n)}, {rng.choice([0, 1, -3, 4, 4, 9, M, -M])})."
                     for x in range(1, n + 1) for _ in range(rng.choice([0, 1, 3, 6]))]
            rng.shuffle(facts)
            text = f"""
:- ptx_id_domain({n}).
:- ptx_table(r/3, [max_answers(6), ids([2])]).
:- mode(q(+, +, -, -, -, -)).
:- ptx_id_inputs(q/6, [1]).
:- ptx_list_output(q/6, 3, max_length({4 + seed})).
q(X, K, L, N, S, F) :-
    pick(X, K, L), count(L, N), foldl(steps(K, L), L, 0, S), ( memberchk(4-Z, L) -> F = Z ; F = 0 ).
{build}
one(X, L) :- findall(V-Z, ( r(X, Z, V), V > -5 ), L).
two(X, L) :- findall(V-Z, ( r(X, Y, _), r(Y, Z, V), V > Y ), L).
longer(L, K) :- length(L, N), N > K.
count(L, N) :- aggregate_all(count, ( member(V-A, L), member(V-B, L), A =< B ), N).
steps(K, L, _-Z, S0, S) :- ( nth0(Z, L, V-_), V < K -> S is S0 + V ; S is S0 - Z ).
"""
            rows = [[x, k] for x in range(1, n + 1) for k in (-1, 0, 1, 2, 3, 4)]
            for options in ({}, {"list_pack": "select", "list_reads": "all"}):
                _rp, got, _ = check(self, [], "q/6", " ".join(facts), rows, program_text=text, options=options)
            self.assertGreater(len({str(g["outputs"]) for g in got}), 3, seed)

    def test_size(self):
        def ops(s, clauses, goals="nbr(X, L), length(L, N)"):
            text = f"""
:- ptx_id_domain(2).
:- ptx_table(r/2, [max_answers({s})]).
:- ptx_table(t/2, [max_answers({s})]).
:- mode(q(+, -)).
:- ptx_id_inputs(q/2, [1]).
q(X, N) :- {goals}.
{clauses}
"""
            facts = " ".join(f"r({1 + k % 2}, {k}). t({1 + k % 2}, {k})." for k in range(2 * s))
            return len(R.lower([], "q/2", facts, program_text=text)["case"]["ops"])
        one = "nbr(X, L) :- findall(Y, r(X, Y), L)."
        two = ("nbr(X, L) :- X > 1, findall(Y, r(X, Y), L).\n"
               "nbr(X, L) :- X =< 1, findall(Y, t(X, Y), L).")
        # Two clauses: the reads of both, and one op a slot to tell them apart.
        a, b, c = (ops(s, two) - 2 * ops(s, one) for s in (4, 8, 16))
        self.assertEqual((b - a, c - b), (8, 16))
        # Building the list again costs its reads and guards again; handing on
        # the one there is costs only what the reader does.
        again = "nbr(X, L), nbr(X, K), length(L, A), length(K, B), N is A + B"
        handed = "nbr(X, L), len(L, A), len(L, B), N is A + B"
        one += "\nlen(L, N) :- length(L, N)."
        by_hand = "findall(Y, r(X, Y), L), length(L, A), length(L, B), N is A + B"
        self.assertEqual(ops(16, one, handed), ops(16, one, by_hand))
        self.assertGreater(ops(16, one, again), ops(16, one, handed) + 16)

    def test_slot_limit(self):
        # Lists handed between predicates are under max_items(N), as member/2
        # is: each level here doubles the slots, and the classifier refuses
        # before anything is compiled ([dot]).
        def lower(levels, options=None):
            text = HELPERS + "\n:- mode(q(+, -)).\n:- ptx_id_inputs(q/2, [1]).\nl0(X, L) :- nbrs(X, L).\n"
            for k in range(1, levels + 1):
                text += f"l{k}(X, L) :- X > {k}, l{k - 1}(X, L).\nl{k}(X, L) :- X =< {k}, l{k - 1}(X, L).\n"
            return R.lower([], "q/2", PAIR_FACTS, options=options,
                           program_text=text + f"q(X, N) :- l{levels}(X, L), cnt(L, N).\n")
        lower(3)
        with self.assertRaisesRegex(R.Refused, r"list_items_past_limit\(\d+,max_items\(8192\)\)"):
            lower(11)
        with self.assertRaisesRegex(R.Refused, r"list_items_past_limit\(\d+,max_items\(60\)\)"):
            lower(3, {"max_items": 60})
        # A list built and read in one clause has no such limit, as before.
        helper_lower("by_hand/3", {"max_items": 1})
        with self.assertRaisesRegex(R.Refused, "list_items_past_limit"):
            helper_lower("up_down/3", {"max_items": 1})

    def test_refusals(self):
        lst = "nbrs(X, L), "
        PairListTest.refused(self, [
            # Two answers are two lists, not one longer one, equal ones too.
            ("p(X, N) :- two_lists(X, L), siz(L, N).", "overlapping_clauses(two_lists/2,1-2)"),
            ("p(X, N) :- same2(X, L), siz(L, N).\nsame2(X, L) :- nbrs(X, L).\nsame2(X, L) :- nbrs(X, L).",
             "overlapping_clauses(same2/2,1-2)"),
            # One shape, in every clause and in both branches.
            ("p(X, N) :- mix(X, L), siz(L, N).\nmix(X, L) :- X > 1, nbrs(X, L).\n"
             "mix(X, L) :- X =< 1, findall(Y, hop(X, Y, _), L).",
             "list_output_not_a_list_in_every_clause(mix/2,2)"),
            ("p(X, N) :- mix(X, L), siz(L, N).\nmix(X, L) :- X > 1, nbrs(X, L).\nmix(X, X) :- X =< 1.",
             "list_output_not_a_list_in_every_clause(mix/2,2)"),
            ("p(X, N) :- ( X > 1 -> nbrs(X, L) ; findall(Y, hop(X, Y, _), L) ), siz(L, N).",
             "list_not_in_both_branches"),
            ("p(X, N) :- ( X > 1 -> nbrs(X, L) ; tot2(X, L) ), siz(L, N).\ntot2(X, X).",
             "list_not_in_both_branches"),
            ("p(X, N) :- ( X > 1 -> nbrs(X, L) ; true ), siz(L, N).", "maybe_bound"),
            # A list already bound is not bound again, nor compared with one.
            ("p(X, N) :- nbrs(X, L), nbrs(X, L), siz(L, N).", "findall_list_not_fresh"),
            ("p(X, N) :- nbrs(X, L), kids(X, K), alike(L, K, N).\nalike(L, L, 1).", "findall_list_used(arg(1))"),
            ("p(X, N) :- nbrs(X, L), kids(X, K), alike(L, K), N = 1.\nalike(L, K) :- L = K.",
             "findall_list_used(arg(1))"),
            ("p(X, N) :- twin(X, L, L), siz(L, N).\ntwin(X, L, K) :- nbrs(X, L), kids(X, K).", "repeated_output"),
            # No value: not in a table, a term, a sum, an accumulator or a key.
            ("p(X, N) :- " + lst + "parent(L, N).", "findall_list_used(local)"),
            ("p(X, N) :- " + lst + "M = L, siz(M, N).", "findall_list_used(local)"),
            ("p(X, N) :- " + lst + "N is L + 1.", "findall_list_used(local)"),
            ("p(X, N) :- " + lst + "in_sum(L, N).\nin_sum(L, N) :- N is L + 1.", "findall_list_used(arg(1))"),
            ("p(X, N) :- findall(L, nbrs(X, L), K), length(K, N).", "findall_list_used(local)"),
            ("p(X, N) :- " + lst + "foldl(swap, L, L, _), N = 1.\nswap(_, A, A).", "findall_list_used(local)"),
            ("p(X, N) :- " + lst + "foldl(lists, L, 0, _), N = 1.\nlists(Y-_, _, K) :- nbrs(Y, K).",
             "fold_result_is_a_list"),
            ("p(X, N) :- X > 0, siz(X, N).", "list_not_built_here(length/2)"),
            # A pattern in the head of a helper that is given a list.
            ("p(X, N) :- " + lst + "len(L, N).\nlen([], 0).\nlen([_|T], N) :- len(T, M), N is M + 1.",
             "list_argument_pattern([])"),
            # Not out of \\+, nor out of a search, which another item may end.
            ("p(X, N) :- \\+ ( nbrs(X, L), siz(L, 9) ), siz(L, N).", "list_not_built_here(length/2)"),
            ("p(X, N) :- nbrs(X, K), once(( member(Y-_, K), nbrs(Y, L) )), siz(L, N).",
             "list_not_built_here(siz/2)"),
            ("p(X, N) :- by_item(X, L), siz(L, N).\n"
             "by_item(X, L) :- nbrs(X, K), once(( member(Y-_, K), nbrs(Y, L) )).",
             "list_not_built_here(output)"),
            # Not out of a recursion (into one: §10.13).
            (":- ptx_bound(top/2, max_depth(3)).\np(X, N) :- top(X, L), siz(L, N).\n"
             "top(X, L) :- root(X), nbrs(X, L).\ntop(X, L) :- parent(X, P), top(P, L).",
             "list_through_recursion(top/2)"),
            # The status of an ID goes along with the slots, clause by clause.
            ("p(X, P) :- some(X, L), nearest_in(L, Y), parent(Y, P).\nsome(X, L) :- X > 1, nbrs(X, L).\n"
             "some(X, L) :- X =< 1, findall(D-Y, hop(X, Y, D), L).", "key_not_a_declared_id_input"),
        ], HELPERS)

    def test_unused_shapes_refuse_nothing(self):
        # A step is rewritten for every shape that the program builds when its
        # list comes from elsewhere. One it can't take matters only to a call
        # with such a list ([dot]).
        two = ":- mode(p(+, -)).\n:- ptx_id_inputs(p/2, [1]).\n"
        text = two + """
p(X, N) :- findall(t(Y, Y, D), hop(X, Y, D), T), siz(T, N0), only_pairs(X, S), N is N0 * 100 + S.
only_pairs(X, S) :- nbrs(X, L), summed(L, S).
summed(L, S) :- foldl(pair_step, L, 0, S).
pair_step(Y-_, A0, A) :- A is A0 + Y.
"""
        _rp, got, _ = check(self, [], "p/2", PAIR_FACTS, [[1], [4]], program_text=HELPERS + text)
        self.assertEqual([g["outputs"] for g in got], [[520], [0]])
        with self.assertRaisesRegex(R.Refused, "fold_step_shape"):
            R.lower([], "p/2", PAIR_FACTS, program_text=HELPERS + two + """
p(X, S) :- findall(t(Y, Y, D), hop(X, Y, D), T), summed(T, S).
summed(L, S) :- foldl(pair_step, L, 0, S).
pair_step(Y-_, A0, A) :- A is A0 + Y.
""")
        # The rewritten name stays reserved, for the fold that needs it.
        taken = text + "'pair_step/3 on t/3 into integers'(7).\n"
        check(self, [], "p/2", PAIR_FACTS, [[1]], program_text=HELPERS + taken)
        with self.assertRaisesRegex(R.Refused, "fold_step_name_taken"):
            R.lower([], "p/2", PAIR_FACTS,
                    program_text=HELPERS + text + "'pair_step/3 on (-)/2 into integers'(7).\n")


CARRIED = HELPERS + r"""
:- ptx_disjoint(root/1, parent/2).
% The nearest one of Y and those above it that is among X's neighbours; and
% the same with a helper for each level written out.
:- ptx_bound(up_in/3, max_depth(4)).
up_in(Y, L, A) :- ( memberchk(Y-_, L) -> A = Y ; parent(Y, P), up_in(P, L, A) ).
:- mode(nearest_named(+, +, -)).
:- ptx_id_inputs(nearest_named/3, [1, 2]).
nearest_named(X, Y, A) :- nbrs(X, L), up_in(Y, L, A).
:- mode(level_by_level(+, +, -)).
:- ptx_id_inputs(level_by_level/3, [1, 2]).
level_by_level(X, Y, A) :- nbrs(X, L), in0(Y, L, A).
in0(Y, L, A) :- ( memberchk(Y-_, L) -> A = Y ; parent(Y, P), in1(P, L, A) ).
in1(Y, L, A) :- ( memberchk(Y-_, L) -> A = Y ; parent(Y, P), in2(P, L, A) ).
in2(Y, L, A) :- ( memberchk(Y-_, L) -> A = Y ; parent(Y, P), in3(P, L, A) ).
in3(Y, L, A) :- ( memberchk(Y-_, L) -> A = Y ; parent(Y, P), in4(P, L, A) ).
in4(Y, L, A) :- ( memberchk(Y-_, L) -> A = Y ; parent(Y, _), fail ).

% Clauses, with the list read on the way down, at the end and on the way back,
% and once more after the recursion.
:- ptx_bound(score/4, max_depth(4)).
score(Y, L, S0, S) :- root(Y), siz(L, N), S is S0 * 10 + N.
score(Y, L, S0, S) :-
    parent(Y, P), named_n(Y, L, H), S1 is S0 * 3 + H, score(P, L, S1, S2), nth0(0, L, _-D), S is S2 + D.
named_n(Y, L, H) :- aggregate_all(count, member(Y-_, L), H).
:- mode(scored(+, +, -, -)).
:- ptx_id_inputs(scored/4, [1, 2]).
scored(X, Y, S, T) :- nbrs(X, L), score(Y, L, 0, S), tot(L, T).

% Each level builds a list of its own under one name beside the one it is given.
:- ptx_bound(overlap_up/3, max_depth(4)).
overlap_up(Y, L, N) :-
    nbrs(Y, K), matches(K, L, N0), ( parent(Y, P) -> overlap_up(P, L, N1) ; siz(K, N1) ), N is N1 * 10 + N0.
:- mode(overlaps(+, +, -)).
:- ptx_id_inputs(overlaps/3, [1, 2]).
overlaps(X, Y, N) :- nbrs(X, L), overlap_up(Y, L, N).

% Every answer: each level gives one for each item with its name.
up_name(Y, L, D) :- member(Y-D, L).
up_name(Y, L, D) :- parent(Y, P), up_name(P, L, D).
:- ptx_bound(up_name/3, max_depth(4)).
:- mode(all_named(+, +, -, -, -)).
:- ptx_id_inputs(all_named/5, [1, 2]).
:- ptx_list_output(all_named/5, 3, max_length(3)).
all_named(X, Y, Ds, C, M) :-
    nbrs(X, L), findall(D, up_name(Y, L, D), Ds), aggregate_all(count, up_name(Y, L, _), C),
    ( once(( up_name(Y, L, M0), M0 > 3 )) -> M = M0 ; M = -1 ).
% Yes or no: a test, under a condition and \+, and inside an enumeration.
under(Y, L) :- memberchk(Y-_, L).
under(Y, L) :- parent(Y, P), under(P, L).
:- ptx_bound(under/2, max_depth(4)).
:- mode(tests(+, +, -, -, -)).
:- ptx_id_inputs(tests/5, [1, 2]).
tests(X, Y, A, B, C) :-
    nbrs(X, L), ( under(Y, L) -> A = 1 ; A = 0 ), ( \+ under(Y, L), Y > 2 -> B = 1 ; B = 0 ),
    aggregate_all(count, ( hop(Y, Z, _), under(Z, L) ), C).

% In a fold's step, with the list in its closure; the list is folded at each
% level too.
:- mode(from_step(+, +, -)).
:- ptx_id_inputs(from_step/3, [1, 2]).
from_step(X, Y, S) :- nbrs(X, L), kids(Y, K), foldl(up_step(L), K, 0, S0), folded(Y, L, S0, S).
up_step(L, Y-_, A0, A) :- ( up_in(Y, L, Z) -> A is A0 * 10 + Z ; A = A0 ).
:- ptx_bound(folded/4, max_depth(4)).
folded(Y, L, S0, S) :- foldl(add, L, S0, S1), ( parent(Y, P) -> folded(P, L, S1, S) ; S = S1 ).

% One recursion for lists of two shapes; two lists of different shapes, and
% one list given twice.
:- ptx_bound(sizes_up/3, max_depth(4)).
sizes_up(Y, L, N) :- siz(L, N0), ( parent(Y, P) -> sizes_up(P, L, N1), N is N1 + N0 ; N = N0 ).
:- ptx_bound(two_up/4, max_depth(4)).
two_up(L, Y, K, N) :-
    ( memberchk(Y, L) -> M = 1 ; M = 0 ), named_n(Y, K, H),
    ( parent(Y, P) -> two_up(L, P, K, N1) ; N1 = 0 ), N is N1 * 10 + M * 5 + H.
:- ptx_bound(twice_up/4, max_depth(4)).
twice_up(Y, L, K, N) :- ( root(Y) -> matches(L, K, N) ; parent(Y, P), twice_up(P, L, K, N) ).
:- mode(shapes(+, +, -, -, -, -)).
:- ptx_id_inputs(shapes/6, [1, 2]).
shapes(X, Y, A, B, C, D) :-
    nbrs(X, L), findall(Z, likes(X, Z, _), K), sizes_up(Y, L, A), sizes_up(Y, K, B),
    two_up(K, Y, L, C), twice_up(Y, L, L, D).

% Past the bound, with a list and with an empty one; a check that fails at the
% third level; the ID status of a field at the last one.
:- ptx_bound(short_up/3, max_depth(1)).
short_up(Y, L, A) :- ( memberchk(Y-_, L) -> A = Y ; parent(Y, P), short_up(P, L, A) ).
:- mode(too_far(+, +, -)).
:- ptx_id_inputs(too_far/3, [1, 2]).
too_far(X, Y, A) :- nbrs(X, L), short_up(Y, L, A).
% In a search, what is found before the bound is the answer; a count goes on.
:- ptx_bound(short_name/3, max_depth(1)).
short_name(Y, L, D) :- member(Y-D, L).
short_name(Y, L, D) :- parent(Y, P), short_name(P, L, D).
:- mode(short_find(+, +, -)).
:- ptx_id_inputs(short_find/3, [1, 2]).
short_find(X, Y, D) :- nbrs(X, L), ( short_name(Y, L, D0), D0 > 3 -> D = D0 ; D = 0 ).
:- mode(short_count(+, +, -)).
:- ptx_id_inputs(short_count/3, [1, 2]).
short_count(X, Y, C) :- nbrs(X, L), aggregate_all(count, short_name(Y, L, _), C).
:- ptx_bound(grows/4, max_depth(4)).
grows(Y, L, S0, S) :-
    siz(L, N), S1 is S0 * 3000 + N, ( parent(Y, P) -> grows(P, L, S1, S) ; S = S1 ).
:- mode(grown(+, +, -)).
:- ptx_id_inputs(grown/3, [1, 2]).
grown(X, Y, S) :- nbrs(X, L), grows(Y, L, 0, S).
:- ptx_bound(top_key/3, max_depth(4)).
top_key(Y, L, Q) :- root(Y), nth0(0, L, Z-_), parent(Z, Q).
top_key(Y, L, Q) :- parent(Y, P), top_key(P, L, Q).
:- mode(last_key(+, +, -)).
:- ptx_id_inputs(last_key/3, [1, 2]).
last_key(X, Y, Q) :- nbrs(X, L), top_key(Y, L, Q).

% The list is a list output of the row as well.
:- mode(kept(+, +, -, -)).
:- ptx_id_inputs(kept/4, [1, 2]).
:- ptx_list_output(kept/4, 3, max_length(4)).
kept(X, Y, L, A) :- by_sign(Y, X, L), up_in(Y, L, A).

% One recursion inside another, both given the list.
:- ptx_bound(outer_up/3, max_depth(3)).
outer_up(Y, L, N) :-
    ( up_in(Y, L, A) -> true ; A = 0 ), ( parent(Y, P) -> outer_up(P, L, N0) ; N0 = 0 ), N is N0 * 10 + A.
:- mode(in_both(+, +, -)).
:- ptx_id_inputs(in_both/3, [1, 2]).
in_both(X, Y, N) :- nbrs(X, L), outer_up(Y, L, N).

% An answer above ends it: what a later level would raise on is not reached,
% and what is reached is raised.
:- ptx_bound(until/4, max_depth(4)).
until(Y, L, S0, S) :- ( memberchk(Y-_, L) -> S = S0 ; S1 is S0 * 5000 + 1, parent(Y, P), until(P, L, S1, S) ).
up_big(Y, L, V) :- member(Y-D, L), V is D * 2000000.
up_big(Y, L, V) :- parent(Y, P), up_big(P, L, V).
:- ptx_bound(up_big/3, max_depth(4)).
:- mode(stops(+, +, -, -)).
:- ptx_id_inputs(stops/4, [1, 2]).
stops(X, Y, A, B) :-
    nbrs(X, L), ( until(Y, L, 1, A0) -> A = A0 ; A = -1 ), ( once(( up_big(Y, L, V), V < 9 )) -> B = V ; B = 1 ).

% Between two recursions that passes can resume.
:- mode(between_sites(+, +, -, -, -)).
:- ptx_id_inputs(between_sites/5, [1, 2]).
between_sites(X, Y, N, A, M) :- downhill(Y, N), nbrs(X, L), up_in(Y, L, A), low_path(Y, M).
"""
CARRIED_CASES = {p: _XYS for p in (
    "nearest_named/3", "level_by_level/3", "scored/4", "overlaps/3", "all_named/5", "tests/5",
    "from_step/3", "shapes/6", "too_far/3", "short_find/3", "short_count/3", "grown/3",
    "last_key/3", "kept/4", "in_both/3", "stops/4", "between_sites/5")}


def carried_lower(pred, options=None):
    return R.lower([], pred, PAIR_FACTS, program_text=CARRIED, options=options)


def sites_suspended(rp, row):
    """The sites that a launch leaves to be resumed for the row, over all of them."""
    n = len(rp.outputs)
    return {s for _kin, r in raw_steps(rp, row, max_passes=12) for s in (1, 2)
            if r[0][n + rp.state_out.index(f"s{s}_phase_out")] == 1}


@unittest.skipUnless(HAVE_SWIPL, "needs swipl")
class RecursiveListTest(PairCase):
    """Note §10.13: a list that a recursion is given and hands on."""

    def run_pred(self, predicate, rows, options=None):
        return check(self, [], predicate, PAIR_FACTS, rows, program_text=CARRIED, options=options)

    def test_against_swi(self):
        for pred, rows in CARRIED_CASES.items():
            self.run_pred(pred, rows)

    def test_values(self):
        # X = 1 has 2 to 6 as neighbours, 2 has 1, 6 and 6, 4 has none.
        self.assertEqual(self.answers("nearest_named/3", [[1, 4], [2, 4], [3, 2], [4, 3], [5, 1]]),
                         [[4], [1], "fail", "fail", [1]])
        # 6 is there twice, and 1, one level up, once: each is an answer, in order.
        self.assertEqual(self.answers("all_named/5", [[2, 6], [1, 4], [6, 4], [4, 4]]),
                         [[[3, 3, 0], 3, -1], [[4, -2, 5], 3, 4], "incomplete", [[], 0, -1]])
        self.assertEqual(self.answers("tests/5", [[2, 4], [4, 4], [3, 2]]), [[1, 0, 0], [0, 1, 0], [0, 0, 0]])
        self.assertEqual(self.answers("kept/4", [[2, 1], [5, 2], [1, 1]]),
                         [[[[1, 0], [6, 3], [6, 3]], 1], [[[5, 5], [2, 2], [1, -1]], 2], "incomplete"])
        # Three levels up the check fails, two are fine; past the bound of 1
        # only what stopped before it is an answer.
        self.assertEqual(self.answers("grown/3", [[2, 1], [2, 2], [2, 3], [2, 4], [4, 4]]),
                         [[3], [9003], "check_failed", "check_failed", [0]])
        self.assertEqual(self.answers("too_far/3", [[1, 4], [2, 3], [2, 2], [4, 3], [4, 2], [4, 1]]),
                         [[4], "incomplete", [1], "incomplete", "fail", "fail"])
        self.assertEqual(self.answers("short_find/3", [[1, 4], [1, 3], [2, 4], [2, 2], [4, 1]]),
                         [[4], [5], "incomplete", [0], [0]])
        self.assertEqual(self.answers("short_count/3", [[1, 4], [1, 2], [2, 6], [4, 3]]),
                         ["incomplete", [1], [3], "incomplete"])
        # The list's first item is read at every level on the way back.
        self.assertEqual(self.answers("scored/4", [[2, 3], [5, 4], [6, 1]]), [[3, 6], [28, 6], [4, 0]])
        self.assertEqual(self.answers("last_key/3", [[1, 4], [2, 4], [3, 4], [4, 4]]), [[1], "fail", [2], "fail"])
        self.assertEqual(self.answers("stops/4", [[1, 4], [2, 2], [2, 6], [2, 3], [1, 6]]),
                         [[1, -4000000], [5001, 0], [1, 0], "check_failed", "check_failed"])

    def test_level_by_level(self):
        # The recursion is the helpers of each level written out, op for op.
        # The last of them can't say "incomplete", only fail.
        def ops(pred):
            e = carried_lower(pred)
            return ([o for o in e["case"]["ops"] if o["out"] not in ("fail", "incomplete")],
                    e["case"]["state0"]["tables"])
        self.assertEqual(ops("nearest_named/3"), ops("level_by_level/3"))

    def test_plain_swi(self):
        rows = [[x, y] for x in range(1, 7) for y in range(1, 7)]
        for pred, n in (("nearest_named", 1), ("scored", 2), ("overlaps", 1), ("tests", 3), ("from_step", 1),
                        ("shapes", 4), ("last_key", 1), ("in_both", 1), ("between_sites", 3)):
            outs = ", ".join(f"O{k}" for k in range(n))
            plain = swi_direct(CARRIED, PAIR_FACTS, *[f"{pred}({x}, {y}, {outs}), O = [{outs}]" for x, y in rows])
            mine = ["fail" if isinstance(o, str) else "[" + ",".join(map(str, o)) + "]"
                    for o in self.answers(f"{pred}/{n + 2}", rows)]
            self.assertEqual(plain, mine, pred)

    def test_options_agree(self):
        # Raw columns and statuses, whichever way a list is packed and read;
        # and nothing depends on what an empty slot of a table holds.
        for pred in ("kept/4", "all_named/5", "overlaps/3", "last_key/3"):
            rows = [[x, y] for x in range(1, 7) for y in range(1, 7)]
            e = carried_lower(pred)
            par = R.RowPredicate(e, paranoid=True)
            base = [raw_row(par, row) for row in rows]
            self.assertFalse([v for vals, _ in base for v in vals if v != v], pred)
            par.host_tables, n = poison(par, e, False)
            self.assertGreater(n, 0)
            self.assertEqual([raw_row(par, row) for row in rows], base, pred)
            for options in ({"list_pack": "select"}, {"list_reads": "all"}):
                rp = R.RowPredicate(carried_lower(pred, options), paranoid=True)
                got = [raw_row(rp, row) for row in rows]
                self.assertEqual([g[1] for g in got], [b[1] for b in base], (pred, options))
                self.assertEqual([g for g in got if g[1] == R.ROW_OK], [b for b in base if b[1] == R.ROW_OK],
                                 (pred, options))

    def test_looped_passes(self):
        # Never resumed: it is unrolled in every pass, between two that are.
        rows = CARRIED_CASES["between_sites/5"]
        def results(got):
            return [(g["status"], g["bad"], g["outputs"]) for g in got]
        one = results(self.run_pred("between_sites/5", rows)[1])
        # Two sites that resume need 2 + 2 - 1 and 5 + 5 - 1 passes at most.
        for options, passes in (({"passes": 2}, 3), ({"passes": 5}, 9), ({"passes": 2, "in_kernel": True}, None),
                                ({"passes": 5, "in_kernel": True}, None)):
            rp = R.RowPredicate(carried_lower("between_sites/5", options))
            self.assertEqual(results(rp.run_cpu(rows, passes=passes)), one)
            if passes:
                self.assertEqual(sites_suspended(rp, [1, 4]), {1, 2})
            sites = {s["predicate"]: s for s in rp.export["loop"]["sites"]}
            self.assertEqual({p: s["resumed"] for p, s in sites.items()},
                             {"downhill/2": True, "up_in/3": False, "low_path/2": True})
            self.assertEqual(sites["up_in/3"]["reason"], "list_argument")
        # So a size limit that it can't meet is refused, not split.
        with self.assertRaisesRegex(R.Refused, r"kernel_too_large\(max_ops\(100\),.*list_argument"):
            carried_lower("nearest_named/3", {"max_ops": 100})

    def small(self, s, k, clauses, goals="up(X, L, N)", facts="", options=None):
        """q/2 over a list of at most ``s`` integers, with up/3 of depth ``k``."""
        text = f"""
:- ptx_id_domain(5).
:- ptx_table(r/2, [max_answers({s})]).
:- ptx_table(parent/2, [key([1]), ids([2])]).
:- ptx_bound(up/3, max_depth({k})).
:- mode(q(+, -)).
:- ptx_id_inputs(q/2, [1]).
q(X, N) :- findall(Y, r(X, Y), L), {goals}.
{clauses}
"""
        facts = "parent(2, 1). parent(3, 2). parent(4, 3). parent(5, 4). " + facts
        rp, got, _ = check(self, [], "q/2", facts, [[x] for x in range(1, 6)], program_text=text, options=options)
        return rp, [g["outputs"][0] if g["status"] == "ok" else g["status"] for g in got]

    def test_bounds(self):
        # Y = 1 .. 5 is 0 .. 4 levels below the top. A row is incomplete when
        # it calls past the bound, whether its list is empty or not; and a list
        # of a table with no facts has no slots at all.
        up = "up(X, L, N) :- length(L, N0), ( parent(X, P) -> up(P, L, N1) ; N1 = 0 ), N is N1 + N0 + 1."
        for k in range(5):
            for facts, one in (("r(3, 7). r(3, 7). r(4, 1).", {3: 9, 4: 8}), ("", {})):
                _rp, got = self.small(2, k, up, facts=facts)
                self.assertEqual(got, [one.get(x, x) if x <= k + 1 else "incomplete" for x in range(1, 6)],
                                 (k, facts))

    def test_slot_limit(self):
        # Each level goes over the 3 items of the list twice, builds a list of
        # its own from 3 slots and reads that once: 12, with a call of has/3,
        # the lookup and the call of the next level.
        up = """up(X, L, N) :-
    findall(Y, r(X, Y), K), length(K, A), has(X, L, B), length(L, C),
    ( parent(X, P) -> up(P, L, N1) ; N1 = 0 ), N is N1 + A * 100 + B * 10 + C.
has(X, L, B) :- aggregate_all(count, member(X, L), B)."""
        level = 12 + 1 + 1 + 1
        facts = "r(4, 4). r(4, 2). r(4, 4). r(3, 9)."
        for k in (0, 1, 4):
            n = 3 + 1 + (level + 1) * (k + 1)
            _rp, got = self.small(3, k, up, facts=facts, options={"max_items": n})
            self.assertEqual(got[:1], [0])
            if k == 4:
                self.assertEqual(got[3], 323 + 103 + 13 + 3)
            with self.assertRaisesRegex(R.Refused, rf"list_items_past_limit\({n},max_items\({n - 1}\)\)"):
                self.small(3, k, up, facts=facts, options={"max_items": n - 1})
        # Refused before anything is compiled, however deep.
        with self.assertRaisesRegex(R.Refused, r"list_items_past_limit\(\d+,max_items\(8192\)\)"):
            self.small(3, 10 ** 6, up, facts=facts)

    def test_random_programs(self):
        # Random facts and trees, and three recursions over the same list.
        rng = random.Random(1313)
        n = 6
        for seed, (order, stop) in enumerate((("member(Y-V, L)", ">"), ("r(Y, _, V), memberchk(V-_, L)", "=<"),
                                              ("member(V-Y, L), V > 1", "=:="))):
            facts = [f"r({x}, {rng.randint(1, n)}, {rng.choice([1, 2, 3, -3, 4, 4, M])})."
                     for x in range(1, n + 1) for _ in range(rng.choice([0, 1, 2, 4]))]
            facts += [f"up({x}, {rng.randint(1, x - 1)})." for x in range(2, n + 1) if rng.random() < 0.8]
            rng.shuffle(facts)
            text = f"""
:- ptx_id_domain({n}).
:- ptx_table(r/3, [max_answers(4), ids([2])]).
:- ptx_table(up/2, [key([1]), ids([2])]).
:- ptx_bound(every/3, max_depth(4)).
:- ptx_bound(first/5, max_depth(4)).
:- ptx_bound(some/3, max_depth(3)).
:- mode(q(+, +, -, -, -)).
:- ptx_id_inputs(q/5, [1, 2]).
:- ptx_list_output(q/5, 3, max_length(5)).
q(X, Y, Vs, F, T) :-
    findall(Z-V, r(X, Z, V), L), findall(V1, every(Y, L, V1), Vs), first(L, Y, L, 0, F),
    ( some(Y, 2, L) -> T = 1 ; \\+ some(X, 1, L) -> T = 2 ; T = 0 ).
every(Y, L, V) :- {order}.
every(Y, L, V) :- up(Y, P), every(P, L, V).
first(K, Y, L, N0, F) :-
    ( once(( member(Y-V, L), member(_-W, K), V {stop} W )) -> F is N0 * 10 + V
    ; up(Y, P) -> length(K, N), N1 is N0 + N, first(K, P, L, N1, F) ; F = -1 ).
some(Y, K, L) :- member(_-V, L), V =:= Y + K.
some(Y, K, L) :- up(Y, P), some(P, K, L).
"""
            rows = [[x, y] for x in range(1, n + 1) for y in range(1, n + 1)]
            for options in ({}, {"list_pack": "select", "list_reads": "all"}):
                _rp, got, _ = check(self, [], "q/5", " ".join(facts), rows, program_text=text, options=options)
            self.assertGreater(len({str(g["outputs"]) for g in got}), 4, seed)
            plain = swi_direct(text, " ".join(facts), *[f"q({x}, {y}, A, B, C), O = [A,B,C]" for x, y in rows])
            for g, p in zip(got, plain):
                if g["status"] == "ok":
                    self.assertEqual("[" + ",".join(map(str, g["outputs"])).replace(" ", "") + "]", p, seed)

    def test_refusals(self):
        two = ":- ptx_bound(w/3, max_depth(3)).\n:- ptx_bound(w/4, max_depth(3)).\n"
        top = two + "p(X, N) :- nbrs(X, L), w(X, L, N).\nw(X, L, N) :- root(X), siz(L, N).\n"
        both = two + "p(X, N) :- nbrs(X, L), kids(X, K), w(X, L, K, N).\nw(X, L, _, N) :- root(X), siz(L, N).\n"
        change = "list_changes_in_recursion(w/3,2)"
        PairListTest.refused(self, [
            # Another list than the one received: built on the way down, made
            # from it, the same answers again, or handed back by a helper.
            (top + "w(X, _, N) :- parent(X, P), nbrs(P, L), w(P, L, N).", change),
            (top + "w(X, L, N) :- parent(X, P), findall(Y-D, ( member(Y-D, L), D > 0 ), K), w(P, K, N).", change),
            (top + "w(X, L, N) :- parent(X, P), given_back(X, L, K), w(P, K, N).", change),
            # No list where one was, and one where none was.
            (top + "w(X, L, N) :- parent(X, P), siz(L, M), w(P, M, N).", change),
            (two + "p(X, N) :- w(X, 0, N).\nw(X, _, N) :- root(X), N = 0.\n"
             "w(X, M, N) :- parent(X, P), nbrs(P, L), siz(L, K), K > M, w(P, L, N).", change),
            # Two lists of one shape that change places, or become one.
            (both + "w(X, L, K, N) :- parent(X, P), w(P, K, L, N).", "list_changes_in_recursion(w/4,2)"),
            (both + "w(X, L, _, N) :- parent(X, P), w(P, L, L, N).", "list_changes_in_recursion(w/4,3)"),
            (two + "p(X, N) :- nbrs(X, L), w(X, L, L, N).\nw(X, L, L, N) :- root(X), siz(L, N).",
             "findall_list_used(arg(2))"),
            # Each recursive call is looked at, wherever it is.
            (top + "w(X, L, N) :- parent(X, P), ( X > 3 -> w(P, L, N) ; nbrs(P, K), w(P, K, N) ).", change),
            (top + "w(X, L, N) :- parent(X, P), nbrs(P, K), ( w(P, K, M) -> N = M ; N = 2 ).", change),
            (top + "w(X, L, N) :- parent(X, P), nbrs(P, K), aggregate_all(count, w(P, K, _), N).", change),
            (top + "w(X, L, N) :- parent(X, P), w(P, L, A), w(P, L, B), N is A + B.", "nonlinear_recursion(w/3)"),
            (top + "w(X, L, N) :- parent(X, P), v(P, L, N).\nv(X, L, N) :- w(X, L, N).", "mutual_recursion(w/3)"),
            (top + "w(X, L, N) :- hop(X, Y, _), w(Y, L, N).", "nondeterministic(hop/3)"),
            (top.replace(":- ptx_bound(w/3, max_depth(3)).\n", "") + "w(X, L, N) :- parent(X, P), w(P, L, N).",
             "unbounded(w/3)"),
            # The mode is the first call's ([-] would be a list to build).
            (top + "w(X, L, N) :- parent(X, P), siz(L, _), w(P, _, N).", "mode_changes_in_recursion(w/3"),
            # A list that the recursion returns, its own argument included.
            (":- ptx_bound(u/2, max_depth(3)).\np(X, N) :- u(X, L), siz(L, N).\n"
             "u(X, L) :- root(X), nbrs(X, L).\nu(X, L) :- parent(X, P), u(P, L).", "list_through_recursion(u/2)"),
            (two + "p(X, N) :- nbrs(X, L), w(X, L, K), siz(K, N).\nw(X, L, L) :- root(X).\n"
             "w(X, L, K) :- parent(X, P), w(P, L, K).", "list_through_recursion(w/3)"),
            # A field that is no ID is no key at the last level either.
            (two + "p(X, Q) :- findall(D-Y, hop(X, Y, D), L), w(X, L, Q).\n"
             "w(X, L, Q) :- root(X), nth0(0, L, Z-_), parent(Z, Q).\nw(X, L, Q) :- parent(X, P), w(P, L, Q).",
             "key_not_a_declared_id_input"),
        ], CARRIED)


WRITTEN = CARRIED + r"""
add2(V, A0, A) :- A is A0 * 3 + V.
addp(V-W, A0, A) :- A is A0 * 2 + V * W.

% The six readers of a list written in the goal; of the same lists written by
% L = [...]; and given to helpers.
:- mode(in_goals(+, +, -, -, -, -, -, -)).
:- ptx_id_inputs(in_goals/8, [1]).
in_goals(X, K, N, A, B, M, H, S) :-
    length([K, X, K], N), ( nth0(K, [10, X, K], A0) -> A = A0 ; A = -1 ),
    ( nth1(K, [X-1, 7-K], B0-K) -> B = B0 ; B = -1 ), ( memberchk(K-M0, [1-10, X-20, 3-30]) -> M = M0 ; M = 0 ),
    aggregate_all(count, member(K, [1, X, 1, 3]), H), foldl(add2, [1, K, X, 1], 0, S).
:- mode(by_name(+, +, -, -, -, -, -, -)).
:- ptx_id_inputs(by_name/8, [1]).
by_name(X, K, N, A, B, M, H, S) :-
    L1 = [K, X, K], length(L1, N), [10, X, K] = L2, ( nth0(K, L2, A0) -> A = A0 ; A = -1 ),
    L3 = [X-1, 7-K], ( nth1(K, L3, B0-K) -> B = B0 ; B = -1 ),
    L4 = [1-10, X-20, 3-30], ( memberchk(K-M0, L4) -> M = M0 ; M = 0 ),
    L5 = [1, X, 1, 3], aggregate_all(count, member(K, L5), H), L6 = [1, K, X, 1], foldl(add2, L6, 0, S).
:- mode(by_helper(+, +, -, -, -, -, -, -)).
:- ptx_id_inputs(by_helper/8, [1]).
by_helper(X, K, N, A, B, M, H, S) :-
    siz([K, X, K], N), ( at0(K, [10, X, K], A0) -> A = A0 ; A = -1 ), ( at1(K, [X-1, 7-K], B0) -> B = B0 ; B = -1 ),
    ( keyed(K, [1-10, X-20, 3-30], M0) -> M = M0 ; M = 0 ), often(K, [1, X, 1, 3], H), digits3([1, K, X, 1], S).
at0(K, L, A) :- nth0(K, L, A).
at1(K, L, B) :- nth1(K, L, B-K).
keyed(K, L, M) :- memberchk(K-M, L).
often(K, L, H) :- aggregate_all(count, member(K, L), H).
digits3(L, S) :- foldl(add2, L, 0, S).

% A test: a set of numbers.
:- mode(small(+)).
small(K) :- memberchk(K, [1, 2, 3]).
:- mode(not_there(+, +)).
not_there(X, K) :- \+ member(K, [X, 1, 5]), member(K, [2, 3, -2]).

% Every item, in order and as often as it is there; fields already bound, one
% variable twice, and a list inside a list.
:- mode(every_item(+, +, -, -, -)).
:- ptx_id_inputs(every_item/5, [1]).
:- ptx_list_output(every_item/5, 3, max_length(6)).
every_item(X, K, L, S, N) :-
    findall(D-Y, ( member(D, [3, K, 3, -2]), hop(X, Y, D1), D1 =:= D ), L),
    aggregate_all(sum(V), member(V-K, [5-1, X-K, 7-K, 7-K, 9-X]), S),
    aggregate_all(count, ( member(V1-V1, [1-X, K-3, 2-2]), member(W, [V1, 3, V1]), W =< V1 ), N).
% The same enumeration with a clause for each item.
:- mode(as_items(+, +, -, -)).
as_items(X, K, N, S) :-
    aggregate_all(count, ( member(D, [3, K, X]), D > 1 ), N), aggregate_all(sum(P), ( member(Q-R, [5-1, X-K]), P is Q * R ), S).
:- mode(as_clauses(+, +, -, -)).
as_clauses(X, K, N, S) :-
    aggregate_all(count, ( one_of(X, K, D), D > 1 ), N), aggregate_all(sum(P), ( one_pair(X, K, Q, R), P is Q * R ), S).
one_of(_, _, 3).
one_of(_, K, K).
one_of(X, _, X).
one_pair(_, _, 5, 1).
one_pair(X, K, X, K).

% The first item that fits, and what comes after it.
:- mode(first_item(+, +, -, -, -)).
:- ptx_id_inputs(first_item/5, [1]).
first_item(X, K, A, B, C) :-
    ( once(( member(Y, [1, K, X, 4]), Y > 1 )) -> A = Y ; A = -9 ),
    ( memberchk(K-Z, [2-0, X-3, 2-8]), Z > 2 -> B = Z ; B = -9 ),
    ( member(P-Q, [K-X, X-K, 5-5]), P >= Q -> C = P ; C = -9 ).
% An error in an item before the first that fits, and in one after it.
:- mode(item_error(+, +, -)).
:- ptx_id_inputs(item_error/3, [1]).
item_error(X, K, V) :- once(( member(D, [X, K, 9, 1]), V is D * 4000000, D > 2 )).
:- mode(every_error(+, +, -)).
every_error(K, S, V) :- aggregate_all(max(Z), ( member(D, [1, K, S]), Z is D * 4000000 ), V).

% Lists of no item. The fold gives its seed back, an ID when that is one, and
% never looks at its step.
:- mode(nothing(+, +, -, -, -, -, -, -)).
:- ptx_id_inputs(nothing/8, [1]).
nothing(X, K, A, B, C, D, E, P) :-
    L = [], length(L, A), ( nth0(K, L, B0) -> B = B0 ; B = -1 ), ( memberchk(_-K, L) -> C = 1 ; C = 0 ),
    ( length([], K) -> D = 1 ; D = 0 ), aggregate_all(count, ( member(Y, []), Y > 0 ), E),
    foldl(no_step(X), [], X-K, Q-_), parent(Q, P).
:- mode(length_is(+, +)).
length_is(K, X) :- K > 0, L = [K, X], length(L, X).
% An empty list beside another: in either branch, of integers or pairs, written
% or built.
:- mode(maybe_none(+, +, -, -, -, -)).
:- ptx_id_inputs(maybe_none/6, [1]).
maybe_none(X, K, A, B, C, D) :-
    ( K > 1 -> L1 = [] ; L1 = [X, K] ), digits3(L1, A), ( K > 2 -> L2 = [K-X, 1-2] ; L2 = [] ), foldl(addp, L2, 1, B),
    ( K > 3 -> L3 = [] ; nbrs(X, L3) ), tot(L3, C), ( K > 0 -> nbrs(X, L4) ; L4 = [K-1, X-X] ),
    ( nth0(0, L4, _-D0) -> D = D0 ; D = -1 ).
% Built or written, one below the other, from a helper and its clauses.
:- mode(some_list(+, +, -, -, -)).
:- ptx_id_inputs(some_list/5, [1]).
some_list(X, K, N, S, P) :- one_list(K, X, L), siz(L, N), foldl(addp, L, 1, S), ( once(( member(Y-_, L), Y > 1 )) -> P = Y ; P = 0 ).
one_list(K, X, L) :- K > 3, nbrs(X, L).
one_list(K, X, L) :- K =< 3, ( K > 1 -> L = [X-K, 2-K, X-1] ; L = [] ).

% What is settled before the row runs, one way or the other.
:- mode(settled(+, +, -, -, -)).
:- ptx_id_inputs(settled/5, [1]).
settled(X, K, A, B, C) :-
    ( memberchk(5, [1, 2]) -> one_list(K, X, L), siz(L, A) ; length([X, 1, K], A) ),
    ( \+ member(2, [1, 2]) -> B = X ; nth0(1, [4, 7], B) ),
    ( member(Y, [1, 2]), Y > 2 -> one_list(K, X, M) ; M = [K-X] ), foldl(addp, M, 1, C).

% A goal that goes over no item still has its one proof, and what comes after
% it runs: a fold, a count, \+, a condition and a helper's test.
:- mode(one_proof(+, +, -, -, -, -)).
:- ptx_id_inputs(one_proof/6, [1]).
:- ptx_list_output(one_proof/6, 3, max_length(2)).
one_proof(X, K, L, N, S, P) :-
    findall(A, foldl(no_step(X), [], K, A), L), aggregate_all(count, foldl(no_step(X), [], K, _), N),
    findall(B-C, ( aggregate_all(count, member(_, []), B), \+ member(_, []), no_item(X, C) ), M), foldl(addp, M, X, S),
    findall(Y, ( member(Z, [X, K]), foldl(no_step(Z), [], Z, Y), \+ nothing_in([]) ), Ys), foldl(add2, Ys, 0, P).
no_item(X, C) :- ( member(Y, []), Y > X -> C = 0 ; C = X ).
nothing_in(L) :- member(_, L).

% A helper that has made its list and then fails, before one that makes a
% shorter one or none; and a list that is made where no row comes.
:- mode(made_and_failed(+, +, -, -)).
:- ptx_id_inputs(made_and_failed/4, [1]).
:- ptx_list_output(made_and_failed/4, 3, max_length(4)).
made_and_failed(X, K, L, N) :-
    ( three_of(X, K, L) -> N = 3 ; K > -2 -> two_or_none(X, K, L), length(L, N) ; none_of(X, L), N = 9 ).
three_of(X, K, L) :- L = [X, 7, X], K > 2.
two_or_none(X, K, L) :- K > 0, L = [K, X, 8], X > 3.
two_or_none(X, K, L) :- K =< 0, ( K < 0 -> L = [] ; L = [X] ).
none_of(X, L) :- memberchk(5, [1, 2]), L = [X, X].
:- mode(no_way(+, +, -, -)).
:- ptx_id_inputs(no_way/4, [1]).
:- ptx_list_output(no_way/4, 3, max_length(3)).
no_way(X, K, L, N) :-
    ( K > 2 -> ( memberchk(5, [1, 2]) -> none_of(X, L) ; L = [X, X], 1 > 2 ), length(L, N) ; L = [K], N = X ).

% The only branch that a row gets past has no item, and the other one, or a
% helper's other clause, stores pairs.
:- mode(only_empty(+, +, -, -)).
:- ptx_id_inputs(only_empty/4, [1]).
:- ptx_list_output(only_empty/4, 3, max_length(2)).
:- ptx_list_output(only_empty/4, 4, max_length(1)).
only_empty(X, K, L, M) :- ( K =< 2 -> L = [] ; L = [K-X, X-3], 1 > 2 ), pairs_or_none(X, K, M).
pairs_or_none(X, K, M) :- X > 2, M = [X-K], memberchk(5, [1, 2]).
pairs_or_none(X, _, M) :- X =< 2, M = [].

% List outputs: of integers, of pairs, of what one clause gives, never an item.
:- mode(out_list(+, +, -, -)).
:- ptx_id_inputs(out_list/4, [1]).
:- ptx_list_output(out_list/4, 3, max_length(4)).
out_list(X, K, L, N) :- ( K > 2 -> L = [X, 1, K] ; K > 0 -> L = [] ; findall(Y, hop(X, Y, _), L) ), length(L, N).
:- mode(out_pairs(+, +, -)).
:- ptx_id_inputs(out_pairs/3, [1]).
:- ptx_list_output(out_pairs/3, 3, max_length(3)).
out_pairs(X, K, L) :- K > 2, one_list(X, X, L).
out_pairs(X, K, L) :- K =< 2, ( K > 0 -> L = [X-K, K-X, 7-7], K > 1 ; [] = L ).
:- mode(out_none(+, -)).
:- ptx_list_output(out_none/2, 2, max_length(2)).
out_none(K, L) :- K > 1, L = [].

% Items as keys: a number written there, an ID that is bound, and both.
:- mode(item_keys(+, +, -, -, -)).
:- ptx_id_inputs(item_keys/5, [1, 2]).
item_keys(X, Y, S, P, Q) :-
    aggregate_all(sum(D), ( member(Z, [2, X, 4, Y]), hop(Z, _, D) ), S),
    ( nth0(0, [Y-9, X-0], Z1-_), parent(Z1, P1) -> P = P1 ; P = 0 ),
    ( once(( member(W, [Y, X, 3]), parent(W, Q1), Q1 > 1 )) -> Q = Q1 ; Q = 0 ).

% A recursion that is given one, a fold's closure that holds one, and one in
% the clause of a recursion, whose items change from level to level.
:- mode(up_to(+, +, -, -)).
:- ptx_id_inputs(up_to/4, [1, 2]).
up_to(X, Y, A, S) :- ( up_in(Y, [3-0, X-1], A0) -> A = A0 ; A = 0 ), nbrs(X, L), foldl(in_set([1, X, 3]), L, 0, S).
in_set(K, Y-_, A0, A) :- ( memberchk(Y, K) -> A is A0 * 10 + Y ; A = A0 ).
:- ptx_bound(level_list/2, max_depth(4)).
:- mode(level_list(+, -)).
:- ptx_id_inputs(level_list/2, [1]).
level_list(X, N) :-
    ( memberchk(X, [1, 4]), L = [X, X, 2], nth0(0, L, 1) -> N = 0
    ; parent(X, P), level_list(P, N0), N is N0 + 1 ).
"""
_KXS = [[k, x] for k in (-2, 0, 1, 2, 3, 4, 5) for x in (-1, 0, 1, 2, 3)]
WRITTEN_CASES = {
    "in_goals/8": _XKS, "by_name/8": _XKS, "by_helper/8": _XKS, "not_there/2": _XKS, "every_item/5": _XKS,
    "as_items/4": _XKS, "as_clauses/4": _XKS, "first_item/5": _XKS, "item_error/3": _XKS, "every_error/3": _KXS,
    "nothing/8": _XKS, "length_is/2": _KXS, "maybe_none/6": _XKS, "some_list/5": _XKS, "settled/5": _XKS, "one_proof/6": _XKS,
    "made_and_failed/4": _XKS, "no_way/4": _XKS, "only_empty/4": _XKS,
    "out_list/4": _XKS,
    "out_pairs/3": _XKS, "item_keys/5": _XYS, "up_to/4": _XYS,
    "small/1": [[k] for k in range(-1, 6)], "out_none/2": [[k] for k in range(-1, 6)], "level_list/2": _XS,
}


def written_lower(pred, options=None):
    return R.lower([], pred, PAIR_FACTS, program_text=WRITTEN, options=options)


@unittest.skipUnless(HAVE_SWIPL, "needs swipl")
class WrittenListTest(PairCase):
    """Note §10.14: a list written in the program."""

    def run_pred(self, predicate, rows, options=None):
        return check(self, [], predicate, PAIR_FACTS, rows, program_text=WRITTEN, options=options)

    def test_against_swi(self):
        for pred, rows in WRITTEN_CASES.items():
            self.run_pred(pred, rows)

    def test_plain_swi(self):
        # Each answer beside the author's own text in SWI, pairs as p(A,B).
        conv = ("\nconv([], []).\nconv([V|T], [U|S]) :-\n"
                "    ( is_list(V) -> conv(V, U) ; V = A-B -> U = p(A,B) ; U = V ), conv(T, S).\n")
        def shown(o):
            if isinstance(o, list):
                return "[" + ",".join("p({},{})".format(*e) if isinstance(e, list) and len(e) == 2 and
                                      not isinstance(e[0], list) and deep else shown(e)
                                      for deep in [o is not top] for e in o) + "]"
            return str(o)
        for pred, rows in WRITTEN_CASES.items():
            name, arity = pred.split("/")
            rows = [r for r in rows if 1 <= r[0] <= 6]
            outs = ", ".join(f"O{k}" for k in range(int(arity) - len(rows[0])))
            goals = [f"catch(( {name}({', '.join(map(str, r))}{', ' * bool(outs)}{outs}), conv([{outs}], O) ), _, O = error)"
                     for r in rows]
            for row, plain, o in zip(rows, swi_direct(WRITTEN + conv, PAIR_FACTS, *goals), self.answers(pred, rows)):
                top = o
                if o in ("check_failed", "ok"):  # off the grid or an error of SWI's own; no ID
                    continue
                if o != "incomplete":
                    self.assertEqual(plain, "fail" if o == "fail" else shown(o), (pred, row))
                else:
                    self.assertTrue(pred.startswith("out_"), (pred, row))

    def test_values(self):
        self.assertEqual(self.answers("in_goals/8", [[2, 1], [2, 3], [1, 9]]),
                         [[3, 2, 2, 10, 2, 43], [3, -1, -1, 30, 1, 61], [3, -1, -1, 0, 0, 112]])
        self.assertEqual(self.answers("every_item/5", [[2, 0], [5, 5]]),
                         [[[[3, 6], [3, 6], [0, 1], [3, 6], [3, 6]], 16, 2], [[[5, 5]], 28, 2]])
        # Off the grid in the first item, in the second, and only after the
        # one that fits: that is never computed.
        self.assertEqual(self.answers("item_error/3", [[5, 3], [1, 5], [3, 9], [1, 3], [1, 2]]),
                         ["check_failed", "check_failed", [12000000], [12000000], "check_failed"])
        self.assertEqual(self.answers("every_error/3", [[1, 4], [2, 5], [5, 1]]),
                         [[16000000], "check_failed", "check_failed"])
        # length([], -2) raises, as in SWI. The seed is an ID, so it is a key.
        self.assertEqual(self.answers("nothing/8", [[4, 0], [3, 5], [1, 5], [4, -2]]),
                         [[0, -1, 0, 1, 0, 3], [0, -1, 0, 0, 0, 2], "fail", "check_failed"])
        # The first goal fails before the length is looked at.
        self.assertEqual(self.answers("length_is/2", [[0, -1], [1, -1], [1, 2], [1, 3]]),
                         ["fail", "check_failed", [], "fail"])
        # A goal over no item has its one proof ([Seed], and a count of 1).
        self.assertEqual(self.answers("one_proof/6", [[1, 3], [1, -2], [2, 0]]),
                         [[[3], 1, 2, 6], [[-2], 1, 2, 1], [[0], 1, 4, 6]])
        # At K = 2, 0 and -1 three_of/3 has made its three items when it fails.
        self.assertEqual(self.answers("made_and_failed/4", [[1, 3], [4, 2], [1, 2], [1, 0], [1, -1], [1, -2]]),
                         [[[1, 7, 1], 3], [[2, 4, 8], 3], "fail", [[1], 1], [[], 0], "fail"])
        self.assertEqual(self.answers("no_way/4", [[1, 3], [2, 2]]), ["fail", [[2], 2]])
        self.assertEqual(self.answers("only_empty/4", [[1, 0], [1, 3], [3, 0]]), [[[], []], "fail", "fail"])
        self.assertEqual(self.answers("small/1", [[0], [1], [3], [4]]), ["fail", [], [], "fail"])

    def test_three_ways_to_write_it(self):
        # In the goal, by L = [...] and as a helper's argument: one circuit. A
        # list costs no op by itself, and trying its items costs what a clause
        # for each item does.
        def case(pred):
            e = written_lower(pred)
            return e["case"]["ops"], e["case"]["state0"]["tables"]
        self.assertEqual(case("in_goals/8"), case("by_name/8"))
        self.assertEqual(case("in_goals/8"), case("by_helper/8"))
        self.assertEqual(case("as_items/4"), case("as_clauses/4"))

    def lower_small(self, body, clauses="", directives="", options=None, head="p(X, K, N)", facts=PAIR_FACTS):
        n = head.count(",") + 1
        text = WRITTEN + f"\n:- mode(p(+, +{', -' * (n - 2)})).\n{directives}\n{head} :- {body}.\n{clauses}\n"
        return text, R.lower([], f"p/{n}", facts, program_text=text, options=options)

    def test_list_outputs(self):
        # Widths from 0 to one more than the list, whether it is written by the
        # row's own clause or by a helper: over it is incomplete before what
        # comes after, which fails here for K = 1 and raises for K = 2. Columns
        # past the length are 0, whichever packing, and whatever the kernel's
        # buffers held; so are all of them where the row has no answer.
        after = "( K =:= 1 -> fail ; K =:= 2 -> N is X * 9000000 ; N = K )"
        rows = [[2, k] for k in range(5)]
        for body, more, columns in (
                ("L = [X, K, X]", "", [[2, 3, 2, 0]]),
                ("three(X, K, L)", "three(X, K, L) :- [X-K, K-1, X-X] = L.", [[2, 3, 2, 0], [3, 1, 2, 0]]),
                ("( K < 9 -> three(X, K, L) ; L = [] )", "three(X, K, L) :- L = [X, K, X].", [[2, 3, 2, 0]])):
            for width in (0, 2, 3, 4):
                own = {"directives": f":- ptx_list_output(p/4, 3, max_length({width})).", "head": "p(X, K, L, N)"}
                want = None
                for options in ({}, {"list_pack": "select"}):
                    text, e = self.lower_small(f"{body}, {after}", more, options=options, **own)
                    want = want or R.oracle([], "p/4", PAIR_FACTS, rows, program_text=text)
                    rp = R.RowPredicate(e, paranoid=True)
                    for g, w in zip(rp.run_cpu(rows), want):
                        self.assertTrue(R.same_result(g, w), (width, body, g, w))
                    got = [raw_row(rp, r) for r in rows]
                    status = [R.ROW_OK, R.ROW_FAIL, R.ROW_CHECK_FAILED, R.ROW_OK, R.ROW_OK]
                    self.assertEqual([st for _v, st in got], [R.ROW_INCOMPLETE] * 5 if width < 3 else status, (width, body))
                    if width >= 3:
                        self.assertEqual(got[3][0][:1 + width * len(columns)],
                                         [3] + [v for c in columns for v in c[:width]], (width, body))
                    for vals, st in got:
                        self.assertFalse([v for v in vals if v != v], (width, body))
                        if st != R.ROW_OK:
                            self.assertFalse([vals[i] for i in list_elem_columns(rp) if vals[i]], (width, body))

    def test_an_output_that_is_only_ever_empty(self):
        # Its columns are those of integers: no use says otherwise. Beside
        # pairs it has theirs, whichever branch comes first.
        for options in ({}, {"list_pack": "select"}):
            rp = R.RowPredicate(written_lower("out_none/2", options))
            self.assertEqual(rp.export["lists"][0]["elements"], ["out_2_e1", "out_2_e2"])
            self.assertEqual([raw_row(rp, [k]) for k in (1, 2)], [([0] * 4, R.ROW_FAIL), ([0] * 4, R.ROW_OK)])
            for body in ("( K > 0 -> L = [] ; L = [X-K] )", "( K =< 0 -> L = [X-K] ; L = [] )",
                         "( K > 0 -> none(L) ; L = [X-K] )"):
                text, e = self.lower_small(body, "none(L) :- L = [].", ":- ptx_list_output(p/3, 3, max_length(2)).",
                                           options, "p(X, K, L)")
                self.assertEqual(e["lists"][0]["functor"], "-")
                rp = R.RowPredicate(e, paranoid=True)
                self.assertEqual([raw_row(rp, [7, k])[0][:5] for k in (0, 1)], [[1, 7, 0, 0, 0], [0] * 5], body)
            # Also where the pairs never get past their width, or past a goal
            # that fails on every row.
            for body, want in (("O is 7, ( O =< 3 -> L = [] ; L = [1-X, 2-X, 3-K] )", [R.ROW_INCOMPLETE] * 2),
                               ("( K > 0 -> L = [] ; L = [X-K], 1 > 2 )", [R.ROW_FAIL, R.ROW_OK]),
                               ("( K =< 0 -> L = [X-K], 1 > 2 ; L = [] )", [R.ROW_FAIL, R.ROW_OK]),
                               ("( 1 > 2 -> L = [X-K] ; L = [] )", [R.ROW_OK] * 2)):
                _text, e = self.lower_small(body, "", ":- ptx_list_output(p/3, 3, max_length(2)).", options, "p(X, K, L)")
                self.assertEqual((e["lists"][0]["functor"], len(e["lists"][0]["elements"])), ("-", 4))
                rp = R.RowPredicate(e, paranoid=True)
                self.assertEqual([raw_row(rp, [7, k]) for k in (0, 1)], [([0] * 6, st) for st in want], body)

    def test_options_agree(self):
        # The raw columns and statuses, however a list is packed and read, and
        # whatever the empty slots of the tables beside it hold.
        for pred in ("out_list/4", "out_pairs/3", "every_item/5", "maybe_none/6", "some_list/5",
                     "made_and_failed/4", "no_way/4", "one_proof/6",
                     "only_empty/4"):
            rows = [r for r in WRITTEN_CASES[pred] if 1 <= r[0] <= 6]
            e = written_lower(pred)
            par = R.RowPredicate(e, paranoid=True)
            base = [raw_row(par, row) for row in rows]
            self.assertFalse([v for vals, _ in base for v in vals if v != v], pred)
            par.host_tables, _n = poison(par, e, False)
            self.assertEqual([raw_row(par, row) for row in rows], base, pred)
            for options in ({"list_pack": "select"}, {"list_reads": "all"}):
                rp = R.RowPredicate(written_lower(pred, options), paranoid=True)
                got = [raw_row(rp, row) for row in rows]
                self.assertEqual([g[1] for g in got], [b[1] for b in base], (pred, options))
                self.assertEqual([g for g in got if g[1] == R.ROW_OK], [b for b in base if b[1] == R.ROW_OK],
                                 (pred, options))
                # What a helper stored before it failed is in no column.
                if pred in ("made_and_failed/4", "no_way/4", "only_empty/4"):
                    self.assertFalse([v for vals, st in base + got if st != R.ROW_OK for v in vals if v], (pred, options))
        rp = R.RowPredicate(written_lower("made_and_failed/4"), paranoid=True)
        self.assertEqual([raw_row(rp, row) for row in ((1, 0), (1, -1))], [([1, 1, 0, 0, 0, 1, 0], 0), ([0] * 7, 0)])

    def test_looped_passes(self):
        # A list in the clause of a recursion doesn't keep it from being
        # resumed; one that the recursion is given does.
        for options in ({"passes": 2}, {"passes": 5}, {"passes": 2, "in_kernel": True}):
            rp, got, _ = self.run_pred("level_list/2", _XS, options)
            self.assertTrue(rp.export["loop"]["sites"][0]["resumed"], options)
            self.assertEqual([g["outputs"] for g in got[2:8]], [[0], [1], [2], [3], [1], [1]])
            rp, _got, _ = self.run_pred("up_to/4", _XYS, options)
            self.assertEqual([(s["resumed"], s["reason"]) for s in rp.export["loop"]["sites"]],
                             [(False, "list_argument")])

    def test_a_fold_over_pairs_alone(self):
        # The step is rewritten for the shape of a list that is only written,
        # wherever that is.
        for goals in ("foldl(s, [K-2, 3-K], 1, N)", "L = [K-2, 3-K], foldl(s, L, 1, N)",
                      "t([K-2, 3-K], N).\nt(L, N) :- foldl(s, L, 1, N)"):
            text = f":- mode(p(+, -)).\np(K, N) :- {goals}.\ns(A-B, N0, N) :- N is N0 * A - B.\n"
            _rp, got, _ = check(self, [], "p/2", "", [[1], [4]], program_text=text)
            self.assertEqual([g["outputs"] for g in got], [[-4], [2]], goals)

    def test_edge_of_the_grid(self):
        text, e = self.lower_small(f"aggregate_all(count, member(K, [{M}, X, {-M}]), N)")
        got = R.RowPredicate(e).run_cpu([[1, M], [M, M], [1, -M], [1, M - 1]])
        self.assertEqual([g["outputs"] for g in got], [[1], [2], [1], [0]])
        for bad in (M + 1, -M - 1):
            for body in (f"aggregate_all(count, member(K, [X, {bad}]), N)", f"L = [{bad}, X], length(L, N)"):
                with self.assertRaisesRegex(R.Refused, f"not_exact\\({bad}\\)"):
                    self.lower_small(body)

    def test_item_limit(self):
        # Writing a list is free; each goal that reads one goes over all its
        # items, once for each proof before it, wherever it is written.
        def limit(n, body, clauses="", directives=""):
            self.lower_small(body, clauses, directives, {"max_items": n})
            with self.assertRaisesRegex(R.Refused, rf"list_items_past_limit\({n},max_items\({n - 1}\)\)"):
                self.lower_small(body, clauses, directives, {"max_items": n - 1})
        two = "aggregate_all(count, ( member(A, {0}), member(A, {1}) ), N)"
        limit(3 + 3 * 4 + 1, two.format("[1, X, 2]", "[K, 1, X, X]"))
        limit(3 + 3 * 4 + 1, "L = [1, X, 2], M = [K, 1, X, X], " + two.format("L", "M"))
        limit(3 + 3 * 3 + 1, "L = [1, X, 2], " + two.format("L", "L"))
        # An empty list has none, and a list from two branches has those of both.
        limit(1 + 3, "aggregate_all(count, member(_, []), A), aggregate_all(count, member(K, [1, X, 2]), B), N is A + B")
        limit(1 + 3 + 2 + 3 + 2, "( K > 0 -> L = [1, X, 2] ; L = [X, 1] ), aggregate_all(count, member(K, L), A), "
                                 "( memberchk(X, L) -> N = A ; N = 9 )")
        limit(1 + 5 + 5 + 2, "( K > 0 -> findall(Y, hop(1, Y, _), L) ; L = [X, 1] ), aggregate_all(count, member(K, L), N)")
        # A goal over an empty list still has its proof, so what follows it is
        # charged, inside an enumeration too ([dot]): first with a test there,
        # and a helper has 1 of its own at each proof.
        one = "foldl(no_step(X), [], K, _)"
        for goal, more, w in (("K > -9", "", 0), (one, "", 0), ("aggregate_all(count, member(_, []), _)", "", 0),
                              ("findall(Y, member(Y, []), _)", "", 0), ("\\+ member(_, [])", "", 0),
                              ("( member(Y, []), Y > 1 -> X > 1 ; true )", "", 0), ("none(X)", "none(X) :- foldl(add2, [], X, _).", 1),
                              ("\\+ some(X)", "some(X) :- member(Y, []), Y > X.", 1), ("length([], 0)", "", 0)):
            limit(1 + 2 * w + 2 + 2 * 3 + 2 + 2 * 3, f"findall(A, ( member(A, [1, 2]), {goal}, memberchk(A, [K, X, 2]) ), L), "
                                                 "aggregate_all(count, ( member(B, L), member(B, [1, X, 3]) ), N)", more)
        # At each level of a recursion.
        for k in (0, 2):
            limit(1 + (1 + 3 + 2 + 1) * (k + 1), "up(X, [1, 2, 3], N)",
                  "up(X, L, N) :- X > 0, aggregate_all(count, member(X, L), A), ( memberchk(X, [4, 5]) -> N = A ; "
                  "X1 is X - 1, up(X1, L, N) ).", f":- ptx_bound(up/3, max_depth({k})).")

    def test_random_programs(self):
        # Random items, with the same list written, built, or either by a test.
        rng = random.Random(1414)
        n = 5
        for seed in range(4):
            facts = [f"r({x}, {rng.randint(1, n)}, {rng.choice([0, 1, -3, 4, 4, M])})."
                     for x in range(1, n + 1) for _ in range(rng.choice([0, 1, 3]))] + ["r(1, 1, 4)."]
            def item():
                return rng.choice(["X", "K", "1", "2", "4", "0", "-3"])
            def ints(k=None):
                return "[" + ", ".join(item() for _ in range(rng.randint(0, 4) if k is None else k)) + "]"
            def pairs(k=None):
                return "[" + ", ".join(f"{item()} - {item()}" for _ in range(rng.randint(0, 3) if k is None else k)) + "]"
            text = f"""
:- ptx_id_domain({n}).
:- ptx_table(r/3, [max_answers(4), ids([2])]).
:- mode(q(+, +, -, -, -, -)).
:- ptx_id_inputs(q/6, [1]).
:- ptx_list_output(q/6, 3, max_length(3)).
q(X, K, L, N, S, F) :-
    ( K > {rng.randint(0, 3)} -> {rng.choice(['L = ' + pairs(), 'findall(Y-V, r(X, Y, V), L)'])} ; pick(X, K, L) ),
    aggregate_all(count, ( member(A, {ints(3)}), member(A-B, L), memberchk(B, {ints(3)}) ), N),
    foldl(step({ints(2)}), L, X, S1), foldl(step1, {ints()}, S1, S),
    ( once(( member(C-D, {pairs(3)}), nth1(C, {ints(4)}, D) )) -> F = D ; \\+ member(X-_, L) -> F = -1 ; F = -2 ).
pick(X, K, L) :- K > 0, L = {pairs(2)}.
pick(X, K, L) :- K =< 0, {rng.choice(['L = []', 'findall(V-Y, r(X, Y, V), L)', 'X > 1, L = ' + pairs(1)])}.
step(J, A-B, S0, S) :- ( memberchk(A, J) -> S is S0 + B ; S is S0 - A ).
step1(A, S0, S) :- S is A - S0.
"""
            rows = [[x, k] for x in range(1, n + 1) for k in (-1, 0, 1, 2, 4)]
            for options in ({}, {"list_pack": "select", "list_reads": "all"}):
                _rp, got, _ = check(self, [], "q/6", " ".join(facts), rows, program_text=text, options=options)
            self.assertGreater(len({str(g["outputs"]) for g in got}), 4, seed)

    def test_refusals(self):
        two = ":- ptx_bound(w/3, max_depth(3)).\n"
        PairListTest.refused(self, [
            # Not a whole list, or not one of numbers.
            ("p(X, N) :- aggregate_all(count, member(X, [1, 2|_]), N).", "list_tail_open"),
            ("p(X, N) :- nbrs(X, L), aggregate_all(count, member(_-_, [1-X|L]), N).", "findall_list_used(local)"),
            ("p(X, N) :- L = [X|T], length(L, N), T = [].", "list_tail_open"),
            ("p(X, N) :- aggregate_all(count, member(X, [1, a]), N).", "list_item(a)"),
            ("p(X, N) :- aggregate_all(count, member(X, [1, 2.0]), N).", "list_item(2.0)"),
            ("p(X, N) :- length([X, []], N).", "list_item([])"),
            ("p(X, N) :- length([[X], [1]], N).", "list_item(["),
            ("p(X, N) :- length([1-(X-2)], N).", "list_item(1-("),
            ("p(X, N) :- L = [X], length([L], N).", "findall_list_used(local)"),
            ("p(X, N) :- length([X, 1-2], N).", "list_items_differ"),
            ("p(X, N) :- length([X-1, X+1], N).", "list_items_differ"),
            # SWI would share an unbound variable with what it is matched with.
            ("p(X, N) :- member(X, [N, 5]).", "list_item_unbound"),
            ("p(X, N) :- once(member(N, [N, X])).", "list_item_unbound"),
            ("p(X, N) :- length([X, _], N).", "list_item_unbound"),
            ("p(X, N) :- L = [Y, X], Y = 1, nth0(0, L, N).", "list_item_unbound"),
            ("p(X, N) :- ( X > 1 -> Y = 2 ; true ), length([X, Y], N).", "maybe_bound"),
            # A pattern of another shape.
            ("p(X, N) :- aggregate_all(count, member(_-_, [1, X]), N).", "list_element_shape(member/2,scalar)"),
            ("p(X, N) :- nth0(0, [X-1], N).", "list_element_shape(nth0/3,(-)/2)"),
            ("p(X, N) :- foldl(addp, [X, 1], 0, N).", "compound_term("),
            # One value for a list, and none for two of them.
            ("p(X, N) :- L = [X], L = [1], length(L, N).", "findall_list_not_fresh"),
            ("p(X, N) :- L = [], L = [], length(L, N).", "findall_list_not_fresh"),
            ("p(X, N) :- X = [], N = 1.", "findall_list_not_fresh"),
            ("p(X, N) :- L = [X], L == [1], N = 1.", "findall_list_used(local)"),
            ("p(X, N) :- L = [X, 1], M = L, length(M, N).", "findall_list_used(local)"),
            ("p(X, N) :- [A, N] = [X, 1], A > 0.", "compound_term"),
            ("p(X, N) :- L = [X], N = L.", "findall_list_used(local)"),
            # No list where there was none in one branch, or of another shape.
            ("p(X, N) :- ( X > 1 -> L = [1] ; true ), length(L, N).", "maybe_bound"),
            ("p(X, N) :- ( X > 1 -> L = [1] ; L = X ), length(L, N).", "findall_list_used(local)"),
            ("p(X, N) :- ( X > 1 -> L = [1] ; nbrs(X, L) ), length(L, N).", "list_not_in_both_branches"),
            ("p(X, N) :- mix(X, L), length(L, N).\nmix(X, L) :- X > 1, L = [X-1].\nmix(X, L) :- X =< 1, L = [X].",
             "list_output_not_a_list_in_every_clause(mix/2,2)"),
            ("p(X, N) :- mix(X, L), length(L, N).\nmix(X, L) :- X > 1, L = [].\nmix(X, X) :- X =< 1.",
             "list_output_not_a_list_in_every_clause(mix/2,2)"),
            # Not out of \\+ or of a search.
            ("p(X, N) :- \\+ ( L = [X], length(L, 2) ), length(L, N).", "list_not_built_here(length/2)"),
            ("p(X, N) :- once(( member(Y, [X, 2]), Y > 1, L = [Y] )), length(L, N).", "list_not_built_here(length/2)"),
            # An output without a width, a list in a table, and in a head.
            ("p(X, L) :- L = [X].", "variable_length_output((=)/2)"),
            ("p(X, N) :- hop(X, [1], N).", "compound_term([1])"),
            ("p(X, N) :- one(X, L), length(L, N).\none(1, [1, 2]).\none(2, [3]).", "list_not_built_here(length/2)"),
            ("p(X, N) :- one(X, L), length(L, N).\none(X, [X, 1]) :- X > 0.", "compound_term(["),
            ("p(X, N) :- len([X, 1], N).\nlen([], 0).\nlen([_|T], N) :- len(T, M), N is M + 1.",
             "list_argument_pattern([])"),
            # Several answers for a row, and a recursion for each item.
            ("p(X, N) :- member(N, [X, 1]).", "nondeterministic(member/2)"),
            (two + "p(X, N) :- w(X, 0, N).\nw(X, K, N) :- X > 5, N = K.\n"
             "w(X, K, N) :- X =< 5, member(Y, [1, 2]), X1 is X + Y, w(X1, K, N).", "nondeterministic(member/2)"),
            # A recursion hands on its own list: not one like it.
            (two + "p(X, N) :- w(X, [1, 2], N).\nw(X, L, N) :- X > 5, length(L, N).\n"
             "w(X, L, N) :- X =< 5, X1 is X + 1, length(L, _), w(X1, [1, 2], N).", "list_changes_in_recursion(w/3,2)"),
            (two + "p(X, N) :- w(X, 0, N).\nw(X, _, N) :- X > 5, N = X.\n"
             "w(X, K, N) :- X =< 5, K < 9, X1 is X + 1, w(X1, [], N).", "list_changes_in_recursion(w/3,2)"),
            (":- ptx_bound(u/2, max_depth(3)).\np(X, N) :- u(X, L), length(L, N).\n"
             "u(X, L) :- X > 5, L = [X].\nu(X, L) :- X =< 5, X1 is X + 1, u(X1, L).", "list_through_recursion(u/2)"),
            # A key outside 1 .. N; and an item is no ID for being a number in
            # it, where the row has to tell which item it is ([dot]).
            ("p(X, S) :- aggregate_all(sum(P), ( member(Y, [2, 0]), parent(Y, P) ), S), X > 0.",
             "constant_key_outside_ids(parent/2,0)"),
            ("p(X, S) :- aggregate_all(sum(P), ( member(Y, [7, X]), parent(Y, P) ), S).",
             "constant_key_outside_ids(parent/2,7)"),
            ("p(X, P) :- nth0(X, [2, 3], Y), parent(Y, P).", "key_not_a_declared_id_input(parent/2,1)"),
            ("p(X, P) :- K is X + 0, foldl(last, [X, K, X], X, Z), parent(Z, P).\nlast(E, _, E).",
             "key_not_a_declared_id_input(parent/2,1)"),
            ("p(X, P) :- K is X + 0, aggregate_all(sum(Q), ( member(Y, [X, K]), parent(Y, Q) ), P).",
             "key_not_a_declared_id_input(parent/2,1)"),
            ("p(X, P) :- ( X > 2 -> L = [X] ; L = [2] ), once(member(Y, L)), parent(Y, P).",
             "key_not_a_declared_id_input(parent/2,1)"),
        ], WRITTEN)

    def test_ids_stay_ids(self):
        # An empty list beside one of IDs takes nothing from it, and numbers
        # outside 1 .. N are fine as numbers.
        for body, want in (("( X > 2 -> kids(X, L) ; L = [] ), ( memberchk(Y-_, L), parent(Y, P) -> true ; P = 0 )", [0, 2, 0]),
                           ("( X > 2 -> L = [] ; L = [X-0, X-9] ), ( nth0(1, L, Y-_), parent(Y, P) -> true ; P = 0 )", [1, 0, 0]),
                           ("aggregate_all(sum(Y), member(Y, [0, 7, X, 900]), P)", [909, 910, 911])):
            text = WRITTEN + f"\n:- mode(p(+, -)).\n:- ptx_id_inputs(p/2, [1]).\np(X, P) :- {body}.\n"
            _rp, got, _ = check(self, [], "p/2", PAIR_FACTS, [[2], [3], [4]], program_text=text)
            self.assertEqual([g["outputs"][0] for g in got], want, body)


def store_case(lists, ops, wires=("at", "v", "w")):
    """A circuit of list_store ops written by hand, inputs ``wires``."""
    names = ["fail", "incomplete", *wires, *[l["length"] for l in lists]]
    return {"name": "hand", "ops": ops,
            "decls": {"tables": [], "lists": lists,
                      "wires": [{"name": n, "grid": [-M, M]} for n in dict.fromkeys(names)]},
            "state0": {"tables": {}, "wires": {n: 0 for n in names}, "status": "ok"}}


class ListStoreTest(unittest.TestCase):
    """The list_store op's own contract (note §10.7, [dot] on #4596)."""

    L = {"name": "l", "length": "n", "elements": ["e1", "e2", "e3"]}
    COUNT = {"op": "affine", "out": "n", "bias": 3, "terms": []}

    def run_store(self, at, v, w, **kw):
        store = {"op": "list_store", "list": "l", "at": "at", "value": "v", "when": "w"}
        prog = C.lower_circuit(store_case([self.L], [store, self.COUNT]), **kw)
        # Length 3 and no other store: a column that was not stored stays NaN.
        vals, st, _viol, _bad = C.simulate_row(prog, inputs={"at": at, "v": v, "w": w},
                                               outputs=["n", "e1", "e2", "e3"], init={}, tables=[])
        self.assertEqual((vals[0], st), (3, R.ROW_OK))
        return [None if x != x else x for x in vals[1:]]

    def test_positions(self):
        for kw in ({}, {"assume_grids": True}, {"paranoid": True}):
            self.assertEqual(self.run_store(0, 7, 1, **kw), [7, None, None])
            self.assertEqual(self.run_store(2, 7, 1, **kw), [None, None, 7])
            for at, w in ((-1, 1), (-M, 1), (3, 1), (M, 1), (0, 0), (2, 0), (-1, 0)):
                self.assertEqual(self.run_store(at, 7, w, **kw), [None] * 3, (at, w, kw))

    def test_fields(self):
        # Note §10.9: an answer of two fields goes to both blocks at one
        # position, under one guard; a wrong number of either is refused.
        L = {"name": "l", "length": "n", "fields": 2, "elements": ["a1", "a2", "b1", "b2"]}
        store = {"op": "list_store", "list": "l", "at": "at", "values": ["v", "w"], "when": 1}
        count = dict(self.COUNT, bias=2)
        prog = C.lower_circuit(store_case([L], [store, count]))
        cols = ["n", "a1", "a2", "b1", "b2"]
        for at, want in ((-1, [None] * 4), (0, [7, None, 9, None]), (1, [None, 7, None, 9]),
                         (2, [None] * 4), (M, [None] * 4)):
            vals, st, _v, _b = C.simulate_row(prog, inputs={"at": at, "v": 7, "w": 9},
                                              outputs=cols, init={}, tables=[])
            self.assertEqual([None if x != x else x for x in vals[1:]], want, at)
        # The zero fill starts at the length in every block.
        prog = C.lower_circuit(store_case([L], [store, dict(count, bias=1)]))
        vals = C.simulate_row(prog, inputs={"at": 0, "v": 7, "w": 9}, outputs=cols, init={}, tables=[])[0]
        self.assertEqual(vals, [1, 7, 0, 9, 0])
        for lists, op in (([dict(L, fields=3)], store), ([dict(L, fields=0)], store),
                          ([L], dict(store, values=["v"])), ([self.L], dict(store, values=["v", "w"]))):
            with self.assertRaises(ValueError):
                C.lower_circuit(store_case(lists, [op, count]))
        with self.assertRaises(ValueError):                    # the blocks side by side too
            C.emit_row_ptx(prog, inputs=[], outputs=["n", "a1", "a2", "at", "b1", "b2"], init={})

    def test_negative_guard_comes_first(self):
        store = {"op": "list_store", "list": "l", "at": "at", "value": "v", "when": "w"}
        prog = C.lower_circuit(store_case([self.L], [store, self.COUNT]))
        (st,) = [i for i in prog.ir if i[0] == "st_list"]
        (ge,) = [i for i in prog.ir if i[:3] == ("setp", "ge", "f32") and i[5] == 0.0]
        self.assertEqual(ge[4], st[2])                         # the position, as f32
        ptx = C.emit_row_ptx(prog, inputs=["at", "v", "w"], outputs=["n", "e1", "e2", "e3"], init={})
        self.assertLess(ptx.index(f"setp.ge.f32 {ge[3]}"), ptx.index("cvt.rzi.u32.f32 %lu"))

    def test_layout(self):
        def emit(lists, outputs, wires=("at", "v", "w")):
            ops = [{"op": "affine", "out": n, "bias": 0, "terms": []}
                   for n in dict.fromkeys(l["length"] for l in lists)]
            prog = C.lower_circuit(store_case(lists, ops, wires))
            for f in (lambda: C.emit_row_ptx(prog, inputs=[], outputs=outputs, init={}),
                      lambda: C.simulate_row(prog, inputs={}, outputs=outputs, init={}, tables=[])):
                f()

        L, two = self.L, {"name": "k", "length": "m", "elements": ["f1", "f2"]}
        emit([L, two], ["n", "e1", "e2", "e3", "v", "m", "f1", "f2"])
        for why, exc, lists, outputs in [
            ("no length", KeyError, [L], ["e1", "e2", "e3"]),
            ("an element missing", KeyError, [L], ["n", "e1", "e2"]),
            ("an element twice", ValueError, [L], ["n", "e1", "e2", "e3", "e1"]),
            ("a wire twice", ValueError, [L], ["n", "e1", "e2", "e3", "v", "v"]),
            ("out of order", ValueError, [L], ["n", "e2", "e1", "e3"]),
            ("a gap", ValueError, [L], ["n", "e1", "v", "e2", "e3"]),
            ("forged overlap", ValueError, [L, dict(two, elements=["e3", "f2"])],
             ["n", "m", "e1", "e2", "e3", "f2"]),
            ("the same element in one list", ValueError, [dict(L, elements=["e1", "e1"])],
             ["n", "e1"]),
            ("one name for two lists", ValueError, [L, dict(two, name="l")],
             ["n", "e1", "e2", "e3", "m", "f1", "f2"]),
            ("one length for two lists", ValueError, [L, dict(two, length="n")],
             ["n", "e1", "e2", "e3", "f1", "f2"]),
            ("another list's length as element", ValueError, [L, dict(two, elements=["f1", "n"])],
             ["m", "f1", "n", "e1", "e2", "e3"]),
            ("an element that is a wire", ValueError, [dict(L, elements=["e1", "v"])],
             ["n", "e1", "v"]),
        ]:
            with self.assertRaises(exc, msg=why):
                emit(lists, outputs)


def swi_direct(program_text, facts, *goals):
    """Each goal in plain SWI on the program's clauses and the facts (the
    ptx_ and mode directives dropped): its output O, or "fail"."""
    keep = [line for line in program_text.splitlines() if not line.startswith(":-")]
    with tempfile.TemporaryDirectory() as d:
        src = Path(d) / "p.pl"
        src.write_text("\n".join(keep) + "\n" + facts.replace(". ", ".\n") + "\n")
        calls = ", ".join(f"\\+ \\+ ( {g} -> print(O) ; write(fail) ), nl" for g in goals)
        done = subprocess.run(["swipl", "-q", "-g", f"consult('{src}'), {calls}", "-t", "halt"],
                              capture_output=True, text=True, check=True)
    return done.stdout.split()


def generic_td_text(max_depth):
    """Declarations that lower the addendum's tree_distance/3 from its
    clauses: the tree check, parent/2's second column as IDs, the bound."""
    return f"""
:- mode(tree_distance(+, +, -)).
:- ptx_id_inputs(tree_distance/3, [1, 2]).
:- ptx_table(root/1, [key([1])]).
:- ptx_table(parent/2, [key([1]), ids([2])]).
:- ptx_disjoint(root/1, parent/2).
:- ptx_tree(root/1, parent/2).
:- ptx_bound(anc/2, max_depth({max_depth})).
"""


def named_cpu(parents, max_depth, rows, lowering):
    """tree_distance/3 through a named method's kernel on the simulator,
    as the definition's terms (dist(D) or bad(P))."""
    from wam_circuit_py.ptx_codegen import simulate_row
    from wam_circuit_py.ptx_tree_distance import build_kernel_source

    src = build_kernel_source(parents, max_depth=max_depth, lowering=lowering)
    out = []
    for a, b in rows:
        vals, st, _vi, _bd = simulate_row(src["prog"], inputs={"a": float(a), "b": float(b)},
                                          outputs=("dist", "bad"), init=src["init"],
                                          tables=src["host_tables"])
        out.append(f"bad({int(vals[1])})" if int(vals[1]) else f"dist({int(vals[0])})")
    return out


@unittest.skipUnless(HAVE_SWIPL, "needs swipl")
class GenericTreeDistanceTest(unittest.TestCase):
    """Slice 4 (note §5): tree_distance/3 compiled from the addendum's
    clauses, as a parity check on the named methods (not a production
    method). Against SWI, the definition's tree_distance_row/3 and the
    builder and ancestry kernels on the simulator."""

    def against_all(self, parents, rows, max_depth, named=True):
        facts = tree_facts(parents)
        _rp, got, _want = check(self, [DEFINITION], "tree_distance/3", facts, rows,
                                program_text=generic_td_text(max_depth))
        valid, defn = definition_rows(facts, rows)
        self.assertTrue(valid)
        d = depths(parents)
        n = len(parents)
        for r, g, w in zip(rows, got, defn):
            if all(1 <= x <= n for x in r) and any(d[x - 1] > max_depth for x in r):
                self.assertEqual(g["status"], "incomplete", (r, g, w))
            else:
                self.assertEqual(as_definition(g), w, r)
        if named and max(d) <= max_depth:
            mine = [as_definition(g) for g in got]
            for lowering in ("builder", "ancestry"):
                self.assertEqual(named_cpu(parents, max_depth, rows, lowering), mine, lowering)
        return got

    def test_decl_tree(self):
        ids = list(range(-1, 10))
        got = self.against_all(DECL_TREE, [[a, b] for a in ids for b in ids], 3)
        self.assertEqual({as_definition(g) for g in got} - {"bad(1)", "bad(2)"},
                         {f"dist({k})" for k in range(6)})

    def test_bound_cuts_deep_rows(self):
        ids = list(range(0, 9))
        got = self.against_all(DECL_TREE, [[a, b] for a in ids for b in ids], 2)
        self.assertIn("incomplete", {g["status"] for g in got})

    def test_random_tree(self):
        parents = random_tree(60, 7)
        rng = random.Random(5)
        rows = [[rng.randint(-1, 62), rng.randint(-1, 62)] for _ in range(80)]
        self.against_all(parents, rows, max(depths(parents)))

    def test_depth_16_leaves(self):
        parents, left, right = two_leaves(16)
        rows = [[left, right], [right, left], [left, left], [1, right], [left, 2],
                [left, len(parents) + 1]]
        got = self.against_all(parents, rows, 16)
        self.assertEqual([as_definition(g) for g in got],
                         ["dist(32)", "dist(32)", "dist(0)", "dist(16)", "dist(15)", "bad(2)"])

    def test_near_without_its_named_method(self):
        # near/4 inlines tree_distance/3 from its clauses when it has no
        # named method: the same rows as with the prior launch.
        text = (NEAR.read_text().replace(":- ptx_named(tree_distance/3).", "")
                .replace(":- ptx_table(parent/2, [key([1])]).",
                         ":- ptx_table(parent/2, [key([1]), ids([2])]).")
                .replace("max_depth(64)", "max_depth(3)"))
        ids = list(range(-1, 9))
        rows = [[a, b, k] for a in ids for b in ids for k in (0, 2, 4)]
        _rp, got, _ = check(self, [DEFINITION], "near/4", tree_facts(DECL_TREE), rows,
                            program_text=text, options={"ids": 7})
        export = R.lower([DEFINITION, NEAR], "near/4", tree_facts(DECL_TREE))
        named = R.RowPredicate(export).run_cpu(rows)
        diffs = [(r, g, w) for r, g, w in zip(rows, got, named) if not R.same_result(g, w)]
        self.assertEqual(diffs, [])

    def test_kernel_size(self):
        # §5: the generic shared/3 compares every pair of ancestor slots.
        sizes = {}
        for k in (4, 8):
            export = R.lower([DEFINITION], "tree_distance/3", tree_facts(DECL_TREE),
                             program_text=generic_td_text(k))
            sizes[k] = len(export["case"]["ops"])
        self.assertGreater(sizes[8], 2.5 * sizes[4])    # about quadratic in the bound

try:
    import torch

    HAVE_TORCH = True
except ImportError:
    HAVE_TORCH = False


# Looped passes (note §8): the recursion as passes of L levels with a
# carried state. Tests the walk's sites against a pass model, against SWI
# and against slice 3's single pass, and the recursions §8.2 refuses.

def ancestors(parents, x):
    out = [x]
    while parents[x - 1]:
        x = parents[x - 1]
        out.append(x)
    return out


WEIGHTED = """
:- mode(weighted_walk(+, +, +, -)).
:- ptx_id_inputs(weighted_walk/4, [1, 2]).
weighted_walk(A, B, W, D) :- walk_distance(A, B, D0), D is D0 * W.
"""


def walk_passes(parents, a, b, k, levels):
    """The pass model of note §8.5 for walk_distance(a, b, _): the sites
    run in sequence, a site that needs m levels takes ceil(m / L) passes
    from the pass it starts in, and a site that passes the bound stops in
    the pass where it calls level K + 1. Returns (passes, past_bound)."""
    d = depths(parents)
    da, db = d[a - 1], d[b - 1]
    anc_b = set(ancestors(parents, b))
    lca = next(x for x in ancestors(parents, a) if x in anc_b)
    needs = [da + 1, db + 1, max(da, db) - d[lca - 1] + 1]
    p = 1
    for m in needs:
        if m - 1 > k:                      # a call at level K + 1
            return p + -(-(k + 1) // levels) - 1, True
        p += -(-m // levels) - 1
    return p, False


LOOP_PROGRAMS = """
:- ptx_table(root/1, [key([1])]).
:- ptx_table(parent/2, [key([1]), ids([2])]).
:- ptx_disjoint(root/1, parent/2).
:- ptx_tree(root/1, parent/2).

:- mode(guarded(+, -)).
:- ptx_id_inputs(guarded/2, [1]).
:- ptx_bound(gd/2, max_depth(4)).
guarded(X, D) :- gd(X, D).
gd(X, D) :- ( root(X) -> D = 0 ; parent(X, P), gd(P, D0), D0 >= 0, D is D0 + 1 ).

:- mode(doubled(+, -)).
:- ptx_id_inputs(doubled/2, [1]).
:- ptx_bound(dd/2, max_depth(4)).
doubled(X, D) :- dd(X, D).
dd(X, D) :- ( root(X) -> D = 1 ; parent(X, P), dd(P, D0), D is D0 * 2 ).

:- mode(in_condition(+, -)).
:- ptx_id_inputs(in_condition/2, [1]).
:- ptx_bound(ic/2, max_depth(4)).
in_condition(X, T) :- ic(X, T).
ic(X, T) :- ( root(X) -> T = 1 ; parent(X, P), ( ic(P, T0) -> T = T0 ; T = 0 ) ).

:- mode(big_step(+, -)).
:- ptx_id_inputs(big_step/2, [1]).
:- ptx_bound(bs/2, max_depth(64)).
big_step(X, D) :- bs(X, D).
bs(X, D) :- ( root(X) -> D = 0 ; parent(X, P), bs(P, D0), D is D0 + 300000 ).

:- mode(id_sum(+, -)).
:- ptx_id_inputs(id_sum/2, [1]).
:- ptx_bound(is_/2, max_depth(4)).
id_sum(X, D) :- is_(X, D).
is_(X, D) :- ( root(X) -> D = 0 ; parent(X, P), is_(P, D0), D is D0 + X ).

:- mode(steps(+, -)).
:- ptx_id_inputs(steps/2, [1]).
:- ptx_bound(st/2, max_depth(4)).
steps(X, D) :- st(X, D).
st(X, D) :- ( root(X) -> D = 0 ; parent(X, P), st(P, D0), D is D0 + 1 - 2 + 3 ).

:- mode(swapped(+, -, -)).
:- ptx_id_inputs(swapped/3, [1]).
:- ptx_bound(sw/3, max_depth(4)).
swapped(X, A, B) :- sw(X, A, B).
sw(X, A, B) :- ( root(X) -> A = 1, B = 2 ; parent(X, P), sw(P, Y, Z), A = Z, B = Y ).

:- mode(two_sums(+, -, -)).
:- ptx_id_inputs(two_sums/3, [1]).
:- ptx_bound(ts/3, max_depth(4)).
two_sums(X, A, B) :- ts(X, A, B).
ts(X, A, B) :- ( root(X) -> A = 1, B = 2 ; parent(X, P), ts(P, Y, Z), A is Y + 1, B = Z ).

:- mode(aliased(+, -)).
:- ptx_id_inputs(aliased/2, [1]).
aliased(X, A) :- ts(X, A, A).

:- mode(pre_bound(+, -)).
:- ptx_id_inputs(pre_bound/2, [1]).
:- ptx_bound(pb/2, max_depth(4)).
pre_bound(X, D) :- pb(X, D).
pb(X, D) :- ( root(X) -> D = 1 ; parent(X, P), D = 2, pb(P, Y), D is Y + 1 ).
"""


@unittest.skipUnless(HAVE_SWIPL, "needs swipl")
class LoopTest(unittest.TestCase):
    """Note §8: the walk run as looped passes, checked against a pass
    model, SWI and slice 3's single pass; [dot]'s fixtures."""

    def lower(self, parents, k, passes=2, extra=None):
        opts = {"passes": passes}
        opts.update(extra or {})
        return R.lower([], "walk_distance/3", tree_facts(parents),
                       program_text=walk_text(k), options=opts)

    def compare(self, parents, k, rows, passes, budgets):
        """Each budget: rows the model says finish equal SWI; the others are
        incomplete and resumable; a row past the bound is incomplete and not
        resumable once it is decided."""
        facts = tree_facts(parents)
        rp = R.RowPredicate(self.lower(parents, k, passes))
        levels = rp.loop["sites"][0]["levels_per_pass"]
        want = R.oracle([], "walk_distance/3", facts, rows, program_text=walk_text(k))
        n = len(parents)
        for budget in budgets:
            got = rp.run_cpu(rows, passes=budget)
            for r, g, w in zip(rows, got, want):
                if all(1 <= x <= n for x in r):
                    need, past = walk_passes(parents, r[0], r[1], k, levels)
                else:
                    need, past = 1, False          # decided by the input check
                if need > budget:
                    self.assertEqual((g["status"], g["resumable"]), ("incomplete", True),
                                     (budget, r, g))
                else:
                    self.assertTrue(R.same_result(g, w), (budget, r, g, w))
                    self.assertFalse(g.get("resumable", False), (budget, r, g))
                    self.assertEqual(g["status"] == "incomplete", past, (budget, r, g))
                    if g.get("passes") is not None and not past:
                        self.assertEqual(g["passes"], need, (budget, r, g))
        return rp

    def test_sites_and_kernel_size(self):
        export = self.lower(DECL_TREE, 64)
        sites = export["loop"]["sites"]
        self.assertEqual([s["predicate"] for s in sites], ["depth_of/2", "depth_of/2", "walk/5"])
        self.assertTrue(all(s["resumed"] and s["levels_per_pass"] == 33 for s in sites))
        self.assertEqual(len(export["state_inputs"]), 18)
        single = R.lower([], "walk_distance/3", tree_facts(DECL_TREE), program_text=walk_text(64))
        self.assertLess(len(export["case"]["ops"]), 0.65 * len(single["case"]["ops"]))
        by_levels = R.lower([], "walk_distance/3", tree_facts(DECL_TREE),
                            program_text=walk_text(64), options={"levels_per_pass": 10})
        self.assertEqual(by_levels["loop"]["sites"][0]["levels_per_pass"], 10)
        self.assertEqual(R.RowPredicate(by_levels).passes, 2)

    def test_levels_per_pass(self):
        # ceil((K + 1) / P): one recursion finishes inside the fixed passes.
        for k, p, want in ((64, 2, 33), (64, 3, 22), (6, 2, 4), (0, 2, 1), (7, 1, 8)):
            export = self.lower(DECL_TREE, k, p)
            self.assertEqual(export["loop"]["sites"][0]["levels_per_pass"], want)

    def test_small_bound_against_model_and_swi(self):
        parents = random_tree(40, 3)
        self.assertGreater(max(depths(parents)), 6)     # rows past the bound too
        rows = [[a, b] for a in range(0, 42, 2) for b in range(1, 41, 3)]
        self.compare(parents, 6, rows, 2, [1, 2, 3, 4, 8])

    def test_finished_rows_keep_results(self):
        # [dot]: a row decided in one pass (ok included) keeps that result.
        parents = random_tree(40, 5)
        rows = [[a, b] for a in range(1, 41, 3) for b in range(1, 41, 4)]
        rp = R.RowPredicate(self.lower(parents, 6))
        runs = [rp.run_cpu(rows, passes=p) for p in range(1, 7)]
        for i in range(len(rows)):
            decided = [r[i] for r in runs if not r[i].get("resumable")]
            first = decided[0]
            for d in decided:
                self.assertEqual({k: v for k, v in d.items() if k != "passes"},
                                 {k: v for k, v in first.items() if k != "passes"})

    def test_short_budget_before_the_bound(self):
        # [dot]: a too-deep row can stop resumable before it reaches K; with
        # more passes it is incomplete and not resumable, as in SWI.
        parents = [0] + list(range(1, 12))             # a chain, depth 11
        rp = R.RowPredicate(self.lower(parents, 8))    # L = 5
        row = [[12, 1]]
        self.assertEqual(R.oracle([], "walk_distance/3", tree_facts(parents), row,
                                  program_text=walk_text(8))[0]["status"], "incomplete")
        one = rp.run_cpu(row, passes=1)[0]
        self.assertEqual((one["status"], one["resumable"]), ("incomplete", True))
        two = rp.run_cpu(row, passes=2)[0]
        self.assertEqual((two["status"], two["resumable"]), ("incomplete", False))

    def test_bound_at_the_pass_boundary(self):
        # A call at level K + 1 that is also the pass boundary: the bound
        # wins. K = 3, P = 2: L = 2, and level 4 is a boundary.
        parents = [0, 1, 2, 3, 4]                       # depth 4 at node 5
        rp = R.RowPredicate(self.lower(parents, 3))
        got = rp.run_cpu([[5, 5], [4, 4]], passes=6)
        self.assertEqual((got[0]["status"], got[0]["resumable"]), ("incomplete", False))
        self.assertEqual(got[1]["outputs"], [0])

    def test_depth_64_fixture(self):
        # [dot]: two depth-64 leaves under the root take four passes.
        parents, left, right = two_leaves(64)
        rp = R.RowPredicate(self.lower(parents, 64))
        rows = [[left, right], [left, left], [left, 1], [right, 2]]
        for p in (1, 2, 3):                 # [dot]: the bit after each pass
            got = rp.run_cpu(rows[:1], passes=p)[0]
            self.assertEqual((got["status"], got["resumable"]), ("incomplete", True), p)
        four = rp.run_cpu(rows, passes=4)
        self.assertEqual([g["outputs"] for g in four], [[128], [0], [64], [65]])
        self.assertEqual([g["passes"] for g in four],
                         [walk_passes(parents, a, b, 64, 33)[0] for a, b in rows])
        self.assertEqual(four[0]["passes"], 4)

    def test_random_tree_depth_64(self):
        parents = random_tree(255, 7)
        rng = random.Random(11)
        rows = [[rng.randint(1, 255), rng.randint(1, 255)] for _ in range(40)]
        rows += [[0, 3], [256, 2]]
        self.compare(parents, 64, rows, 2, [2, 6])

    def test_resumed_only_when_safe(self):
        # §8.2: these keep slice 3's full unrolling, and still match SWI.
        facts = tree_facts([0, 1, 2, 3, 4, 5, 6, 7])
        rows = [[x] for x in range(0, 10)]
        for pred, reason in (("guarded/2", "after_call"),
                             ("doubled/2", "not_additive_after_call"),
                             ("in_condition/2", "recursive_call_in_condition"),
                             ("big_step/2", "total_not_bounded"),
                             ("id_sum/2", "addend_not_constant"),
                             ("swapped/3", "output_from_another_slot"),
                             ("pre_bound/2", "destination_not_fresh")):
            export = R.lower([], pred, facts, program_text=LOOP_PROGRAMS, options={"passes": 2})
            site = export["loop"]["sites"][0]
            self.assertFalse(site["resumed"], pred)
            self.assertIn(reason, site["reason"], pred)
            got = R.RowPredicate(export).run_cpu(rows)
            want = R.oracle([], pred, facts, rows, program_text=LOOP_PROGRAMS)
            self.assertEqual([R.same_result(g, w) for g, w in zip(got, want)], [True] * len(rows), pred)
        # Mixed signs whose total is bounded, and two outputs each from its
        # own slot, are resumed (L = 1 here, so every level is a pass).
        for pred in ("steps/2", "two_sums/3"):
            export = R.lower([], pred, facts, program_text=LOOP_PROGRAMS,
                             options={"levels_per_pass": 1})
            self.assertTrue(export["loop"]["sites"][0]["resumed"], pred)
            got = R.RowPredicate(export).run_cpu(rows, passes=8)
            want = R.oracle([], pred, facts, rows, program_text=LOOP_PROGRAMS)
            self.assertEqual([R.same_result(g, w) for g, w in zip(got, want)],
                             [True] * len(rows), pred)
        # [dot] on 08ad5fa: one variable as two outputs is refused, looped
        # or not (SWI fails at the root, where ts/3 gives 1 and 2).
        for opts in ({"levels_per_pass": 1}, None):
            with self.assertRaises(R.Refused) as cm:
                R.lower([], "aliased/2", facts, program_text=LOOP_PROGRAMS, options=opts)
            self.assertIn("repeated_output", str(cm.exception))
        self.assertEqual(R.oracle([], "aliased/2", facts, [[1]],
                                  program_text=LOOP_PROGRAMS)[0]["status"], "fail")
        # [dot]'s bound destination, with L = 1: unrolled, so one step above
        # the root succeeds with 2, as in SWI.
        export = R.lower([], "pre_bound/2", facts, program_text=LOOP_PROGRAMS,
                         options={"levels_per_pass": 1})
        self.assertFalse(export["loop"]["sites"][0]["resumed"])
        got = R.RowPredicate(export).run_cpu([[1], [2], [3]], passes=8)
        self.assertEqual([(g["status"], g["outputs"]) for g in got],
                         [("ok", [1]), ("ok", [2]), ("fail", [0])])
        # [dot]'s swap, with L = 1: unrolled, so (2, 1) at odd depths as in SWI.
        export = R.lower([], "swapped/3", facts, program_text=LOOP_PROGRAMS,
                         options={"levels_per_pass": 1})
        got = R.RowPredicate(export).run_cpu([[2], [3]], passes=8)
        self.assertEqual([g["outputs"] for g in got], [[2, 1], [1, 2]])

    def test_without_the_option_nothing_changes(self):
        export = R.lower([], "walk_distance/3", tree_facts(DECL_TREE), program_text=walk_text(64))
        self.assertNotIn("loop", export)
        self.assertNotIn("state_inputs", export)


# Aggregates inside a looped site (note §10.5).
LOOP_AGG = LOOP_PROGRAMS + r"""
:- ptx_table(likes/2, [max_answers(3)]).

% A guard on a count before the recursive call: resumed.
:- mode(liked_walk(+, -)).
:- ptx_id_inputs(liked_walk/2, [1]).
:- ptx_bound(lw/2, max_depth(6)).
liked_walk(X, D) :- lw(X, D).
lw(X, D) :- ( root(X) -> D = 0
            ; parent(X, P), aggregate_all(count, likes(X, _), C), C >= 1,
              lw(P, D0), D is D0 + 1 ).

% The recursion inside the aggregate: kept unrolled.
:- mode(around(+, -)).
:- ptx_id_inputs(around/2, [1]).
:- ptx_bound(ar/2, max_depth(6)).
around(X, D) :- ar(X, D).
ar(X, D) :- ( root(X) -> D = 0 ; parent(X, P), aggregate_all(count, ar(P, _), D) ).

% Another bounded recursion inside the aggregate: kept unrolled.
:- mode(nested(+, -)).
:- ptx_id_inputs(nested/2, [1]).
:- ptx_bound(ne/2, max_depth(6)).
:- ptx_bound(up2/2, max_depth(6)).
nested(X, D) :- ne(X, D).
ne(X, D) :- ( root(X) -> D = 0
            ; parent(X, P), aggregate_all(count, up2(X, _), C), C >= 1,
              ne(P, D0), D is D0 + 1 ).
up2(X, X).
up2(X, A) :- parent(X, P), up2(P, A).

% A count as the addend: its range 0..3 (likes/2's max_answers) bounds
% the total (rule 3, §10.5), so it resumes.
:- mode(count_addend(+, -)).
:- ptx_id_inputs(count_addend/2, [1]).
:- ptx_bound(ca/2, max_depth(6)).
count_addend(X, D) :- ca(X, D).
ca(X, D) :- ( root(X) -> D = 0
            ; parent(X, P), aggregate_all(count, likes(X, _), C), ca(P, D0), D is D0 + C ).
"""

LOOP_AGG_FACTS = (tree_facts(list(range(10))) + " likes(2, 1). likes(3, 1). likes(3, 2). "
                  "likes(4, 4). likes(5, 1). likes(6, 2). likes(7, 3). likes(8, 1). "
                  "likes(8, 2). likes(8, 3). likes(10, 1).")


# Note §10.5 with [dot]'s pins on the plan: a count as the addend after the
# recursive call. fans/2 holds at most three facts per node (the cap) on
# the chain 1 <- 2 <- ... <- 10 and leaves 11 and 12 under the root: node 2
# counts 3 at depth 1, node 4 counts 0, and with max_depth(6) nodes past 7
# are past the bound.
COUNT_ADDEND = LOOP_PROGRAMS + r"""
:- ptx_table(fans/2, [max_answers(3)]).

% Resumed: (6 + 1) * 3 + 0 = 21.
:- mode(fan_addend(+, -)).
:- ptx_id_inputs(fan_addend/2, [1]).
:- ptx_bound(fa/2, max_depth(6)).
fan_addend(X, D) :- fa(X, D).
fa(X, D) :- ( root(X) -> D = 0
            ; parent(X, P), aggregate_all(count, fans(X, _), C), fa(P, D0), D is D0 + C ).

% Each occurrence counts: C + C is 2 * 3.
:- mode(fan_twice(+, -)).
:- ptx_id_inputs(fan_twice/2, [1]).
:- ptx_bound(ft/2, max_depth(6)).
fan_twice(X, D) :- ft(X, D).
ft(X, D) :- ( root(X) -> D = 0
            ; parent(X, P), aggregate_all(count, fans(X, _), C), ft(P, D0), D is D0 + C + C ).

% The static boundary: 16777195 + 21 = 2^24 resumes, one more does not.
:- mode(fan_fit(+, -)).
:- ptx_id_inputs(fan_fit/2, [1]).
:- ptx_bound(ff/2, max_depth(6)).
fan_fit(X, D) :- ff(X, D).
ff(X, D) :- ( root(X) -> D = 16777195
            ; parent(X, P), aggregate_all(count, fans(X, _), C), ff(P, D0), D is D0 + C ).

:- mode(fan_over(+, -)).
:- ptx_id_inputs(fan_over/2, [1]).
:- ptx_bound(fo/2, max_depth(6)).
fan_over(X, D) :- fo(X, D).
fo(X, D) :- ( root(X) -> D = 16777196
            ; parent(X, P), aggregate_all(count, fans(X, _), C), fo(P, D0), D is D0 + C ).

% 16777175 + 7 * 6 = 2^24 + 1: past the bound only because C + C is 2N.
:- mode(fan_twice_over(+, -)).
:- ptx_id_inputs(fan_twice_over/2, [1]).
:- ptx_bound(fto/2, max_depth(6)).
fan_twice_over(X, D) :- fto(X, D).
fto(X, D) :- ( root(X) -> D = 16777175
             ; parent(X, P), aggregate_all(count, fans(X, _), C), fto(P, D0), D is D0 + C + C ).

% An actual overflow ([dot]): 16777214 + 3 at node 2 is check_failed on
% every path through it; leaf 11 (count 3) fails its guard, and a path
% past the bound is incomplete, before any sum is evaluated.
:- mode(fan_overflow(+, -)).
:- ptx_id_inputs(fan_overflow/2, [1]).
:- ptx_bound(fv/2, max_depth(6)).
fan_overflow(X, D) :- fv(X, D).
fv(X, D) :- ( root(X) -> D = 16777214
            ; parent(X, P), X =\= 11, aggregate_all(count, fans(X, _), C), fv(P, D0), D is D0 + C ).

% A count in the condition of the then-branch holding the call: resumed.
:- mode(fan_then(+, -)).
:- ptx_id_inputs(fan_then/2, [1]).
:- ptx_bound(fh/2, max_depth(6)).
fan_then(X, D) :- fh(X, D).
fh(X, D) :- ( root(X) -> D = 0
            ; parent(X, P),
              ( aggregate_all(count, fans(X, _), C), C >= 0 -> fh(P, D0), D is D0 + C ; D = 0 ) ).

% The count's condition fails and the else-branch binds C to a constant
% past the bound ([dot]): the else-branch must not borrow the count's range.
:- mode(fan_cond_fail(+, -)).
:- ptx_id_inputs(fan_cond_fail/2, [1]).
:- ptx_bound(fc/2, max_depth(6)).
fan_cond_fail(X, D) :- fc(X, D).
fc(X, D) :- ( root(X) -> D = 0
            ; parent(X, P),
              ( aggregate_all(count, fans(X, _), C), C > 5 -> D = 0
              ; C = 5000000, fc(P, D0), D is D0 + C ) ).

% A sum(1) addend (resumed since §5A), and a count whose result is bound
% before it (no range proof).
:- mode(fan_sum(+, -)).
:- ptx_id_inputs(fan_sum/2, [1]).
:- ptx_bound(fs/2, max_depth(6)).
fan_sum(X, D) :- fs(X, D).
fs(X, D) :- ( root(X) -> D = 0
            ; parent(X, P), aggregate_all(sum(1), fans(X, _), S), fs(P, D0), D is D0 + S ).

:- mode(fan_bound(+, -)).
:- ptx_id_inputs(fan_bound/2, [1]).
:- ptx_bound(fb/2, max_depth(6)).
fan_bound(X, D) :- fb(X, D).
fb(X, D) :- ( root(X) -> D = 0
            ; parent(X, P), C = 2, aggregate_all(count, fans(X, _), C), fb(P, D0), D is D0 + C ).

% Two counts with their own caps, after an unrelated one ([dot]): solo/2
% holds one fact per node, so the caps are [1, 3]; the label walk and
% the marking find each occurrence, not a repeated variable.
:- ptx_table(solo/2, [max_answers(1)]).
:- mode(fan_mixed(+, -)).
:- ptx_id_inputs(fan_mixed/2, [1]).
:- ptx_bound(fm/2, max_depth(6)).
fan_mixed(X, D) :- fm(X, D).
fm(X, D) :- ( root(X) -> D = 0
            ; parent(X, P), aggregate_all(count, fans(X, _), U), U >= 0,
              aggregate_all(count, solo(X, _), C1), aggregate_all(count, fans(X, _), C2),
              fm(P, D0), D is D0 + C1 + C2 ).

% An error inside the counted goal ([dot]): W * 9000000 passes 2^24 for
% W >= 2, so node 2 (and every path through it), node 10 (whose walk
% would pass the bound) and leaf 12 (whose guard after the count would
% fail) are check_failed: the aggregate's error comes first.
:- mode(fan_error(+, -)).
:- ptx_id_inputs(fan_error/2, [1]).
:- ptx_bound(fe/2, max_depth(6)).
fan_error(X, D) :- fe(X, D).
fe(X, D) :- ( root(X) -> D = 0
            ; parent(X, P), aggregate_all(count, ( fans(X, W), V is W * 9000000, V > 0 ), C),
              X =\= 12, fe(P, D0), D is D0 + C ).
"""

COUNT_ADDEND_FACTS = (tree_facts(list(range(10)) + [1, 1]) + " fans(2, 1). fans(2, 2). fans(2, 3). "
                      "fans(3, 1). fans(5, 1). fans(5, 2). fans(6, 1). fans(6, 2). "
                      "fans(6, 3). fans(7, 1). fans(8, 1). fans(10, 3). fans(11, 1). fans(11, 2). "
                      "fans(11, 3). fans(12, 2). solo(2, 1). solo(4, 1). solo(6, 2).")


def _sum_site(name, pred, body, base="0", table=None):
    """One sum/max/min addend fixture over the COUNT_ADDEND tree: a walk to
    the root whose recursive clause runs `body` (with X, P, D0, D)."""
    return f"""
:- mode({name}(+, -)).
:- ptx_id_inputs({name}/2, [1]).
:- ptx_bound({pred}/2, max_depth(6)).
{name}(X, D) :- {pred}(X, D).
{pred}(X, D) :- ( root(X) -> D = {base} ; parent(X, P), {body.replace("REC", pred)} ).
"""


# Note §10.5, findall design-space note §5A: sum, max and min results as
# the addend after the recursive call ([dot] on the plan).
SUM_ADDEND = COUNT_ADDEND + r"""
:- ptx_table(wts/2, [max_answers(2)]).
:- ptx_table(neg/2, [max_answers(2)]).
:- ptx_table(cancel/2, [max_answers(2)]).
:- ptx_table(score/2, [max_answers(2)]).
:- ptx_table(big/2, [max_answers(3)]).
""" + "".join([
    # Resumed: sum(W) over fans/2 (values 1..3, 3 slots): 0..9 a level.
    _sum_site("fan_wsum", "ws", "aggregate_all(sum(W), fans(X, W), S), REC(P, D0), D is D0 + S"),
    # Signed: wts/2 holds -5..4, 2 slots, so a level adds -10..8.
    _sum_site("fan_ssum", "ss", "aggregate_all(sum(W), wts(X, W), S), REC(P, D0), D is D0 + S"),
    _sum_site("fan_ssub", "sb", "aggregate_all(sum(W), wts(X, W), S), REC(P, D0), D is D0 - S"),
    # Negative-only sums from 2^24: resumed (the abs bound refused it).
    _sum_site("fan_nsum_top", "nt", "aggregate_all(sum(W), neg(X, W), S), REC(P, D0), D is D0 + S",
              base="16777216"),
    _sum_site("fan_sub_count", "sc", "aggregate_all(count, fans(X, _), C), REC(P, D0), D is D0 - C",
              base="16777216"),
    # Upper boundary: 16777153 + 7 * 9 = 2^24 resumes, one more does not.
    _sum_site("fan_wsum_fit", "wf", "aggregate_all(sum(W), fans(X, W), S), REC(P, D0), D is D0 + S",
              base="16777153"),
    _sum_site("fan_wsum_over", "wo", "aggregate_all(sum(W), fans(X, W), S), REC(P, D0), D is D0 + S",
              base="16777154"),
    # Lower boundary: -16777174 + 7 * -6 = -2^24 resumes, one less does not.
    _sum_site("fan_nsum_fit", "nf", "aggregate_all(sum(W), neg(X, W), S), REC(P, D0), D is D0 + S",
              base="-16777174"),
    _sum_site("fan_nsum_over", "no", "aggregate_all(sum(W), neg(X, W), S), REC(P, D0), D is D0 + S",
              base="-16777175"),
    # max and min: score/2 on every node of the walk but 11 (no proof: fails).
    _sum_site("fan_max", "mx", "aggregate_all(max(V), score(X, V), M), REC(P, D0), D is D0 + M"),
    _sum_site("fan_min", "mn", "aggregate_all(min(V), score(X, V), M), REC(P, D0), D is D0 - M"),
    # Cancellation inside the aggregate: 5 and -5 under one key.
    _sum_site("fan_cancel", "cn", "aggregate_all(sum(W), cancel(X, W), S), REC(P, D0), D is D0 + S"),
    # [dot]: net 0 per level, but an intermediate leaves 2^24: not resumed.
    _sum_site("fan_cc_top", "ct", "aggregate_all(count, fans(X, _), C), REC(P, D0), D is D0 + C - C",
              base="16777216"),
    _sum_site("fan_cc_bottom", "cb", "aggregate_all(count, fans(X, _), C), REC(P, D0), D is D0 - C + C",
              base="-16777216"),
    _sum_site("fan_two_step", "tw",
              "aggregate_all(count, fans(X, _), C), REC(P, D0), D1 is D0 + C, D is D1 - C",
              base="16777216"),
    # No range proof.
    _sum_site("fan_sum_expr", "se",
              "aggregate_all(sum(V), ( fans(X, W), V is W * 2 ), S), REC(P, D0), D is D0 + S"),
    _sum_site("fan_sum_tpl", "tp",
              "aggregate_all(sum(X), fans(X, _), S), REC(P, D0), D is D0 + S"),
    _sum_site("fan_sum_cond", "sd",
              "( aggregate_all(sum(W), fans(X, W), S), S > 5 -> D = 0 "
              "; S = 5000000, REC(P, D0), D is D0 + S )"),
    # [dot]: an actual overflow of a sum addend (unrolled: 2^24 - 2 + 7 * 9
    # is past the bound): node 2's sum 6 is check_failed when the call
    # returns; leaf 11 fails its guard, a walk past the bound is incomplete.
    _sum_site("fan_sum_overflow", "sv",
              "X =\\= 11, aggregate_all(sum(W), fans(X, W), S), REC(P, D0), D is D0 + S",
              base="16777214"),
    # [dot]: the aggregate's running sum passes 2^24 before -20 brings it
    # back (16777210 + 10 - 20): check_failed, not 16777200.
    _sum_site("fan_sum_back", "sk", "aggregate_all(sum(W), big(X, W), S), REC(P, D0), D is D0 + S"),
    # An error inside the summed goal: W * 9000000 passes 2^24 for W >= 2.
    _sum_site("fan_sum_error", "sr",
              "aggregate_all(sum(W), ( fans(X, W), V is W * 9000000, V > 0 ), S), X =\\= 12, "
              "REC(P, D0), D is D0 + S"),
])

SUM_ADDEND_FACTS = (COUNT_ADDEND_FACTS
                    + " wts(2, -5). wts(2, 4). wts(3, -1). wts(5, 3). wts(6, -5). wts(6, -4)."
                    " wts(11, 4). wts(11, -5)."
                    " neg(2, -3). neg(3, -1). neg(6, -2). neg(6, -3)."
                    " cancel(2, 5). cancel(2, -5). cancel(3, 5). cancel(6, -5). cancel(6, 5)."
                    " score(2, 7). score(2, -3). score(3, -2). score(4, 5). score(5, -6)."
                    " score(5, 1). score(6, 0). score(7, 9). score(8, -1). score(9, 2)."
                    " score(10, 3). score(12, 4). score(12, -4)."
                    " big(2, 16777210). big(2, 10). big(2, -20). big(3, 4).")


@unittest.skipUnless(HAVE_SWIPL, "needs swipl")
class LoopAggregateTest(unittest.TestCase):
    """Note §10.5: an aggregate inside a looped site, against SWI."""

    ROWS = [[x] for x in range(0, 12)]

    def run_pred(self, pred, opts):
        export = R.lower([], pred, LOOP_AGG_FACTS, program_text=LOOP_AGG, options=opts)
        got = R.RowPredicate(export).run_cpu(self.ROWS, passes=10)
        want = R.oracle([], pred, LOOP_AGG_FACTS, self.ROWS, program_text=LOOP_AGG)
        diffs = [(r, g, w) for r, g, w in zip(self.ROWS, got, want) if not R.same_result(g, w)]
        self.assertEqual(diffs, [], (pred, opts))
        return export, got, want

    def test_guard_resumed(self):
        for opts in ({"levels_per_pass": 1}, {"levels_per_pass": 2}, {"passes": 2}):
            export, got, want = self.run_pred("liked_walk/2", opts)
            self.assertTrue(export["loop"]["sites"][0]["resumed"], opts)
        self.assertEqual([w["status"] for w in want[1:11]],
                         ["ok"] * 7 + ["incomplete", "fail", "fail"])
        # Two passes at L = 1 stop a depth-3 row resumable, and it finishes later.
        export = R.lower([], "liked_walk/2", LOOP_AGG_FACTS, program_text=LOOP_AGG,
                         options={"levels_per_pass": 1})
        got = R.RowPredicate(export).run_cpu([[4]], passes=2)
        self.assertEqual((got[0]["status"], got[0]["resumable"]), ("incomplete", True))
        self.assertEqual(R.RowPredicate(export).run_cpu([[4]], passes=4)[0]["outputs"], [3])
        # The same site looped inside one launch (note §11).
        for opts in ({"levels_per_pass": 1, "in_kernel": True}, {"passes": 2, "in_kernel": True}):
            export = R.lower([], "liked_walk/2", LOOP_AGG_FACTS, program_text=LOOP_AGG,
                             options=opts)
            self.assertTrue(export["loop"]["sites"][0]["resumed"], opts)
            got = R.RowPredicate(export).run_cpu(self.ROWS)
            self.assertEqual([R.same_result(g, w) for g, w in zip(got, want)],
                             [True] * len(self.ROWS), opts)

    def test_kept_unrolled(self):
        for pred, reason in (("around/2", "recursive_call_under(aggregate_all/3)"),
                             ("nested/2", "nested_recursion")):
            export, _got, _want = self.run_pred(pred, {"passes": 2})
            site = export["loop"]["sites"][0]
            self.assertFalse(site["resumed"], pred)
            self.assertIn(reason, site["reason"], pred)

def run_rows(export, rows):
    """run_cpu with enough host passes, or none for the in-kernel loop
    (its own trip count; #4570 refuses a runtime cap there)."""
    rp = R.RowPredicate(export)
    if export.get("loop", {}).get("in_kernel"):
        return rp.run_cpu(rows)
    return rp.run_cpu(rows, passes=10)


@unittest.skipUnless(HAVE_SWIPL, "needs swipl")
class CountAddendTest(unittest.TestCase):
    """Note §10.5: an aggregate count as the addend after the recursive
    call, against SWI and the unrolled kernel; [dot]'s pins on the plan."""

    ROWS = [[x] for x in range(0, 12)]
    LOOPS = ({"levels_per_pass": 1}, {"levels_per_pass": 2}, {"passes": 2},
             {"levels_per_pass": 1, "in_kernel": True}, {"passes": 2, "in_kernel": True})

    def lower(self, pred, opts, text=COUNT_ADDEND, facts=COUNT_ADDEND_FACTS):
        return R.lower([], pred, facts, program_text=text, options=opts)

    def check(self, pred, opts, text=COUNT_ADDEND, facts=COUNT_ADDEND_FACTS, rows=None):
        export = self.lower(pred, opts, text, facts)
        got = run_rows(export, rows or self.ROWS)
        want = R.oracle([], pred, facts, rows or self.ROWS, program_text=text)
        diffs = [(r, g, w) for r, g, w in zip(rows or self.ROWS, got, want)
                 if not R.same_result(g, w)]
        self.assertEqual(diffs, [], (pred, opts))
        return export, got, want

    def site(self, export):
        sites = export["loop"]["sites"]
        self.assertEqual(len(sites), 1)
        return sites[0]

    def test_resumed_against_swi_and_unrolled(self):
        for pred, caps in (("fan_addend/2", [3]), ("fan_twice/2", [3, 3]),
                           ("fan_fit/2", [3]), ("fan_then/2", [3])):
            _e, unrolled, want = self.check(pred, {})
            for opts in self.LOOPS:
                with self.subTest(predicate=pred, **opts):
                    export, got, _w = self.check(pred, opts)
                    site = self.site(export)
                    self.assertTrue(site["resumed"], site)
                    self.assertEqual(site["count_caps"], caps)
                    self.assertEqual([R.same_result(g, u) for g, u in zip(got, unrolled)],
                                     [True] * len(self.ROWS))
        # Rows 1-7 finish, 8-10 pass the bound; node 2 counts 3, node 4 0.
        _e, got, want = self.check("fan_addend/2", {"passes": 2})
        self.assertEqual([w["status"] for w in want[1:11]], ["ok"] * 7 + ["incomplete"] * 3)
        self.assertEqual([g["outputs"] for g in got[1:8]],
                         [[0], [3], [4], [4], [6], [9], [10]])
        _e, got, _w = self.check("fan_fit/2", {"passes": 2})
        self.assertEqual(got[7]["outputs"], [16777205])

    def test_resumable_after_a_short_budget(self):
        export = self.lower("fan_addend/2", {"levels_per_pass": 1})
        rp = R.RowPredicate(export)
        got = rp.run_cpu([[6]], passes=2)
        self.assertEqual((got[0]["status"], got[0]["resumable"]), ("incomplete", True))
        self.assertEqual(rp.run_cpu([[6]], passes=6)[0]["outputs"], [9])

    def test_static_bound(self):
        for pred, total in (("fan_over/2", 16777217), ("fan_twice_over/2", 16777217),
                            ("fan_overflow/2", 16777214 + 21)):
            with self.subTest(predicate=pred):
                export, _got, _want = self.check(pred, {"passes": 2})
                site = self.site(export)
                self.assertFalse(site["resumed"])
                self.assertEqual(site["reason"], f"total_not_bounded({total})")

    def test_actual_overflow(self):
        # Unrolled (the total is not bounded), so each evaluated sum is
        # checked as SWI evaluates it.
        for opts in ({}, {"passes": 2}):
            _e, got, _w = self.check("fan_overflow/2", opts)
            by = {r[0]: g for r, g in zip(self.ROWS, got)}
            self.assertEqual((by[1]["status"], by[1]["outputs"]), ("ok", [16777214]))
            self.assertEqual([by[x]["status"] for x in range(2, 8)], ["check_failed"] * 6)
            # Past the bound the walk stops, and leaf 11 fails, before a sum.
            self.assertEqual([by[x]["status"] for x in (8, 9, 10, 11)],
                             ["incomplete"] * 3 + ["fail"])

    def test_no_range_proof(self):
        for pred, reason in (("fan_bound/2", "count_result_not_fresh"),
                             ("fan_cond_fail/2", "count_not_on_path")):
            with self.subTest(predicate=pred):
                export, _got, _want = self.check(pred, {"passes": 2})
                site = self.site(export)
                self.assertFalse(site["resumed"])
                self.assertEqual(site["reason"], reason)
        # The else-branch's constant: unrolled, 5000000 a level, past 2^24
        # at depth 4.
        _e, got, _w = self.check("fan_cond_fail/2", {"passes": 2})
        self.assertEqual([g["status"] for g in got[1:8]],
                         ["ok"] * 4 + ["check_failed"] * 3)

    def test_distinct_counts(self):
        _e, unrolled, _w = self.check("fan_mixed/2", {})
        for opts in self.LOOPS:
            with self.subTest(**opts):
                export, got, _w = self.check("fan_mixed/2", opts)
                site = self.site(export)
                self.assertEqual((site["resumed"], site["count_caps"]), (True, [1, 3]))
                self.assertEqual([R.same_result(g, u) for g, u in zip(got, unrolled)],
                                 [True] * len(self.ROWS))
        # Node 2: solo 1 + fans 3; node 4: 1 + 0; node 6 adds 1 + 3.
        self.assertEqual([g["outputs"] for g in unrolled[1:5]], [[0], [4], [5], [6]])

    def test_error_inside_the_count(self):
        rows = self.ROWS + [[12]]
        _e, unrolled, want = self.check("fan_error/2", {}, rows=rows)
        by = {r[0]: w["status"] for r, w in zip(rows, want)}
        # Node 10's walk would pass the bound, leaf 12's guard would fail.
        self.assertEqual([by[x] for x in (1, 2, 3, 10, 12)], ["ok"] + ["check_failed"] * 4)
        for opts in self.LOOPS:
            with self.subTest(**opts):
                export, got, _w = self.check("fan_error/2", opts, rows=rows)
                self.assertTrue(self.site(export)["resumed"])
                self.assertEqual([R.same_result(g, u) for g, u in zip(got, unrolled)],
                                 [True] * len(rows))

    def test_load_cap(self):
        # A fourth fact under a key whose cap is three fails the load check.
        with self.assertRaises(R.Refused) as cm:
            self.lower("fan_addend/2", {"passes": 2},
                       facts=COUNT_ADDEND_FACTS + " fans(2, 4).")
        self.assertIn("at_most_answers(3,fans/2", str(cm.exception))

    def test_liked_count_addend(self):
        # The LOOP_AGG fixture that §10.5 kept unrolled now resumes.
        for opts in self.LOOPS:
            export = R.lower([], "count_addend/2", LOOP_AGG_FACTS, program_text=LOOP_AGG,
                             options=opts)
            site = self.site(export)
            self.assertEqual((site["resumed"], site["count_caps"]), (True, [3]), opts)
            got = run_rows(export, self.ROWS)
            want = R.oracle([], "count_addend/2", LOOP_AGG_FACTS, self.ROWS,
                            program_text=LOOP_AGG)
            self.assertEqual([R.same_result(g, w) for g, w in zip(got, want)],
                             [True] * len(self.ROWS), opts)


@unittest.skipUnless(HAVE_SWIPL, "needs swipl")
class SumAddendTest(unittest.TestCase):
    """Note §10.5, findall design-space note §5A: sum, max and min results
    as the addend, with signed lower and upper bounds ([dot] on the plan)."""

    ROWS = [[x] for x in range(0, 13)]
    LOOPS = CountAddendTest.LOOPS
    site = CountAddendTest.site

    def lower(self, pred, opts, text=SUM_ADDEND, facts=SUM_ADDEND_FACTS):
        return R.lower([], pred, facts, program_text=text, options=opts)

    def check(self, pred, opts, text=SUM_ADDEND, facts=SUM_ADDEND_FACTS, rows=None):
        rows = rows or self.ROWS
        export = self.lower(pred, opts, text, facts)
        got = run_rows(export, rows)
        want = R.oracle([], pred, facts, rows, program_text=text)
        diffs = [(r, g, w) for r, g, w in zip(rows, got, want) if not R.same_result(g, w)]
        self.assertEqual(diffs, [], (pred, opts))
        return export, got, want

    RESUMED = (("fan_wsum/2", "sum", 3, [0, 3], [0, 9]),
               ("fan_ssum/2", "sum", 2, [-5, 4], [-10, 8]),
               ("fan_ssub/2", "sum", 2, [-5, 4], [-10, 8]),
               ("fan_nsum_top/2", "sum", 2, [-3, 0], [-6, 0]),
               ("fan_wsum_fit/2", "sum", 3, [0, 3], [0, 9]),
               ("fan_nsum_fit/2", "sum", 2, [-3, 0], [-6, 0]),
               ("fan_max/2", "max", None, [-6, 9], [-6, 9]),
               ("fan_min/2", "min", None, [-6, 9], [-6, 9]),
               ("fan_cancel/2", "sum", 2, [-5, 5], [-10, 10]),
               ("fan_sum/2", "sum", 3, [0, 1], [0, 3]),
               ("fan_sum_error/2", "sum", 3, [0, 3], [0, 9]))

    def test_resumed_against_swi_and_unrolled_sums(self):
        for pred, op, slots, tmpl, rng in self.RESUMED:
            _e, unrolled, _w = self.check(pred, {})
            for opts in self.LOOPS:
                with self.subTest(predicate=pred, **opts):
                    export, got, _w = self.check(pred, opts)
                    site = self.site(export)
                    self.assertTrue(site["resumed"], site)
                    self.assertNotIn("count_caps", site)
                    self.assertEqual(site["addend_ranges"],
                                     [{"op": op, "slots": slots, "template": tmpl, "range": rng}])
                    self.assertEqual([R.same_result(g, u) for g, u in zip(got, unrolled)],
                                     [True] * len(self.ROWS))

    def test_values(self):
        by = lambda got: {r[0]: g for r, g in zip(self.ROWS, got)}
        _e, got, _w = self.check("fan_ssum/2", {"passes": 2})
        g = by(got)
        # Node 3: -1 + (2: -5 + 4) = -2; node 6: -9 + 3 + 0 - 1 - 1 = -8.
        self.assertEqual((g[3]["outputs"], g[6]["outputs"]), ([-2], [-8]))
        self.assertEqual(g[11]["outputs"], [-1])            # 4 - 5, then root
        _e, got, _w = self.check("fan_nsum_top/2", {"passes": 2})
        self.assertEqual(by(got)[6]["outputs"], [16777216 - 9])
        _e, got, _w = self.check("fan_sub_count/2", {"passes": 2})
        self.assertTrue(self.site(_e)["resumed"])
        self.assertEqual(by(got)[2]["outputs"], [16777213])
        _e, got, _w = self.check("fan_max/2", {"passes": 2})
        g = by(got)
        self.assertEqual([g[x]["outputs"] for x in (2, 3, 5)], [[7], [5], [11]])
        self.assertEqual(g[11]["status"], "fail")          # no score: max fails
        _e, got, _w = self.check("fan_min/2", {"passes": 2})
        self.assertEqual(by(got)[5]["outputs"], [6])       # 6 - 5 + 2 + 3
        _e, got, _w = self.check("fan_cancel/2", {"passes": 2})
        self.assertEqual(by(got)[6]["outputs"], [5])
        _e, got, _w = self.check("fan_sum_error/2", {"passes": 2})
        self.assertEqual([by(got)[x]["status"] for x in (1, 2, 3, 12)],
                         ["ok"] + ["check_failed"] * 3)

    def test_static_bounds_both_sides(self):
        for pred, total in (("fan_wsum_over/2", 16777217), ("fan_nsum_over/2", -16777217),
                            ("fan_cc_top/2", 16777237), ("fan_cc_bottom/2", -16777237),
                            ("fan_two_step/2", 16777237)):
            with self.subTest(predicate=pred):
                export, _got, _want = self.check(pred, {"passes": 2})
                site = self.site(export)
                self.assertFalse(site["resumed"])
                self.assertEqual(site["reason"], f"total_not_bounded({total})")

    def test_cancellation_does_not_hide_an_overflow(self):
        # [dot]: net 0 a level, but D0 + C (or D0 - C) leaves the grid
        # first: check_failed wherever a count is not 0, as the oracle.
        for pred in ("fan_cc_top/2", "fan_cc_bottom/2", "fan_two_step/2"):
            for opts in ({}, {"passes": 2}):
                with self.subTest(predicate=pred, **opts):
                    _e, got, _w = self.check(pred, opts)
                    st = {r[0]: g["status"] for r, g in zip(self.ROWS, got)}
                    self.assertEqual(st[1], "ok")
                    self.assertEqual([st[x] for x in (2, 3, 4, 5, 6, 7)], ["check_failed"] * 6)

    def test_actual_sum_overflow(self):
        for opts in ({}, {"passes": 2}, {"levels_per_pass": 1}):
            with self.subTest(**opts):
                export, got, _w = self.check("fan_sum_overflow/2", opts)
                if opts:
                    self.assertEqual(self.site(export)["reason"], "total_not_bounded(16777277)")
                st = {r[0]: (g["status"], g["outputs"]) for r, g in zip(self.ROWS, got)}
                self.assertEqual(st[1], ("ok", [16777214]))
                self.assertEqual([st[x][0] for x in range(2, 8)], ["check_failed"] * 6)
                self.assertEqual([st[x][0] for x in (8, 9, 10, 11)],
                                 ["incomplete"] * 3 + ["fail"])
                _e, got, _w = self.check("fan_sum_back/2", opts)
                st = {r[0]: g["status"] for r, g in zip(self.ROWS, got)}
                # Node 2's partial 16777220 is the error, on every walk
                # through it; node 3 alone adds 4.
                self.assertEqual([st[x] for x in (1, 2, 3)], ["ok", "check_failed", "check_failed"])

    def test_no_range_proof_sums(self):
        for pred, reason in (("fan_sum_expr/2", "addend_template_range_unknown(sum)"),
                             ("fan_sum_tpl/2", "aggregate_template_not_fresh"),
                             ("fan_sum_cond/2", "aggregate_not_on_path")):
            with self.subTest(predicate=pred):
                export, _got, _want = self.check(pred, {"passes": 2})
                site = self.site(export)
                self.assertFalse(site["resumed"])
                self.assertEqual(site["reason"], reason)

    def test_count_fixtures_unchanged(self):
        # The count fixtures keep their caps and their reasons.
        export = self.lower("fan_twice/2", {"passes": 2})
        site = self.site(export)
        self.assertEqual(site["count_caps"], [3, 3])
        self.assertEqual(site["addend_ranges"],
                         [{"op": "count", "slots": 3, "template": [1, 1], "range": [0, 3]}] * 2)


@unittest.skipUnless(HAVE_SWIPL, "needs swipl")
class BudgetTest(unittest.TestCase):
    """Note §9: a kernel size limit, max_ops, picks the fewest passes that
    fit; checked against the fixed-pass kernels' sizes, the pass model and
    SWI. These are host passes, so the limit is given with in_kernel false
    (note §11.10); the in-kernel default is DefaultInKernelTest."""

    def lower(self, parents, k, **opts):
        if "max_ops" in opts:
            opts.setdefault("in_kernel", False)
        return R.lower([], "walk_distance/3", tree_facts(parents),
                       program_text=walk_text(k), options=opts)

    @classmethod
    def setUpClass(cls):
        # The kernel size of each candidate at K = 64 (the single pass is
        # P = 1), from the fixed-pass lowering.
        cls.sizes = {1: len(R.lower([], "walk_distance/3", tree_facts(DECL_TREE),
                                    program_text=walk_text(64))["case"]["ops"])}
        for p in (2, 3, 4, 9, 65):
            e = R.lower([], "walk_distance/3", tree_facts(DECL_TREE),
                        program_text=walk_text(64), options={"passes": p})
            cls.sizes[p] = len(e["case"]["ops"])

    def test_fewest_passes_that_fit(self):
        s = self.sizes
        for limit, want in ((s[1], 1), (s[1] - 1, 2), (s[2], 2), (s[2] - 1, 3),
                            (s[4], 4), (s[9], 9), (s[65], 65)):
            export = self.lower(DECL_TREE, 64, max_ops=limit)
            b = export["budget"]
            self.assertEqual(b["passes"], want, limit)
            self.assertEqual(b["ops"], len(export["case"]["ops"]))
            self.assertEqual(b["ops"], s[want], limit)
            self.assertLessEqual(b["ops"], limit)
            self.assertEqual(b["probe_ops"], None if want == 1 else s[65])
            self.assertTrue(b["complete"])
            trials = b["trials"]
            self.assertEqual([t["result"] for t in trials],
                             ["too_large"] * (len(trials) - 1) + ["fits"], limit)
            self.assertEqual(trials[-1]["passes"], want)
            for t in trials[:-1]:
                if t["passes"] in s:
                    self.assertGreater(s[t["passes"]], limit)
            if want > 1:
                self.assertEqual(export["loop"]["passes"], want)
                self.assertEqual(R.RowPredicate(export).passes, want)

    def test_candidates_skip_repeated_levels(self):
        export = self.lower(DECL_TREE, 64, max_ops=self.sizes[65])
        trials = export["budget"]["trials"]
        self.assertEqual([t["passes"] for t in trials],
                         [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 17, 22, 33, 65])
        self.assertIsNone(trials[0]["levels"])            # the single pass
        self.assertEqual([l["levels"] for l in trials[1]["levels"]], [33, 33])
        self.assertEqual([l["predicate"] for l in trials[1]["levels"]], ["depth_of/2", "walk/5"])

    def test_unrelated_large_bound(self):
        # [dot] on 97ab1fe: a bound the predicate never reaches does not
        # make candidates, and a kernel that fits is tried first.
        text = walk_text(64) + ":- ptx_bound(unused/1, max_depth(1000000)).\n"
        export = R.lower([], "walk_distance/3", tree_facts(DECL_TREE), program_text=text,
                         options={"max_ops": 10 ** 6})
        self.assertEqual([t["passes"] for t in export["budget"]["trials"]], [1])
        self.assertIsNone(export["budget"]["probe_ops"])
        export = R.lower([], "walk_distance/3", tree_facts(DECL_TREE), program_text=text,
                         options={"max_ops": self.sizes[65]})
        trials = export["budget"]["trials"]
        self.assertEqual([t["passes"] for t in trials][-1], 65)
        self.assertEqual(len(trials), 16)
        self.assertTrue(all(l["predicate"] != "unused/1" for t in trials[1:] for l in t["levels"]))

    def test_candidates_by_levels_vector(self):
        # [dot] on b3dc2b5: with bounds 64 and 11, P = 11 and P = 12 give
        # depth_of/2 the same six levels, but walk/5 two and then one, so
        # both are candidates; a P that changes neither is skipped.
        text = walk_text(64).replace(":- ptx_bound(walk/5, max_depth(64)).",
                                     ":- ptx_bound(walk/5, max_depth(11)).")
        smallest = len(R.lower([], "walk_distance/3", tree_facts(DECL_TREE), program_text=text,
                               options={"passes": 65})["case"]["ops"])
        export = R.lower([], "walk_distance/3", tree_facts(DECL_TREE), program_text=text,
                         options={"max_ops": smallest})
        by_p = {t["passes"]: [l["levels"] for l in t["levels"]]
                for t in export["budget"]["trials"][1:]}     # [0] is the single pass
        self.assertEqual(by_p[11], [6, 2])
        self.assertEqual(by_p[12], [6, 1])
        self.assertNotIn(14, by_p)                        # [5, 1], as P = 13
        self.assertEqual(by_p[13], [5, 1])
        vecs = list(by_p.values())
        self.assertEqual(len(vecs), len({tuple(v) for v in vecs}))

    def test_fits_stays_single_pass(self):
        export = self.lower(DECL_TREE, 64, max_ops=10 ** 6)
        self.assertNotIn("loop", export)
        self.assertNotIn("state_inputs", export)
        self.assertEqual(export["budget"]["passes"], 1)
        self.assertEqual(export["budget"]["max_passes_needed"], 1)
        rp = R.RowPredicate(export)
        self.assertEqual((rp.passes, rp.default_max_passes), (1, 3))

    def test_max_passes_needed(self):
        # Sum over the three resumed sites of ceil((K + 1) / L), minus 2.
        for p, want in ((2, 4), (3, 7), (4, 10)):
            export = self.lower(DECL_TREE, 64, max_ops=self.sizes[p])
            self.assertEqual(export["budget"]["max_passes_needed"], want, p)
            rp = R.RowPredicate(export)
            self.assertEqual(rp.default_max_passes, want)
        # Fixed passes keep their default.
        self.assertEqual(R.RowPredicate(self.lower(DECL_TREE, 64, passes=2)).default_max_passes, 3)

    def test_bound_against_model_and_swi(self):
        # K = 6 on a random tree with nodes past the bound: at each limit,
        # no row needs more than max_passes_needed passes, and with that
        # many every row equals SWI.
        parents = random_tree(40, 3)
        facts = tree_facts(parents)
        rows = [[a, b] for a in range(0, 42, 2) for b in range(1, 41, 3)]
        want = R.oracle([], "walk_distance/3", facts, rows, program_text=walk_text(6))
        single = len(self.lower(parents, 6)["case"]["ops"])
        seen = set()
        for limit in (single, single - 1, 400, 300):
            try:
                export = self.lower(parents, 6, max_ops=limit)
            except R.Refused:
                continue
            b = export["budget"]
            seen.add(b["passes"])
            rp = R.RowPredicate(export)
            got = rp.run_cpu(rows, passes=b["max_passes_needed"])
            self.assertEqual([R.same_result(g, w) for g, w in zip(got, want)],
                             [True] * len(rows), limit)
            if b["passes"] > 1:
                levels = export["loop"]["sites"][0]["levels_per_pass"]
                need = max(walk_passes(parents, r[0], r[1], 6, levels)[0]
                           for r in rows if all(1 <= x <= 40 for x in r))
                self.assertLessEqual(need, b["max_passes_needed"], limit)
        self.assertGreater(len(seen), 1)

    def test_depth_64_fixture_meets_the_bound(self):
        # [dot]'s fixture needs exactly max_passes_needed passes at P = 2.
        parents, left, right = two_leaves(64)
        export = self.lower(parents, 64, max_ops=self.sizes[2])
        self.assertEqual(export["budget"]["passes"], 2)
        rp = R.RowPredicate(export)
        n = export["budget"]["max_passes_needed"]
        self.assertEqual(n, 4)
        self.assertTrue(rp.run_cpu([[left, right]], passes=n - 1)[0]["resumable"])
        self.assertEqual(rp.run_cpu([[left, right]], passes=n)[0]["outputs"], [128])

    def test_refusals(self):
        with self.assertRaises(R.Refused) as cm:
            self.lower(DECL_TREE, 64, max_ops=self.sizes[65] - 1)
        self.assertIn("kernel_too_large", str(cm.exception))
        self.assertIn(f"probe_ops({self.sizes[65]})", str(cm.exception))
        with self.assertRaises(R.Refused) as cm:
            self.lower(DECL_TREE, 64, max_ops=2000, plan_work=50)
        self.assertIn("kernel_size_unknown", str(cm.exception))
        for opts in ({"max_ops": 2000, "passes": 2}, {"max_ops": 2000, "levels_per_pass": 5},
                     {"passes": 2, "levels_per_pass": 33}, {"plan_work": 100}, {"max_ops": 0}):
            with self.assertRaises(R.Refused, msg=str(opts)):
                self.lower(DECL_TREE, 64, **opts)
        # A key the command line does not read is an error, not ignored.
        with self.assertRaisesRegex(RuntimeError, "ptx_rows_option.*max_op"):
            self.lower(DECL_TREE, 64, max_op=2000)
        # A site that is not resumed is unrolled in every candidate; the
        # refusal names it.
        facts = tree_facts([0, 1, 2, 3, 4, 5, 6, 7])
        with self.assertRaises(R.Refused) as cm:
            R.lower([], "guarded/2", facts, program_text=LOOP_PROGRAMS, options={"max_ops": 5})
        self.assertIn("gd/2", str(cm.exception))
        self.assertIn("after_call", str(cm.exception))
        export = R.lower([], "guarded/2", facts, program_text=LOOP_PROGRAMS,
                         options={"max_ops": 10 ** 6})
        self.assertEqual([t["passes"] for t in export["budget"]["trials"]], [1])

    def test_no_bounded_recursion(self):
        text = ":- mode(inc(+, -)).\ninc(X, Y) :- Y is X + 1.\n"
        export = R.lower([], "inc/2", "", program_text=text, options={"max_ops": 100})
        self.assertEqual(export["budget"]["passes"], 1)
        self.assertIsNone(export["budget"]["probe_ops"])
        with self.assertRaises(R.Refused) as cm:
            R.lower([], "inc/2", "", program_text=text, options={"max_ops": 1})
        self.assertIn("kernel_too_large", str(cm.exception))


@unittest.skipUnless(HAVE_SWIPL, "needs swipl")
class DefaultInKernelTest(unittest.TestCase):
    """Note §11.10: under max_ops, the in-kernel loop is the default when the
    limit forces passes; in_kernel false keeps host passes. Fixed passes
    stay host passes, and a single pass that fits stays one."""

    def lower(self, parents, k, **opts):
        return R.lower([], "walk_distance/3", tree_facts(parents),
                       program_text=walk_text(k), options=opts)

    @classmethod
    def setUpClass(cls):
        cls.size4 = len(R.lower([], "walk_distance/3", tree_facts(DECL_TREE),
                                program_text=walk_text(64), options={"passes": 4})["case"]["ops"])

    def test_default_is_the_explicit_in_kernel_export(self):
        for limit in (2000, self.size4):
            default = self.lower(DECL_TREE, 64, max_ops=limit)
            self.assertEqual(default, self.lower(DECL_TREE, 64, max_ops=limit, in_kernel=True))
            self.assertEqual(default["loop"]["in_kernel"],
                             {"max_trips": default["budget"]["max_passes_needed"], "trips": False})
            self.assertEqual(R.RowPredicate(default).ptx,
                             R.RowPredicate(self.lower(DECL_TREE, 64, max_ops=limit,
                                                       in_kernel=True)).ptx)
            rp = R.RowPredicate(default)
            self.assertEqual((rp.passes, rp.default_max_passes), (1, 1))
            self.assertEqual(rp.kernel_inputs, rp.inputs + ["go"])

    def test_host_passes_differ_only_in_the_mode(self):
        # The opt-out is today's host-pass export: the same search, the
        # same body; only loop.in_kernel is absent, and the kernel keeps
        # its state columns and resumable output.
        for limit in (2000, self.size4):
            default = self.lower(DECL_TREE, 64, max_ops=limit)
            host = self.lower(DECL_TREE, 64, max_ops=limit, in_kernel=False)
            self.assertNotIn("in_kernel", host["loop"])
            stripped = dict(default, loop={k: v for k, v in default["loop"].items()
                                           if k != "in_kernel"})
            self.assertEqual(stripped, host)
            rp = R.RowPredicate(host)
            self.assertEqual(rp.passes, host["budget"]["passes"])
            self.assertEqual(rp.default_max_passes, host["budget"]["max_passes_needed"])
            self.assertEqual(rp.kernel_outputs[-1], "resumable")

    def test_single_pass_fit_and_fixed_passes(self):
        fit = self.lower(DECL_TREE, 64, max_ops=10 ** 6)
        self.assertNotIn("loop", fit)
        for opts in ({"in_kernel": True}, {"in_kernel": False}, {"trips": True},
                     {"in_kernel": True, "trips": True}):
            self.assertEqual(self.lower(DECL_TREE, 64, max_ops=10 ** 6, **opts), fit, opts)
        self.assertFalse(R.RowPredicate(self.lower(DECL_TREE, 64, max_ops=10 ** 6,
                                                   trips=True)).trips)
        # Fixed schedules are not chosen by a limit: host passes, as before.
        for opts in ({"passes": 2}, {"levels_per_pass": 5}):
            self.assertNotIn("in_kernel", self.lower(DECL_TREE, 64, **opts)["loop"], opts)

    def test_json_in_kernel_absent_true_false(self):
        absent = self.lower(DECL_TREE, 64, max_ops=2000)
        true = self.lower(DECL_TREE, 64, max_ops=2000, in_kernel=True)
        false = self.lower(DECL_TREE, 64, max_ops=2000, in_kernel=False)
        self.assertEqual(absent, true)
        self.assertIn("in_kernel", absent["loop"])
        self.assertNotIn("in_kernel", false["loop"])
        # Anything else is an input error of the CLI, before the lowering.
        with self.assertRaises(RuntimeError) as cm:
            self.lower(DECL_TREE, 64, max_ops=2000, in_kernel="yes")
        self.assertIn("in_kernel", str(cm.exception))

    def test_trips_and_refusals(self):
        e = self.lower(DECL_TREE, 64, max_ops=2000, trips=True)       # in-kernel implied
        self.assertEqual(e["loop"]["in_kernel"]["trips"], True)
        self.assertEqual(R.RowPredicate(e).kernel_outputs[-1], "trips")
        for opts, why in (({"max_ops": 2000, "in_kernel": False, "trips": True},
                           "loop_trips_without_in_kernel"),
                          ({"max_ops": 10 ** 6, "in_kernel": False, "trips": True},
                           "loop_trips_without_in_kernel"),
                          ({"in_kernel": False}, "loop_host_passes_without_max_ops"),
                          ({"passes": 2, "in_kernel": False}, "loop_host_passes_without_max_ops"),
                          ({"trips": True}, "loop_trips_without_in_kernel")):
            with self.assertRaises(R.Refused, msg=str(opts)) as cm:
                self.lower(DECL_TREE, 64, **opts)
            self.assertIn(why, str(cm.exception), opts)

    def test_runtime_pass_cap_refused(self):
        # [dot]: the trips are compiled in, so a pass count is refused, not
        # ignored; the old short cap is the host-pass export's.
        parents, left, right = two_leaves(64)
        size2 = len(self.lower(parents, 64, passes=2)["case"]["ops"])
        default = R.RowPredicate(self.lower(parents, 64, max_ops=size2))
        with self.assertRaises(ValueError):
            default.run_cpu([[left, right]], passes=2)
        self.assertEqual(default.run_cpu([[left, right]])[0]["outputs"], [128])
        host = R.RowPredicate(self.lower(parents, 64, max_ops=size2, in_kernel=False))
        self.assertTrue(host.run_cpu([[left, right]], passes=2)[0]["resumable"])
        self.assertEqual(host.run_cpu([[left, right]], passes=4)[0]["outputs"], [128])

    def test_parity_with_host_passes_and_swi(self):
        for parents, k, limit, rows in (
                (random_tree(40, 5), 6, 400,
                 [[a, b] for a in range(1, 41, 3) for b in range(0, 42, 4)]),
                (DECL_TREE, 64, 2000, [[a, b] for a in range(0, 9) for b in range(0, 9)])):
            facts = tree_facts(parents)
            default = self.lower(parents, k, max_ops=limit)
            self.assertIn("in_kernel", default["loop"], (k, limit))
            host = R.RowPredicate(self.lower(parents, k, max_ops=limit, in_kernel=False))
            got = R.RowPredicate(default).run_cpu(rows)
            want = host.run_cpu(rows, passes=host.default_max_passes)
            swi = R.oracle([], "walk_distance/3", facts, rows, program_text=walk_text(k))
            strip = lambda d: {x: v for x, v in d.items() if x not in ("passes", "resumable")}
            for r, g, w, o in zip(rows, got, want, swi):
                self.assertEqual(strip(g), strip(w), (k, r))
                self.assertTrue(R.same_result(g, o), (k, r, g, o))


@unittest.skipUnless(HAVE_SWIPL and HAVE_TORCH, "needs swipl and torch")
class TorchDefaultInKernelTest(unittest.TestCase):
    """Note §11.10: the op of a default export is one launch, and a pass
    count or cap given to it is refused."""

    def test_op(self):
        parents, left, right = two_leaves(64)
        size2 = len(R.lower([], "walk_distance/3", tree_facts(parents), program_text=walk_text(64),
                            options={"passes": 2})["case"]["ops"])
        export = R.lower([], "walk_distance/3", tree_facts(parents), program_text=walk_text(64),
                         options={"max_ops": size2})
        op = R.RowPredicateOp(export)
        launches = []
        real = op._launch
        op._launch = lambda kin: (launches.append(int(kin.shape[0])), real(kin))[1]
        x = torch.tensor([[left, right], [left, 1], [2, 1]])
        outs, bad, status = op(x)
        self.assertEqual(outs.tolist(), [[128], [64], [1]])
        self.assertEqual(launches, [3])                       # one row-kernel launch
        self.assertEqual(op.checked(x)["outputs"].tolist(), [[128], [64], [1]])
        self.assertEqual(launches, [3, 3])                    # checked adds none
        # The opt-out: host passes, its fixed passes then the retries.
        host = R.RowPredicateOp(R.lower([], "walk_distance/3", tree_facts(parents),
                                        program_text=walk_text(64),
                                        options={"max_ops": size2, "in_kernel": False}))
        hl = []
        hreal = host._launch
        host._launch = lambda kin: (hl.append(int(kin.shape[0])), hreal(kin))[1]
        self.assertEqual(host.checked(x)["outputs"].tolist(), [[128], [64], [1]])
        self.assertEqual(hl, [3, 3, 2, 1])                    # 2 passes, then rows 0 and 1, then row 0
        for kw in ({"max_passes": 2}, {"max_passes": 10}, {"passes": 1}):
            with self.assertRaises(ValueError, msg=str(kw)):
                op.checked(x, **kw)
            with self.assertRaises(ValueError, msg=str(kw)):
                op.run(x, **kw)




def synth_case(wires, ops, tables=None):
    """A hand-written row circuit: ``wires`` name -> (lo, hi, init)."""
    tables = tables or {}
    return {
        "decls": {"wires": [{"name": n, "grid": [lo, hi]} for n, (lo, hi, _i) in wires.items()],
                  "tables": [{"name": n, "grid": list(g)} for n, (g, _v) in tables.items()]},
        "state0": {"wires": {n: i for n, (_lo, _hi, i) in wires.items()},
                   "tables": {n: list(v) for n, (_g, v) in tables.items()}},
        "ops": ops,
    }


def synth_prog(extra_wires, ops, tables=None, pairs=(("s_in", "s_out"),), max_trips=5):
    """A synthetic pass kernel: always incomplete and resumable, with
    ``extra_wires`` and ``ops`` after that; then host-pass and looped forms."""
    wires = {"fail": (0, 1, 0), "incomplete": (0, 1, 0), "resumable": (0, 1, 0)}
    wires.update(extra_wires)
    ops = [{"op": "affine", "out": "incomplete", "bias": 1, "terms": []},
           {"op": "affine", "out": "resumable", "bias": 1, "terms": []}] + ops
    case = synth_case(wires, ops, tables)
    host = C.latch_resumable(C.lower_circuit(case, assume_grids=True))
    loop = C.loop_program(host, list(pairs), max_trips=max_trips, trips="trips")
    return case, host, loop


def run_synth(prog, case, inputs, outputs):
    init = dict(case["state0"]["wires"])
    tables = [float(v) for n in prog.table_names for v in case["state0"]["tables"][n]]
    return C.simulate_row(prog, inputs=inputs, outputs=outputs, init=init, tables=tables)


@unittest.skipUnless(HAVE_SWIPL, "needs swipl")
class InKernelLoopTest(unittest.TestCase):
    """Note §11: the pass kernel looped inside one row-kernel launch, against
    the checked wrapper (host passes), SWI and [dot]'s fixtures."""

    def lower(self, parents, k, **opts):
        return R.lower([], "walk_distance/3", tree_facts(parents),
                       program_text=walk_text(k), options=opts)

    def test_export_and_options(self):
        export = self.lower(DECL_TREE, 64, in_kernel=True)
        self.assertEqual(export["loop"]["passes"], 2)                 # the default body
        self.assertEqual(export["loop"]["in_kernel"], {"max_trips": 4, "trips": False})
        rp = R.RowPredicate(export)
        self.assertEqual(rp.kernel_inputs, rp.inputs + ["go"])
        self.assertEqual(rp.kernel_outputs, rp.outputs)               # no state, no resumable
        self.assertEqual(rp.passes, 1)
        e3 = self.lower(DECL_TREE, 64, in_kernel=True, passes=3, trips=True)
        self.assertEqual(e3["loop"]["in_kernel"], {"max_trips": 7, "trips": True})
        self.assertEqual(R.RowPredicate(e3).kernel_outputs[-1], "trips")
        # With a size limit: §9.2's search unchanged, the loop on top.
        size4 = len(self.lower(DECL_TREE, 64, passes=4)["case"]["ops"])
        eb = self.lower(DECL_TREE, 64, in_kernel=True, max_ops=size4)
        self.assertEqual(eb["budget"]["passes"], 4)
        self.assertEqual(eb["loop"]["in_kernel"]["max_trips"], eb["budget"]["max_passes_needed"])
        # A single pass that fits stays one, with no loop.
        e1 = self.lower(DECL_TREE, 64, in_kernel=True, max_ops=10 ** 6)
        self.assertNotIn("loop", e1)
        with self.assertRaises(R.Refused) as cm:
            self.lower(DECL_TREE, 64, trips=True)
        self.assertIn("loop_trips_without_in_kernel", str(cm.exception))

    def compare(self, parents, k, rows, **opts):
        facts = tree_facts(parents)
        export = self.lower(parents, k, in_kernel=True, trips=True, **opts)
        body = {o: v for o, v in opts.items()} or {"passes": 2}
        if "max_ops" in body:
            body["in_kernel"] = False                  # host passes (note §11.10)
        host = R.RowPredicate(self.lower(parents, k, **body))
        t = export["loop"]["in_kernel"]["max_trips"]
        got = R.RowPredicate(export).run_cpu(rows)
        want = host.run_cpu(rows, passes=t)
        swi = R.oracle([], "walk_distance/3", facts, rows, program_text=walk_text(k))
        for r, g, w, o in zip(rows, got, want, swi):
            self.assertFalse(w.get("resumable", False), (r, w))       # t passes suffice
            strip = lambda d: {x: v for x, v in d.items() if x not in ("passes", "resumable")}
            self.assertEqual(strip(g), strip(w), (opts, r))
            self.assertEqual(g.get("passes"), w.get("passes"), (opts, r))   # trips = passes used
            self.assertFalse(g.get("resumable", False))
            self.assertTrue(R.same_result(g, o), (opts, r, g, o))
        return got

    def test_parity_small_bound(self):
        parents = random_tree(40, 3)
        rows = [[a, b] for a in range(0, 42, 2) for b in range(1, 41, 3)]
        self.compare(parents, 6, rows)
        got = self.compare(parents, 6, rows, levels_per_pass=1)
        self.assertIn(19, [g.get("passes") for g in got])               # some finish on T

    def test_parity_with_a_size_limit(self):
        parents = random_tree(40, 5)
        rows = [[a, b] for a in range(1, 41, 3) for b in range(0, 42, 4)]
        self.compare(parents, 6, rows, max_ops=400)

    def test_depth_64_fixture(self):
        # [dot]: two depth-64 leaves under the root take 4 trips at L = 33,
        # which is T: a row can finish on T.
        parents, left, right = two_leaves(64)
        export = self.lower(parents, 64, in_kernel=True, trips=True)
        rp = R.RowPredicate(export)
        rows = [[left, right], [left, left], [left, 1], [right, 2], [0, 1]]
        got = rp.run_cpu(rows)
        self.assertEqual([g["outputs"] for g in got], [[128], [0], [64], [65], [0]])
        self.assertEqual([g.get("passes") for g in got[:4]],
                         [walk_passes(parents, a, b, 64, 33)[0] for a, b in rows[:4]])
        self.assertEqual(got[0]["passes"], 4)
        self.assertEqual(got[4]["bad"], 1)

    def test_capped_row_is_terminal(self):
        # [dot]: beside a row that finishes on T, a row that still wants a
        # trip at T ends incomplete and not resumable (no state, no resume).
        parents, left, right = two_leaves(64)
        export = self.lower(parents, 64, in_kernel=True, trips=True)
        export["loop"]["in_kernel"]["max_trips"] = 3       # one short for the fixture
        rp = R.RowPredicate(export)
        got = rp.run_cpu([[left, right], [left, 1]])
        self.assertEqual((got[0]["status"], got[0]["resumable"], got[0]["passes"]),
                         ("incomplete", False, 3))
        self.assertEqual((got[1]["outputs"], got[1]["passes"]), ([64], 3))   # needs exactly 3

    def test_paranoid_same_results(self):
        parents = random_tree(30, 2)
        rows = [[a, b] for a in range(0, 32, 3) for b in range(1, 31, 4)]
        export = self.lower(parents, 6, in_kernel=True, trips=True)
        plain = R.RowPredicate(export)
        paranoid = R.RowPredicate(export, paranoid=True)
        self.assertGreater(len(paranoid.prog.checks), len(plain.prog.checks))
        self.assertEqual(paranoid.run_cpu(rows), plain.run_cpu(rows))

    def test_go_zero_runs_one_trip(self):
        parents, left, right = two_leaves(64)
        rp = R.RowPredicate(self.lower(parents, 64, in_kernel=True, trips=True))
        inputs = {"in_1": float(left), "in_2": float(right)}
        for go, trips in ((1.0, 4), (0.0, 1)):
            vals, st, _v, _b = C.simulate_row(rp.prog, inputs={**inputs, "go": go},
                                              outputs=rp.kernel_outputs, init=rp.init,
                                              tables=rp.host_tables)
            self.assertEqual(vals[-1], trips)
            self.assertEqual(st, R.ROW_OK if go else R.ROW_INCOMPLETE)

    def test_back_edge_checks_and_copy(self):
        # The walk's unproved carried values are each site's phase and level
        # (§11.3); the copy covers exactly the declared state pairs.
        export = self.lower(DECL_TREE, 64, in_kernel=True)
        rp = R.RowPredicate(export)
        host = R.RowPredicate(self.lower(DECL_TREE, 64, passes=2))
        extra = rp.prog.checks[len(host.prog.checks):]
        self.assertEqual(sorted(c.context for c in extra),
                         sorted(f"s{i}_{f}_in" for i in (1, 2, 3) for f in ("phase", "level")))
        ir = rp.prog.ir
        b = [i for i, ins in enumerate(ir) if ins[0] == "bra"]
        self.assertEqual(len(b), 1)
        n = len(rp.state_in)
        copies = ir[b[0] - n - 1:b[0] - 1]
        cont = ir[b[0]][1]
        # Guarded on the back edge: dst = cont ? tmp : dst ([dot] on 8a9ab81).
        self.assertTrue(all(ins[0] == "selp" and ins[4] == ins[2] and ins[5] == cont
                            for ins in copies), copies[:2])
        loaded = {ins[2]: ins[1] for ins in ir if ins[0] == "ld_wire"}
        names = rp.prog.wire_names
        self.assertEqual({ins[2] for ins in copies},
                         {loaded[names.index(w)] for w in rp.state_in})
        self.assertEqual((rp.ptx.count("bra $LOOP;"), rp.ptx.count("$LOOP:")), (1, 1))


class SyntheticLoopTest(unittest.TestCase):
    """[dot]'s synthetic fixtures for note §11 (no SWI needed)."""

    WIRES = {"x": (-M, M, 0), "v": (-M, M, 0), "s_in": (0, 2, 0), "s_out": (-M, M, 0)}

    def test_latched_row_is_not_resumable(self):
        # A pass that latches (index_read out of range) with its sites
        # suspended: host passes no longer retry it, and the loop stops.
        ops = [{"op": "index_read", "out": "v", "table": "t", "index": "x"},
               {"op": "affine", "out": "s_out", "bias": 0, "terms": [{"w": 1, "x": "s_in"}]}]
        case, host, loop = synth_prog(self.WIRES, ops, {"t": ((0, 10), [5, 6, 7])})
        for x, resumable in ((1, 1.0), (5, 0.0)):
            vals, st, _v, _b = run_synth(host, case, {"x": x, "s_in": 0}, ["resumable"])
            self.assertEqual((vals, st), ([resumable], R.ROW_INCOMPLETE), x)
        vals, st, _v, _b = run_synth(loop, case, {"x": 5, "s_in": 0, "go": 1}, ["trips"])
        self.assertEqual((vals, st), ([1.0], R.ROW_INCOMPLETE))
        # In range it goes round until the cap, and ends incomplete there.
        vals, st, _v, _b = run_synth(loop, case, {"x": 1, "s_in": 0, "go": 1}, ["trips"])
        self.assertEqual((vals, st), ([5.0], R.ROW_INCOMPLETE))

    def test_invalid_carried_phase(self):
        # s_out = s_in + 1 leaves s_in's grid 0..2 on the third trip: the
        # back-edge check fails, with its own number, and no next trip runs.
        ops = [{"op": "affine", "out": "s_out", "bias": 1, "terms": [{"w": 1, "x": "s_in"}]}]
        case, host, loop = synth_prog(self.WIRES, ops)
        k = len(host.checks)
        self.assertEqual([(c.kind, c.context) for c in loop.checks[k:]], [("grid", "s_in")])
        vals, st, viol, bad = run_synth(loop, case, {"s_in": 0, "go": 1}, ["trips", "s_out"])
        self.assertEqual((st, viol, bad), (R.ROW_CHECK_FAILED, k, 3.0))
        self.assertEqual(vals, [3.0, 3.0])

    def test_state_kept_on_exit(self):
        # [dot] on 8a9ab81: an output that reads s_in gets the last trip's
        # s_in, not the s_out the copy would have proposed after it.
        ops = [{"op": "affine", "out": "s_out", "bias": 1, "terms": [{"w": 1, "x": "s_in"}]}]
        wires = dict(self.WIRES, s_in=(-M, M, 0))
        case, _host, loop = synth_prog(wires, ops, max_trips=3)
        vals, st, _v, _b = run_synth(loop, case, {"s_in": 0, "go": 1}, ["trips", "s_in", "s_out"])
        self.assertEqual((vals, st), ([3.0, 2.0, 3.0], R.ROW_INCOMPLETE))

    def test_trip_cap_is_exact(self):
        # [dot]: the f32 trip counter counts exactly up to 2^24.
        ops = [{"op": "affine", "out": "s_out", "bias": 0, "terms": [{"w": 1, "x": "s_in"}]}]
        _case, host, _loop = synth_prog(self.WIRES, ops)
        C.loop_program(host, [("s_in", "s_out")], max_trips=M)
        for bad in (M + 1, 0, 2.0):
            with self.assertRaises(ValueError, msg=str(bad)):
                C.loop_program(host, [("s_in", "s_out")], max_trips=bad)

    def test_pass_local_value_does_not_persist(self):
        # loc = loc + 1 reads loc's start value in every pass; if it carried
        # across trips it would count them.
        wires = dict(self.WIRES, loc=(-M, M, 0))
        ops = [{"op": "affine", "out": "loc", "bias": 1, "terms": [{"w": 1, "x": "loc"}]},
               {"op": "affine", "out": "s_out", "bias": 0, "terms": [{"w": 1, "x": "s_in"}]}]
        case, _host, loop = synth_prog(wires, ops, max_trips=4)
        vals, st, _v, _b = run_synth(loop, case, {"s_in": 0, "go": 1}, ["trips", "loc"])
        self.assertEqual((vals, st), ([4.0, 1.0], R.ROW_INCOMPLETE))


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

    def test_walk_and_incomplete(self):
        # Slice 3: an unrolled recursion, with incomplete rows in the batch.
        export = R.lower([], "walk_distance/3", tree_facts(DECL_TREE),
                         program_text=walk_text(2))
        rows = [[a, b] for a in range(-1, 10) for b in (0, 1, 4, 7, 8)]
        self.same_as_run_cpu(export, rows)
        export = R.lower([], "no_root_path/2", INCOMPLETE_FACTS, program_text=INCOMPLETE)
        self.same_as_run_cpu(export, [[x] for x in range(0, 11)])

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

    def test_rows_per_launch(self):
        # The same rows, split or not: a prior launch, host passes with a
        # retry of the rows still resumable, and the in-kernel loop.
        near = [[a, b, k] for a in (-1, 0, 1, 4, 7, 8) for b in (0, 2, 5, 9) for k in (0, 2)] + [[1, 2, M + 1]]
        walk = [[a, b] for a in range(0, 32, 3) for b in range(1, 31, 5)]

        def walker(**options):
            return R.lower([], "walk_distance/3", tree_facts(random_tree(30, 1)), program_text=walk_text(6),
                           options=options)

        for export, rows, cap in (
                (R.lower([DEFINITION, NEAR], "near/4", tree_facts(DECL_TREE)), near, {}),
                (walker(passes=2), walk, {"max_passes": 8}),
                (walker(passes=2, in_kernel=True, trips=True), walk, {})):
            x, results = torch.tensor(rows), {}
            for size in (None, 1, 7, len(rows) - 1, len(rows), len(rows) + 1):
                op, sizes = R.RowPredicateOp(export, rows_per_launch=size), []
                one = op._launch_rows
                op._launch_rows = lambda *a: (sizes.append([len(t) for t in a[:3]]), one(*a))[1]
                results[size] = op.checked(x, **cap)
                want = []
                for n in [len(rows)] * (2 if cap else 1) + (op.last_retried if cap else []):
                    want += [min(size or n, n - i) for i in range(0, n, size or n)]
                self.assertEqual(sizes, [[n] * 3 for n in want])
                for k in ("outputs", "bad", "status", "resumable"):
                    self.assertTrue(torch.equal(results[size][k], results[None][k]), (size, k))
            self.assertGreater(len(results[None]["status"].unique()) + int(results[None]["bad"].any()), 1)
            empty = R.RowPredicateOp(export, rows_per_launch=7)(x[:0])
            self.assertEqual([len(t) for t in empty], [0, 0, 0])
        for wrong in (0, -1, True, 16384.0, "16384"):
            with self.assertRaisesRegex(ValueError, "rows_per_launch"):
                R.RowPredicateOp(export, rows_per_launch=wrong)
            with self.assertRaisesRegex(ValueError, "rows_per_launch"):
                op.rows_per_launch = wrong
        self.assertEqual(op.rows_per_launch, len(walk) + 1)

    def test_rows_per_launch_seams(self):
        # The GPU check's own checks, on the simulator.
        path = REPO_ROOT / "examples" / "ptx_rows" / "gpu_check_rows_per_launch.py"
        done = subprocess.run([sys.executable, str(path), "--cpu"], capture_output=True, text=True)
        self.assertIn("ROWS_PER_LAUNCH_CPU PASS 3/3", done.stdout, done.stderr)


@unittest.skipUnless(HAVE_SWIPL and HAVE_TORCH, "needs swipl and torch")
class TorchStablePackTest(unittest.TestCase):
    """Note §10.7 through the op on CPU tensors: rows with no answer have
    zero columns, whatever their clauses stored."""

    def test_op(self):
        for pred, rows in PACK_CASES.items():
            want = R.oracle([], pred, PACK_FACTS, rows, program_text=PACK)
            op = R.RowPredicateOp(R.lower([], pred, PACK_FACTS, program_text=PACK))
            outs, bad, status = op(torch.tensor(rows, dtype=torch.int64))
            for row, o, b, s, w in zip(rows, outs.tolist(), bad.tolist(), status.tolist(), want):
                g = {"status": R.STATUS_NAMES[s], "bad": b, "outputs": op.rp.head_values(o)}
                self.assertTrue(R.same_result(g, w), (pred, row, g, w))
                if g["status"] != "ok" or b:
                    self.assertEqual(o, [0] * len(o), (pred, row))

    def test_checked_loops(self):
        # The calls GPU check 26 makes on lists beside a resumed recursion.
        for pred in ("list_depth/3", "depth_list/3"):
            rows = PACK_CASES[pred]
            want = R.oracle([], pred, PACK_FACTS, rows, program_text=PACK)
            for options, cap in (({"passes": 5}, {"max_passes": 5}),
                                 ({"passes": 2}, {"max_passes": 3}),
                                 ({"passes": 2, "in_kernel": True}, {}),
                                 ({"passes": 5, "in_kernel": True, "trips": True}, {})):
                op = R.RowPredicateOp(R.lower([], pred, PACK_FACTS, program_text=PACK,
                                              options=options))
                r = op.checked(torch.tensor(rows, dtype=torch.int64), **cap)
                for row, o, b, s, w in zip(rows, r["outputs"].tolist(), r["bad"].tolist(),
                                           r["status"].tolist(), want):
                    g = {"status": R.STATUS_NAMES[s], "bad": b, "outputs": op.rp.head_values(o)}
                    self.assertTrue(R.same_result(g, w), (pred, options, row, g, w))


@unittest.skipUnless(HAVE_SWIPL and HAVE_TORCH, "needs swipl and torch")
class TorchLoopTest(unittest.TestCase):
    """The op's looped passes on CPU tensors (the simulator): the no-sync
    call runs the fixed passes; the checked wrapper reruns only the rows
    still resumable."""

    def results(self, r):
        return [{"status": R.STATUS_NAMES[int(s)], "outputs": o, "bad": int(b),
                 "resumable": bool(res)}
                for o, b, s, res in zip(r["outputs"].tolist(), r["bad"].tolist(),
                                        r["status"].tolist(), r["resumable"].tolist())]

    def cpu(self, rp, rows, passes):
        out = []
        for g in rp.run_cpu(rows, passes=passes):
            g = dict(g)
            g.pop("passes", None)
            g.setdefault("resumable", False)
            out.append(g)
        return out

    def test_fixed_and_checked(self):
        parents = random_tree(30, 1)
        export = R.lower([], "walk_distance/3", tree_facts(parents), program_text=walk_text(6),
                         options={"passes": 2})
        op = R.RowPredicateOp(export)
        rows = [[a, b] for a in range(0, 32, 2) for b in range(1, 31, 3)]
        x = torch.tensor(rows)
        fixed = op.run(x)
        self.assertEqual(self.results(fixed), self.cpu(op.rp, rows, 2))
        resumable = int(fixed["resumable"].sum())
        self.assertGreater(resumable, 0)
        outs, bad, status = op(x)
        self.assertTrue(torch.equal(outs, fixed["outputs"]) and torch.equal(status, fixed["status"]))
        checked = op.checked(x, max_passes=3)
        self.assertEqual(self.results(checked), self.cpu(op.rp, rows, 3))
        self.assertEqual(op.last_retried[0], resumable)   # only those rows
        checked = op.checked(x, max_passes=8)
        self.assertFalse(bool(checked["resumable"].any()))

    def test_only_eligible_rows_are_rerun(self):
        # [dot] on c530cb9: an inexact weight between two resumable rows is
        # check_failed and never gathered for a retry.
        parents = [0] + list(range(1, 12))             # a chain, depth 11
        text = walk_text(16) + WEIGHTED
        export = R.lower([], "weighted_walk/4", tree_facts(parents), program_text=text,
                         options={"levels_per_pass": 5})
        op = R.RowPredicateOp(export)
        rows = [[12, 1, 2], [12, 1, M + 5], [12, 1, 3]]
        r = op.checked(torch.tensor(rows), passes=1, max_passes=6)
        self.assertEqual(op.last_retried[0], 2)
        got = self.results(r)
        self.assertEqual([g["status"] for g in got], ["ok", "check_failed", "ok"])
        self.assertEqual([g["outputs"] for g in got], [[22], [0], [33]])
        want = R.oracle([], "weighted_walk/4", tree_facts(parents), rows, program_text=text)
        self.assertEqual([R.same_result(g, w) for g, w in zip(got, want)], [True] * 3)
        with self.assertRaises(ValueError):
            op.checked(torch.tensor(rows), passes=4, max_passes=3)

    def test_depth_64_fixture(self):
        parents, left, right = two_leaves(64)
        export = R.lower([], "walk_distance/3", tree_facts(parents), program_text=walk_text(64),
                         options={"passes": 2})
        op = R.RowPredicateOp(export)
        x = torch.tensor([[left, right], [left, 1], [0, 1]])
        three = op.checked(x, max_passes=3)
        self.assertEqual(three["status"].tolist()[0], R.ROW_INCOMPLETE)
        self.assertEqual(three["resumable"].tolist(), [True, False, False])
        self.assertEqual(op.last_retried, [2])            # the bad row is never rerun
        four = op.checked(x, max_passes=4)
        self.assertEqual(four["outputs"].tolist(), [[128], [64], [0]])
        self.assertEqual(four["bad"].tolist(), [0, 0, 1])
        self.assertEqual(op.last_retried, [2, 1])


    def test_budget_checked_default(self):
        # Note §9.3: passes chosen by a limit default the checked wrapper to
        # max_passes_needed, so dot's fixture finishes without a cap given.
        parents, left, right = two_leaves(64)
        size2 = len(R.lower([], "walk_distance/3", tree_facts(parents), program_text=walk_text(64),
                            options={"passes": 2})["case"]["ops"])
        export = R.lower([], "walk_distance/3", tree_facts(parents), program_text=walk_text(64),
                         options={"max_ops": size2, "in_kernel": False})
        op = R.RowPredicateOp(export)
        rows = [[left, right], [left, 1], [2, 1]]
        x = torch.tensor(rows)
        r = op.checked(x)
        self.assertEqual(r["outputs"].tolist(), [[128], [64], [1]])
        self.assertFalse(bool(r["resumable"].any()))
        # A cap of 2 leaves exactly the rows the pass model says need more.
        short = op.checked(x, max_passes=2)
        need = [walk_passes(parents, a, b, 64, 33)[0] for a, b in rows]
        self.assertEqual(need, [4, 3, 1])
        self.assertEqual(short["resumable"].tolist(), [n > 2 for n in need])
        with self.assertRaises(ValueError):
            op.checked(x, max_passes=1)


@unittest.skipUnless(HAVE_SWIPL and HAVE_TORCH, "needs swipl and torch")
class TorchInKernelTest(unittest.TestCase):
    """Note §11: the op's in-kernel loop on CPU tensors (the simulator): one
    launch, the same rows as run_cpu, nothing resumable."""

    def test_walk(self):
        parents, left, right = two_leaves(64)
        export = R.lower([], "walk_distance/3", tree_facts(parents), program_text=walk_text(64),
                         options={"in_kernel": True, "trips": True})
        op = R.RowPredicateOp(export)
        rows = [[left, right], [left, 1], [0, 1], [2, 1]]
        r = op.run(torch.tensor(rows))
        self.assertEqual(r["outputs"].tolist(), [[128], [64], [0], [1]])
        self.assertEqual(r["bad"].tolist(), [0, 0, 1, 0])
        self.assertFalse(bool(r["resumable"].any()))
        self.assertIsNone(r["state"])
        self.assertEqual(op.last_trips.tolist()[:2], [4, 3])
        c = op.checked(torch.tensor(rows))
        self.assertTrue(torch.equal(c["outputs"], r["outputs"]))
        want = op.rp.run_cpu(rows)
        self.assertEqual([R.STATUS_NAMES[int(s)] for s in r["status"].tolist()],
                         [w["status"] for w in want])


@unittest.skipUnless(HAVE_SWIPL and shutil.which("ptxas"), "needs swipl and ptxas")
class PtxasTest(unittest.TestCase):
    def test_width_zero_assembles(self):
        for pred in WIDTH_ZERO:
            for pack in ("store", "select"):
                self.assemble(pair_lower(pred, {"list_pack": pack}), 3)

    def assemble(self, export, opt):
        self.assemble_text(R.RowPredicate(export).ptx, opt)

    def assemble_text(self, ptx, opt):
        with tempfile.TemporaryDirectory() as d:
            src = Path(d) / "k.ptx"
            src.write_text(ptx)
            subprocess.run(["ptxas", "-arch=sm_75", f"-O{opt}", str(src),
                            "-o", str(Path(d) / "k.cubin")], check=True)

    def test_assembles(self):
        export = R.lower([DEFINITION, NEAR], "near/4", tree_facts(DECL_TREE))
        for exp in (export, R.lower([], "weight/3", CASE_FACTS, program_text=CASES, options=IDS)):
            self.assemble(exp, 3)

    def test_unrolled_walk_assembles(self):
        # The depth-64 walk (about 5,700 ops), at the JIT level RowPredicateOp
        # uses for it: seconds at -O1, minutes at the default -O3.
        walk = R.lower([], "walk_distance/3", tree_facts(DECL_TREE), program_text=walk_text())
        self.assertGreater(len(walk["case"]["ops"]), R.LARGE_KERNEL_OPS)
        self.assemble(walk, 1)

    def test_pass_kernel_assembles(self):
        # Note §8: the depth-64 walk's pass kernel (33 levels per site).
        walk = R.lower([], "walk_distance/3", tree_facts(DECL_TREE), program_text=walk_text(),
                       options={"passes": 2})
        self.assemble(walk, 1)

    def test_aggregate_kernels_assemble(self):
        # Slice 4: an aggregate, and the generic tree_distance/3 at bound 16.
        self.assemble(R.lower([], "common/3", AGG_FACTS, program_text=AGG), 3)
        parents, _l, _r = two_leaves(16)
        td = R.lower([DEFINITION], "tree_distance/3", tree_facts(parents),
                     program_text=generic_td_text(16))
        self.assemble(td, 1)

    def test_list_read_kernels_assemble(self):
        # Note §10.8: a list output that is read, a read inside another
        # enumeration, and an element as the key of a looped site.
        for pred, options in (("listed/5", None), ("picked/2", None),
                              ("steps/2", {"passes": 2, "in_kernel": True})):
            self.assemble(R.lower([], pred, AGG_FACTS, program_text=LIST_READS, options=options), 3)

    def test_written_list_kernels_assemble(self):
        # Note §10.14: stores of constants, one of them past a width of 2, and
        # a row whose items are all settled before it runs.
        for pred in ("in_goals/8", "out_list/4", "out_pairs/3", "out_none/2", "settled/5"):
            for pack in ("store", "select"):
                self.assemble(written_lower(pred, {"list_pack": pack}), 3)
        self.assemble(written_lower("level_list/2", {"passes": 2, "in_kernel": True}), 3)

    def test_pair_and_fold_kernels_assemble(self):
        # Note §10.9: two columns stored per answer, folds, and a fold whose
        # result is the next key of the in-kernel loop.
        for pred, options in (("first_over/4", None), ("own_lists/2", None), ("who_reaches/2", None),
                              ("climb_first/2", {"passes": 2, "in_kernel": True})):
            self.assemble(item_lower(pred, options), 3)
        for pred, options in (("near_swapped/4", None), ("all_of_it/5", None), ("reaches/2", None),
                              ("chase/2", {"passes": 2, "in_kernel": True})):
            self.assemble(pair_lower(pred, options), 3)

    def test_helper_list_kernels_assemble(self):
        # Note §10.12: a list output from a helper of two clauses, lists in a
        # step's closure, and a helper's list before the call of a looped site.
        for pred, options in (("handed_out/3", None), ("handed_out/3", {"list_pack": "select"}),
                              ("in_closure/3", None), ("downhill/2", {"passes": 2, "in_kernel": True})):
            self.assemble(helper_lower(pred, options), 3)

    def test_carried_list_kernels_assemble(self):
        # Note §10.13: lists built at each level beside the one handed on, one
        # that is a list output, and one between two sites of the in-kernel loop.
        for pred, options in (("overlaps/3", None), ("kept/4", None),
                              ("between_sites/5", {"passes": 2, "in_kernel": True})):
            self.assemble(carried_lower(pred, options), 3)

    def test_list_kernels_assemble(self):
        # Note §10.7: guarded stores and the zero fill, also under the loop.
        store = {"op": "list_store", "list": "l", "at": "at", "value": "v", "when": "w"}
        prog = C.lower_circuit(store_case([ListStoreTest.L], [store, ListStoreTest.COUNT]))
        self.assemble_text(C.emit_row_ptx(prog, inputs=["at", "v", "w"],
                                          outputs=["n", "e1", "e2", "e3"], init={}), 3)
        for pred in PACK_CASES:
            self.assemble(R.lower([], pred, PACK_FACTS, program_text=PACK), 3)
        self.assemble(R.lower([], "list_depth/3", PACK_FACTS, program_text=PACK,
                              options={"passes": 2, "in_kernel": True}), 3)


if __name__ == "__main__":
    unittest.main()
