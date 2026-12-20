#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Slices 2 and 3 of PTX_PREDICATE_BODIES.md: row kernels compiled from clauses.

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

    def test_aggregate(self):
        # Without the named method, tree_distance/3 would be inlined: its
        # recursions unroll (slice 3), but its aggregates are slice 4.
        text = (NEAR.read_text().replace(":- ptx_named(tree_distance/3).", ""))
        with self.assertRaises(R.Refused) as cm:
            R.lower([DEFINITION], "near/4", tree_facts(DECL_TREE), program_text=text,
                    options={"ids": 7})
        self.assertIn("not_in_this_slice(aggregate)", str(cm.exception))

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


@unittest.skipUnless(HAVE_SWIPL and shutil.which("ptxas"), "needs swipl and ptxas")
class PtxasTest(unittest.TestCase):
    def assemble(self, export, opt):
        ptx = R.RowPredicate(export).ptx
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


if __name__ == "__main__":
    unittest.main()
