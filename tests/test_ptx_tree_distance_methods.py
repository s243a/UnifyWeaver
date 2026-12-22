#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""tree_distance/3 on the method list (PTX_PREDICATE_BODIES.md §4,
``wam_circuit_py/ptx_named_methods.py``).

* the named kernel with ``deep=True``: a tree deeper than the bound is
  built, a row that reads a deep node is ``incomplete`` (builder), an
  unknown ID still decides the row first (``bad``), the ancestry chain
  answers every row, bsearch refuses such a tree, and with no deep node
  the builder's kernel is the one built without ``deep``;
* the plan: ``named(builder)``, ``parent_walk([])``, ``host(swi)``;
* the chain on the PTX simulator, against the addendum's definition
  (``tree_distance_row/3``): every row with nodes no deeper than the bound
  is answered by the named kernel, deeper rows by the parent walk up to
  its own bound, the rest by SWI; without ``host(swi)``, or past its
  inference limit, those rows stay ``incomplete``;
* the PyTorch op on CPU tensors: ``op(x)`` is the named kernel alone,
  ``op.checked(x)`` agrees with ``run_cpu``.

The plan's declarations and refusals are in
``tests/test_ptx_method_policy.pl``. GPU: examples/ptx_rows/gpu_check_tree_distance_methods.py.

Also: the chain's one input rule (``chain_id``: integral ints or floats
within ±2^24, anything else the unknown ID 0, before any tier), with the
named kernel first and with the walk first; the ancestry kernel sized by
the tree, not the bound; the walk's clauses in ``src`` (the example is a
copy) and carried in the plan.

    python3 -m unittest tests/test_ptx_tree_distance_methods.py -v
"""

from __future__ import annotations

import random
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src" / "unifyweaver" / "targets"))
sys.path.insert(0, str(REPO_ROOT / "tests"))

from wam_circuit_py import ptx_methods as PM  # noqa: E402
from wam_circuit_py import ptx_named_methods as NM  # noqa: E402
from wam_circuit_py import ptx_rows as R  # noqa: E402
from wam_circuit_py.ptx_codegen import ROW_INCOMPLETE, ROW_OK, simulate_row  # noqa: E402
from wam_circuit_py.ptx_tree_distance import build_kernel_source, prepare_tree  # noqa: E402
import test_ptx_rows as T  # noqa: E402


def decl(bound, methods=None):
    m = f", methods({methods})" if methods else ""
    return (f":- ptx_predicate(tree_distance/3, [inputs([a-node, b-node]), outputs([dist-int]),"
            f" tables([parent/2]), bound(max_depth({bound})){m}]).\n")


def chain_for(parents, bound, methods=None, options=None):
    facts = T.tree_facts(parents)
    p = PM.plan([], "tree_distance/3", facts, program_text=decl(bound, methods),
                options=options)
    return p, NM.NamedChain(p, options=options)


def sim(src, a, b):
    vals, st, _vi, _bd = simulate_row(src["prog"], inputs={"a": float(a), "b": float(b)},
                                      outputs=("dist", "bad"), init=src["init"],
                                      tables=src["host_tables"])
    return int(vals[0]), int(vals[1]), st


def deep_tree():
    """A depth-12 chain and a depth-5 branch under the root, 18 nodes."""
    parents = [0]
    prev = 1
    for _ in range(12):
        parents.append(prev)
        prev = len(parents)
    prev = 1
    for _ in range(5):
        parents.append(prev)
        prev = len(parents)
    return parents


class DeepKernelTest(unittest.TestCase):
    """The named kernel built on a tree deeper than its bound."""

    def test_refused_without_deep(self):
        with self.assertRaises(ValueError):
            prepare_tree(T.DECL_TREE, 1)
        t = prepare_tree(T.DECL_TREE, 1, deep=True)
        self.assertEqual(t["deep"], [0, 0, 0, 1, 1, 1, 1])
        self.assertEqual(t["tree_depth"], 3)

    def test_builder_rows(self):
        d = T.depths(T.DECL_TREE)
        for bound in (0, 1, 2):
            src = build_kernel_source(T.DECL_TREE, max_depth=bound, deep=True)
            full = build_kernel_source(T.DECL_TREE, max_depth=3)
            for a in range(-1, 9):
                for b in range(-1, 9):
                    dist, bad, st = sim(src, a, b)
                    known = 1 <= a <= 7 and 1 <= b <= 7
                    if known and max(d[a - 1], d[b - 1]) > bound:
                        self.assertEqual((dist, bad, st), (0, 0, ROW_INCOMPLETE), (bound, a, b))
                    else:
                        # Within the bound, or an unknown ID: the full tree's answer.
                        self.assertEqual((dist, bad, st), sim(full, a, b), (bound, a, b))
                        self.assertEqual(st, ROW_OK)

    def test_ancestry_answers_deep_rows(self):
        src = build_kernel_source(T.DECL_TREE, max_depth=1, lowering="ancestry", deep=True)
        full = build_kernel_source(T.DECL_TREE, max_depth=3, lowering="ancestry")
        for a in range(0, 9):
            for b in range(0, 9):
                self.assertEqual(sim(src, a, b), sim(full, a, b))

    def test_bsearch_refuses_a_deep_tree(self):
        with self.assertRaises(ValueError):
            build_kernel_source(T.DECL_TREE, max_depth=1, lowering="bsearch", deep=True)
        build_kernel_source(T.DECL_TREE, max_depth=3, lowering="bsearch", deep=True)

    def test_no_deep_node_same_kernel(self):
        a = build_kernel_source(T.DECL_TREE, max_depth=3)
        b = build_kernel_source(T.DECL_TREE, max_depth=3, deep=True)
        self.assertEqual(a["ptx"], b["ptx"])
        self.assertEqual(a["host_tables"], b["host_tables"])


@unittest.skipUnless(T.HAVE_SWIPL, "needs swipl")
class ChainTest(unittest.TestCase):
    """Each row is answered by the first method that can, and agrees with
    the addendum's definition."""

    def against_definition(self, parents, bound, rows, methods=None, walk_bound=None,
                           host=True):
        p, chain = chain_for(parents, bound, methods)
        got = chain.run_cpu(rows)
        valid, want = T.definition_rows(T.tree_facts(parents), rows)
        self.assertTrue(valid)
        d = T.depths(parents)
        n = len(parents)
        walk = walk_bound if walk_bound is not None else max(d)
        names = [m["method"] for m in chain.available]
        walk_name = next((m["method"] for m in chain.available if m["kind"] == "parent_walk"),
                         None)
        for r, g, w in zip(rows, got, want):
            known = all(1 <= x <= n for x in r)
            deepest = max(d[x - 1] for x in r) if known else -1
            if not known or deepest <= bound:
                self.assertEqual(g["method"], names[0], (r, g))
                self.assertEqual(T.as_definition(g), w, r)
            elif deepest <= walk:
                self.assertEqual(g["method"], walk_name, (r, g))
                self.assertEqual(T.as_definition(g), w, r)
            elif host:
                self.assertEqual(g["method"], names[-1], (r, g))
                self.assertEqual(T.as_definition(g), w, r)
            else:
                self.assertEqual(g["status"], "incomplete", (r, g))
        return p, got

    def test_decl_tree(self):
        ids = list(range(-1, 10))
        rows = [[a, b] for a in ids for b in ids]
        for bound in (0, 1, 2, 3):
            p, got = self.against_definition(T.DECL_TREE, bound, rows)
            used = {g["method"] for g in got}
            if bound < 3:
                self.assertEqual(used, {"named(builder)", "parent_walk([])"}, bound)
            else:
                self.assertEqual(used, {"named(builder)"})
                self.assertEqual(p["methods"][1]["status"], "skipped")

    def test_walk_bound_then_host(self):
        # Bound 3 on the kernel, 8 on the walk: the chain's deepest rows
        # (depth 9 to 12) reach SWI.
        parents = deep_tree()
        rows = [[a, b] for a in range(0, 20) for b in (1, 5, 9, 13, 14, 18)]
        _p, got = self.against_definition(
            parents, 3, rows,
            methods="[named(builder), parent_walk([max_depth(8)]), host(swi)]",
            walk_bound=8)
        self.assertEqual({g["method"] for g in got},
                         {"named(builder)", "parent_walk([max_depth(8)])", "host(swi)"})

    def test_without_host(self):
        parents = deep_tree()
        rows = [[13, 18], [13, 1], [5, 18], [2, 3]]
        _p, got = self.against_definition(
            parents, 3, rows, methods="[named(builder), parent_walk([max_depth(8)])]",
            walk_bound=8, host=False)
        self.assertEqual([g["status"] for g in got], ["incomplete", "incomplete", "ok", "ok"])

    def test_inference_limit(self):
        parents = deep_tree()
        p, chain = chain_for(parents, 3, "[named(builder), parent_walk([max_depth(8)]),"
                                         " host(swi, [inference_limit(30)])]")
        got = chain.run_cpu([[13, 1], [2, 3]])
        self.assertEqual([(g["status"], g["method"]) for g in got],
                         [("incomplete", "host(swi,[inference_limit(30)])"),
                          ("ok", "named(builder)")])

    def test_walk_unrolled_and_in_passes(self):
        parents = deep_tree()
        rows = [[a, b] for a in (1, 6, 9, 13) for b in (2, 13, 18, 19)]
        # Unrolled (a loop(_) option that is not in_kernel or passes: the
        # walk's own bound fits one pass), host passes, the in-kernel loop.
        for opts in ("[max_depth(12), loop(levels_per_pass(13))]",
                     "[max_depth(12), loop(passes(2))]",
                     "[max_depth(12), loop(in_kernel)]"):
            self.against_definition(parents, 3, rows,
                                    methods=f"[named(builder), parent_walk({opts}), host(swi)]",
                                    walk_bound=12)

    def test_random_tree(self):
        parents = T.random_tree(255, 7)
        rng = random.Random(5)
        rows = [[rng.randint(-2, 258), rng.randint(-2, 258)] for _ in range(200)]
        bound = max(T.depths(parents)) // 2
        self.against_definition(parents, bound, rows)

    def test_ancestry_first(self):
        # The ancestry chain is as wide as the tree: it answers every row,
        # so the walk is skipped.
        rows = [[a, b] for a in range(0, 9) for b in range(0, 9)]
        p, chain = chain_for(T.DECL_TREE, 1, "[named(ancestry), parent_walk([]), host(swi)]")
        self.assertEqual([m["status"] for m in p["methods"]], ["available", "skipped", "available"])
        self.assertEqual(p["methods"][1]["reason"], "no_row_left(named(ancestry))")
        got = chain.run_cpu(rows)
        _valid, want = T.definition_rows(T.tree_facts(T.DECL_TREE), rows)
        self.assertEqual([T.as_definition(g) for g in got], want)
        self.assertEqual({g["method"] for g in got}, {"named(ancestry)"})

    def test_ids_not_root_first(self):
        # Root 2: the named kernel is skipped and the walk goes first.
        facts = "root(2). parent(1, 2). parent(3, 1). parent(4, 3)."
        p = PM.plan([], "tree_distance/3", facts, program_text=decl(1))
        chain = NM.NamedChain(p)
        self.assertEqual(chain.device["method"], "parent_walk([])")
        got = chain.run_cpu([[4, 2], [1, 3], [5, 1]])
        self.assertEqual([T.as_definition(g) for g in got], ["dist(3)", "dist(1)", "bad(1)"])


# The chain's input rule ([dot] on #4566): integral values within ±2^24 are
# IDs, as ints or floats; anything else is the unknown ID 0, before any tier.
NAN = float("nan")
MIXED = [[9.0, 2.0], [4, 13.0], [13.0, 18], [2.0, 3], [2.5, 3], [13, 2.5], [NAN, 13], [13, NAN],
         [float("inf"), 1], [2 ** 25, 13], [13, -(2 ** 25)], [-3, 13], [13, 0.0],
         [True, 2], [1.0, 1.0]]


def as_ids(row):
    return [NM.chain_id(v) for v in row]


@unittest.skipUnless(T.HAVE_SWIPL, "needs swipl")
class InputRuleTest(unittest.TestCase):

    def test_chain_id(self):
        self.assertEqual([NM.chain_id(v) for v in (3, 3.0, -2.0, 2.5, NAN, float("inf"),
                                                  2 ** 24, 2 ** 24 + 1, float(2 ** 25),
                                                  True, "3", None)],
                         [3, 3, -2, 0, 0, 0, 2 ** 24, 0, 0, 0, 0, 0])

    def mixed(self, chain):
        got = chain.run_cpu(MIXED)
        want = chain.run_cpu([as_ids(r) for r in MIXED])
        self.assertEqual(got, want)
        return got

    def test_default_chain(self):
        # Shallow and deep rows with float IDs, fractions, NaN, out of range.
        _p, chain = chain_for(deep_tree(), 3, "[named(builder), parent_walk([max_depth(8)]),"
                                              " host(swi)]")
        got = self.mixed(chain)
        self.assertEqual({g["method"] for g in got},
                         {"named(builder)", "parent_walk([max_depth(8)])", "host(swi)"})
        self.assertEqual([T.as_definition(g) for g in got[4:]],
                         ["bad(1)", "bad(2)", "bad(1)", "bad(2)", "bad(1)", "bad(1)", "bad(2)",
                          "bad(1)", "bad(2)", "bad(1)", "dist(0)"])

    def test_walk_first(self):
        facts = "root(2). parent(1, 2). parent(3, 1). parent(4, 3)."
        p = PM.plan([], "tree_distance/3", facts, program_text=decl(1))
        chain = NM.NamedChain(p)
        self.assertEqual(chain.device["kind"], "parent_walk")
        got = chain.run_cpu([[4.0, 2], [4, 2.5], [NAN, 1], [3, 2 ** 25]])
        self.assertEqual([T.as_definition(g) for g in got],
                         ["dist(3)", "bad(2)", "bad(1)", "bad(2)"])


class AncestryMemoryTest(unittest.TestCase):
    def test_huge_bound_small_tree(self):
        # The ancestry chain is as wide as the tree: a declared bound of 10^9
        # prepares rows of width depth + 1, not 10^9 + 1 ([dot] on #4566).
        src = build_kernel_source(T.DECL_TREE, max_depth=10 ** 9, lowering="ancestry",
                                  deep=True)
        self.assertEqual(src["tree"]["width"], 4)
        self.assertEqual(len(src["tree"]["paths"]), 7 * 4)
        # The declared bound is still checked first ([dot]): no float, no negative.
        for bad in (1e9, 3.0, -1, True):
            with self.assertRaises(ValueError, msg=repr(bad)):
                build_kernel_source(T.DECL_TREE, max_depth=bad, lowering="ancestry", deep=True)

    @unittest.skipUnless(T.HAVE_SWIPL, "needs swipl")
    def test_planned(self):
        p, chain = chain_for(T.DECL_TREE, 10 ** 9, "[named(ancestry), host(swi)]")
        self.assertEqual(p["methods"][0]["status"], "available")
        got = chain.run_cpu([[4, 7], [5, 9]])
        self.assertEqual([T.as_definition(g) for g in got], ["dist(5)", "bad(2)"])


@unittest.skipUnless(T.HAVE_SWIPL, "needs swipl")
class WalkProgramTest(unittest.TestCase):
    def test_example_is_the_canonical_walk(self):
        # examples/ptx_rows/tree_walk.pl is a copy of the src one: same terms.
        src = REPO_ROOT / "src" / "unifyweaver" / "targets" / "ptx_tree_walk.pl"
        out = T.swi_direct("", "", f"read_file_to_terms('{src}', A, []), "
                                   f"read_file_to_terms('{T.WALK}', B, []), "
                                   f"( A =@= B -> O = same ; O = differ )")
        self.assertEqual(out, ["same"])

    def test_plan_carries_the_text(self):
        p, chain = chain_for(deep_tree(), 3, "[named(builder), parent_walk([max_depth(8)]),"
                                             " host(swi)]")
        text = p["walk"]["program_text"]
        self.assertIn("walk_distance", text)
        self.assertIn("max_depth(8)", text)
        self.assertNotIn("program", p["walk"])


@unittest.skipUnless(T.HAVE_SWIPL and R.HAVE_TORCH, "needs swipl and torch")
class OpTest(unittest.TestCase):
    def test_op_and_checked(self):
        torch = R.torch
        parents = deep_tree()
        _p, chain = chain_for(parents, 3, "[named(builder), parent_walk([max_depth(8)]),"
                                          " host(swi)]")
        op = NM.NamedChainOp(chain)
        rows = [[a, b] for a in (-1, 0, 1, 4, 6, 9, 13, 19) for b in (1, 5, 9, 13, 18)]
        x = torch.tensor(rows, dtype=torch.int64)
        outs, bad, status = op(x)
        named = chain.named_rows("named(builder)", rows)
        self.assertEqual([R.STATUS_NAMES[int(s)] for s in status], [g["status"] for g in named])
        self.assertEqual(outs[:, 0].tolist(), [g["outputs"][0] for g in named])
        r = op.checked(x)
        want = chain.run_cpu(rows)
        got = [{"status": R.STATUS_NAMES[int(s)], "bad": int(b), "outputs": [int(o[0])],
                "method": op.method_names[int(m)]}
               for s, b, o, m in zip(r["status"], r["bad"], r["outputs"], r["method"])]
        self.assertEqual(got, want)


    def test_float_tensor(self):
        # The same float tensor in both: shallow rows on the named kernel,
        # deep rows through the walk and SWI, invalid values bad.
        torch = R.torch
        for parents, methods in ((deep_tree(), "[named(builder), parent_walk([max_depth(8)]),"
                                               " host(swi)]"),):
            _p, chain = chain_for(parents, 3, methods)
            op = NM.NamedChainOp(chain)
            rows = [[float(v) for v in r] for r in MIXED]   # (True reads 1.0 here)
            x = torch.tensor(rows, dtype=torch.float64)
            r = op.checked(x)
            want = chain.run_cpu(rows)
            got = [{"status": R.STATUS_NAMES[int(s)], "bad": int(b), "outputs": [int(o[0])],
                    "method": op.method_names[int(m)]}
                   for s, b, o, m in zip(r["status"], r["bad"], r["outputs"], r["method"])]
            self.assertEqual(got, want)

    def test_float_tensor_walk_first(self):
        torch = R.torch
        facts = "root(2). parent(1, 2). parent(3, 1). parent(4, 3)."
        p = PM.plan([], "tree_distance/3", facts, program_text=decl(1))
        chain = NM.NamedChain(p)
        op = NM.NamedChainOp(chain)
        rows = [[4.0, 2.0], [4.0, 2.5], [NAN, 1.0], [3.0, float(2 ** 25)]]
        outs, bad, status = op(torch.tensor(rows, dtype=torch.float32))
        self.assertEqual([(int(s), int(b), int(o[0])) for s, b, o in zip(status, bad, outs)],
                         [(R.STATUS_CODES["ok"], 0, 3), (R.STATUS_CODES["ok"], 2, 0),
                          (R.STATUS_CODES["ok"], 1, 0), (R.STATUS_CODES["ok"], 2, 0)])


if __name__ == "__main__":
    unittest.main()
