# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""CPU checks for the descendant counts of examples/ptx_category_neighbours:
the spans against a separate walk, descendants.pl on every row of small graphs
against plain SWI, the oracle, the simulator and Python, the control's programs
and kernels as they were, and the smallest cuts against trying every set."""

import collections
import itertools
import json
import random
import shutil
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "examples" / "ptx_category_neighbours"), str(REPO / "tests")]

import categories as C  # noqa: E402
import compare as M  # noqa: E402
import cycle_cuts as K  # noqa: E402
import descendants as D  # noqa: E402
import run  # noqa: E402
import test_ptx_category_neighbours as base  # noqa: E402

CONTROL = ("closest/3", "near/4", "near3/8")
SPAN = ("closest_span/3", "near_span/4", "near3_span/8")
CAP = 3


def graph(text):
    return D.with_spans(base.graph(text))


def named(g, order):
    return {name: order[i] for i, name in enumerate(g.names, 1)}


def random_links(seed, n, links, loops=True):
    rng = random.Random(seed)
    return [(rng.randint(1, n), p) if loops else (c, p)
            for c, p in (rng.sample(range(1, n + 1), 2) for _ in range(links))]


# x's parents: "few" has 2 children and 6 categories below it, "many" 3 and 3,
# "also" 3 and 3 too but comes later, "big" over CAP, "one" an only child.
# m and k are on a cycle; o has only parents over CAP, big (4) and huge (5).
PICKS = """x few|y few|y1 y|y2 y|y3 y|y4 y3|x many|a many|b many|x also|a also|c also
x big|a big|b big|o big|x one|o huge|h1 huge|h2 huge|h3 huge|h4 huge
m k|k m|x k|b m|solo single|m2 m"""


class SpanTest(unittest.TestCase):
    """Child then parent, as in the data; spans are of the categories below."""

    def spans(self, text, want):
        g = graph(text)
        self.assertEqual(g.span, D.walked_spans(g.n, g.down))
        self.assertEqual(named(g, g.span), want)

    def test_chain(self):
        self.spans("b a|c b|d c", {"a": 3, "b": 2, "c": 1, "d": 0})

    def test_diamond_counts_the_bottom_once(self):
        self.spans("b a|c a|d b|d c|e d", {"a": 4, "b": 2, "c": 2, "d": 1, "e": 0})

    def test_disconnected(self):
        self.spans("b a|d c|e c", {"a": 1, "b": 0, "c": 2, "d": 0, "e": 0})

    def test_isolated(self):
        self.assertEqual(D.spans(4, {1: [3]}), [0, 1, 0, 0, 0])
        self.assertEqual(D.walked_spans(4, {1: [3]}), [0, 1, 0, 0, 0])

    def test_empty(self):
        self.assertEqual((D.spans(0, {}), D.walked_spans(0, {}), D.components(0, {})), ([0], [0], []))
        self.assertEqual(D.spans(2, {}), [0, 0, 0])

    def test_self_loop_adds_nothing(self):
        self.spans("a a|b a|b b", {"a": 1, "b": 0})

    def test_cycle_members_tie(self):
        # p, q and r go round. p leads to s and t, q to t and u: three in all.
        self.spans("q p|r q|p r|s p|t p|t q|u q|p top|v u",
                   {"p": 4, "q": 4, "r": 4, "s": 0, "t": 0, "u": 1, "v": 0, "top": 7})

    def test_two_cycles_over_shared_ground(self):
        # {a, b} is over {c, d} and over e, which c also leads to.
        self.spans("b a|a b|d c|c d|c a|c b|e b|e c|f e",
                   {"a": 4, "b": 4, "c": 2, "d": 2, "e": 1, "f": 0})

    def test_components(self):
        for seed in range(60):
            n = 9
            down = collections.defaultdict(list)
            for c, p in random_links(seed, n, seed % 20):
                down[p].append(c)
            comps = D.components(n, down)
            self.assertEqual(sorted(v for comp in comps for v in comp), list(range(1, n + 1)))
            at = {v: i for i, comp in enumerate(comps) for v in comp}
            below = {v: D.walk(v, down) for v in range(1, n + 1)}
            for v, w in itertools.product(below, below):
                self.assertEqual(at[v] == at[w], w in below[v] and v in below[w])
                if w in below[v]:
                    self.assertGreaterEqual(at[v], at[w])                      # children first
            self.assertEqual(D.spans(n, down), D.walked_spans(n, down), seed)

    def test_a_long_chain_and_a_long_cycle(self):
        n = 5000                                                               # no recursion
        chain = {v: [v + 1] for v in range(1, n)}
        self.assertEqual(D.spans(n, chain)[1:4], [n - 1, n - 2, n - 3])
        self.assertEqual(set(D.spans(n, {**chain, n: [1]})), {0})

    def test_slices(self):
        """The numbers of dot's exploration of d554405b3, CAP = 32."""
        for name, eligible, several, moved, vision, ai in (
                ("wide_enwiki", 11562, 5482, 1205, (6, 1442), (7, 601)),
                ("wide_simplewiki", 9105, 5513, 1090, (6, 1363), None)):
            g = D.with_spans(C.load(name))
            self.assertEqual(g.span, D.walked_spans(g.n, g.down))
            children = [g.size.get(v, 0) for v in range(g.n + 1)]
            a, b = M.chosen(g, 32, children), M.chosen(g, 32, g.span)
            self.assertEqual((len(a), len(b), M.moved(a, b)), (eligible, eligible, moved))
            self.assertEqual(sum(len(D.eligible(g, 32, x)) > 1 for x in a), several)
            ids = {v: i for i, v in enumerate(g.names, 1)}
            for parent, want in (("Vision", vision), ("Artificial_intelligence_engineering", ai)):
                if want:
                    self.assertEqual((g.size[ids[parent]], g.span[ids[parent]]), want)
            if ai:
                ai = ids["Artificial_intelligence_engineering"]
                self.assertEqual((a[ids["Machine_learning"]], b[ids["Machine_learning"]]), (ai, ai))
                self.assertEqual((a[ids["Computer_vision"]], b[ids["Computer_vision"]]), (ids["Vision"], ai))


class SelectorTest(unittest.TestCase):
    def test_known_answers(self):
        g = graph(PICKS)
        i = {name: k for k, name in enumerate(g.names, 1)}
        ref, was = g.reference(CAP), C.Reference(g, CAP)
        self.assertEqual([(g.size[i[p]], g.span[i[p]]) for p in ("few", "many", "also", "big", "one")],
                         [(2, 6), (3, 3), (3, 3), (4, 4), (1, 1)])
        self.assertEqual(ref.want("near/4", [i["x"]]), [C.FOUND, i["y"], 2])            # the control
        self.assertEqual(ref.want("closest_span/3", [i["x"]]), [i["many"], 3])          # ties with also: first
        self.assertEqual(ref.want("near_span/4", [i["x"]]), [C.FOUND, i["a"], 3])
        self.assertEqual(ref.want("near3_span/8", [i["x"]])[:2], [C.FOUND, i["a"]])
        # No eligible parent: the status and the size are the control's.
        self.assertEqual(ref.want("near_span/4", [i["o"]]), [C.TOO_WIDE, 0, 4])
        self.assertIsNone(ref.want("closest_span/3", [i["o"]]))
        self.assertEqual(ref.want("near_span/4", [i["solo"]]), [C.NONE, 0, 0])          # an only child
        self.assertEqual(ref.want("near_span/4", [i["big"]]), [C.NONE, 0, 0])           # no parent
        for x in range(1, g.n + 1):
            self.assertEqual(ref.want("near/4", [x]), was.want("near/4", [x]))

    def test_fact_order_breaks_a_tie(self):
        links = "a p|b p|x p|c q|d q|x q"
        for order, want in ((links, "p"), ("|".join(reversed(links.split("|"))), "q")):
            g = graph(order)
            p, _ = g.reference(CAP).want("closest_span/3", [g.names.index("x") + 1])
            self.assertEqual(g.names[p - 1], want)

    def test_same_rows_are_answered(self):
        # Which rows are found, empty or over CAP never depends on the order.
        for seed in range(20):
            g = D.with_spans(base.random_graph(seed, n=14, links=30, hub=True))
            ref = g.reference(CAP)
            for x in range(1, g.n + 1):
                a, b = ref.want("near/4", [x]), ref.want("near_span/4", [x])
                self.assertEqual(a[0], b[0])
                if a[0] != C.FOUND:
                    self.assertEqual(a, b)

    def test_the_control_is_untouched(self):
        # The program and facts are byte for byte those of #4639's GPU run.
        records = [json.loads(l) for l in (REPO / "examples" / "ptx_category_neighbours" / "results"
                                           / "gpu.jsonl").read_text().splitlines()]
        for name in ("wide_enwiki", "wide_simplewiki"):
            g = C.load(name)
            was = next(r["sha256"] for r in records if (r["data"], r["variant"]) == (name, "real"))
            self.assertEqual((run.digest(g.program(32)), run.digest(g.facts(32))), (was["program"], was["facts"]))
            h = D.with_spans(g)
            self.assertTrue(h.program(32).startswith(g.program(32)) and h.facts(32).startswith(g.facts(32)))


@unittest.skipUnless(shutil.which("swipl"), "needs swipl")
class ParityTest(unittest.TestCase):
    """Every predicate on every row, unknown IDs included."""

    def check(self, g, cap=CAP, oracle=True):
        ref, preds = g.reference(cap), CONTROL + SPAN
        low = run.lower(g, cap, preds)
        rows = [[x] for x in range(0, g.n + 2)]                                # 0 and N + 1 are none
        good = [r for r in rows if not run.bad_input(g, r)]
        for p in preds:
            want = [run.expect(g, ref, p, r) for r in rows]
            self.assertIn("rp", low[p], low[p])
            rp = low[p]["rp"]
            results = [rp.run_cpu(rows)]
            if oracle:
                results.append(run.R.oracle([], p, low["facts"], rows, program_text=low["text"]))
            for got in results:
                for r, a, b in zip(rows, got, want, strict=True):
                    self.assertTrue(run.T.same(a, b), (g.name, p, r, a, b))
            self.assertEqual(run.swi_all(g, cap, p, good)["answers"], [ref.want(p, r) for r in good], p)
            # The kernel's own columns, status and violation, before a cast or a mask.
            for r, w, k in zip(rows, want, run.kernel_inputs(g, rows)):
                cols, status, violation, _ = run.simulated(rp, k)
                if not w["bad"]:
                    self.assertEqual((status, violation), (run.R.STATUS_CODES[w["status"]], run.R.NO_VIOLATION), (p, r))
                    if w["status"] == "ok":
                        self.assertEqual(cols, [*w["outputs"], 0], (p, r))
        return low

    def test_picks(self):
        g = graph(PICKS)
        low = self.check(g)
        # The control's kernels don't change with the clauses and facts beside them.
        alone = run.lower(C.Graph(g.name, g.names, g.links), CAP, CONTROL)
        for p in CONTROL:
            self.assertEqual(alone[p]["export"], low[p]["export"], p)

    def test_cycles_and_self_loops(self):
        g = D.with_spans(C.Graph("random, with loops", [str(v) for v in range(1, 13)],
                                 list(dict.fromkeys(random_links(4, 12, 34)))))
        self.assertTrue(any(c == p for c, p in g.links))
        self.assertTrue(any(len(comp) > 2 for comp in D.components(g.n, g.down)))
        ref = g.reference(8)
        self.assertTrue(any(ref.want("closest_span/3", [x]) != ref.want("near/4", [x]) and
                            ref.by_span.closest(x) and ref.by_span.closest(x) != ref.closest(x, 2)
                            for x in range(1, g.n + 1)))
        self.check(g, cap=8, oracle=False)

    def test_no_links(self):
        self.check(D.with_spans(C.Graph("no links", ["a", "b", "c"], [])))

    @unittest.skipUnless(run.R.HAVE_TORCH, "needs torch")
    def test_gpu_job(self):
        g = graph(PICKS)
        for group in run.GROUPS["descendants"]:
            low = run.lower(g, CAP, group)
            job = run.gpu_job(g, CAP, {p: low[p]["export"] for p in group}, [4], 1, 2)
            res = run.run_job(job, 300, dry_run=True)
            self.assertNotIn("error", res)
            for p in group:
                self.assertEqual((res["preds"][p]["wrong"], res["preds"][p]["raw_wrong"]), (0, 0))


class CutTest(unittest.TestCase):
    """Arcs here are (parent, child)."""

    def test_against_every_set(self):
        sizes = collections.Counter()
        for seed in range(150):
            n = 3 + seed % 4
            arcs = [(p, c) for c, p in random_links(seed, n, 4 + seed % 8, loops=seed % 3 == 0)]
            cuts = K.cuts(n, arcs)
            found = sorted(k for one in cuts for k in one.links)
            best = next([list(ks) for ks in itertools.combinations(range(len(arcs)), size)
                         if K.acyclic(n, arcs, ks)] for size in range(len(arcs) + 1)
                        if any(K.acyclic(n, arcs, ks) for ks in itertools.combinations(range(len(arcs)), size)))
            every = sorted(sorted(itertools.chain(*sets)) for sets in itertools.product(*(c.optimal for c in cuts)))
            self.assertEqual(every, sorted(best), seed)                        # all of them, once each
            self.assertEqual(found, min(best), seed)
            self.assertEqual(sum(c.gap for c in cuts), 0)
            dfs = K.dfs_cut(n, arcs)
            self.assertTrue(K.acyclic(n, arcs, dfs))
            self.assertGreaterEqual(len(dfs), len(found))
            sizes[len(found), len(dfs) > len(found)] += 1
        self.assertTrue(any(size > 2 for size, _ in sizes))
        self.assertTrue(any(more for _, more in sizes))                        # depth first is not always best

    def test_acyclic(self):
        self.assertTrue(K.acyclic(0, []) and K.acyclic(3, [(1, 2), (1, 3), (2, 3)]))
        self.assertFalse(K.acyclic(1, [(1, 1)]) or K.acyclic(3, [(1, 2), (2, 1)]))
        self.assertTrue(K.acyclic(3, [(1, 2), (2, 1)], [1]))

    def test_links_between_components_stay(self):
        arcs = [(1, 2), (2, 1), (2, 3), (3, 4), (4, 5), (5, 3), (1, 5), (6, 6), (6, 1)]
        cuts = K.cuts(6, arcs)
        self.assertEqual([one.nodes for one in cuts], [[1, 2], [3, 4, 5], [6]])
        self.assertEqual([one.links for one in cuts], [[0], [3], [7]])
        cut = {k for one in cuts for ks in one.optimal for k in ks} | set(K.dfs_cut(6, arcs))
        self.assertFalse({2, 6, 8} & cut)

    def test_repeated_links_all_go(self):
        self.assertEqual(K.cuts(2, [(1, 2), (1, 2), (2, 1)])[0].links, [2])

    def test_out_of_steps(self):
        # Every category over every other: 10 of the 20 links have to go, one of each two.
        arcs = [(p, c) for p in range(1, 6) for c in range(1, 6) if p != c]
        one, = K.cuts(5, arcs, max_steps=1)
        self.assertIsNone(one.optimal)
        self.assertTrue(K.acyclic(5, arcs, one.links))                         # still a cut
        self.assertEqual(one.gap, len(one.links) - one.lower)
        done, = K.cuts(5, arcs)
        self.assertEqual((len(done.links), len(done.optimal), done.gap), (10, 120, 0))      # one for each order
        self.assertLessEqual(one.lower, 10)

    def test_a_cut_tells_a_cycles_members_apart(self):
        arcs = [(1, 2), (2, 3), (3, 1), (3, 4)]
        self.assertEqual(D.spans(4, {1: [2], 2: [3], 3: [1, 4]}), [0, 1, 1, 1, 0])
        cut = K.cuts(4, arcs)[0].links
        self.assertEqual((cut, K.spans_without(4, arcs, cut)), ([0], [0, 0, 3, 2, 0]))
        self.assertEqual(K.spans_without(4, arcs, []), [0, 1, 1, 1, 0])

    def test_slices(self):
        for name, parts, dfs in (("wide_enwiki", {2: [1] * 5, 3: [1], 5: [1, 1]}, 8),
                                 ("wide_simplewiki", {2: [1], 3: [1], 4: [1], 6: [2], 35: [3]}, 15)):
            g = C.load(name)
            arcs = [(p, c) for c, p in g.links]
            cuts = K.cuts(g.n, arcs)
            got = collections.defaultdict(list)
            for one in cuts:
                got[len(one.nodes)].append(len(one.links))
                self.assertEqual((one.gap, one.disjoint_cycles), (0, len(one.links)))      # proved twice
            self.assertEqual((dict(got), len(K.dfs_cut(g.n, arcs))), (parts, dfs))
            self.assertTrue(K.acyclic(g.n, arcs, [k for one in cuts for k in one.links]))


class CompareTest(unittest.TestCase):
    def test_pairs(self):
        a, b = [0, 1, 2, 3, 3], [0, 5, 9, 7, 7]
        self.assertEqual(M.pairs(a, b, [[1, 2, 3, 4]]), {"same": 3, "opposite": 2, "tied": 1})
        self.assertEqual(M.pairs(a, b, [[1, 2], [3, 4], [2]]), {"same": 1, "opposite": 0, "tied": 1})

    def test_moved(self):
        g = graph(PICKS)
        children = [g.size.get(v, 0) for v in range(g.n + 1)]
        a, b = M.chosen(g, CAP, children), M.chosen(g, CAP, g.span)
        ref = g.reference(CAP)
        self.assertEqual(set(a), set(b))
        for x in range(1, g.n + 1):
            for picks, pred, one in ((a, "near/4", ref), (b, "near_span/4", ref.by_span)):
                self.assertEqual(x in picks, ref.want(pred, [x])[0] == C.FOUND)
                if x in picks:
                    self.assertEqual(picks[x], one.closest(x, 2)[0])
        self.assertGreater(M.moved(a, b), 0)


if __name__ == "__main__":
    unittest.main()
