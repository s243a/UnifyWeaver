# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""CPU checks for meaning.py of examples/ptx_category_neighbours, on made-up vectors:
entropy by hand and by drawing, topics that don't depend on order, cuts of the smallest
size against trying every set, the pick's cost through descendants.pl as it is (plain
SWI, the oracle, the simulator and Python), and weights that are refused."""

import collections
import contextlib
import io
import itertools
import json
import math
import os
import random
import shutil
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "examples" / "ptx_category_neighbours"), str(REPO / "tests")]

import categories as C  # noqa: E402
import compare as Q  # noqa: E402
import cycle_cuts as K  # noqa: E402
import descendants as D  # noqa: E402
import encode_titles as E  # noqa: E402
import meaning as M  # noqa: E402
import meaning_run as R  # noqa: E402
import numpy as np  # noqa: E402
import test_ptx_category_descendants as spans  # noqa: E402
import test_ptx_category_neighbours as base  # noqa: E402


def made_up(g, seed=0, topics=3, size=5):
    """Random unit vectors and topics."""
    rng = np.random.default_rng(seed)
    return M.unit(rng.normal(size=(g.n, size))), rng.integers(0, topics, g.n).tolist()


def ids(g):
    return {name: i for i, name in enumerate(g.names, 1)}


def links(g, ks):
    return sorted(f"{g.names[g.links[k][0] - 1]} {g.names[g.links[k][1] - 1]}" for k in ks)     # child parent


class EntropyTest(unittest.TestCase):
    def test_by_hand(self):
        self.assertEqual([M.entropy(c) for c in ([], [7], [100])], [0, 0, 0])
        self.assertAlmostEqual(math.exp(M.entropy([25] * 4)), 4)
        self.assertAlmostEqual(M.entropy([3, 1]), -(0.75 * math.log(0.75) + 0.25 * math.log(0.25)))
        self.assertEqual(M.entropy([5, 1, 2]), M.entropy([2, 5, 1]))                 # to the last digit

    def test_at_equal_size_is_the_mean_over_every_draw(self):
        for counts in ([3, 2], [4, 1, 1], [2, 2, 2], [6], [1, 1, 1, 1]):
            things = [t for t, c in enumerate(counts) for _ in range(c)]
            for m in range(0, len(things) + 1):
                draws = [M.entropy(list(collections.Counter(d).values())) for d in itertools.combinations(things, m)]
                self.assertAlmostEqual(M.entropy_at(counts, m), sum(draws) / len(draws), places=12)

    def test_more_things_of_the_same_kinds_are_no_broader_at_equal_size(self):
        self.assertGreater(M.entropy([40, 40]), M.entropy([1]))
        self.assertAlmostEqual(M.entropy_at([4000, 4000], 2), M.entropy_at([400000, 400000], 2), places=4)

    def test_chain_diamond_empty_and_one_topic(self):
        # d and e lie below a on two paths and count once. Topic 1 is d's alone.
        g = base.graph("b a|c a|d b|d c|e d")
        i = ids(g)
        topic = [int(name == "d") for name in g.names]
        b = M.Below(g, topic)
        self.assertEqual(sorted(b.counts(b.bits(i["a"]))), [1, 3])
        self.assertEqual(b.counts(b.bits(i["e"])), [])
        self.assertEqual(M.entropy(b.counts(b.bits(i["d"]))), 0)                    # one topic below
        self.assertEqual([sum(b.counts(b.bits(v))) for v in range(1, g.n + 1)], D.spans(g.n, g.down)[1:])


class TopicsTest(unittest.TestCase):
    def test_the_same_whatever_the_order(self):
        rng = np.random.default_rng(1)
        x, titles = M.unit(rng.normal(size=(200, 6))), [f"t{i:03}" for i in range(200)]
        a = M.fit_topics(titles, x, 9)
        order = rng.permutation(200)
        b = M.fit_topics([titles[i] for i in order], x[order], 9)
        self.assertTrue((a == b).all())
        self.assertTrue(np.allclose(np.linalg.norm(a, axis=1), 1))
        self.assertEqual(sorted(set(M.topic_of(x, a))), list(range(9)))              # none empty

    def test_clear_groups_are_found(self):
        rng = np.random.default_rng(2)
        centre = np.eye(4)
        x = M.unit(np.repeat(centre, 10, axis=0) + 0.05 * rng.normal(size=(40, 4)))
        at = M.topic_of(x, M.fit_topics([f"{i:02}" for i in range(40)], x, 4))
        self.assertEqual([len(set(at[i:i + 10])) for i in range(0, 40, 10)], [1] * 4)
        self.assertEqual(len(set(at)), 4)

    def test_no_more_topics_than_different_titles(self):
        x = np.array([[1.0, 0], [1, 0], [0, 1]])
        self.assertEqual(len(M.fit_topics(["a", "b", "c"], x, 64)), 2)


class DirectionTest(unittest.TestCase):
    def test_the_link_is_taken_out(self):
        g = base.graph("b a|c b|d b|e a")
        b = M.Below(g, [0] * g.n)
        self.assertEqual([b.bits_without(k).bit_count() for k in range(4)], [1, 1, 1, 3])       # a without b has e

    def test_another_way_down_is_left_out(self):
        g = base.graph("b a|c b|c a")                                                # a > c, and a > b > c
        f = M.free_links(M.Below(g, [0] * g.n))
        self.assertEqual((links(g, f.links), f.another_way), (["b a", "c b"], 1))

    def test_links_in_a_group_are_never_used(self):
        g = base.graph("a b|b a|c a|d b")
        f = M.free_links(M.Below(g, [0] * g.n))
        self.assertEqual(links(g, f.links), ["c a", "d b"])

    def test_the_counts_are_those_of_the_design(self):
        """direction_counts.py has them from its own code."""
        import direction_counts
        g = C.load("wide_enwiki")
        f = M.free_links(M.Below(g, [0] * g.n))
        x, parents = direction_counts.differences(g)
        self.assertTrue(np.array_equal(f.size, x[:, 0]) and np.array_equal(f.parents, parents))
        self.assertEqual((len(f.links), f.another_way), (23749, 4087))
        self.assertFalse(f.topics.any() or f.equal.any())                            # one topic: nothing to add


class FitTest(unittest.TestCase):
    def test_settles_where_the_slope_is_zero(self):
        rng = np.random.default_rng(3)
        x = rng.normal(size=(4000, 2)) + [0.8, 0.3]
        w = M.fit(x)
        self.assertTrue(np.allclose(x.T @ (1 / (1 + np.exp(x @ w))), 0, atol=1e-5))
        self.assertTrue((w > 0).all())

    def test_refusals(self):
        rng = np.random.default_rng(4)
        x = rng.normal(size=(200, 2)) + 0.5
        for bad, why in ((np.where(x > 2, np.nan, x), "finite"), (np.c_[x[:, 0], 2 * x[:, 0]], "apart"),
                         (np.c_[x[:, 0], 0 * x[:, 0]], "apart"), (abs(x), "singular|settled"), (-x, "positive")):
            with self.assertRaisesRegex(M.NoFit, why):
                M.fit(bad)
        with self.assertRaisesRegex(M.NoFit, "no links"):
            M.fit(np.zeros((0, 2)))
        with self.assertRaisesRegex(M.NoFit, "settled"):
            M.fit(x, rounds=1)


class RankTest(unittest.TestCase):
    def test_half_for_a_tie(self):
        r = M.Rank([1, 2, 2, 5])
        self.assertEqual([float(r(v)) for v in (0, 1, 2, 3, 5, 9)], [0, 0.125, 0.5, 0.75, 0.875, 1])
        self.assertEqual(float(M.Rank([])(3)), 0.5)


class CutTest(unittest.TestCase):
    ARMS = [M.Weights(1, 0, 0), M.Weights(1, 0.7, 0.5), M.Weights(0, 1, 0.5), M.Weights(1, 0, 1)]

    def test_no_cycle_no_cut(self):
        g = base.graph("b a|c b|c a")
        m = M.Meaning(g, *made_up(g))
        self.assertEqual([m.cut(w).links for w in [None, *self.ARMS]], [[]] * 5)

    def test_two_filed_under_each_other(self):
        # a has three categories below it, b one: b belongs under a, whichever link is first.
        for text in ("a b|b a|c a|d a|e a|f b", "b a|a b|c a|d a|e a|f b"):
            g = base.graph(text)
            m = M.Meaning(g, *made_up(g))
            self.assertEqual(m.distance[0], m.distance[1])
            self.assertEqual(links(g, m.cut(M.Weights(1, 0, 0.5)).links), ["a b"])
            alone = m.cut(M.Weights(1, 0, 1))                                        # distance alone can't tell
            self.assertEqual((alone.links, alone.tied), (m.cut(None).links, [0]))

    def test_topics_decide_where_counts_tie(self):
        g = base.graph("b a|a b|c a|d a|e b|f b|z w")                                # z w: a difference of 0
        i = ids(g)
        topic = [0] * g.n
        topic[i["e"] - 1] = 1                                                        # b covers two topics, a one
        m = M.Meaning(g, made_up(g)[0], topic)
        self.assertEqual(m.cut(M.Weights(1, 0, 0)).tied, [0])
        for w in (M.Weights(1, 0.5, 0.5), M.Weights(0, 1, 0)):
            self.assertEqual((links(g, m.cut(w).links), m.cut(w).tied), (["b a"], []))

    def test_a_collapsed_tie_stays_and_is_reported(self):
        # Breadth differs, but every free link has the same difference, above both.
        g = base.graph("b a|a b|c a|d a|e b|f b")
        topic = [int(name == "e") for name in g.names]
        m = M.Meaning(g, made_up(g)[0], topic)
        got = m.cut(M.Weights(1, 0.5, 0))
        self.assertEqual((got.links, got.tied, got.collapsed), (m.cut(None).links, [0], [0]))
        self.assertEqual(m.cut(M.Weights(1, 0, 0)).collapsed, [])                    # counts really tie

    def test_distance_decides_where_breadth_ties(self):
        # Round a > b > c > a, nothing else below: the link between the two furthest apart goes.
        g = base.graph("b a|c b|a c")
        at = {"a": (1, 0), "b": (0.8, 0.6), "c": (0.6, 0.8)}
        m = M.Meaning(g, np.array([at[t] for t in g.names]), [0] * 3)
        g2 = base.graph("b a|c b|a c|x y|z y|y w")                                    # with links to rank against
        near = np.array([at.get(t, (1, 0) if t in "xy" else (0.7, 0.7)) for t in g2.names])
        self.assertEqual(links(g2, M.Meaning(g2, near, [0] * g2.n).cut(M.Weights(1, 0, 0.5)).links), ["a c"])
        self.assertEqual(m.cut(M.Weights(1, 0, 0.5)).tied, [0])                       # nothing to rank against

    def test_against_every_set(self):
        """On small random graphs: as few links as any set that leaves no cycle, and of
        those of that size the one with the lowest total, group by group."""
        cyclic = 0
        for seed in range(40):
            rng = random.Random(seed)
            n = 7
            some = list(dict.fromkeys((c, p) for c, p in ((rng.randint(1, n), rng.randint(1, n)) for _ in range(13))))
            g = C.Graph(f"random {seed}", [str(v) for v in range(1, n + 1)], some)
            m = M.Meaning(g, *made_up(g, seed))
            arcs, inside = m.below.arcs, sorted(m.below.inside)
            size = next(s for s in range(len(inside) + 1)
                        if any(K.acyclic(g.n, arcs, ks) for ks in itertools.combinations(inside, s)))
            sets = [ks for ks in itertools.combinations(inside, size) if K.acyclic(g.n, arcs, ks)]
            cyclic += size > 1
            for w in self.ARMS:
                keep, cut = m.keep(w), m.cut(w)
                self.assertTrue(K.acyclic(g.n, arcs, cut.links))
                self.assertEqual(len(cut.links), size)
                self.assertAlmostEqual(sum(keep[k] for k in cut.links), min(sum(keep[k] for k in ks) for ks in sets))
        self.assertGreater(cyclic, 10)

    def test_a_groups_own_links_do_not_count(self):
        # a and b reach each other, but only what lies outside is below them.
        g = base.graph("b a|a b|c a|d b|e d|f d")
        b, i = M.Below(g, [0] * g.n), ids(g)
        self.assertEqual({v: b.bits(i[v]) for v in "ab"},
                         {"a": 1 << i["c"], "b": 1 << i["d"] | 1 << i["e"] | 1 << i["f"]})

    def test_renumbering_changes_no_cut(self):
        for seed in range(12):
            g = base.random_graph(seed, n=10, links=22)
            h = C.shuffled(g, seed)
            v, t = made_up(g, seed)
            back = {new: old for old, new in h.relabel.items()}
            order = [back[i] - 1 for i in range(1, h.n + 1)]
            a, b = M.Meaning(g, v, t), M.Meaning(h, v[order], [t[i] for i in order])
            for w in self.ARMS:
                self.assertEqual(a.cut(w).links, b.cut(w).links)                      # places in the file's order

    def test_slices(self):
        """Counts alone, as the design has them, and the baseline as it was."""
        for name, groups, picks in (("wide_enwiki", 5, 14), ("wide_simplewiki", 3, 20)):
            g = C.load(name)
            m = M.Meaning(g, np.ones((g.n, 1)), [0] * g.n)
            first, counts = m.cut(None).links, m.cut(M.Weights(1, 0, 0)).links
            self.assertEqual(first, sorted(k for c in K.cuts(g.n, m.below.arcs) for k in c.links))
            self.assertEqual((len(first), len(counts)), (8, 8))
            self.assertEqual(sum(not set(c.links) <= set(counts) for c in m.cuts), groups)
            by = [Q.chosen(g, 32, K.spans_without(g.n, m.below.arcs, cut)) for cut in (first, counts)]
            self.assertEqual(Q.moved(*by), picks)


class PickTest(unittest.TestCase):
    def test_counts_alone_pick_the_fewest_descendants(self):
        for seed in range(15):
            g = base.random_graph(seed, n=14, links=30, hub=True)
            m = M.Meaning(g, *made_up(g, seed))
            cut = m.cut(None).links
            by = M.with_costs(g, m.costs(cut, 5, M.Shares(0, 1, 0))).reference(5).by_span
            for x, p in Q.chosen(g, 5, K.spans_without(g.n, m.below.arcs, cut)).items():
                self.assertEqual(by.closest(x)[0], p)

    def test_shares_by_hand(self):
        # x under p (1 other child, near) and q (2 others, far); y, z, w, u below them.
        g = base.graph("x p|y p|x q|z q|w q|u z")
        at = {"x": (1, 0), "p": (1, 0), "q": (0, 1), "y": (0, 1), "z": (0, 1), "w": (0, 1), "u": (0, 1)}
        m = M.Meaning(g, np.array([at[t] for t in g.names]), [int(t in "xw") for t in g.names])
        # Links to p: 0 and 1, to q: 2, 3, 4; z has an only child, so link 5 can't be picked.
        # Distances 0, 1, 1, 0, 0 rank .3, .8, .8, .3, .3; breadth 2 and 4 below, both of two topics.
        h = [M.entropy([1, 1]), M.entropy([2, 2])]
        self.assertAlmostEqual(*h)
        want = [0.5 * d + 0.25 * n + 0.25 * 0.5 for d, n in
                ((0.3, 0.2), (0.8, 0.2), (0.8, 0.7), (0.3, 0.7), (0.3, 0.7))]
        self.assertEqual(m.costs([], 3), [round(v * M.PARTS) for v in want] + [M.PARTS])

    def test_refuses_a_cut_that_leaves_a_cycle(self):
        g = base.graph("b a|a b|c a|d b")
        with self.assertRaisesRegex(ValueError, "cycle"):
            M.Meaning(g, *made_up(g)).costs([], 3)

    def test_coverage_is_the_baselines(self):
        for seed in range(10):
            g = D.with_spans(base.random_graph(seed, n=14, links=30, hub=True))
            m = M.Meaning(g, *made_up(g, seed))
            was, now = g.reference(3), M.with_costs(g, m.costs(m.cut(None).links, 3)).reference(3)
            for x in range(1, g.n + 1):
                a, b = was.want("near_span/4", [x]), now.want("near_span/4", [x])
                self.assertEqual(a if a[0] != C.FOUND else a[0], b if b[0] != C.FOUND else b[0])
                self.assertEqual(was.want("near/4", [x]), now.want("near/4", [x]))    # the control


@unittest.skipUnless(shutil.which("swipl"), "needs swipl")
class ParityTest(spans.ParityTest):
    """descendants.pl as it is, with a cost where the span was, on every row."""

    def costed(self, g, cap, seed):
        m = M.Meaning(g, *made_up(g, seed))
        return M.with_costs(g, m.costs(m.cut(None).links, cap))

    def test_picks(self):
        g = self.costed(base.graph(spans.PICKS), spans.CAP, 1)
        was = D.with_spans(g).reference(spans.CAP).by_span
        self.assertTrue(any(was.closest(x) != g.reference(spans.CAP).by_span.closest(x) for x in range(1, g.n + 1)))
        self.assertEqual(g.program(spans.CAP), D.with_spans(g).program(spans.CAP))    # only the facts differ
        self.check(g)

    def test_cycles_and_self_loops(self):
        g = C.Graph("random, with loops", [str(v) for v in range(1, 13)],
                    list(dict.fromkeys(spans.random_links(4, 12, 34))))
        self.check(self.costed(g, 8, 2), cap=8, oracle=False)

    def test_no_links(self):
        self.check(self.costed(C.Graph("no links", ["a", "b", "c"], []), spans.CAP, 3))

    test_gpu_job = None                    # the same kernels, run by the descendants' tests


class GateTest(unittest.TestCase):
    @staticmethod
    def free(rng, n, topics):
        """Links whose parent is broader in counts, and in topics if ``topics``."""
        size = rng.normal(0.5, 1, n)
        other = rng.normal(topics, 1, n)
        return M.Free(list(range(n)), np.arange(n) // 4, size, other, other / 2, 0)

    def test_topics_pass_only_if_they_add(self):
        rng = np.random.default_rng(5)
        for topics, want in ((1.0, True), (0.0, False)):
            got = R.gate(self.free(rng, 4000, topics), self.free(rng, 4000, topics), np.ones(4000, bool), 200)
            self.assertEqual(got["topics_pass"], want, got)

    def test_a_hair_is_decided_unrounded(self):
        rng = np.random.default_rng(8)
        fit = self.free(rng, 4000, 1.0)
        got = R.gate(fit, self.free(rng, 4000, 1.0), np.ones(4000, bool), 50)
        self.assertEqual(got["accepted_weights"], dict(zip(("size", "topics"), got["counts and topics"]["weights"])))
        self.assertNotEqual(got["counts and topics"]["weights"][1], round(got["counts and topics"]["weights"][1], 6))
        with mock.patch.object(R.np, "percentile", return_value=np.array([1e-12, 1.0])):
            self.assertTrue(R.gate(fit, fit, np.ones(4000, bool), 5)["topics_pass"])
        with mock.patch.object(R.np, "percentile", return_value=np.array([0.0, 1.0])):
            failed = R.gate(fit, fit, np.ones(4000, bool), 5)
        self.assertEqual((failed["topics_pass"], failed["accepted_weights"]), (False, {"size": 1.0, "topics": 0.0}))

    def test_no_links_to_score(self):
        f = self.free(np.random.default_rng(9), 40, 1)
        with self.assertRaisesRegex(M.NoFit, "score"):
            R.gate(f, f, np.zeros(40, bool))

    def test_it_repeats(self):
        a, b = (R.gate(self.free(np.random.default_rng(6), 400, 1), self.free(np.random.default_rng(7), 400, 1),
                       np.arange(400) % 3 > 0, 50) for _ in range(2))
        self.assertEqual(a, b)
        self.assertEqual(a["links"], 266)


class TitlesTest(unittest.TestCase):
    """The file of vectors, on a tiny pair of graphs."""

    def setUp(self):
        self.dir = Path(self.enterContext(tempfile.TemporaryDirectory()))
        for name in E.GRAPHS:
            folder = self.dir / "data" / "benchmark" / name
            folder.mkdir(parents=True)
            (folder / "category_parent.tsv").write_text(
                "child\tparent\n" + "".join(f"{c}\t{p}\n" for c, p in (("b_1", "a"), ("c", "a"), (name, "c"))))
        self.enterContext(mock.patch.object(C, "REPO", self.dir))
        self.clean = {"commit": "f" * 40, "changed_files": 0}
        self.enterContext(mock.patch.object(E, "git_head", lambda: dict(self.clean)))
        self.titles, self.path = E.all_titles(), self.dir / "t.npz"
        self.about = {"encoder": E.MODEL, "revision": E.REVISION, "prefix": E.PREFIX, "device": "cpu",
                      "files": {"model.safetensors": "0"}, "versions": {"torch": "2"}, "git": dict(self.clean)}
        self.vectors = M.unit(np.random.default_rng(0).normal(size=(len(self.titles), E.NUMBERS))).astype(np.float32)

    def test_a_planned_file_is_read_back(self):
        E.save(self.path, self.titles, self.vectors, self.about)
        titles, vectors, _ = E.load(self.path, planned=True)
        self.assertEqual(titles, ["a", "b_1", "c", "wide_enwiki", "wide_simplewiki"])
        self.assertTrue((vectors == self.vectors).all())

    def test_saved_wrong(self):
        """Consistent files that are not the plan's. Only the plan minds, but for the last five."""
        nan, long, short = self.vectors.copy(), self.vectors.copy(), self.vectors[:, :64]
        nan[0, 0], long[1] = np.nan, 2 * long[1]
        t, v = self.titles, self.vectors
        for why, titles, vectors, change, always in (
                ("encoder", t, v, {"encoder": "fake"}, False), ("revision", t, v, {"revision": "main"}, False),
                ("prefix", t, v, {"prefix": ""}, False), ("device", t, v, {"device": "cuda"}, False),
                ("numbers", t, short, {}, False), ("length", t, long, {}, False), ("files", t, v, {"files": {}}, False),
                ("versions", t, v, {"versions": {}}, False),
                ("clean", t, v, {"git": {"commit": "f", "changed_files": 1}}, False),
                ("finite", t, nan, {}, True), ("exactly", t[:-1], v[:-1], {}, True),
                ("exactly", t[::-1], v, {}, True), ("exactly", [*t[:-1], t[0]], v, {}, True),
                ("one vector", t, v[:-1], {}, True)):
            E.save(self.path, titles, vectors, {**self.about, **change})
            with self.assertRaisesRegex(E.BadTitles, why):
                E.load(self.path, planned=True)
            if always:
                with self.assertRaisesRegex(E.BadTitles, why):
                    E.load(self.path)
            else:
                E.load(self.path)

    def test_changed_afterwards(self):
        E.save(self.path, self.titles, self.vectors, self.about)
        with np.load(self.path) as z:
            was = dict(z)
        other = self.vectors.copy()
        other[2, 3] = np.nextafter(other[2, 3], 1, dtype=np.float32)
        about = json.loads(str(was["about"]))
        for why, change in (("vectors were changed", {"vectors": other}),
                            ("titles were changed", {"titles": np.array(["A", *self.titles[1:]])}),
                            ("32-bit", {"vectors": self.vectors.astype(np.float64)}),
                            ("other graphs", {"about": json.dumps({**about, "graphs": {}})})):
            np.savez(self.path, **{**was, **change})
            with self.assertRaisesRegex(E.BadTitles, why):
                E.load(self.path)

    def test_too_few_topics_or_another_commit(self):
        E.save(self.path, self.titles, self.vectors, self.about)
        with self.assertRaisesRegex(E.BadTitles, "5 topics"):                        # five titles
            R.Titles(self.path)
        self.assertEqual(R.Titles(self.path, exploratory=True).kind["k"], 5)
        with mock.patch.object(M, "TOPICS", 5):
            R.Titles(self.path, 5)
            self.clean["commit"] = "e" * 40
            with self.assertRaisesRegex(E.BadTitles, "commit"):
                R.Titles(self.path, 5)

    def test_changes_reads_the_gates_weights(self):
        E.save(self.path, self.titles, self.vectors, self.about)
        t = R.Titles(self.path, 3, exploratory=True)
        gate = {"kind": "gate", **t.kind, "topics_pass": True, "accepted_weights": {"size": 0.7, "topics": 0.3}}
        path = self.dir / "gate.json"

        def read(**change):
            path.write_text(json.dumps({**gate, **change}))
            return R.accepted(path, t)
        self.assertEqual(read(), M.Weights(0.7, 0.3))
        self.assertEqual(read(topics_pass=False, accepted_weights={"size": 1.0, "topics": 0.0}), M.Weights(1, 0))
        for why, change in (("did not pass", {"topics_pass": False}), ("another k", {"k": 64}),
                            ("exploratory", {"exploratory": False}), ("another centres", {"centres_sha256": "0"}),
                            ("other vectors", {"titles": {**t.about, "vectors_sha256": "0"}})):
            with self.assertRaisesRegex(E.BadTitles, why):
                read(**change)
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            R.main(["changes", str(self.path), "--exploratory"])                     # no gate, no weights

    def test_e5_stays_on_the_cpu_and_offline(self):
        """With stand-ins for the two libraries: what they are asked for."""
        folder, seen = self.dir / E.REVISION, {}
        folder.mkdir()
        (folder / "model.safetensors").write_bytes(b"weights")

        class Model:
            where = "cpu"

            def __init__(self, path, **how):
                seen.update(path=path, how=how, env={k: os.environ.get(k) for k in (
                    "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "CUDA_VISIBLE_DEVICES")})

            def parameters(self):
                return [types.SimpleNamespace(device=types.SimpleNamespace(type=self.where))]

            def encode(self, texts, **how):
                seen.update(texts=texts, encode=how)
                return np.ones((len(texts), 2), dtype=np.float32)
        hub = types.SimpleNamespace(snapshot_download=lambda name, **how: seen.update(name=name, hub=how) or str(folder))
        with mock.patch.dict(sys.modules, huggingface_hub=hub,
                             sentence_transformers=types.SimpleNamespace(SentenceTransformer=Model)), \
                mock.patch.dict(os.environ):
            _, about = E.e5(["Sound"], 8)
            Model.where = "cuda"
            with self.assertRaisesRegex(E.BadTitles, "cuda"):
                E.e5(["Sound"], 8)
            with mock.patch.object(E, "REVISION", "0" * 40), self.assertRaisesRegex(E.BadTitles, "pinned"):
                E.e5(["Sound"], 8)
        self.assertEqual((seen["name"], seen["texts"]), (E.MODEL, ["query: Sound"]))
        self.assertTrue(seen["hub"]["local_files_only"])
        self.assertEqual(seen["how"], {"device": "cpu", "trust_remote_code": False})
        self.assertEqual((seen["encode"]["device"], seen["encode"]["normalize_embeddings"]), ("cpu", True))
        self.assertEqual(seen["env"], {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "CUDA_VISIBLE_DEVICES": ""})
        self.assertEqual((about["device"], list(about["files"])), ("cpu", ["model.safetensors"]))


if __name__ == "__main__":
    unittest.main()
