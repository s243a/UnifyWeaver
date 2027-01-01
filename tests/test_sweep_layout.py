# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""CPU checks for the layout made in C++ (wam_circuit_py/sweep_layout.py): the
same arrays and launches as NumPy's, a proof from the links alone, arrays
damaged on purpose, and no quiet turn to NumPy."""

import copy
import itertools
import os
import random
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "examples" / "ptx_category_neighbours"), str(REPO / "src" / "unifyweaver" / "targets")]

import gpu_check_sweep as G  # noqa: E402
from wam_circuit_py import ptx_sweep as S  # noqa: E402
from wam_circuit_py import ptx_sweep_diffs as D  # noqa: E402
from wam_circuit_py import sweep_layout as N  # noqa: E402

NATIVE = N.Native(cache="")


def links_of(rng, n, most=3, down=0.0):
    """Random links; ``down`` of them go from a higher number to a lower one, which makes few loops."""
    many = int(rng.integers(0, most * n + 1))
    a, b = rng.integers(0, n, many), rng.integers(0, n, many)
    turn = rng.random(many) < down
    return np.where(turn, np.maximum(a, b), a), np.where(turn, np.minimum(a, b), b)


class SameTest(unittest.TestCase):
    def same(self, n, a, b, *slices):
        plain, native = S.Layout(n, a, b), NATIVE.layout(n, a, b)
        self.assertIsNone(N.differs(plain, native))
        for lay in (plain, native):
            N.certify(lay, a, b)
        for s in slices:
            ours, theirs = list(native.launches(s)), list(plain.launches(s))
            self.assertEqual(len(ours), len(theirs))
            for x, y in zip(ours, theirs):
                self.assertTrue(all(np.array_equal(u, v) for u, v in zip(x, y)))
                plain.check_launch(x)
        return native

    def test_random_graphs(self):
        rng = np.random.default_rng(0)
        for i in range(600):
            n = int(rng.integers(1, 60))
            self.same(n, *links_of(rng, n, down=(0, 0.9, 1)[i % 3]), 1)
        for _ in range(12):
            n = int(rng.integers(300, 20000))
            self.same(n, *links_of(rng, n, 2, 0.97), int(rng.integers(1, 4)))

    def test_edges(self):
        none = np.zeros(0, np.int64)
        for n in (0, 1, 5, 255, 256, 257):
            self.same(n, none, none, 1, 64)
        self.same(1, np.zeros(3, np.int64), np.zeros(3, np.int64), 1)        # a node linked to itself, three times
        ring = np.arange(5000)
        self.assertEqual(self.same(5000, ring, np.roll(ring, 1), 1).comps, 1)
        chain = self.same(3000, ring[1:3000], ring[:2999], 2)
        self.assertEqual(len(chain.first_row), 3001)
        self.same(600, *links_of(np.random.default_rng(3), 600), 10 ** 12)    # more slices than there are

    def test_wanted_columns(self):
        """Columns for some of the nodes: NumPy's arrays and launches, and a proof."""
        rng = np.random.default_rng(5)
        for i in range(600):
            n = int(rng.integers(1, 60)) if i % 20 else int(rng.integers(300, 3000))
            a, b = links_of(rng, n, 2, (0, 0.9, 1)[i % 3])
            wanted = rng.permutation(n)[:int(rng.integers(0, n + 1))]
            plain, native = S.Layout(n, a, b, wanted), NATIVE.layout(n, a, b, wanted)
            self.assertIsNone(N.differs(plain, native))
            for lay in (plain, native):
                N.certify(lay, a, b, wanted)
            ours, theirs = list(native.launches(1)), list(plain.launches(1))
            self.assertEqual(len(ours), len(theirs))
            for x, y in zip(ours, theirs):
                self.assertTrue(all(np.array_equal(u, v) for u, v in zip(x, y)))

    def test_wanted_refused_as_numpy_does(self):
        a = np.array([0, 1, 2])
        for what, wanted in (("twice", [1, 1]), ("outside", [3]), ("below 0", [-1]), ("not whole", [0.5]), ("rows", [[0, 1]]),
                             ("a table of none", np.zeros((0, 2), np.int64)), ("large", [2 ** 32]), ("one number", 1)):
            for make in (S.Layout, NATIVE.layout):
                with self.subTest(what), self.assertRaises(ValueError):
                    make(3, a, a, np.asarray(wanted))
        none = np.zeros(0, np.int64)
        self.assertIsNone(N.differs(S.Layout(3, a, a, none), NATIVE.layout(3, a, a, none)))

    def test_the_check_graphs(self):
        for name, n, links in (*G.small_graphs(), *G.pick_graphs()):
            a, b = (np.asarray(links, np.int64).reshape(-1, 2) - 1).T
            with self.subTest(name):
                self.same(n, b, a, *G.WIDTHS)
                self.same(n, a, b, 1)

    def test_kinds_of_numbers(self):
        rng = np.random.default_rng(4)
        a, b = links_of(rng, 200)
        want = NATIVE.layout(200, a, b)
        for kind in (np.int16, np.uint8, np.int32, np.uint32, np.uint64, ">i4"):
            self.assertIsNone(N.differs(want, NATIVE.layout(200, a.astype(kind), b.astype(kind))))
        wide = np.zeros((len(a), 4), np.int64)
        wide[:, 1], wide[:, 3] = a, b
        self.assertIsNone(N.differs(want, NATIVE.layout(200, wide[:, 1], wide[:, 3])))      # columns with gaps

    def test_grouping(self):
        rng = np.random.default_rng(5)
        for n in (1, 7, 300):
            for many in (0, 1, 1000):
                key, val = rng.integers(0, n, many), rng.integers(0, n, many)
                for x, y in zip(NATIVE.csr(n, key, val), S._csr(n, key, val)):
                    self.assertTrue(np.array_equal(x, y))
        for n, key, val in ((3, [3], [0]), (3, [-1], [0]), (3, [2 ** 32], [0]), (3, [0], [2 ** 32]), (3, [0, 1], [0]), (-1, [], [])):
            with self.assertRaises(ValueError):
                NATIVE.csr(n, np.array(key, np.int64), np.array(val, np.int64))

    def test_refused_as_numpy_does(self):
        good = np.array([0, 1])
        for n, a, b in ((3, good, good[:1]), (3, good + 0.5, good), (3, good.reshape(1, 2), good.reshape(1, 2)),
                        (2 ** 31, good, good), (-1, good, good), (3, good - 1, good), (3, good, good + 2),
                        (3, good + 2 ** 32, good), (0, good, good)):
            said = []
            for make in (S.Layout, NATIVE.layout):
                with self.assertRaises(ValueError) as e:
                    make(n, a, b)
                said.append(str(e.exception))
            self.assertEqual(*said)
        with self.assertRaisesRegex(ValueError, "at least one slice"):
            next(NATIVE.layout(3, good, good).launches(0))


class AnswersTest(unittest.TestCase):
    """The kernel's own simulator on a layout from C++, against walks and SWI's rules worked out here."""

    def test_counts_and_picks(self):
        by = G.sweeps()
        pick = by[G.CLOSEST]
        rng = random.Random(6)
        graphs = [(n, links) for _name, n, links in (*G.small_graphs(), *G.pick_graphs()) if n <= 1000]
        graphs += [(40, [(rng.randint(1, 40), rng.randint(1, 40)) for _ in range(70)]) for _ in range(10)]
        for n, links in graphs:
            for name in G.PREDICATES:
                sweep = by[name]
                lay = G.layout(sweep, n, links, NATIVE)
                want = G.reached(n, links, sweep["node"] == 1, sweep["own_loop"] == "included")
                self.assertEqual(lay.answers(S.simulate(sweep, lay, 2), sweep["own_loop"]).tolist(), want)
            facts = np.asarray(links, np.int64).reshape(-1, 2)
            ours, plain = (S.Gather(pick, n, facts, native=x) for x in (NATIVE, None))
            for name in ("at", "to", "degree", "row_of"):
                self.assertTrue(np.array_equal(getattr(ours, name), getattr(plain, name)), name)
            for gather in (ours, plain):
                N.certify_gather(pick, gather, facts)
            picks = S.simulate_pick(pick, ours, S.simulate(pick["sweep"], ours.layout, 2))
            self.assertTrue(np.array_equal(picks, G.picked(n, links, G.reached(n, links))))


class DamageTest(unittest.TestCase):
    """Arrays changed on purpose, each caught by the check that is there for it."""

    def setUp(self):
        rng = np.random.default_rng(8)
        a, b = links_of(rng, 900, 2, 0.97)
        loops = np.array([(0, 1), (1, 2), (2, 0), (2, 5), (7, 1), (880, 881), (881, 880), (881, 3), (899, 880)])
        self.a, self.b = np.r_[a, loops[:, 0]], np.r_[b, loops[:, 1]]
        self.n = 900
        self.lay = NATIVE.layout(self.n, self.a, self.b)
        N.certify(self.lay, self.a, self.b)

    def changed(self, **arrays):
        lay = copy.copy(self.lay)
        for name, x in arrays.items():
            setattr(lay, name, x)
        return lay

    def put(self, name, at, value):
        x = getattr(self.lay, name).copy()
        x[at] = value
        return {name: x}

    def test_certify(self):
        lay, m = self.lay, self.lay.comps
        multi = int(np.flatnonzero(lay.size > 1)[0])
        inside = np.flatnonzero(lay.comp == multi)
        alone = int(np.flatnonzero((lay.size == 1) & (lay.row != S.NO_ROW))[3])
        level2 = int(np.flatnonzero(lay.level == 2)[0])
        drop = lambda x, i: np.delete(x, i)                                        # noqa: E731
        two = np.flatnonzero(lay.row != S.NO_ROW)[[2, 9]]
        swapped = lay.row.copy()
        swapped[two] = swapped[two[::-1]]
        merged, other = lay.comp.copy(), lay.size.copy()
        node = int(np.flatnonzero(lay.comp == alone)[0])
        merged[node] = multi
        other[multi] += 1
        other[alone] -= 1
        wrong_to = lay.push.copy()
        wrong_to[0] = wrong_to[0] - 1 if wrong_to[0] else 1
        late = lay.push_at.copy()
        late[3:-1] += 1
        exchanged = lay.column.copy()
        pair = [int(np.flatnonzero(lay.comp == c)[0]) for c in (multi, alone)]
        exchanged[pair] = exchanged[pair[::-1]]
        faults = {
            "membership: a node in a loop that it isn't on": {"comp": merged, "size": other},
            "membership: a node of a loop in another component": self.put("comp", inside[-1], alone),
            "a size": self.put("size", 0, lay.size[0] + 1),
            "a loop not known": self.put("cyclic", multi, False),
            "a number of links": {"links": lay.links - 1},
            "a level": self.put("level", level2, 1 if (lay.level == 1).any() else 3),
            "the first row of a level": self.put("first_row", 2, lay.first_row[2] + 1),
            "two rows exchanged": {"row": swapped},
            "a component with no row": self.put("row", alone, S.NO_ROW),
            "a push left out": {"push": drop(lay.push, 0), "push_at": np.r_[0, lay.push_at[1:] - 1]},
            "a push twice": {"push": np.r_[lay.push[:1], lay.push], "push_at": np.r_[0, lay.push_at[1:] + 1]},
            "a push to another row": {"push": wrong_to},
            "pushes of the next row": {"push_at": np.sort(late)},
            "a seed left out": {"seed_row": drop(lay.seed_row, 5), "seed_col": drop(lay.seed_col, 5)},
            "a seed twice": {"seed_row": np.r_[lay.seed_row[:1], lay.seed_row], "seed_col": np.r_[lay.seed_col[:1], lay.seed_col]},
            "seeds out of order": {"seed_row": lay.seed_row[::-1], "seed_col": lay.seed_col[::-1]},
            "a seed in another row": self.put("seed_row", 4, (int(lay.seed_row[4]) + 1) % lay.rows),
            "a column twice": self.put("column", 0, lay.column[1]),
            "two columns exchanged": {"column": exchanged},
        }
        self.assertGreater(m, 100)
        for what, arrays in faults.items():
            with self.subTest(what), self.assertRaises(AssertionError):
                N.certify(self.changed(**arrays), self.a, self.b)
        for a, b in ((self.a[1:], self.b[1:]), (self.b, self.a)):                  # right for other links
            with self.assertRaises(AssertionError):
                N.certify(self.lay, a, b)

    def test_certify_splits_and_joins(self):
        """A layout that is right in itself, of a graph in which a loop is cut open or closed."""
        ring = np.arange(6)
        cut = NATIVE.layout(6, ring[:5], ring[1:])
        whole = NATIVE.layout(6, ring, np.roll(ring, -1))
        for lay, a, b in ((cut, ring, np.roll(ring, -1)), (whole, ring[:5], ring[1:])):
            with self.assertRaises(AssertionError):
                N.certify(lay, a, b)

    def test_ranges(self):
        """What the kernel takes for granted: the library refuses it, and says what."""
        lay, big = self.lay, 2 ** 32 - 1
        for why, arrays in (("level order", self.put("level", -1, 0)),
                            ("grouped by row", self.put("push_at", -1, len(lay.push) + 1)),
                            ("grouped by row", self.put("push_at", 3, big)),
                            ("higher level", self.put("push", 0, 0)), ("higher level", self.put("push", 0, big)),
                            ("higher level", self.put("push", -1, lay.rows)),
                            ("a seed lies outside", self.put("seed_row", 0, lay.rows)),
                            ("a seed lies outside", self.put("seed_col", -1, self.n)),
                            ("a seed lies outside", {"seed_col": lay.seed_col[::-1]}),
                            ("share a column", self.put("column", 0, lay.column[1])),
                            ("share a column", self.put("column", 0, self.n)),
                            ("lengths", {"level": lay.level[1:]}), ("lengths", {"push_at": lay.push_at[1:]}),
                            ("lengths", {"seed_row": lay.seed_row[1:]}), ("as many columns", {"column": lay.column[1:]}),
                            ("as many columns", self.put("column", 0, big))):
            with self.subTest(why), self.assertRaisesRegex(AssertionError, why):
                self.changed(**arrays).check()
        with self.assertRaisesRegex(ValueError, "32 bits"):
            self.changed(**self.put("level", 0, -1)).check()

    def test_every_call_looks_first(self):
        """A layout damaged after its check: the calls that go by it refuse it too, before they use it."""
        lay, big = self.lay, 2 ** 32 - 1
        good = lay.lists(1)
        for why, arrays in (("higher level", self.put("push", 0, big)), ("higher level", self.put("push", 0, 0)),
                            ("grouped by row", self.put("push_at", 3, big)), ("grouped by row", self.put("push_at", -1, big)),
                            ("a seed lies outside", self.put("seed_row", 0, big)),
                            ("a seed lies outside", self.put("seed_col", -1, big)), ("level order", self.put("level", 0, 9))):
            bad = self.changed(**arrays)
            for call in (lambda: bad.lists(1), lambda: bad.check_lists(1, 0, *good), lambda: list(bad.launches(1))):
                with self.subTest(why), self.assertRaisesRegex(AssertionError, why):
                    call()
        for slices, first in ((1, 4), (1, 2 ** 40), (0, 0)):
            with self.assertRaises(ValueError):
                lay.lists(slices, first)
        for name in ("level", "push", "push_at", "seed_row", "seed_col", "column", "row", "comp"):
            with self.assertRaisesRegex(ValueError, "read-only"):
                getattr(lay, name)[0] = 0

    def test_a_column_for_some_nodes_only(self):
        """Nothing here takes a layout for some ``wanted`` nodes for one of all of them, or of others."""
        wanted = np.arange(0, self.n, 2)
        some = NATIVE.layout(self.n, self.a, self.b, wanted)
        self.assertEqual((some.n, some.columns, self.lay.columns), (self.n, self.n // 2, self.n))
        self.assertEqual(N.differs(some, self.lay), "columns")
        N.certify(some, self.a, self.b, wanted)
        for lay, other, why in ((some, None, "each that is wanted"), (self.lay, wanted, "each that is wanted"),
                                (some, wanted + 1, "without a column is wanted"), (some, wanted[1:], "each that is wanted"),
                                (some, np.r_[wanted, 0], "wanted twice"), (some, np.r_[wanted[1:], self.n], "out of range")):
            with self.subTest(why), self.assertRaisesRegex(AssertionError, why):
                N.certify(lay, self.a, self.b, other)
        good = self.lay.lists(1)
        for columns in (self.n // 2, self.n - 1, self.n + 1, 0):
            bad = self.changed(columns=columns)
            for call in (bad.check, lambda: bad.lists(1), lambda: bad.check_lists(1, 0, *good)):
                with self.subTest(columns), self.assertRaisesRegex(AssertionError, "as many columns"):
                    call()
            with self.subTest(columns), self.assertRaisesRegex(AssertionError, "each node"):
                N.certify(bad, self.a, self.b)
        # as many columns as it says, but one is another's or none of them
        for name, value in (("n", 2 ** 50), ("n", -1), ("comps", 2 ** 50), ("rows", 2 ** 50), ("columns", 2 ** 50)):
            bad = copy.copy(some)                              # refused before anything of that size is made
            setattr(bad, name, value)
            with self.subTest(name), self.assertRaises(AssertionError):
                N.certify(bad, self.a, self.b, wanted)
        x = some.column.copy()
        for to in (x[2], some.columns):
            bad = copy.copy(some)
            bad.column = x.copy()
            bad.column[0] = to
            with self.subTest(int(to)), self.assertRaisesRegex(AssertionError, "share a column"):
                bad.check()
        every = NATIVE.layout(self.n, self.a, self.b, np.arange(self.n))
        self.assertIsNone(N.differs(every, self.lay))
        N.certify(every, self.a, self.b)

    def test_the_kind_and_length_of_every_array(self):
        for name in ("comp", "size", "cyclic", "column", "row", "level", "first_row", "push_at", "push", "seed_row", "seed_col"):
            x = getattr(self.lay, name)
            for how, y in (("short", x[1:]), ("long", np.r_[x, x[-1:]]), ("not whole", x + 0.5), ("two columns", np.c_[x, x]),
                           ("none", x[:0]), *((("below 0", self.put(name, 0, 0)[name].astype(np.int64) - 1),
                                               ("large", self.put(name, 0, 0)[name].astype(np.int64) + 2 ** 31)) if name != "cyclic" else ())):
                with self.subTest(f"{name}, {how}"), self.assertRaises(AssertionError):
                    N.certify(self.changed(**{name: y}), self.a, self.b)

    def test_certify_gather(self):
        pick = G.sweeps()[G.CLOSEST]
        links = G.NESTED + [(4, 2), (4, 2), (4, 9), (1, 1)]
        facts = np.asarray(links, np.int64)
        gather = S.Gather(pick, 14, facts, native=NATIVE)
        N.certify_gather(pick, gather, facts)
        at, to, degree, row_of = gather.at, gather.to, gather.degree, gather.row_of
        four = int(at[3])
        turned = to.copy()
        turned[four:at[4]] = turned[four:at[4]][::-1]
        other = np.flatnonzero(row_of != S.NO_ROW)

        def put(x, i, value):
            x = x.copy()
            x[i] = value
            return x
        for what, arrays in (
                ("a link left out", {"to": np.delete(to, four), "at": np.r_[at[:4], at[4:] - 1]}),
                ("a repeat left out", {"to": np.delete(to, at[4] - 2), "at": np.r_[at[:4], at[4:] - 1]}),
                ("the order of a node's links", {"to": turned}), ("another parent", {"to": put(to, four, (to[four] + 1) % 14)}),
                ("a parent outside", {"to": put(to, 0, 14)}), ("a link of the next node", {"at": put(at, 4, at[4] - 1)}),
                ("starts that go back", {"at": put(at, 4, 0)}), ("a start outside", {"at": put(at, 4, 99)}),
                ("a number of children", {"degree": put(degree, 1, degree[1] + 1)}),
                ("the row of another", {"row_of": put(row_of, other[0], row_of[other[-1]])}),
                ("no row", {"row_of": put(row_of, other[0], S.NO_ROW)}), ("a row outside", {"row_of": put(row_of, 0, 99)}),
                ("short", {"row_of": row_of[1:]}), ("short", {"degree": degree[1:]}), ("short", {"at": at[1:]})):
            bad = copy.copy(gather)
            for name, x in arrays.items():
                setattr(bad, name, x)
            with self.subTest(what), self.assertRaises(AssertionError):
                N.certify_gather(pick, bad, facts)
        bad = copy.copy(gather)                                # a layout for some nodes isn't one to pick by
        for lay in (S.Layout(14, facts[:, 1] - 1, facts[:, 0] - 1, np.arange(13)), copy.copy(gather.layout)):
            lay.column = np.where(np.arange(14) == 13, S.NO_ROW, lay.column)
            bad.layout = lay
            with self.assertRaisesRegex(AssertionError, "each node"):
                N.certify_gather(pick, bad, facts)
        for wrong in (facts[1:], facts[::-1], facts + 1):
            with self.assertRaises(AssertionError):
                N.certify_gather(pick, gather, wrong)

    def test_launches(self):
        rows_at, rows, cuts_at, cuts = self.lay.lists(1)
        self.lay.check_lists(1, 0, rows_at, rows, cuts_at, cuts)
        second = int(rows_at[1])

        def put(x, at, value):
            x = x.copy()
            x[at] = value
            return x
        gone = (np.r_[rows_at[:1], rows_at[1:] - np.uint64(1)], np.delete(rows, second - 1), cuts_at,
                put(cuts, int(cuts_at[1]) - 1, second - 1))
        for why, lists in (("leaves out a row", gone), ("twice or out of order", (rows_at, put(rows, 1, rows[0]), cuts_at, cuts)),
                           ("twice or out of order", (rows_at, put(rows, 0, 2 ** 32 - 1), cuts_at, cuts)),
                           ("outside its levels", (rows_at, rows, cuts_at, put(cuts, 0, 1))),
                           ("outside its levels", (rows_at, rows, cuts_at, put(cuts, 1, 2 ** 32 - 1))),
                           ("mixes two levels", (rows_at, rows, cuts_at, put(cuts, 1, cuts[1] + 1))),
                           ("aren't those of the groups", (rows_at[:-1], rows, cuts_at[:-1], cuts)),
                           ("aren't those of the groups", (rows_at, rows, cuts_at[:-1], cuts)),
                           ("aren't those of the groups", (put(rows_at, 1, 2 ** 60), rows, cuts_at, cuts)),
                           ("aren't those of the groups", (rows_at, rows[:-1], cuts_at, cuts))):
            with self.subTest(why), self.assertRaisesRegex(AssertionError, why):
                self.lay.check_lists(1, 0, *lists)
        with mock.patch.object(self.lay, "lists", lambda *_: gone), self.assertRaisesRegex(AssertionError, "leaves out a row"):
            next(self.lay.launches(1))                                             # before the first launch


class SearchTest(unittest.TestCase):
    """The search of an update: the same nodes, links and work as NumPy's, the same updates, and damaged rows refused."""

    @staticmethod
    def numpy(view, start, most):
        """(nodes, links, work) by ptx_sweep_diffs, or None."""
        work, live = D.Work(most), SimpleNamespace(native=None, seen=np.zeros(len(view.rows.at), bool))
        try:
            nodes = D.Live._reach(live, view, start, work)
        except D.TooWide:
            return None
        finally:
            assert not live.seen.any()
        to, of = view.spread(nodes)
        return nodes, sorted(zip(of.tolist(), np.searchsorted(nodes, to).tolist())), work.done

    def both(self, view, start, most):
        rows = view.rows
        due = self.numpy(view, start, most)
        got = NATIVE.reach(rows.at, rows.used, rows.to, view.lists, start, most, links=True)
        short = NATIVE.reach(rows.at, rows.used, rows.to, view.lists, start, most)
        if due is None or got is None or short is None:
            self.assertTrue(due is got is short is None)
            return None
        nodes, of, to, work = got
        self.assertTrue(nodes.dtype == np.int64 and np.array_equal(nodes, due[0]) and np.array_equal(short[0], nodes))
        self.assertEqual(sorted(zip(of.tolist(), to.tolist())), due[1])
        self.assertEqual((work, short[3], len(short[1]), len(short[2])), (due[2], due[2], 0, 0))
        return work

    def table(self, rng, n):
        """Rows after some edits, so with gaps and rows that moved, and the lists of one more edit."""
        a, b = links_of(rng, n, 2, 0.8)
        rows, facts = D.Rows(n, a, b, int(rng.integers(0, 3)), 8 * n + 64), list(zip(a.tolist(), b.tolist()))
        for last in (False, False, True):
            rng.shuffle(facts)
            much = int(rng.integers(0, min(len(facts), 5) + 1))
            gone = [tuple(map(int, f)) for f in facts[:much]]
            come = [tuple(map(int, f)) for f in rng.integers(0, n, (int(rng.integers(0, 5)), 2))]
            w = rows.edit(gone, come)
            if last:
                return rows, w.lists
            facts = facts[much:] + come
            for name in ("to", "at", "used", "room"):
                index, value = getattr(w, name)
                getattr(rows, name)[index] = value
            rows.end = w.end

    def test_random_tables(self):
        rng, gaps, limits = np.random.default_rng(11), 0, 0
        for i in range(400):
            n = int(rng.integers(1, 80)) if i % 25 else int(rng.integers(500, 4000))
            rows, lists = self.table(rng, n)
            gaps += int((rows.to[:rows.end] == D.GAP).any())
            for view in (D.View(rows, {}), D.View(rows, lists)):
                start = rng.integers(0, n, int(rng.integers(0, 4)))
                work = self.both(view, start, 1e9)
                if work:                                  # the last that fits, and one less
                    limits += 1
                    self.assertEqual(self.both(view, start, work), work)
                    self.assertEqual(self.both(view, start, work + 0.5), work)
                    self.assertIsNone(self.both(view, start, work - 1))
                    self.assertIsNone(self.both(view, start, work - 0.5))
                    self.assertIsNone(self.both(view, start, 0))
        self.assertGreater(gaps, 300)
        self.assertGreater(limits, 500)

    def test_edges(self):
        for n in (1, 63, 64, 65, 128, 129):
            up = np.arange(n - 1)
            view = D.View(D.Rows(n, up, up + 1, 2), {})
            for start in ([], [0], [n - 1], [n - 1, 0, 0]):
                self.both(view, np.array(start, np.int64), 1e9)
        self.both(D.View(D.Rows(3, np.array([0]), np.array([0]), 2), {1: np.array([1, 1, 2], np.uint32)}), np.array([0, 1]), 1e9)

    def test_twin_updates(self):
        """The same updates with and without the library: what each says of itself, and every table."""
        pick, ways = S.lower_pick(G.PICKS, G.CLOSEST), {"part": 0, "whole": 0, "none": 0}
        for seed in range(60):
            rng = random.Random(seed)
            n = rng.randint(2, 60)
            facts = [(rng.randint(1, n), rng.randint(1, n)) for _ in range(rng.randint(0, 2 * n))]
            if seed % 2:
                facts = [(max(f), min(f)) for f in facts]
            plain, native = (D.Live(pick, n, facts, D.NumpyEngine(pick), share=(0, 1e9, 0.02)[seed % 3], slots=2, spare=9, native=x)
                             for x in (None, NATIVE))
            for _ in range(8):
                remove = rng.sample(facts, min(len(facts), rng.randint(0, 3)))
                add = [(rng.randint(1, n), rng.randint(1, n)) for _ in range(rng.randint(0, 3))] + remove[:1]
                for f in remove:
                    facts.remove(f)
                facts += add
                said = []
                for live in (plain, native):
                    stats = live.update(add=add, remove=remove)
                    stats.pop("seconds")
                    said.append(stats)
                    live.check()
                self.assertEqual(*said)
                ways[said[0]["way"]] += 1
                for name in ("counts", "picks", "facts"):
                    self.assertTrue(np.array_equal(getattr(plain, name)(), getattr(native, name)()), name)
                counts = G.reached(n, facts)
                self.assertTrue(np.array_equal(native.counts(), counts))
                self.assertTrue(np.array_equal(native.picks(), G.picked(n, facts, counts)))
        self.assertTrue(all(ways.values()), ways)

    def test_damaged_rows(self):
        rows = D.Rows(6, np.array([0, 1, 2, 3]), np.array([1, 2, 3, 4]), 2)
        start, words = np.array([0]), len(rows.to)
        good = NATIVE.reach(rows.at, rows.used, rows.to, {}, start, 1e9)
        self.assertEqual(good[0].tolist(), [0, 1, 2, 3, 4])

        def put(x, i, value):
            x = x.copy()
            x[i] = value
            return x
        tables = {"at": rows.at, "used": rows.used, "to": rows.to, "lists": {}, "start": start}
        for what, change in (
                ("a row before the table", {"at": put(rows.at, 2, -1)}), ("behind it", {"at": put(rows.at, 2, words)}),
                ("far behind it", {"at": put(rows.at, 2, 2 ** 62)}), ("of less than no words", {"used": put(rows.used, 2, -1)}),
                ("longer than the table", {"used": put(rows.used, 2, words + 1)}), ("far longer", {"used": put(rows.used, 2, 2 ** 62)}),
                ("a link outside", {"to": put(rows.to, rows.at[2], 6)}), ("a start outside", {"start": np.array([6])}),
                ("a start below 0", {"start": np.array([-1])}), ("a list's link outside", {"lists": {1: np.array([6], np.uint32)}}),
                ("a gap in a list", {"lists": {1: np.array([1, D.GAP], np.uint32)}}),
                ("a list of half a node", {"lists": {1.5: np.array([1], np.uint32)}}),
                ("a list of halves", {"lists": {1: np.array([1.5])}}), ("a list of no node", {"lists": {6: np.array([1], np.uint32)}}), ("below 0", {"lists": {-1: np.array([1], np.uint32)}}),
                ("other numbers", {"at": rows.at.astype(np.int32)}), ("other words", {"to": rows.to.astype(np.int64)}),
                ("rows left out", {"used": rows.used[1:]}), ("every second", {"at": np.repeat(rows.at, 2)[::2]})):
            with self.subTest(what), self.assertRaises(ValueError):
                NATIVE.reach(*{**tables, **change}.values(), 1e9, links=True)
        for most in (-1, float("nan"), float("inf")):
            with self.subTest(most=most), self.assertRaises(ValueError):
                NATIVE.reach(*tables.values(), most)
            with self.subTest(share=most), self.assertRaises(ValueError):
                pick = S.lower_pick(G.PICKS, G.CLOSEST)
                D.Live(pick, 3, [(2, 1)], D.NumpyEngine(pick), share=most)
        # a damaged row that the search doesn't come to goes unseen: whole rows are their owner's part
        self.assertEqual(NATIVE.reach(put(rows.at, 5, -1), rows.used, rows.to, {}, start, 1e9)[0].tolist(), [0, 1, 2, 3, 4])

    def test_rows_that_change_during_a_search(self):
        """The second look at the links trusts nothing of the first: a library whose first look leaves out a node, or
        whose second finds a row gone, says so."""
        code, rows = N.SOURCE.read_text(), D.Rows(6, np.array([0, 1, 2, 3]), np.array([1, 2, 3, 4]), 2)
        for old, new in (("if (seen.add(from[i])) todo", "if (from[i] != 3 && seen.add(from[i])) todo"),
                         ("    if (!links) return OK;", "    if (!links) return OK;\n    const_cast<i64 *>(g.at)[1] = -1;")):
            self.assertEqual(code.count(old), 1)
            with tempfile.TemporaryDirectory() as folder:
                source = Path(folder) / "other.cpp"
                source.write_text(code.replace(old, new))
                native = N.Native(cache="", source=source, flags=[f for f in N.FLAGS if f != "-O3"])
            with self.assertRaisesRegex(AssertionError, "changed during a search"):
                native.reach(rows.at.copy(), rows.used, rows.to, {}, np.array([0]), 1e9, links=True)

    def test_a_failed_search_changes_nothing(self):
        """No memory, or a wrong result: the update raises before any write, and can be given again."""
        pick, facts = S.lower_pick(G.PICKS, G.CLOSEST), [(2, 1), (3, 2), (4, 3)]
        for name in ("sweep_reach", "sweep_reach_take", "sweep_make", "sweep_check"):
            for status, error in ((1, MemoryError), (3, AssertionError)):
                live = D.Live(pick, 5, facts, D.NumpyEngine(pick), share=1e9, native=copy.copy(NATIVE))
                counts, picks = live.counts(), live.picks()
                lib, real = live.native.lib, getattr(live.native.lib, name)
                live.native.lib = SimpleNamespace(**{k: getattr(lib, k) for k in N.SIGNATURES})
                setattr(live.native.lib, name, lambda *_: status)
                with self.subTest(name, status=status), self.assertRaises(error):
                    live.update(add=[(5, 4)])
                self.assertEqual(live.number, 0)
                self.assertTrue(np.array_equal(live.counts(), counts) and np.array_equal(live.picks(), picks))
                live.check()
                setattr(live.native.lib, name, real)
                self.assertEqual(live.update(add=[(5, 4)])["number"], 1)
                self.assertTrue(np.array_equal(live.counts(), G.reached(5, facts + [(5, 4)])))


class BatchTest(unittest.TestCase):
    def test_64_launches_at_a_time(self):
        """A narrow launch makes many groups: their lists come in parts, and no part holds them all."""
        n = 50_000
        rng = np.random.default_rng(9)
        a = rng.integers(1, n, 90_000)
        b = rng.integers(0, a)
        lay, plain = NATIVE.layout(n, a, b), S.Layout(n, a, b)
        firsts = []
        real = lay.lists
        with mock.patch.object(lay, "lists", lambda s, first: firsts.append(first) or real(s, first)):
            launches = lay.launches(1)
            first = list(itertools.islice(launches, 3))
            self.assertEqual(firsts, [0])
            for ours, theirs in itertools.zip_longest(itertools.chain(first, launches), plain.launches(1)):
                self.assertTrue(all(np.array_equal(x, y) for x, y in zip(ours, theirs)))
        self.assertEqual(firsts, [0, 64, 128, 192])
        whole = sum(x.nbytes for f in firsts for x in real(1, f))
        self.assertLess(lay.list_bytes, whole / 2)


class LibraryTest(unittest.TestCase):
    """Building, keeping and refusing it."""

    def setUp(self):
        place = tempfile.TemporaryDirectory()
        self.addCleanup(place.cleanup)
        self.folder = Path(place.name)

    def test_kept(self):
        first, again = (N.Native(cache=str(self.folder)).about for _ in range(2))
        self.assertEqual((first["built"], again["built"]), (True, False))
        self.assertEqual(first["library_sha256"], again["library_sha256"])
        self.assertEqual(len(list(self.folder.iterdir())), 1)
        kept = next(self.folder.iterdir())
        whole = kept.read_bytes()
        for data in (whole[:-1], whole[:200] + bytes([whole[200] ^ 1]) + whole[201:], b"", whole[65:]):
            kept.write_bytes(data)                                                 # damaged: built again, never loaded
            self.assertTrue(N.Native(cache=str(self.folder)).about["built"])
            self.assertEqual(kept.read_bytes(), whole)
        elsewhere = self.folder.parent / (self.folder.name + "_kept")
        kept.rename(elsewhere)
        self.addCleanup(elsewhere.unlink)
        kept.symlink_to(elsewhere)                                                 # a link, or one that others can write: not read
        self.assertTrue(N.Native(cache=str(self.folder)).about["built"])
        self.assertFalse(kept.is_symlink())
        kept.chmod(0o666)
        self.assertTrue(N.Native(cache=str(self.folder)).about["built"])
        self.assertFalse(N.Native(cache=str(self.folder)).about["built"])
        N.Native(cache=str(self.folder), flags=("-O1", *N.FLAGS))                  # other flags are another library
        self.assertEqual(len(list(self.folder.iterdir())), 2)

    def test_the_users_cache(self):
        with mock.patch.dict(os.environ, {"XDG_CACHE_HOME": str(self.folder)}):
            self.assertTrue(N.Native().about["built"])
            self.assertFalse(N.Native().about["built"])
            N._cache().chmod(0o777)                                                # another user could have put it there
            self.assertIsNone(N._cache())
            self.assertTrue(N.Native().about["built"])

    def test_a_named_folder_has_to_be_safe(self):
        inside = self.folder / "open" / "private"
        inside.mkdir(parents=True)
        link = self.folder / "link"
        link.symlink_to(inside)
        inside.parent.chmod(0o777)                                                 # somebody else could put another "private" there
        for folder, why in ((inside, "others can write to .*open"), (inside.parent, "others can write"), (link, "a folder of its own"),
                            (self.folder / "none", "a folder of its own"), (Path("/tmp"), "others can write|another user")):
            with self.subTest(why), self.assertRaisesRegex(N.Unavailable, f"not a place to keep it: .*{why}"):
                N.Native(cache=str(folder))
        inside.parent.chmod(0o700)
        self.assertIsNone(N.unsafe(inside))
        if os.getuid() == 0:
            os.chown(inside, 12345, -1)
        with mock.patch.object(os, "getuid", lambda real=os.getuid(): real and 12345):
            self.assertRegex(N.unsafe(inside), "another user")

    def test_another_compiler_is_another_library(self):
        """The same path and version, and a changed file."""
        script = self.folder / "c++"
        for extra in ("", "# changed\n"):
            script.write_text(f'#!/bin/sh\n{extra}exec {NATIVE.about["compiler"]} "$@"\n')
            script.chmod(0o700)
            cache = self.folder / "cache"
            cache.mkdir(exist_ok=True)
            self.assertTrue(N.Native(cxx=str(script), cache=str(cache)).about["built"])

    def test_no_library(self):
        broken, other, empty = (self.folder / f"{x}.cpp" for x in "abc")
        code = N.SOURCE.read_text()
        broken.write_text(code + "\nint x = ;\n")
        other.write_text(re.sub(r"(sweep_abi\(\) \{ return) \d+", r"\1 99", code))
        empty.write_text("")
        for how, why in (({"cxx": "no-such-compiler"}, "no C\\+\\+ compiler"), ({"cxx": "false"}, "CalledProcessError"),
                         ({"source": broken}, "failed: "), ({"source": other}, "another interface"),
                         ({"source": empty}, "doesn't load"), ({"source": self.folder / "none"}, "FileNotFoundError")):
            with self.subTest(why), self.assertRaisesRegex(N.Unavailable, why):
                N.Native(cache="", **how)

    def test_only_auto_falls_back(self):
        with mock.patch.dict(os.environ, {"CXX": "no-such-compiler"}):
            self.assertRegex(" ".join(map(str, N.prepare("auto"))), "None no C\\+\\+ compiler")
            with self.assertRaises(N.Unavailable):
                N.prepare("native")
            self.assertEqual(N.prepare("numpy"), (None, "asked for"))
        self.assertIsInstance(N.prepare("native")[0], N.Native)
        with self.assertRaisesRegex(ValueError, "no such way"):
            N.prepare("c++")

    def test_no_exception_gets_out(self):
        code, node = N.SOURCE.read_text(), np.array([0, 1])
        for thrown, error, why in (("std::bad_alloc()", MemoryError, "out of memory"), ("7", AssertionError, "unknown exception")):
            source = self.folder / "throws.cpp"
            source.write_text(code.replace("    vector<u32> by_b(links)", f"    if (links) throw {thrown};\n    vector<u32> by_b(links)")
                              .replace("vector<u32> next(size_t(n) + 1, 0);", f"vector<u32> next(size_t(n) + 1, 0);\n        throw {thrown};"))
            native = N.Native(cache="", source=source)
            for call in (lambda: native.layout(2, node, node), lambda: native.csr(2, node, node)):
                with self.assertRaisesRegex(error, why):
                    call()

    def test_sanitizers(self):
        cxx = NATIVE.about["compiler"]
        command = [cxx, "-std=c++17", "-O1", "-g", "-Wall", "-Wextra", "-Werror", "-fsanitize=address,undefined", "-fno-sanitize-recover=all",
                   f'-DSOURCE="{N.SOURCE}"', str(REPO / "tests" / "sweep_layout_faults.cpp"), "-o", str(self.folder / "faults")]
        built = subprocess.run(command, capture_output=True, text=True, timeout=300)
        self.assertEqual(built.returncode, 0, built.stderr[-2000:])
        done = subprocess.run([str(self.folder / "faults")], capture_output=True, text=True, timeout=300,
                              env=dict(os.environ, ASAN_OPTIONS="detect_leaks=1"))
        self.assertEqual(done.returncode, 0, (done.stdout + done.stderr)[-3000:])
        graphs, failures, refused = map(int, re.fullmatch(r"(\d+) graphs, (\d+) failed allocations, (\d+) damaged\n", done.stdout).groups())
        self.assertGreater(graphs, 3000)
        self.assertGreater(failures, 50)
        self.assertGreater(refused, 3000)


if __name__ == "__main__":
    unittest.main()
