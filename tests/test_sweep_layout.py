# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""CPU checks for the layout made in C++ (wam_circuit_py/sweep_layout.py): the
same arrays and launches as NumPy's, a proof from the links alone, arrays
damaged on purpose, and no quiet turn to NumPy."""

import copy
import os
import random
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "examples" / "ptx_category_neighbours"), str(REPO / "src" / "unifyweaver" / "targets")]

import gpu_check_sweep as G  # noqa: E402
from wam_circuit_py import ptx_sweep as S  # noqa: E402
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
                            ("lengths", {"seed_row": lay.seed_row[1:]}), ("each node", {"column": lay.column[1:]})):
            with self.subTest(why), self.assertRaisesRegex(AssertionError, why):
                self.changed(**arrays).check()
        with self.assertRaisesRegex(ValueError, "32 bits"):
            self.changed(**self.put("level", 0, -1)).check()

    def test_launches(self):
        rows_at, rows, cuts_at, cuts = self.lay.lists(1)
        self.lay.check_lists(1, rows_at, rows, cuts_at, cuts)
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
                self.lay.check_lists(1, *lists)
        with mock.patch.object(self.lay, "lists", lambda _s: gone), self.assertRaisesRegex(AssertionError, "leaves out a row"):
            next(self.lay.launches(1))                                             # before the first launch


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
        N.Native(cache=str(self.folder), flags=("-O1", *N.FLAGS))                  # other flags are another library
        self.assertEqual(len(list(self.folder.iterdir())), 2)

    def test_the_users_cache(self):
        with mock.patch.dict(os.environ, {"XDG_CACHE_HOME": str(self.folder)}):
            self.assertTrue(N.Native().about["built"])
            self.assertFalse(N.Native().about["built"])
            N._cache().chmod(0o777)                                                # another user could have put it there
            self.assertIsNone(N._cache())
            self.assertTrue(N.Native().about["built"])

    def test_no_library(self):
        broken, other, empty = (self.folder / f"{x}.cpp" for x in "abc")
        code = N.SOURCE.read_text()
        broken.write_text(code + "\nint x = ;\n")
        other.write_text(re.sub(r"(sweep_abi\(\) \{ return) 1", r"\1 2", code))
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
        graphs, failures = map(int, re.fullmatch(r"(\d+) graphs, (\d+) failed allocations\n", done.stdout).groups())
        self.assertGreater(graphs, 3000)
        self.assertGreater(failures, 50)


if __name__ == "__main__":
    unittest.main()
