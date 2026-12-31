# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""CPU checks for the closure sweep (wam_circuit_py/ptx_sweep.py): the program
run by SWI-Prolog, walks over the graph, the NumPy simulator and the printed
PTX in ptx_interpreter.py must all give the same counts, and faults put into
the kernel or the layout must be caught."""

import collections
import hashlib
import random
import re
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "examples" / "ptx_category_neighbours"), str(REPO / "tests"),
                str(REPO / "src" / "unifyweaver" / "targets")]

import gpu_check_sweep as G  # noqa: E402
import ptx_interpreter as I  # noqa: E402
from wam_circuit_py import ptx_sweep as S  # noqa: E402
from wam_circuit_py.ptx_backend import assemble_ptx, find_ptxas  # noqa: E402

CLOSURE = """:- dynamic(broader/2). :- table below/2.
below(P, D) :- broader(D, P).
below(P, D) :- broader(C, P), below(C, D).
"""
OTHERS = CLOSURE + """
:- mode(reach(+, -)). :- mode(above(+, -)). :- mode(around(+, -)).
reach(P, N) :- aggregate_all(count, below(P, D), N).
above(D, N) :- aggregate_all(count, ( below(P, D), \\+ below(D, P) ), N).
around(D, N) :- aggregate_all(count, below(P, D), N).
"""

# 1 -> 1; 2 <-> 3 under 4 and under itself twice removed; a loop of three over
# a loop of two; a diamond; a repeated link; 14 has none.
NESTED = [(1, 1), (2, 3), (3, 2), (2, 4), (3, 4), (5, 2), (6, 7), (7, 8), (8, 6), (4, 6), (4, 8),
          (9, 5), (9, 10), (10, 5), (11, 9), (11, 10), (11, 10), (12, 1), (13, 8), (6, 13)]


def random_graph(seed, most=40):
    rng = random.Random(seed)
    n = rng.randint(2, most)
    return n, [(rng.randint(1, n), rng.randint(1, n)) for _ in range(rng.randint(0, 2 * n))]


def reached(n, links, up, own):
    """Walks, one from each node: how many it reaches, by the four counts."""
    to = collections.defaultdict(set)
    back = collections.defaultdict(set)
    for c, p in links:
        a, b = (c, p) if up else (p, c)
        to[a].add(b)
        back[b].add(a)

    def walk(v, step):
        seen, todo = set(), list(step[v])
        while todo:
            w = todo.pop()
            if w not in seen:
                seen.add(w)
                todo += step[w]
        return seen
    return [len(walk(v, to) if own else walk(v, to) - walk(v, back)) for v in range(1, n + 1)]


def on_card(sweep, layout, slices, *, seed=0, edit=None, launches=None, runs=1, threads=8, free=2 ** 32):
    """``SweepOp`` as it is, over the interpreter. ``edit`` changes the PTX,
    ``launches`` what the layout hands out."""
    fake = I.FakeDriver(seed, free)
    bindings = types.ModuleType("cuda.bindings")
    bindings.driver = fake
    ptx = S.emit_sweep_ptx(sweep)
    if edit:
        changed = edit(ptx)
        if changed == ptx:
            raise ValueError("the edit changed nothing")     # not an AssertionError: those count as caught
        ptx = changed
    patches = [mock.patch.dict(sys.modules, {"cuda": types.ModuleType("cuda"), "cuda.bindings": bindings}),
               mock.patch.object(S, "THREADS", threads),
               mock.patch.object(S, "emit_sweep_ptx", lambda *_a, **_k: ptx)]
    if launches:
        patches.append(mock.patch.object(layout, "launches", launches))
    for p in patches:
        p.start()
    try:
        op = S.SweepOp(sweep, layout, slices=slices, spare=0)
        try:
            for _ in range(runs):
                counts = op.run()
                if not op.state_is_clear():
                    raise AssertionError("bits left behind")
        finally:
            op.close()
        assert not fake.memory.buffers, "a buffer was not freed"
        return counts, fake.launches
    finally:
        for p in reversed(patches):
            p.stop()


SWEEP = S.lower(G.PROGRAM, "span/2")


class AnswersTest(unittest.TestCase):
    def check(self, program, text, predicate, up, own, graphs):
        sweep = S.lower(program, predicate, program_text=text)
        self.assertEqual(sweep["own_loop"], "included" if own else "excluded")
        for k, (n, links) in enumerate(graphs):
            with self.subTest(predicate=predicate, graph=k):
                want = reached(n, links, up, own)
                facts = " ".join(f"broader({c}, {p})." for c, p in links)
                self.assertEqual(S.oracle(program, predicate, facts, n, program_text=text), want)
                lay = G.layout(sweep, n, links)
                got = lay.answers(S.simulate(sweep, lay, 1), sweep["own_loop"])
                self.assertEqual(got.tolist(), want)
                counts, _ = on_card(sweep, lay, 1, seed=k)
                self.assertEqual(lay.answers(counts, sweep["own_loop"]).tolist(), want)

    GRAPHS = [(14, NESTED), (3, []), (1, [(1, 1)])] + [random_graph(s) for s in range(12)]

    def test_the_program(self):
        self.check(G.PROGRAM, "", "span/2", False, False, self.GRAPHS)

    def test_own_loop_counted(self):
        self.check([], OTHERS, "reach/2", False, True, self.GRAPHS[:8])

    def test_the_other_way(self):
        self.check([], OTHERS, "above/2", True, False, self.GRAPHS[:8])

    def test_the_other_way_with_the_loop(self):
        self.check([], OTHERS, "around/2", True, True, self.GRAPHS[:8])

    def test_recursion_on_the_left(self):
        text = """:- dynamic(link/3). :- table below/2. :- mode(span(+, -)).
below(P, D) :- below(P, C), link(D, _, C).
below(P, D) :- link(D, _, P).
span(P, N) :- aggregate_all(count, ( below(P, D), \\+ below(D, P) ), N)."""
        sweep = S.lower([], "span/2", program_text=text)
        self.assertEqual((sweep["table"], sweep["node"], sweep["next"]), ("link/3", 3, 1))
        n, links = 14, NESTED
        facts = " ".join(f"link({c}, 7, {p})." for c, p in links)
        self.assertEqual(S.oracle([], "span/2", facts, n, program_text=text), reached(n, links, False, False))

    def test_refused(self):
        with self.assertRaisesRegex(S.Refused, "not_tabled"):
            S.lower([], "span/2", program_text=(REPO / G.PROGRAM[0]).read_text().replace(":- table", "% :- table"))
        with self.assertRaisesRegex(S.Refused, r"count_not_built\(hll\(4096\)\)"):
            S.lower(G.PROGRAM, "span/2", count="hll(4096)")


class SlicesTest(unittest.TestCase):
    """Many columns: slices, launches of different sizes, and nothing left over."""

    def test_small_graphs_on_the_card(self):
        for name, n, links in G.small_graphs():
            if n > 1000:
                continue
            want, lay = G.walked(n, links), G.layout(SWEEP, n, links)
            for slices in (1, 3):
                with self.subTest(graph=name, slices=slices):
                    counts, sizes = on_card(SWEEP, lay, slices, seed=n, runs=2)
                    self.assertEqual(lay.answers(counts, "excluded").tolist(), want.tolist())
                    if links:
                        self.assertEqual(sizes[0], min(slices, lay.slices))
                    if name == "random, 1000" and slices == 3:
                        self.assertEqual(sizes, [3, 1, 3, 1])

    def test_everything_simulated(self):
        for name, n, links, want in G.cases():
            lay = G.layout(SWEEP, n, links)
            for slices in (1, 3, 64):
                with self.subTest(graph=name, slices=slices):
                    G.same(name, lay.answers(S.simulate(SWEEP, lay, slices), "excluded"), want)

    def test_one_thread_or_many(self):
        n, links = 300, random_graph(5, 300)[1]
        n = max(max(link) for link in links)
        lay = G.layout(SWEEP, n, links)
        want = reached(n, links, False, False)
        for threads in (1, 3, 32):
            counts, _ = on_card(SWEEP, lay, 2, threads=threads)
            self.assertEqual(lay.answers(counts, "excluded").tolist(), want)

    def test_as_many_slices_as_fit(self):
        n, links = 1000, [(i + 1, i) for i in range(1, 1000)]
        lay = G.layout(SWEEP, n, links)
        fixed = 2 ** 20 + 30_000                             # the links and lists take some 28,000
        _, sizes = on_card(SWEEP, lay, 64, free=fixed + 2 * lay.rows * S.ROW_BYTES)
        self.assertLess(max(sizes), lay.slices)
        with self.assertRaisesRegex(MemoryError, "not one slice"):
            on_card(SWEEP, lay, 64, free=2 ** 20)


class LayoutTest(unittest.TestCase):
    def test_loops_have_a_row_of_their_own(self):
        lay = G.layout(SWEEP, 14, NESTED)
        loops = int((lay.level == 0).sum())
        self.assertEqual(loops, 1)                           # {2, 3}; nothing is above {6, 7, 8, 13}
        self.assertFalse(np.isin(np.arange(loops), lay.row).any())      # no component counts there
        self.assertEqual(lay.cyclic.sum(), 3)                # and 1, linked to itself

    def test_a_large_loop_costs_no_more_seeds_than_links(self):
        n = 400
        links = [(i, i % 300 + 1) for i in range(1, 301)] + [(7, p) for p in range(301, 401)]
        lay = G.layout(SWEEP, n, links)
        self.assertLessEqual(len(lay.seed_row), len(links))
        self.assertEqual(lay.answers(S.simulate(SWEEP, lay), "excluded").tolist(), G.walked(n, links).tolist())

    def test_ids_outside(self):
        for link in ((0, 1), (1, 4)):
            with self.assertRaisesRegex(ValueError, "names a node"):
                G.layout(SWEEP, 3, [link])

    def test_a_launch_is_checked(self):
        n, links = 700, [(i + 1, i) for i in range(1, 700)]
        lay = G.layout(SWEEP, n, links)
        launch = next(lay.launches(1))
        rows, at = launch.rows, launch.levels
        for bad, why in ((launch._replace(rows=rows[1:], levels=np.r_[0, at[2:] - 1]), "leaves out a row"),
                         (launch._replace(rows=np.r_[rows[0], rows], levels=np.r_[0, at[1:] + 1]), "twice"),
                         (launch._replace(levels=np.delete(at, 1)), "mixes two levels")):
            with self.assertRaisesRegex(AssertionError, why):
                lay.check_launch(bad)


class FaultsTest(unittest.TestCase):
    """Each fault must show on at least one of a few graphs: as a race, a bad
    address, a wrong count or bits left behind."""

    @classmethod
    def setUpClass(cls):
        links = [(i, 1) for i in range(2, 40)] + [(700, i) for i in range(2, 40)] + \
                [(i, i // 2) for i in range(701, 900)] + [(41, 700), (42, 41), (41, 42)]
        cls.graphs = [(900, links), (600, [(i + 1, i) for i in range(1, 600)])]

    def caught(self, edit=None, launches=None, why=None):
        """What showed, up to the first that ``why`` matches."""
        whys = []
        for n, links in self.graphs:
            lay = G.layout(SWEEP, n, links)
            want = G.walked(n, links).tolist()
            for seed in range(3):
                try:
                    counts, _ = on_card(SWEEP, lay, 2, seed=seed, edit=edit,
                                        launches=launches and launches(lay, lay.launches), runs=2)
                    if lay.answers(counts, "excluded").tolist() != want:
                        whys.append("wrong count")
                except (I.Fault, AssertionError) as e:
                    whys.append(str(e))
                if why and whys and re.search(why, whys[-1]):
                    return whys
        return whys

    def test_no_fault(self):
        self.assertEqual(self.caught(), [])

    def test_kernel(self):
        def sub(old, new, count=1):
            return lambda ptx: ptx.replace(old, new, count)
        ordinary = ("ld.global.u32 %one, [%at];\n    add.u32 %one, %one, %n;\n"
                    "    st.global.v1.u32 [%at], {%one};")
        push = "red.relaxed.gpu.global.or.b64 [%there+0], %v0;"
        for name, edit, why in (
            ("no barrier", sub("    bar.sync 0;\n", ""), "race"),
            ("threads with no rows leave", sub("add.u32 %level, %level, 1;", "add.u32 %level, %level, 1;\n"
                                               "    setp.ge.u32 %p, %i, %last;\n    @%p bra $DONE;"),
             "ended while others wait"),
            ("half the row stride", sub("%rowbytes, 32;", "%rowbytes, 16;"), "race|wrong|bits|buffer"),
            ("the slice beside it", sub("mul.wide.u32 %off, %slice, 32;", "mul.wide.u32 %off, %slice, 24;"),
             "race|aligned"),
            ("every thread takes every row", lambda p: re.sub(
                r"(?s)(\$LEVEL:.*?)add\.u32 %i, %i, %thread;", r"\1add.u32 %i, %i, 0;", p).replace(
                "ld.global.u32 %row, [%at];\n    add.u32 %i, %i, %threads;", "ld.global.u32 %row, [%at];\n"
                "    add.u32 %i, %i, 1;"), "race"),
            ("counts for one block only", sub("gpu.global.add.u32", "cta.global.add.u32"), "race: atomic and atomic"),
            ("counts not atomic", sub("red.relaxed.gpu.global.add.u32 [%at], %n;", ordinary), "race"),
            ("a push that stores", sub("@%has0 " + push, "st.global.v1.u64 [%there+0], {%v0};"), "race|wrong"),
            ("a row not cleared", sub("st.global.v2.u64 [%here+0], {%zero, %zero};", ""), "bits left behind"),
            ("a word not counted", sub("    popc.b64 %one, %v3;\n    add.u32 %n, %n, %one;\n", ""), "wrong count"),
            ("a word not pushed", sub("@%has2 red.relaxed.gpu.global.or.b64 [%there+16], %v2;", ""), "wrong count"),
            ("seeds of another slice", sub("mul.lo.u32 %word, %slice, 256;", "mul.lo.u32 %word, %slice, 0;"),
             "race|wrong|buffer"),
            ("seeds one row on", sub("mul.wide.u32 %off, %row, %rowbytes;\n    add.u64 %there",
                                     "add.u32 %row, %row, 1;\n    mul.wide.u32 %off, %row, %rowbytes;\n"
                                     "    add.u64 %there"), "race|wrong|bits|outside"),
            ("levels end one early", sub("add.u32 %level, %level, 1;", "add.u32 %level, %level, 1;\n"
                                         "    setp.ge.u32 %p, %level, %n_levels;\n    @%p bra $LEVEL;"),
             "wrong count|bits"),
        ):
            with self.subTest(fault=name):
                whys = self.caught(edit, why=why)
                self.assertTrue(whys, "not caught")
                self.assertRegex(" ".join(whys), why)

    def test_layout(self):
        def changed(change):
            def launches(lay, given):
                return lambda slices: (change(x) for x in given(slices))
            return launches

        def two_levels_at_once(x):
            return x._replace(levels=np.delete(x.levels, 1)) if len(x.levels) > 2 else x

        def a_row_twice(x):
            return x._replace(rows=np.r_[x.rows[0], x.rows], levels=np.r_[0, x.levels[1:] + 1])

        def a_row_left_out(x):
            return x._replace(rows=x.rows[:-1], levels=np.minimum(x.levels, len(x.rows) - 1))

        for change, why in ((two_levels_at_once, "race"), (a_row_twice, "race"),
                            (a_row_left_out, "wrong count|bits left behind")):
            with self.subTest(fault=change.__name__):
                whys = self.caught(launches=changed(change), why=why)
                self.assertTrue(whys, "not caught")
                self.assertRegex(" ".join(whys), why)

    def test_counts_not_cleared(self):
        real = I.FakeDriver.cuMemsetD32
        with mock.patch.object(I.FakeDriver, "cuMemsetD32",
                               lambda s, at, v, n: real(s, at, v, n) if v else (0,)):
            self.assertIn("wrong count", self.caught(why="wrong count"))

    def test_a_write_beside_a_buffer(self):
        whys = self.caught(lambda p: p.replace("mul.wide.u32 %off, %slice, 4;\n    add.u64 %at, %seeds, %off;",
                                               "sub.u64 %at, %counts, 8;\n    red.relaxed.gpu.global.add.u32 [%at], 1;\n"
                                               "    mul.wide.u32 %off, %slice, 4;\n    add.u64 %at, %seeds, %off;"), why="outside")
        self.assertRegex(" ".join(whys), "wrote outside counts")


class KernelTest(unittest.TestCase):
    def test_popcount_without_numpy_2(self):
        words = np.random.default_rng(0).integers(0, 2 ** 63, (50, 3, S.LANES), np.uint64)
        want = [sum(int(w).bit_count() for w in row.ravel()) for row in words]
        self.assertEqual(S._popcount(words).tolist(), want)
        with mock.patch.object(S, "np", types.SimpleNamespace(unpackbits=np.unpackbits, uint8=np.uint8, uint32=np.uint32,
                                                              ndarray=np.ndarray)):
            self.assertEqual(S._popcount(words).tolist(), want)

    def test_ops(self):
        for change in ({"seed": [["ld", "v"]]}, {"visit": [["push_max", "v"]]}, {"visit": [["ld"]]}):
            with self.assertRaises(ValueError):
                S.emit_sweep_ptx({**SWEEP, **change})

    def test_row_addresses_are_64_bit(self):
        self.assertEqual(S.emit_sweep_ptx(SWEEP).count("mul.wide.u32 %off, %row, %rowbytes;"), 2)
        self.assertNotIn("mul.lo.u32 %off", S.emit_sweep_ptx(SWEEP))

    @unittest.skipUnless(find_ptxas(), "ptxas not found")
    def test_ptxas(self):
        ok, err = assemble_ptx(S.emit_sweep_ptx(SWEEP))
        self.assertTrue(ok, err)


class FullGraphTest(unittest.TestCase):
    """The large graph's path, on a small file."""

    def run_it(self, folder, *more):
        return subprocess.run([sys.executable, str(REPO / "examples/ptx_category_neighbours/gpu_check_sweep.py"),
                               "cpu", *more], capture_output=True, text=True, cwd=folder)

    def test_file(self):
        names = [f"Caf\u00e9_{i}" for i in range(1, 15)]
        order = {}
        for c, p in NESTED:
            for v in (c, p):
                order.setdefault(v, len(order) + 1)
        links = [(order[c], order[p]) for c, p in NESTED]
        want = np.array(reached(len(order), links, False, False), "<u4").tobytes()
        with tempfile.TemporaryDirectory() as folder:
            text = "child\tparent\n" + "".join(f"{names[c - 1]}\t{names[p - 1]}\n" for c, p in NESTED)
            Path(folder, "g.tsv").write_bytes(text.encode())
            sha = hashlib.sha256(text.encode()).hexdigest()
            log = G.Log(None)
            with mock.patch("builtins.print"):
                n, got = G.read_links(Path(folder, "g.tsv"), sha, log)
                self.assertEqual((n, got.tolist()), (len(order), [list(x) for x in links]))
                args = types.SimpleNamespace(full=Path(folder, "g.tsv"), sha256=sha, slices=64, limit=9,
                                             want_sha256=hashlib.sha256(want).hexdigest())
                G.full(SWEEP, log, args, True)
                args.want_sha256 = "0" * 64
                with self.assertRaisesRegex(SystemExit, "not the ones expected"):
                    G.full(SWEEP, log, args, True)
                with self.assertRaisesRegex(SystemExit, "another file"):
                    G.read_links(Path(folder, "g.tsv"), "0" * 64, log)
            self.assertIn("--full needs", self.run_it(folder, "--full", "g.tsv").stderr)


if __name__ == "__main__":
    unittest.main()
