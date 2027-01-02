# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""CPU checks for the closure sweep (wam_circuit_py/ptx_sweep.py): the program
run by SWI-Prolog, walks over the graph, the NumPy simulator and the printed
PTX in ptx_interpreter.py must all give the same counts, and faults put into
the kernel or the layout must be caught."""

import hashlib
import json
import os
import random
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time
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

NESTED, OTHERS, reached = G.NESTED, G.OTHERS, G.reached


def random_graph(seed, most=40):
    rng = random.Random(seed)
    n = rng.randint(2, most)
    return n, [(rng.randint(1, n), rng.randint(1, n)) for _ in range(rng.randint(0, 2 * n))]


def over(fake, threads=8):
    """The driver's bindings replaced by ``fake``, and small thread blocks."""
    bindings = types.ModuleType("cuda.bindings")
    bindings.driver = fake
    return [mock.patch.dict(sys.modules, {"cuda": types.ModuleType("cuda"), "cuda.bindings": bindings}),
            mock.patch.object(S, "THREADS", threads)]


def on_card(sweep, layout, slices, *, seed=0, edit=None, launches=None, runs=1, threads=8, free=2 ** 32,
            margin=S.SweepOp.MARGIN):
    """``SweepOp`` as it is, over the interpreter. ``edit`` changes the PTX,
    ``launches`` what the layout hands out."""
    fake = I.FakeDriver(seed, free, margin)
    ptx = S.emit_sweep_ptx(sweep)
    if edit:
        changed = edit(ptx)
        if changed == ptx:
            raise ValueError("the edit changed nothing")     # not an AssertionError: those count as caught
        ptx = changed
    patches = [*over(fake, threads), mock.patch.object(S, "emit_sweep_ptx", lambda *_a, **_k: ptx)]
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
            want, lay = reached(n, links), G.layout(SWEEP, n, links)
            for slices in (1, 3):
                with self.subTest(graph=name, slices=slices):
                    counts, sizes = on_card(SWEEP, lay, slices, seed=n, runs=2)
                    self.assertEqual(lay.answers(counts, "excluded").tolist(), want)
                    if links:
                        self.assertEqual(sizes[0], min(slices, lay.slices))
                    if name == "random, 1000" and slices == 3:
                        self.assertEqual(sizes, [3, 1, 3, 1])

    def test_everything_simulated(self):
        by = G.sweeps()
        for name, predicate, n, links, want in G.cases(by):
            if predicate == G.CLOSEST:
                continue                                                 # PickTest
            lay = G.layout(by[predicate], n, links)
            for slices in G.WIDTHS:
                with self.subTest(graph=name, predicate=predicate, slices=slices):
                    G.same(name, lay.answers(S.simulate(by[predicate], lay, slices), by[predicate]["own_loop"]), want)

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
        fixed = 2 ** 20 + 100_000                            # links, lists and margins, and some to spare
        _, sizes = on_card(SWEEP, lay, 64, free=fixed + 2 * lay.rows * S.ROW_BYTES)
        self.assertTrue(1 <= max(sizes) < lay.slices, sizes)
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
        self.assertEqual(lay.answers(S.simulate(SWEEP, lay), "excluded").tolist(), reached(n, links))

    def test_other_names_same_answers(self):
        """The nodes renumbered and the links in another order: the counts move
        with the nodes, and their hash changes."""
        n, links = 300, random_graph(3, 300)[1]
        n = max(max(link) for link in links)
        new = list(range(1, n + 1))
        random.Random(1).shuffle(new)
        moved = [(new[c - 1], new[p - 1]) for c, p in links]
        random.Random(2).shuffle(moved)
        a, b = (lay.answers(S.simulate(SWEEP, lay), "excluded") for lay in
                (G.layout(SWEEP, n, links), G.layout(SWEEP, n, moved)))
        self.assertEqual([b[new[v] - 1] for v in range(n)], a.tolist())
        self.assertNotEqual(a.tobytes(), b.tobytes())

    def test_bad_links(self):
        good = np.array([0, 1])
        for n, a, b in ((3, good, good[:1]), (3, good + 0.5, good), (3, good.reshape(1, 2), good.reshape(1, 2)),
                        (2 ** 31, good, good), (-1, good, good)):
            with self.assertRaises(ValueError):
                S.Layout(n, a, b)
        with self.assertRaisesRegex(ValueError, "at least one slice"):
            next(G.layout(SWEEP, 3, [(1, 2)]).launches(0))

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

    def caught(self, edit=None, launches=None, why=None, **how):
        """What showed, up to the first that ``why`` matches."""
        whys = []
        for n, links in self.graphs:
            lay = G.layout(SWEEP, n, links)
            want = reached(n, links)
            for seed in range(3):
                try:
                    counts, _ = on_card(SWEEP, lay, 2, seed=seed, edit=edit,
                                        launches=launches and launches(lay, lay.launches), runs=2, **how)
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
                    "    st.global.u32 [%at], %one;")
        push = "red.relaxed.gpu.global.or.b64 [%there+0], %v0;"
        for name, edit, why in (
            ("no barrier", sub("    bar.sync 0;\n", ""), "race"),
            ("threads with no rows leave", sub("add.u32 %level, %level, 1;", "add.u32 %level, %level, 1;\n"
                                               "    setp.ge.u32 %p, %i, %last;\n    @%p bra $DONE;"),
             "ended while others wait"),
            ("half the row stride", sub("%rowbytes, 32;", "%rowbytes, 16;"), "race|wrong|bits|outside"),
            ("the slice beside it", sub("mul.wide.u32 %off, %slice, 32;", "mul.wide.u32 %off, %slice, 24;"),
             "race|aligned"),
            ("every thread takes every row", lambda p: re.sub(
                r"(?s)(\$LEVEL:.*?)add\.u32 %i, %i, %thread;", r"\1add.u32 %i, %i, 0;", p).replace(
                "ld.global.u32 %row, [%at];\n    add.u32 %i, %i, %threads;", "ld.global.u32 %row, [%at];\n"
                "    add.u32 %i, %i, 1;"), "race"),
            ("counts for one block only", sub("gpu.global.add.u32", "cta.global.add.u32"), "race: atomic and atomic"),
            ("counts not atomic", sub("red.relaxed.gpu.global.add.u32 [%at], %n;", ordinary), "race"),
            ("a push that stores", sub("@%has0 " + push, "st.global.v2.u64 [%there+0], {%v0, %v1};"), "race|wrong"),
            ("a row not cleared", sub("st.global.v2.u64 [%here+0], {%zero, %zero};", ""), "bits left behind"),
            ("a word not counted", sub("    popc.b64 %one, %v3;\n    add.u32 %n, %n, %one;\n", ""), "wrong count"),
            ("a word not pushed", sub("@%has2 red.relaxed.gpu.global.or.b64 [%there+16], %v2;", ""), "wrong count"),
            ("seeds of another slice", sub("mul.lo.u32 %word, %slice, 256;", "mul.lo.u32 %word, %slice, 0;"),
             "race|wrong|outside"),
            ("seeds one row on", sub("mul.wide.u32 %off, %row, %rowbytes;\n    add.u64 %there",
                                     "add.u32 %row, %row, 1;\n    mul.wide.u32 %off, %row, %rowbytes;\n"
                                     "    add.u64 %there"), "race|wrong|bits|outside"),
            ("levels end one early", sub("add.u32 %level, %level, 1;", "add.u32 %level, %level, 1;\n"
                                         "    setp.ge.u32 %p, %level, %n_levels;\n    @%p bra $LEVEL;"),
             "wrong count|bits"),
            ("a loop with no end", sub("    add.u32 %e, %e, 1;\n", ""), "a loop with no end"),
            ("pushes of two widths", sub("@%has0 " + push, "@%has0 " + push + "\n    red.relaxed.gpu.global.or.b32 [%there+0], %n;"), "race"),
            ("a read beside a buffer", sub("ld.global.u32 %to, [%at];", "ld.global.u32 %to, [%at+0];\n"
                                           "    sub.u64 %at, %counts, 4;\n    ld.global.u32 %n, [%at];"), "outside"),
            ("another barrier", sub("bar.sync 0;", "bar.sync 1;"), "isn't known here"),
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
                                               "    mul.wide.u32 %off, %slice, 4;\n    add.u64 %at, %seeds, %off;"), why="outside", margin=0)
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
        """Another op, order or register is refused by the printer and the simulator."""
        lay, visit = G.layout(SWEEP, 14, NESTED), S.VISIT
        for change in ({"seed": [["ld", "v"]]}, {"seed": []}, {"visit": [["push_max", "v"], *visit[1:]]},
                       {"visit": [["ld", "w"], *visit[1:]]}, {"visit": visit[:1] + visit[4:5] + visit[1:4] + visit[5:]},
                       {"visit": [*visit[:2], ["popc", "n", "w"], *visit[3:]]}, {"visit": visit[:-1]}):
            for use in (S.emit_sweep_ptx, lambda s: S.simulate(s, lay)):
                with self.assertRaisesRegex(ValueError, "not a sweep that is known"):
                    use({**SWEEP, **change})

    def test_row_addresses_are_64_bit(self):
        self.assertEqual(S.emit_sweep_ptx(SWEEP).count("mul.wide.u32 %off, %row, %rowbytes;"), 2)
        self.assertNotIn("mul.lo.u32 %off", S.emit_sweep_ptx(SWEEP))

    @unittest.skipUnless(find_ptxas(), "ptxas not found")
    def test_ptxas(self):
        ok, err = assemble_ptx(S.emit_sweep_ptx(SWEEP))
        self.assertTrue(ok, err)


PICK = S.lower_pick(G.PICKS, "closest/2")


def table(links):
    return np.array(links, np.int64).reshape(-1, 2)


def by_hand(n, links):
    """The picks by the words of the rule, one node at a time; None for no answer."""
    span, children, out = reached(n, links), {}, [None] * n
    for _c, p in links:
        children[p] = children.get(p, 0) + 1
    for c, p in links:
        if 2 <= children[p] <= 32 and (out[c - 1] is None or span[p - 1] < span[out[c - 1] - 1]):
            out[c - 1] = p
    return out


class PickTest(unittest.TestCase):
    """closest.pl: SWI, the rule by hand, the reference of the check, the
    simulator and the printed PTX give every node the same parent or none."""

    def run_card(self, n, links, *, slices=1, seed=0, edit=None, gather=None, runs=1, threads=8):
        """(picks, counts) of ``PickOp`` over the interpreter."""
        fake = I.FakeDriver(seed, 2 ** 32, S.SweepOp.MARGIN)
        ptx = S.emit_pick_ptx(PICK)
        if edit:
            changed = edit(ptx)
            if changed == ptx:
                raise ValueError("the edit changed nothing")
            ptx = changed
        g = gather or S.Gather(PICK, n, table(links))
        with over(fake, threads)[0], over(fake, threads)[1], mock.patch.object(S, "emit_pick_ptx", lambda *_a, **_k: ptx):
            op = S.PickOp(PICK, g, slices=slices, spare=0)
            try:
                for _ in range(runs):
                    picks = op.run()
                return picks.tolist(), g.layout.answers(op.counts(), "excluded").tolist()
            finally:
                op.close()
                assert not fake.memory.buffers, "a buffer was not freed"

    def check(self, n, links, seed=0, swi=True):
        want = by_hand(n, links)
        zero = [p or 0 for p in want]
        if swi:
            facts = " ".join(f"broader({c}, {p})." for c, p in links)
            self.assertEqual(S.oracle(G.PICKS, "closest/2", facts, n), want)
        self.assertEqual(G.picked(n, links, reached(n, links)).tolist(), zero)
        g = S.Gather(PICK, n, table(links))
        rows = S.simulate(PICK["sweep"], g.layout, 2)
        self.assertEqual(S.simulate_pick(PICK, g, rows).tolist(), zero)
        self.assertEqual(self.run_card(n, links, seed=seed, slices=2), (zero, reached(n, links)))
        return zero

    def test_random_graphs(self):
        for s in range(25):
            n, links = random_graph(s)
            with self.subTest(seed=s):
                self.check(n, links + links[: s % 5], s)
        for n, links in ((14, NESTED), (3, []), (1, [(1, 1)]), (1, [(1, 1)] * 2), (1, [(1, 1)] * 3)):
            self.check(n, links)

    def test_the_reference(self):
        """It stands for itself: no order of writes, and a key may be over n."""
        for links, want in (([(1, 1)] * 3, [1]), ([(1, 2), (1, 3), (1, 4)] + [(5, p) for p in (4, 3, 2)], [2, 0, 0, 0, 4]),
                            ([(1, 4), (1, 3), (1, 2)] + [(5, p) for p in (2, 3, 4)], [4, 0, 0, 0, 2])):
            n = len(want)
            self.assertEqual(G.picked(n, links, [7] * n).tolist(), want)
            self.assertEqual(G.picked(n, links, np.bincount([p for _c, p in links], minlength=n + 1)[1:]).tolist(), want)

    def test_shuffled_facts(self):
        """Another order of the facts may only change ties, and does."""
        n, links = random_graph(3, 30)
        seen = set()
        for s in range(6):
            random.Random(s).shuffle(links)
            seen.add(tuple(self.check(n, links, s)))
        self.assertGreater(len(seen), 1)
        span = reached(n, links)
        self.assertEqual(len({tuple(p and span[p - 1] for p in picks) for picks in seen}), 1)

    def test_limits_ties_and_loops(self):
        by = {name: (n, links) for name, n, links in G.pick_graphs()}
        got = self.check(*by["limits and ties"])
        self.assertEqual([got[i - 1] for i in (1, 2, 3, 4)], [913, 921, 931, 0])
        links = by["limits and ties"][1]
        only = {p: {got[c - 1] for c, q in links if q == p and c > 4} for p in (911, 912, 913, 922)}
        self.assertEqual(only, {911: {0}, 912: {912}, 913: {913}, 922: {0}})      # 33, 32, 2, and 31 with 2 repeats
        got = self.check(*by["parents on a loop"])
        self.assertEqual(got, [2, 4, 2, 0, 5, 0, 7, 5, 5, 6, 0, 0])
        rows = S.Gather(PICK, 12, table(by["parents on a loop"][1])).row_of.tolist()
        self.assertEqual([rows[i - 1] == S.NO_ROW for i in (2, 4, 5, 7)], [True, False, False, True])
        self.check(*by["repeats"])

    def test_row_0_is_a_row(self):
        by = {name: (n, links) for name, n, links in G.pick_graphs()}
        for name, first in (("two alike", 2), ("two alike, turned", 4)):
            self.assertEqual(sorted(S.Gather(PICK, 5, table(by[name][1])).row_of[[1, 3]]), [0, 1])
            self.assertEqual(self.check(*by[name])[0], first)

    def test_slices_of_the_graph(self):
        for name in G.SLICES:
            g = G.C.load(name)
            span = G.D.spans(g.n, g.down)
            old = G.D.BySpan(g, 32, span)
            want = [(old.closest(x) or (0,))[0] for x in range(1, g.n + 1)]
            self.assertEqual(G.picked(g.n, g.links, span[1:]).tolist(), want)
            gather = S.Gather(PICK, g.n, table(g.links))
            rows = S.simulate(PICK["sweep"], gather.layout, 64)
            self.assertEqual(S.simulate_pick(PICK, gather, rows).tolist(), want)

    def test_threads_and_blocks(self):
        n, links = random_graph(11, 90)
        want = [p or 0 for p in by_hand(n, links)]
        for threads in (1, 7, n, n + 1, 64):
            self.assertEqual(self.run_card(n, links, threads=threads)[0], want)

    def test_the_same_op_on_other_data(self):
        """Counts and picks are made anew: the op runs on one graph, then on another of its shape."""
        n, links = random_graph(4, 40)
        name = list(range(1, n + 1))
        random.Random(1).shuffle(name)
        other = [(name[c - 1], name[p - 1]) for c, p in links][::-1]
        graphs = [(x, S.Gather(PICK, n, table(x))) for x in (links, other)]
        fake = I.FakeDriver(0, 2 ** 32, S.SweepOp.MARGIN)
        with over(fake)[0], over(fake)[1]:
            op = S.PickOp(PICK, graphs[0][1], slices=1, spare=0)
            with self.assertRaisesRegex(RuntimeError, "no counts of a whole sweep"):
                op.pick()
            for x, g in graphs * 2:
                op.gather, op.layout = g, g.layout
                for what in ("push_at", "push", "seed_row", "seed_col"):
                    op._put(what, getattr(g.layout, what))
                for what in ("at", "to", "degree", "row_of"):
                    op._put(what, getattr(g, what))
                self.assertEqual(op.run().tolist(), [p or 0 for p in by_hand(n, x)])
                self.assertEqual(g.layout.answers(op.counts(), "excluded").tolist(), reached(n, x))
            # a sweep that stops half way leaves nothing to pick from
            with self.assertRaises(TimeoutError):
                op.run(limit=0)
            for use in (op.pick, op.counts):
                with self.assertRaisesRegex(RuntimeError, "no counts of a whole sweep"):
                    use()
            op.close()
        self.assertNotEqual(by_hand(n, links), by_hand(n, other))

    def test_a_damaged_sweep_is_not_read(self):
        n, links = random_graph(4, 40)
        fake, emit = I.FakeDriver(0), S.emit_sweep_ptx
        beside = ("    mul.wide.u32 %off, %slice, 4;\n    add.u64 %at, %seeds, %off;",
                  "    sub.u64 %at, %counts, 8;\n    red.relaxed.gpu.global.add.u32 [%at], 1;\n"
                  "    mul.wide.u32 %off, %slice, 4;\n    add.u64 %at, %seeds, %off;")
        with over(fake)[0], over(fake)[1], mock.patch.object(S, "emit_sweep_ptx", lambda *a, **k: emit(*a, **k).replace(*beside)):
            op = S.PickOp(PICK, S.Gather(PICK, n, table(links)), slices=1, spare=0)
            with self.assertRaisesRegex(AssertionError, "wrote outside counts"):
                op.run()
            self.assertEqual(len(fake.launches), len(op.launch_ms))              # the pick wasn't launched
            with self.assertRaisesRegex(RuntimeError, "no counts of a whole sweep"):
                op.pick()
            op.close()

    def test_faults(self):
        by = {name: (n, links) for name, n, links in G.pick_graphs()}
        graphs = [*by.values(), *(random_graph(s) for s in range(8))]

        def caught(edit=None, change=None):
            whys = []
            for seed, (n, links) in enumerate(graphs):
                g = S.Gather(PICK, n, table(links))
                if change:
                    change(g)
                try:
                    if self.run_card(n, links, edit=edit, gather=g, seed=seed)[0] != [p or 0 for p in by_hand(n, links)]:
                        whys.append("wrong pick")
                except (I.Fault, AssertionError) as e:
                    whys.append(str(e))
            return whys

        def sub(old, new):
            return lambda ptx: ptx.replace(old, new, 1)

        def backwards(g):
            for a, b in zip(g.at[:-1], g.at[1:]):
                g.to[a:b] = g.to[a:b][::-1].copy()

        def set_up(g):
            g.degree = np.bincount(np.unique(np.stack([np.repeat(np.arange(g.n), np.diff(g.at)), g.to]), axis=1)[1],
                                   minlength=g.n)
        self.assertEqual(caught(), [])
        for name, edit, change, why in (
                ("the last of a tie", sub("setp.ge.u32 %p, %r1, %least", "setp.gt.u32 %p, %r1, %least"), None, "wrong"),
                ("links from the last", None, backwards, "wrong"),
                ("1 child is enough", sub("%r0, 2;", "%r0, 1;"), None, "wrong"),
                ("3 children needed", sub("%r0, 2;", "%r0, 3;"), None, "wrong"),
                ("33 children allowed", sub("%r0, 32;", "%r0, 33;"), None, "wrong"),
                ("31 children allowed", sub("%r0, 32;", "%r0, 31;"), None, "wrong"),
                ("repeats not counted", None, set_up, "wrong"),
                ("no row isn't looked for", sub("@%p bra $NONE_r1;", ""), None, "outside"),
                ("row 0 taken for none", sub("%row, 4294967295;", "%row, 0;"), None, "outside|wrong"),
                ("no row read as row 0", None, lambda g: g.row_of.__setitem__(g.row_of == S.NO_ROW, 0), "wrong"),
                ("rows one on", None, lambda g: g.row_of.__setitem__(
                    g.row_of != S.NO_ROW, (g.row_of[g.row_of != S.NO_ROW] + 1) % max(1, g.layout.rows)), "wrong"),
                ("the register of the link before", sub("mov.u32 %r1, 0;", ""), None, "wrong|before it is written"),
                ("numbers from 0", sub("add.u32 %best, %p1, 1;", "mov.u32 %best, %p1;"), None, "wrong"),
                ("no answer isn't written", sub("$ANSWER:\n", "$ANSWER:\n    setp.eq.u32 %p, %best, 0;\n    @%p bra $DONE;\n"),
                 None, "no answer written"),
                ("a thread too many", sub("setp.ge.u32 %p, %node, %nodes;", "setp.gt.u32 %p, %node, %nodes;"), None, "outside"),
                ("one link short", sub("mov.u32 %best, 0;", "mov.u32 %best, 0;\n"
                                       "    setp.ge.u32 %p, %e, %end;\n    @%p bra $ANSWER;\n    sub.u32 %end, %end, 1;"), None, "wrong"),
                ("two threads, one answer", sub("mul.wide.u32 %off, %node, 4;\n    add.u64 %here, %picks",
                                                "shr.u32 %node, %node, 1;\n    mul.wide.u32 %off, %node, 4;\n"
                                                "    add.u64 %here, %picks"), None, "race")):
            with self.subTest(fault=name):
                whys = caught(edit, change)
                self.assertTrue(whys, "not caught")
                self.assertRegex(" ".join(whys), why)

    def test_layout_is_checked(self):
        facts = table(NESTED)
        with self.assertRaisesRegex(ValueError, "aren't the rows of broader/2"):
            S.Gather(PICK, 14, np.c_[facts, facts])
        for wrong in ([(0, 1)], [(1, 15)], [(-1, 1)]):
            with self.assertRaisesRegex(ValueError, "isn't one of 1..nodes"):
                S.Gather(PICK, 14, table(wrong))
        for change, why in ((lambda g: g.at.__setitem__(3, 99), "grouped by node"), (lambda g: g.to.__setitem__(0, 14), "no node"),
                            (lambda g: g.row_of.__setitem__(0, g.layout.rows), "row isn't one"),
                            (lambda g: g.row_of.__setitem__(0, 0), "a loop's members")):
            g = S.Gather(PICK, 14, facts)
            self.assertEqual(g.layout.level[0], 0)                       # a row that holds a loop's members
            change(g)
            with self.assertRaisesRegex(AssertionError, why):
                g.check()

    def test_ops(self):
        g, visit = S.Gather(PICK, 14, table(NESTED)), PICK["visit"]
        for ops in ([], visit[:-1], [*visit, visit[-1]], visit[1:], [["ld_count", "r0", "other"], *visit[1:]],
                    [visit[0], ["skip_unless", "ne", "r0", 2], *visit[2:]], [visit[0], ["skip_unless", "ge", "r0", -1], *visit[2:]],
                    [visit[0], ["skip_unless", "ge", "r0", 2 ** 32], *visit[2:]], [*visit[:-1], ["keep_max", "r1"]]):
            for use in (S.emit_pick_ptx, lambda p: S.simulate_pick(p, g, np.zeros(g.layout.rows, np.uint32))):
                with self.assertRaisesRegex(ValueError, "a pick"):
                    use({**PICK, "visit": ops})

    def test_another_program(self):
        """Another table and order of goals, and the fewest children as the key."""
        text = """:- dynamic(link/3). :- table below/2. :- mode(span(+, -)). :- mode(size(+, -)). :- mode(best(+, -)).
below(P, D) :- link(P, _, D).
below(P, D) :- link(P, _, C), below(C, D).
span(P, N) :- aggregate_all(count, ( below(P, D), \\+ below(D, P) ), N).
size(P, W) :- aggregate_all(count, link(P, _, _), W).
best(X, P) :- aggregate_all(min(W, Q), ( link(Q, _, X), span(Q, N), N > 2, size(Q, W), W < 4, N =< 9 ), min(_, P))."""
        pick = S.lower_pick([], "best/2", program_text=text)
        self.assertEqual((pick["asker"], pick["offered"], pick["degree"]), (3, 1, 1))
        for s in range(6):
            n, links = random_graph(s)
            facts = " ".join(f"link({p}, 5, {c})." for c, p in links)
            want = [p or 0 for p in S.oracle([], "best/2", facts, n, program_text=text)]
            g = S.Gather(pick, n, np.array([(p, 5, c) for c, p in links], np.int64).reshape(-1, 3))
            self.assertEqual(S.simulate_pick(pick, g, S.simulate(pick["sweep"], g.layout)).tolist(), want)
            fake = I.FakeDriver(s, 2 ** 32, S.SweepOp.MARGIN)
            with over(fake)[0], over(fake)[1]:
                op = S.PickOp(pick, g, slices=1, spare=0)
                self.assertEqual(op.run().tolist(), want)
                op.close()

    def test_refused(self):
        with self.assertRaisesRegex(S.Refused, "aggregate"):
            S.lower_pick([], "closest/2", program_text="".join(p.read_text() for p in G.PICKS).replace("min(N, P1)", "max(N, P1)"))

    @unittest.skipUnless(find_ptxas(), "ptxas not found")
    def test_ptxas(self):
        ok, err = assemble_ptx(S.emit_pick_ptx(PICK))
        self.assertTrue(ok, err)


class RunTest(unittest.TestCase):
    """The watched runs of gpu_check_sweep.py, rehearsed without a card."""

    @classmethod
    def setUpClass(cls):
        cls.place = tempfile.TemporaryDirectory()
        cls.folder = Path(cls.place.name)
        names = [f"Caf\u00e9_{i}" for i in range(1, 15)]
        text = "child\tparent\n" + "".join(f"{names[c - 1]}\t{names[p - 1]}\n" for c, p in NESTED)
        cls.graph = cls.folder / "g.tsv"
        cls.graph.write_bytes(text.encode())
        order = {}
        for v in (v for link in NESTED for v in link):
            order.setdefault(v, len(order) + 1)
        cls.links = [(order[c], order[p]) for c, p in NESTED]
        spans = np.array(reached(len(order), cls.links), "<u4")
        lay, picks = G.layout(SWEEP, len(order), cls.links), G.picked(len(order), cls.links, spans)
        cls.want = {"bytes": len(text.encode()), "sha256": hashlib.sha256(text.encode()).hexdigest(),
                    "categories": len(order), "links": lay.links, "components": lay.comps, "levels": G.levels(lay),
                    "sum": int(spans.sum()), "largest": int(spans.max()), "counts_bytes": 4 * len(order),
                    "counts_sha256": hashlib.sha256(spans.tobytes()).hexdigest(),
                    "picks_sha256": hashlib.sha256(picks.astype("<u4").tobytes()).hexdigest(),
                    "picks": G.pick_numbers(len(order), cls.links, spans, picks)}
        cls.commit = G.git("rev-parse", "HEAD")

    @classmethod
    def tearDownClass(cls):
        cls.place.cleanup()

    def run_it(self, do, out, *more, want=None, graph=None, idle=True):
        """(exit code or the reason not to start, receipt or None)"""
        args = [do, *([str(graph or self.graph), "--after", str(self.folder / "small")] if do == "full" else []),
                "--cpu", "--out", str(self.folder / out), "--commit", self.commit, "--memory-gb", "2",
                "--want", json.dumps({**self.want, **(want or {})}), *more]
        real = G.git
        with mock.patch.object(G, "git", lambda *a: "" if a[0] == "status" else real(*a)), mock.patch("builtins.print"), \
                mock.patch.object(os, "getloadavg", lambda: (0.0 if idle else 9.0,) * 3):
            try:
                code = G.main(args)
            except SystemExit as e:
                return str(e), None
        return code, json.loads((self.folder / out / "receipt.json").read_text())

    def test_1_small_then_full(self):
        why, _ = self.run_it("full", "early")
        self.assertRegex(why, "not started: .*isn't a complete run of small: FileNotFoundError")
        code, receipt = self.run_it("small", "small")
        self.assertEqual((code, receipt["verdict"], receipt["why"]), (0, "complete", []))
        code, receipt = self.run_it("full", "full")
        self.assertEqual((code, receipt["verdict"], receipt["why"]), (0, "complete", []))
        self.assertEqual(receipt["sha256"]["counts.u32"], self.want["counts_sha256"])
        self.assertEqual(receipt["kernels_sha256"], receipt["after"]["kernels_sha256"])
        said = G.read_log(self.folder / "full" / "log.jsonl")[-4:-2]
        self.assertEqual([e["stage"] for e in said], ["right picks", "picks"])
        self.assertEqual([e["sha256"] for e in said], [receipt["sha256"]["picks.u32"]] * 2)
        for out in ("small", "full"):                                     # C++, built for the run and loaded again
            log = G.read_log(self.folder / out / "log.jsonl")
            built = [e for e in log if e["stage"] == "library"]
            self.assertEqual([e["built"] for e in built], [True, False])
            self.assertEqual(json.loads((self.folder / out / "receipt.json").read_text())["library"], G.identity(built[0]))
        times = next(e for e in log if e["stage"] == "times")
        for since in ("seconds_from_links", "seconds_from_file"):
            self.assertEqual(list(times[since]), ["counts_in_memory", "counts_and_picks"])
            self.assertEqual(sorted(times[since].values()), list(times[since].values()))
        self.assertGreater(times["list_bytes_at_once"], 0)
        self.assertRegex(self.run_it("full", "never", "--prepare", "numpy")[0], "prepared with native")

    def test_1d_prepared_in_numpy(self):
        code, receipt = self.run_it("small", "small_numpy", "--prepare", "numpy")
        self.assertEqual((code, receipt["verdict"], receipt["prepare"]), (0, "complete", "numpy"))
        self.assertNotIn("library", [e["stage"] for e in G.read_log(self.folder / "small_numpy" / "log.jsonl")])

    def test_1e_no_compiler_is_no_numpy(self):
        with mock.patch.dict(os.environ, {"CXX": "no-such-compiler"}):
            code, receipt = self.run_it("small", "no_compiler")
        self.assertEqual((code, receipt["verdict"]), (3, "incomplete"))
        self.assertIn("Unavailable: no C++ compiler", receipt["why"][0])
        self.assertNotIn("case", [e["stage"] for e in G.read_log(self.folder / "no_compiler" / "log.jsonl")])

    def test_1b_small_has_to_be_whole(self):
        """A receipt that says complete isn't enough: its log has to be the one it names, with each case once."""
        folder = self.folder / "small"
        kept = {name: (folder / name).read_bytes() for name in ("log.jsonl", "receipt.json")}
        lines, receipt = kept["log.jsonl"].decode().splitlines(True), json.loads(kept["receipt.json"])
        case = next(i for i, line in enumerate(lines) if '"case"' in line)

        def leave(text, **more):
            (folder / "log.jsonl").write_text(text)
            (folder / "receipt.json").write_text(json.dumps({**receipt, "sha256": {
                "log.jsonl": G.sha256(folder / "log.jsonl")}, **more}))
        try:
            for text, more, why in (
                    ("".join(lines[:case] + lines[case + 1:]), {}, "of .* cases"),
                    ("".join(lines + [lines[case]]), {}, "times in all"),
                    ("".join(lines), {"sha256": {"log.jsonl": "0"}}, "its log has changed"),
                    ("".join(lines), {"verdict": "incomplete"}, "small, incomplete"),
                    ("".join(lines), {"commit": "abc"}, "another commit"), ("".join(lines), {"cpu": False}, "small, complete")):
                leave(text, **more)
                self.assertRegex(self.run_it("full", "never")[0], why)
            leave("".join(lines), kernels_sha256="0" * 64)               # noticed by the process itself, first thing
            code, got = self.run_it("full", "kernels")
            self.assertEqual((code, got["verdict"]), (3, "incomplete"))
            self.assertIn("aren't the kernels", got["why"][0])
            self.assertNotIn("read", [e["stage"] for e in G.read_log(self.folder / "kernels" / "log.jsonl")])
            other = {**receipt["library"], "library_sha256": "0" * 64}
            leave("".join(lines), library=other)
            self.assertRegex(self.run_it("full", "never")[0], "library isn't the one in its log")
            leave("".join(lines).replace(receipt["library"]["library_sha256"], "0" * 64), library=other)
            code, got = self.run_it("full", "library")                   # the same source, another file built
            self.assertEqual((code, got["verdict"]), (3, "incomplete"))
            self.assertIn("isn't the library that small had", got["why"][0])
            self.assertNotIn("read", [e["stage"] for e in G.read_log(self.folder / "library" / "log.jsonl")])
        finally:
            for name, data in kept.items():
                (folder / name).write_bytes(data)

    def test_1c_what_full_left_is_read_again(self):
        """Changes to the log and the files of a complete run of full: an exit without an error isn't enough."""
        self.assertTrue((self.folder / "full" / "receipt.json").exists())
        out = self.folder / "changed"
        args = types.SimpleNamespace(do="full", out=str(out), graph=str(self.graph), commit=self.commit,
                                     prepare="native")
        lines = G.read_log(self.folder / "full" / "log.jsonl")
        files = {name: (self.folder / "full" / name).read_bytes() for name in ("counts.u32", "picks.u32")}
        out.mkdir()
        real = G.git

        def verdict(log=lines, status="", head=None, tail="", **other):
            for name, data in files.items():
                data = other.get(name[:-4], data)
                (out / name).unlink(missing_ok=True)
                if data is not None:
                    (out / name).write_bytes(data)
            (out / "log.jsonl").write_text("".join(json.dumps(e) + "\n" for e in log[:-1]) + tail + json.dumps(log[-1]) + "\n")
            with mock.patch.object(G, "git", lambda *a: status if a[0] == "status" else head or real(*a)):
                return G.judge(args, G.read_log(out / "log.jsonl"), self.want, 0, None)

        def changed(stage, **more):
            return [{**e, **more} if e["stage"] == stage else e for e in lines]

        def without(stage, field=None):
            return [{k: v for k, v in e.items() if k != field} if e["stage"] == stage else e for e in lines
                    if field or e["stage"] != stage]
        self.assertEqual(verdict(), ("complete", []))
        twice = {stage: [f for e in lines for f in ([e, e] if e["stage"] == stage else [e])]
                 for stage in ("counts", "right picks", "picks")}
        both = [{**e, "sha256": "0" * 64} if "picks" in e["stage"] else e for e in lines]
        short = [{**e, "bytes": 4} if "picks" in e["stage"] else e for e in lines]
        built = [e for e in lines if e["stage"] == "library"]
        for log in (*twice.values(), *map(without, twice), without("proved"), changed("proved", what=["layout"]), without("library"), changed("library", built=False),
                    changed("library", source_sha256="0"),
                    without("library", "compiler_sha256"), [{**e, "library_sha256": "0"} if e is built[1] else e for e in lines],
                    changed("start", prepare="numpy"), without("start", "prepare")):
            self.assertEqual(verdict(log)[0], "incomplete")
        for log in (changed("counts", sum=1), changed("counts", largest=1), changed("counts", bytes=4), changed("counts", sha256="0"),
                    without("counts", "sum"), changed("right picks", tied_spans=99), without("right picks", "with_several"),
                    changed("picks", sha256="0" * 64), changed("picks", bytes=4), without("picks", "sha256"), both, short,
                    without("right picks", "sha256")):
            self.assertEqual(verdict(log)[0], "failed")
        for name in ("counts", "picks"):
            data = files[name + ".u32"]
            self.assertEqual(verdict(**{name: data[:-4]})[0], "failed")
            self.assertEqual(verdict(**{name: bytes([data[0] ^ 1]) + data[1:]})[0], "failed")
            self.assertEqual(verdict(**{name: None})[0], "incomplete")
        for how, why in (({"tail": '{"stage": "co\n'}, "can't be read"), ({"tail": "7\n"}, "can't be read"),
                         ({"status": " M x"}, "code changed"), ({"head": "abc"}, "code changed")):
            got = verdict(**how)
            self.assertEqual(got[0], "incomplete")
            self.assertRegex(got[1][0], why)

    def test_2_wrong_or_unfinished(self):
        code, receipt = self.run_it("full", "other", want={"counts_sha256": "0" * 64})
        self.assertEqual((code, receipt["verdict"]), (1, "failed"))
        self.assertIn("not the processor's", receipt["why"][0])
        code, receipt = self.run_it("full", "shape", want={"levels": 99})
        self.assertEqual((code, receipt["verdict"]), (1, "failed"))
        code, receipt = self.run_it("full", "picks", want={"picks": {**self.want["picks"], "tied_spans": 99}})
        self.assertEqual((code, receipt["verdict"]), (1, "failed"))
        self.assertIn("the picks' numbers", receipt["why"][0])
        code, receipt = self.run_it("full", "picks_hash", want={"picks_sha256": "0" * 64})
        self.assertEqual((code, receipt["verdict"]), (1, "failed"))
        self.assertIn("not the ones known to be right", receipt["why"][0])
        code, receipt = self.run_it("full", "late", "--minutes", "0.001")
        self.assertEqual((code, receipt["verdict"]), (3, "incomplete"))
        self.assertRegex(receipt["why"][0], "over 0.06 seconds")
        code, receipt = self.run_it("full", "big", "--memory-gb", "0.01")
        self.assertEqual((code, receipt["verdict"]), (3, "incomplete"))
        self.assertRegex(receipt["why"][0], "GB of memory")

    def test_3_not_started(self):
        for more, why in (({"want": {"bytes": 7}}, "isn't a file of 7 bytes"), ({"want": {"sha256": "0" * 64}}, "another file"),
                          ({"idle": False}, "processor is busy")):
            self.assertRegex(self.run_it("full", "never", **more)[0], why)
        self.assertRegex(self.run_it("small", "small")[0], "exists")
        self.assertRegex(self.run_it("small", "never", "--memory-gb", "100000")[0], "memory is free")
        for limit in ("0", "-1", "nan", "inf"):
            self.assertRegex(self.run_it("small", "never", "--minutes", limit)[0], "not a number over 0")
        self.assertRegex(self.run_it("small", "never", "--commit", "abc")[0], "not abc")
        open_to_all = self.folder / "open"
        open_to_all.mkdir()
        open_to_all.chmod(0o777)
        self.assertRegex(self.run_it("small", "open/never")[0], "library can't be built at --out: others can write")
        self.assertFalse((self.folder / "never").exists())

    def test_4_verdicts(self):
        """A signal or the driver is never a wrong answer; a wrong answer never less."""
        args = types.SimpleNamespace(do="small", out="nowhere", commit=self.commit)
        args.repeats, args.cpu, args.prepare = 5, False, "numpy"
        done = [{"stage": "start", "prepare": "numpy"}]
        done += [{"stage": "case", "graph": n, "predicate": p, "slices": s, "runs": 5 if n in G.SLICES else 2}
                for n, p, *_ in G.cases(G.sweeps()) for s in G.WIDTHS] + [{"stage": "done"}]
        once = [done[0], {**done[1], "runs": 1}, *done[2:]]
        wrong = [{"stage": "wrong", "what": "x"}]
        real = G.git
        clean = mock.patch.object(G, "git", lambda *a: "" if a[0] == "status" else real(*a))
        for log, code, why, verdict in (
                (done, 0, None, "complete"), (done[:1] + done[2:], 0, None, "incomplete"), (done[1:], 0, None, "incomplete"), (done[:-1], 0, None, "incomplete"),
                (done[:2] + done[1:], 0, None, "incomplete"), (once, 0, None, "incomplete"),
                (done[:5], -11, None, "incomplete"), (done[:5], -9, "over 600 seconds", "incomplete"),
                (done[:5] + [{"stage": "stopped", "why": "CUDA driver error 2"}], 3, None, "incomplete"),
                (done[:5] + wrong, 1, None, "failed"), (done[:5] + wrong, -9, "over 600 seconds", "failed"),
                ([], 1, None, "incomplete")):                             # Python's own exit code for a crash
            with clean:
                self.assertEqual(G.judge(args, log, {}, code, why)[0], verdict)

    def test_4b_the_whole_session_is_watched(self):
        """Memory of a process that the watched one started counts, and it is stopped with it."""
        grandchild = "import time; x = bytearray(150_000_000); print('up', flush=True); time.sleep(60)"
        command = [sys.executable, "-c", "import subprocess, sys; subprocess.run([sys.executable, '-c', sys.argv[1]])",
                   grandchild]
        code, why, most = G.watched(command, self.folder / "errors_1", 0.12, 30)
        self.assertEqual((code, why), (-9, "over 0.12 GB of memory"))
        self.assertGreater(most, 0.12)
        for _ in range(50):                                               # its session's id is gone with it
            if not subprocess.run(["pgrep", "-f", "bytearray.150_000_000"], capture_output=True).stdout:
                break
            time.sleep(0.1)
        else:
            self.fail("the process it started is still there")

    def test_4c_interrupted(self):
        threading.Timer(0.5, os.kill, (os.getpid(), signal.SIGTERM)).start()
        code, why, _ = G.watched([sys.executable, "-c", "import time; time.sleep(60)"], self.folder / "errors_2", 1, 30)
        self.assertEqual((code, why), (-9, "interrupted"))

    def test_5_the_card_is_asked_first(self):
        args = G.argparse.Namespace(do="small", out=str(self.folder / "never"), commit=self.commit, memory_gb=0.1,
                                    max_load=1e9, cpu=False, card_free_mib=2500, prepare="native")
        for busy, free, why in ((50, 5000, "busy: 50%"), (0, 1000, "1000 MiB")):
            with mock.patch.object(G, "the_card_now", lambda b=busy, f=free: {"busy_percent": b, "free_mib": f}):
                self.assertRegex("; ".join(G.problems(args, {})[0]), why)
        with mock.patch("shutil.which", lambda _: "/bin/true"), mock.patch.object(G.time, "sleep", lambda _: None), \
                mock.patch.object(subprocess, "run", lambda *_a, **_k: types.SimpleNamespace(stdout="a, 1, 6, 5, 0\nb, 1, 6, 5, 0\n")):
            with self.assertRaisesRegex(ValueError, "2 cards"):
                G.the_card_now()
        with self.assertRaisesRegex(SystemExit, "--want is for --cpu"):
            G.main(["small", "--out", str(self.folder / "never"), "--commit", self.commit, "--want", "{}"])

    def test_6_card_path(self):
        """What the watched process does on a card, over the interpreter."""
        fake = I.FakeDriver(1, margin=S.SweepOp.MARGIN)
        fake.cuDeviceGetName = lambda *_: (0, b"stand-in\0\0")
        fake.cuDriverGetVersion = lambda: (0, 13010)
        fake.cuDeviceGetCount = lambda: (0, 1)
        bindings = types.ModuleType("cuda.bindings")
        bindings.driver = fake
        lines = []
        by = G.sweeps()
        some = [c for c in G.cases(by) if c[0] in ("nested loops", "no links", "random, 257", "parents on a loop")]
        with mock.patch.dict(sys.modules, {"cuda": types.ModuleType("cuda"), "cuda.bindings": bindings}), \
                mock.patch.object(S, "THREADS", 4), mock.patch.object(G, "CARD_SPARE", 0), \
                mock.patch.object(G, "cases", lambda _by: some), \
                mock.patch.object(G, "Log", lambda _path=None: lambda stage, **more: lines.append((stage, more))):
            args = G.argparse.Namespace(do="small", cpu=False, repeats=1, out=str(self.folder), slices=2,
                                        graph=str(self.graph), want=None, card="stand-in", kernels=None, prepare="native")

            def again():                                                  # each run has a folder of its own
                args.out = tempfile.mkdtemp(dir=self.folder)
                return G.child(args)
            self.assertEqual(again(), 0, lines[-1])
            args.library = json.dumps(G.identity(next(more for stage, more in lines if stage == "library")))
            args.do = "full"
            self.assertEqual(again(), 3)                            # not small's kernels
            self.assertEqual([stage for stage, _ in lines[-2:]], ["start", "stopped"])     # the card wasn't asked
            args.kernels = G.kernel_hash(by)
            with mock.patch.object(G, "FULL", self.want):
                self.assertEqual(again(), 0, lines[-1])
            times = next(more for stage, more in lines if stage == "times")
            self.assertEqual(list(times["seconds_from_links"]), ["counts_on_card", "counts_in_memory", "counts_and_picks"])
            self.assertLessEqual({"clear", "lists", "send", "launches", "read", "pick"}, set(times["parts"]))
            with mock.patch.object(G, "FULL", {**self.want, "sum": 0}):
                self.assertEqual(again(), 1)
            args.card = "another"
            self.assertEqual(again(), 3)
            self.assertIn("CUDA sees 1 cards, the first stand-in", lines[-1][1]["why"])
        stages = [s for s, _ in lines]
        self.assertEqual(stages.count("case"), 3 * len(some))
        self.assertEqual((stages.count("done"), stages.count("wrong"), stages[-1]), (2, 1, "stopped"))


if __name__ == "__main__":
    unittest.main()
