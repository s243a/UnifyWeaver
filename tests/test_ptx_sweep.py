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


def on_card(sweep, layout, slices, *, seed=0, edit=None, launches=None, runs=1, threads=8, free=2 ** 32,
            margin=S.SweepOp.MARGIN):
    """``SweepOp`` as it is, over the interpreter. ``edit`` changes the PTX,
    ``launches`` what the layout hands out."""
    fake = I.FakeDriver(seed, free, margin)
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
        lay = G.layout(SWEEP, len(order), cls.links)
        cls.want = {"bytes": len(text.encode()), "sha256": hashlib.sha256(text.encode()).hexdigest(),
                    "categories": len(order), "links": lay.links, "components": lay.comps, "levels": G.levels(lay),
                    "sum": int(spans.sum()), "largest": int(spans.max()), "counts_bytes": 4 * len(order),
                    "counts_sha256": hashlib.sha256(spans.tobytes()).hexdigest()}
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
        finally:
            for name, data in kept.items():
                (folder / name).write_bytes(data)

    def test_2_wrong_or_unfinished(self):
        code, receipt = self.run_it("full", "other", want={"counts_sha256": "0" * 64})
        self.assertEqual((code, receipt["verdict"]), (1, "failed"))
        self.assertIn("not the processor's", receipt["why"][0])
        code, receipt = self.run_it("full", "shape", want={"levels": 99})
        self.assertEqual((code, receipt["verdict"]), (1, "failed"))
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
        self.assertFalse((self.folder / "never").exists())

    def test_4_verdicts(self):
        """A signal or the driver is never a wrong answer; a wrong answer never less."""
        args = types.SimpleNamespace(do="small", out="nowhere")
        args.repeats, args.cpu = 5, False
        done = [{"stage": "case", "graph": n, "predicate": p, "slices": s, "runs": 5 if n in G.SLICES else 2}
                for n, p, *_ in G.cases(G.sweeps()) for s in G.WIDTHS] + [{"stage": "done"}]
        once = [{**done[0], "runs": 1}, *done[1:]]
        wrong = [{"stage": "wrong", "what": "x"}]
        for log, code, why, verdict in (
                (done, 0, None, "complete"), (done[1:], 0, None, "incomplete"), (done[:-1], 0, None, "incomplete"),
                (done[:1] + done, 0, None, "incomplete"), (once, 0, None, "incomplete"),
                (done[:5], -11, None, "incomplete"), (done[:5], -9, "over 600 seconds", "incomplete"),
                (done[:5] + [{"stage": "stopped", "why": "CUDA driver error 2"}], 3, None, "incomplete"),
                (done[:5] + wrong, 1, None, "failed"), (done[:5] + wrong, -9, "over 600 seconds", "failed"),
                ([], 1, None, "incomplete")):                             # Python's own exit code for a crash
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
                                    max_load=1e9, cpu=False, card_free_mib=2500)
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
        some = [c for c in G.cases(by) if c[0] in ("nested loops", "no links", "random, 257")]
        with mock.patch.dict(sys.modules, {"cuda": types.ModuleType("cuda"), "cuda.bindings": bindings}), \
                mock.patch.object(S, "THREADS", 4), mock.patch.object(G, "CARD_SPARE", 0), \
                mock.patch.object(G, "cases", lambda _by: some), \
                mock.patch.object(G, "Log", lambda _path=None: lambda stage, **more: lines.append((stage, more))):
            args = G.argparse.Namespace(do="small", cpu=False, repeats=1, out=str(self.folder), slices=2,
                                        graph=str(self.graph), want=None, card="stand-in", kernels=None)
            self.assertEqual(G.child(args), 0, lines[-1])
            args.do = "full"
            self.assertEqual(G.child(args), 3)                            # not small's kernels
            self.assertEqual([stage for stage, _ in lines[-2:]], ["start", "stopped"])     # the card wasn't asked
            args.kernels = G.kernel_hash(by)
            with mock.patch.object(G, "FULL", self.want):
                self.assertEqual(G.child(args), 0, lines[-1])
            with mock.patch.object(G, "FULL", {**self.want, "sum": 0}):
                self.assertEqual(G.child(args), 1)
            args.card = "another"
            self.assertEqual(G.child(args), 3)
            self.assertIn("CUDA sees 1 cards, the first stand-in", lines[-1][1]["why"])
        stages = [s for s, _ in lines]
        self.assertEqual(stages.count("case"), 3 * len(some))
        self.assertEqual((stages.count("done"), stages.count("wrong"), stages[-1]), (2, 1, "stopped"))


if __name__ == "__main__":
    unittest.main()
