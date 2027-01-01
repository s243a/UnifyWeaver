# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""CPU checks for ptx_sweep_diffs.py: after every update both answers are those of
the changed facts, by walks and by SWI-Prolog, on NumPy and through the printed
PTX in ptx_interpreter.py. An update that is broken off at any step leaves the
facts as they were, and no answer is given from tables that can't be trusted."""

import hashlib
import json
import random
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "examples" / "ptx_category_neighbours"), str(REPO / "tests"),
                str(REPO / "src" / "unifyweaver" / "targets")]

import gpu_check_diffs as R  # noqa: E402
import gpu_check_sweep as G  # noqa: E402
import ptx_interpreter as I  # noqa: E402
import test_ptx_sweep as T  # noqa: E402
from wam_circuit_py import ptx_sweep as S  # noqa: E402
from wam_circuit_py import ptx_sweep_diffs as D  # noqa: E402
from wam_circuit_py.ptx_backend import assemble_ptx, find_ptxas  # noqa: E402

CLOSEST = S.lower_pick(G.PICKS, G.CLOSEST)


def walks(n, facts):
    """Both answers from sets and the clauses read aloud, sharing no code with the sweep or the pick."""
    down = [set() for _ in range(n + 1)]
    children = [0] * (n + 1)
    for c, p in facts:
        down[p].add(c)
        children[p] += 1
    below = [set()]
    for x in range(1, n + 1):
        got, todo = set(), list(down[x])
        while todo:
            y = todo.pop()
            if y not in got:
                got.add(y)
                todo += down[y]
        below.append(got)
    counts = [sum(x not in below[y] for y in below[x]) for x in range(1, n + 1)]
    picks = []
    for x in range(1, n + 1):
        best = 0
        for c, p in facts:
            if c == x and 2 <= children[p] <= 32 and (not best or counts[p - 1] < counts[best - 1]):
                best = p
        picks.append(best)
    return counts, picks


def some_graph(rng, most=40, kind=0):
    n = rng.randint(1, most)
    facts = [(rng.randint(1, n), rng.randint(1, n)) for _ in range(rng.randint(0, 2 * n))]
    if kind % 2:                                          # without loops, but for links to oneself
        facts = [(max(f), min(f)) for f in facts]
    if kind % 3 == 0 and n > 34:                          # a parent at the limit of 32 children
        facts += [(x, 1) for x in range(2, 2 + rng.randint(30, 33))]
    return n, facts


def some_edit(rng, n, facts, most=4):
    """(add, remove), and the facts after them: one of each goes, the first."""
    remove = [facts[i] for i in rng.sample(range(len(facts)), rng.randint(0, min(most, len(facts))))]
    add = [(rng.randint(1, n), rng.randint(1, n)) for _ in range(rng.randint(0, most))]
    if remove and rng.random() < .4:                      # out, and back in at the end
        add.insert(rng.randint(0, len(add)), remove[0])
    if add and rng.random() < .3:                         # the same one twice
        add.append(add[0])
    after = list(facts)
    for f in remove:
        after.remove(f)
    return add, remove, after + add


def on_card(seed=0, edit=None, threads=8, free=2 ** 32, **how):
    """A ``CardEngine`` over the interpreter: (the engine, its driver, what to stop at the end)."""
    fake = I.FakeDriver(seed, free, S.SweepOp.MARGIN)
    patches = T.over(fake, threads)
    if edit:
        load = fake.cuModuleLoadData

        def changed(image):
            text = image.rstrip(b"\0").decode()
            return load(edit(text).encode() + b"\0")
        fake.cuModuleLoadData = changed
    for p in patches:
        p.start()

    def stop():
        for p in reversed(patches):
            p.stop()
    return D.CardEngine(CLOSEST, spare=0, **how), fake, stop


class Base(unittest.TestCase):
    def right(self, live, n, facts):
        counts, picks = walks(n, facts)
        self.assertEqual(live.counts().tolist(), counts)
        self.assertEqual(live.picks().tolist(), picks)
        self.assertEqual(sorted(map(tuple, live.facts().tolist())), sorted(facts))
        live.check()


class UpdateTest(Base):
    def go(self, seed, updates, engine=None, most=40, **how):
        rng = random.Random(seed)
        n, facts = some_graph(rng, most, seed)
        live = D.Live(CLOSEST, n, facts, engine or D.NumpyEngine(CLOSEST), **{"share": 1e9, **how})
        self.right(live, n, facts)
        ways = []
        for k in range(updates):
            add, remove, facts = some_edit(rng, n, facts)
            ways.append(live.update(add, remove, number=k + 1))
            self.right(live, n, facts)
        self.assertEqual(live.number, updates)
        return ways

    def test_random_updates(self):
        ways = [w for seed in range(150) for w in self.go(seed, 6)]
        self.assertEqual({w["way"] for w in ways}, {"part", "none"})

    def test_rows_that_move_and_tables_made_anew(self):
        anew = [w["anew"] for seed in range(150) for w in self.go(seed, 6, slots=1, spare=5)]
        self.assertTrue(30 < sum(anew) < len(anew) - 30, sum(anew))

    def test_too_wide_is_a_whole_recount(self):
        for share in (0, 1, 2):
            with mock.patch.object(D, "LAUNCH_AS_LINKS", 0):
                ways = [w["way"] for seed in range(60) for w in self.go(seed, 5, share=share)]
            self.assertIn("whole", ways)
            self.assertEqual("part" in ways, share > 0)

    def test_on_the_card(self):
        moved = 0
        for seed in range(25):
            engine, fake, stop = on_card(seed, threads=8 if seed % 2 else 3)
            try:
                moved += sum(w["anew"] for w in self.go(seed, 4, engine, 24, slots=2, spare=6,
                                                        share=1e9 if seed % 4 else 0))
                self.assertEqual(len(engine.modules), 3)          # compiled once
                engine.close()
                self.assertFalse(fake.memory.buffers, "a buffer was not freed")
            finally:
                stop()
        self.assertGreater(moved, 0)

    def test_many_columns_on_the_card(self):
        """More than one slice and more than one launch, before and after."""
        n = 700
        facts = [(x, x // 3 + 1) for x in range(2, n + 1)]
        engine, fake, stop = on_card(3, slices=2)
        try:
            live = D.Live(CLOSEST, n, facts, engine, share=1e9)
            facts.remove((2, 1))
            fake.launches.clear()
            stats = live.update([(2, 3)], [(2, 1)])
            self.right(live, n, facts + [(2, 3)])
            self.assertEqual(stats["way"], "part")
            self.assertGreater(stats["columns"], 256)
            engine.close()
        finally:
            stop()

    def test_the_real_slices(self):
        import categories
        for name in ("wide_enwiki", "wide_simplewiki"):
            g = categories.load(name)
            rng = random.Random(1)
            facts = [tuple(f) for f in g.links]
            live = D.Live(CLOSEST, g.n, facts, D.NumpyEngine(CLOSEST), share=1e9)
            for _ in range(25):
                moved = rng.sample(facts, rng.randint(1, 3))
                add = [(c, rng.choice(facts)[1]) for c, _ in moved]
                for f in moved:
                    facts.remove(f)
                facts += add
                live.update(add, moved)
            counts = G.reached(g.n, facts)
            self.assertEqual(live.counts().tolist(), counts)
            self.assertEqual(live.picks().tolist(), G.picked(g.n, facts, counts).tolist())
            live.check()

    def test_prolog_says_the_same(self):
        """The programs themselves, over facts that SWI retracts and asserts."""
        rng = random.Random(5)
        script, want = [], []
        for seed in range(12):
            n, facts = some_graph(rng, 14, seed)
            live = D.Live(CLOSEST, n, facts, D.NumpyEngine(CLOSEST), share=1e9)
            script.append("retractall(broader(_, _))," + "".join(f"assertz(broader({c}, {p}))," for c, p in facts))
            for _ in range(4):
                add, remove, facts = some_edit(rng, n, facts)
                live.update(add, remove)
                script.append("".join(f"once(retract(broader({c}, {p})))," for c, p in remove) +
                              "".join(f"assertz(broader({c}, {p}))," for c, p in add) +
                              f"abolish_all_tables, answers({n}),")
                want.append([live.counts().tolist(), live.picks().tolist()])
        program = "".join(Path(p).read_text() for p in G.PICKS)
        program += ("\n:- dynamic broader/2.\nanswers(N) :- numlist(1, N, L),\n"
                    "    findall(S, (member(X, L), (span(X, S) -> true ; S = 0)), Ss),\n"
                    "    findall(P, (member(X, L), (closest(X, P) -> true ; P = 0)), Ps),\n"
                    "    print([Ss, Ps]), nl.\n" +
                    "".join(f"step({i}) :- {s} true.\n" for i, s in enumerate(script)) +
                    f"main :- forall(between(0, {len(script) - 1}, I), step(I)).\n")
        with tempfile.TemporaryDirectory() as d:
            file = Path(d) / "p.pl"
            file.write_text(program)
            out = subprocess.run(["swipl", "-q", "-g", "main", "-t", "halt", str(file)], capture_output=True, text=True,
                                 timeout=120)
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertEqual([eval(line) for line in out.stdout.splitlines()], want)        # lists of numbers


class RowsTest(unittest.TestCase):
    def test_gaps_keep_the_order(self):
        rows = D.Rows(3, np.array([0, 0, 0, 2]), np.array([7, 8, 9, 7]), slots=4, spare=10)

        def apply(remove, add):
            w = rows.edit(remove, add)
            for name in ("to", "at", "used", "room"):
                index, value = getattr(w, name)
                getattr(rows, name)[index] = value
            rows.end = w.end
            return w
        w = apply([(0, 8)], [(0, 5)])
        self.assertEqual(rows.to[:4].tolist(), [7, D.GAP, 9, 5])              # one word out, one in
        self.assertEqual(w.to[0].tolist(), [1, 3])
        apply([], [(0, 6)])                                                   # full: the gap is closed
        self.assertEqual(rows.to[:4].tolist(), [7, 9, 5, 6])
        self.assertEqual(rows.end, 12)
        apply([(0, 6)], [])                                                   # the last one leaves no gap
        self.assertEqual((rows.to[:4].tolist(), rows.used[0]), ([7, 9, 5, D.GAP], 3))
        apply([], [(0, 7), (0, 7)])                                           # moves, with twice the room
        self.assertEqual((rows.at[0], rows.used[0], rows.room[0], rows.end), (12, 5, 10, 22))
        to, of = D.View(rows, {2: np.array([1, 1])}).spread(np.array([0, 1, 2]))
        self.assertEqual((to.tolist(), of.tolist()), ([7, 9, 5, 7, 7, 1, 1], [0] * 5 + [2] * 2))

    def test_no_such_fact(self):
        rows = D.Rows(2, np.array([0, 0]), np.array([1, 1]), slots=2)
        with self.assertRaisesRegex(ValueError, "not as often"):
            rows.edit([(0, 1)] * 3, [])


class LayoutTest(unittest.TestCase):
    """The columns wanted, as a part of ``Layout``."""

    def test_counts_of_some_columns(self):
        rng = random.Random(2)
        sweep = CLOSEST["sweep"]
        for seed in range(150):
            n, facts = some_graph(rng, 40, seed)
            node, nxt = np.array([p for _, p in facts], int) - 1, np.array([c for c, _ in facts], int) - 1
            wanted = np.array(sorted(rng.sample(range(n), rng.randint(0, n))), int)
            lay = S.Layout(n, node, nxt, wanted)
            self.assertEqual((lay.n, lay.columns), (n, len(wanted)))
            down = [set(nxt[node == x].tolist()) for x in range(n)]
            below = []
            for x in range(n):
                got, todo = set(), list(down[x])
                while todo:
                    y = todo.pop()
                    if y not in got:
                        got.add(y)
                        todo += down[y]
                below.append(got)
            counts = S.simulate(sweep, lay, 2)
            some = set(wanted.tolist())
            self.assertEqual(lay.answers(counts, "excluded").tolist(),
                             [sum(y in some and x not in below[y] for y in below[x]) for x in range(n)])
            self.assertEqual(lay.answers(counts, "included").tolist(), [len(some & below[x]) for x in range(n)])

    def test_all_wanted_is_the_same_layout(self):
        rng = random.Random(3)
        for seed in range(30):
            n, facts = some_graph(rng, 40, seed)
            node, nxt = np.array([p for _, p in facts], int) - 1, np.array([c for c, _ in facts], int) - 1
            one, two = S.Layout(n, node, nxt), S.Layout(n, node, nxt, np.arange(n))
            for name, value in vars(one).items():
                if name != "seconds":
                    self.assertTrue(np.array_equal(value, getattr(two, name)), name)

    def test_what_may_be_wanted(self):
        for wanted in ([3], [-1], [0, 0], [[0]], [.5]):
            with self.assertRaises(ValueError):
                S.Layout(3, np.array([0]), np.array([1]), np.array(wanted))


class AllOrNothingTest(Base):
    FACTS = [(2, 1), (3, 1), (4, 2), (5, 2), (4, 3), (5, 3), (6, 4), (7, 4), (6, 5), (7, 5), (1, 8)]
    ADD, REMOVE = [(6, 3), (8, 7), (2, 3)], [(4, 2), (1, 8)]
    AFTER = [(2, 1), (3, 1), (5, 2), (4, 3), (5, 3), (6, 4), (7, 4), (6, 5), (7, 5), *ADD]

    def host(self, live):
        return [np.copy(x) for r in (live.up, live.down) for x in (r.to, r.at, r.used, r.room, r.end)] + \
            [live.degree.copy(), live.spans.copy(), live.links, live.number]

    def same(self, a, b):
        self.assertTrue(all(np.array_equal(x, y) for x, y in zip(a, b)))

    def test_a_batch_that_cannot_be_done(self):
        live = D.Live(CLOSEST, 8, self.FACTS, D.NumpyEngine(CLOSEST))
        was = self.host(live)
        for add, remove, why in (([(1, 9)], [], "1..nodes"), ([(0, 1)], [], "1..nodes"), ([], [(1, 2)], "no such fact"),
                                 ([(3, 4)], [(2, 1), (2, 1)], "not as often"), ([(1, 2, 3)], [], "pairs"),
                                 ([(1.5, 2)], [], "pairs")):
            with self.assertRaisesRegex(ValueError, why):
                live.update(add, remove)
            self.same(was, self.host(live))
            self.right(live, 8, self.FACTS)
        with self.assertRaisesRegex(ValueError, "update 2 came after 0"):
            live.update([], [], number=2)
        live.update(self.ADD, self.REMOVE, number=1)
        self.right(live, 8, self.AFTER)

    def broken_off(self, live, was, arm):
        """One failure, wherever ``arm`` put it: nothing changed, no answers, then all is well again."""
        with self.assertRaises(D.Unusable):
            live.update(self.ADD, self.REMOVE)
        arm(None)
        self.same(was, self.host(live))
        for ask in (live.picks, live.counts, live.check, lambda: live.update([], [])):
            with self.assertRaises(D.Unusable):
                ask()
        live.rebuild()
        self.right(live, 8, self.FACTS)
        live.update(self.ADD, self.REMOVE, number=1)          # the same batch, once
        self.right(live, 8, self.AFTER)

    def test_every_call_of_the_driver(self):
        """The driver fails at its first call in an update, or its second, and so on."""
        calls = ("cuMemAlloc", "cuMemFree", "cuMemsetD32", "cuMemcpyHtoD", "cuMemcpyDtoH", "cuLaunchKernel",
                 "cuCtxSynchronize", "cuCtxSetCurrent", "cuMemGetInfo")
        for how in ({"share": 1e9}, {"share": 0}, {"share": 1e9, "slots": 1, "spare": 1}):
            k, done = 0, False
            while not done:
                engine, fake, stop = on_card(k)
                try:
                    live = D.Live(CLOSEST, 8, self.FACTS, engine, **how)
                    was = self.host(live)
                    left = [k]

                    def arm(at):
                        left[0] = at

                    def failing(real):
                        def call(*args):
                            if left[0] is not None:
                                left[0] -= 1
                                if left[0] < 0:
                                    return (999,)
                            return real(*args)
                        return call
                    for name in calls:
                        setattr(fake, name, failing(getattr(fake, name)))
                    try:
                        live.update(self.ADD, self.REMOVE)
                        done = left[0] >= 0                   # it took fewer calls than that
                        arm(None)
                        self.assertTrue(done, f"call {k} failed and nobody noticed")
                        self.right(live, 8, self.AFTER)
                    except D.Unusable:
                        arm(None)
                        self.same(was, self.host(live))
                        for ask in (live.picks, live.counts, lambda: live.update([], [])):
                            with self.assertRaises(D.Unusable):
                                ask()
                        live.rebuild()
                        self.right(live, 8, self.FACTS)
                        live.update(self.ADD, self.REMOVE, number=1)
                        self.right(live, 8, self.AFTER)
                finally:
                    stop()
                k += 1
            self.assertGreater(k, 30)

    def test_numpy_engine_fails(self):
        for name in ("sweep_rows", "write", "pick_all"):
            for at in range(2 if name != "pick_all" else 1):
                live = D.Live(CLOSEST, 8, self.FACTS, D.NumpyEngine(CLOSEST), share=1e9)
                real, left = getattr(live.engine, name), [at]

                def arm(k):
                    left[0] = k

                def call(*args):
                    if left[0] is not None:
                        left[0] -= 1
                        if left[0] < 0:
                            raise OSError("gone")
                    return real(*args)
                setattr(live.engine, name, call)
                self.broken_off(live, self.host(live), arm)

    def test_no_memory_is_said_before_a_launch(self):
        live = D.Live(CLOSEST, 8, self.FACTS, D.NumpyEngine(CLOSEST), share=1e9)
        with mock.patch.object(live.engine, "sweep_rows", side_effect=MemoryError("not one slice")):
            with self.assertRaises(MemoryError):
                live.update(self.ADD, self.REMOVE)
        self.right(live, 8, self.FACTS)

    def test_the_host_is_undone(self):
        """A write on the host that fails, which it can't: the ones before it go back."""
        for at in range(10):
            live = D.Live(CLOSEST, 8, self.FACTS, D.NumpyEngine(CLOSEST), share=1e9)
            was, left, tables = self.host(live), [at], []

            class Table(np.ndarray):
                def __setitem__(self, i, v):
                    if any(self is t for t in tables):        # not one that was made from it
                        left[0] -= 1
                        if left[0] == -1:
                            super().__setitem__(i, v)
                            raise OSError("gone")
                    super().__setitem__(i, v)
            for of, names in ((live, ("spans", "degree")), (live.up, ("to", "at", "used", "room")),
                              (live.down, ("to", "at", "used", "room"))):
                for name in names:
                    tables.append(getattr(of, name).view(Table))
                    setattr(of, name, tables[-1])
            with self.assertRaises(OSError):
                live.update(self.ADD, self.REMOVE)
            left[0] = 10 ** 9
            self.same(was, self.host(live))
            with self.assertRaises(D.Unusable):
                live.picks()
            live.rebuild()
            self.right(live, 8, self.FACTS)

    def test_one_at_a_time(self):
        live = D.Live(CLOSEST, 8, self.FACTS, D.NumpyEngine(CLOSEST), share=1e9)
        inside, go, seen = threading.Event(), threading.Event(), []
        real = live.engine.write

        def slow(*args):
            inside.set()
            go.wait(10)
            return real(*args)
        live.engine.write = slow
        a = threading.Thread(target=live.update, args=(self.ADD, self.REMOVE))
        a.start()
        inside.wait(10)
        b = threading.Thread(target=lambda: seen.append(live.picks().tolist()))
        b.start()
        b.join(.2)
        self.assertEqual(seen, [])                            # it waits for the update
        go.set()
        a.join(10)
        b.join(10)
        self.assertEqual(seen, [walks(8, self.AFTER)[1]])


class KernelTest(Base):
    def caught(self, edit):
        for seed in range(12):
            rng = random.Random(seed)
            n, facts = some_graph(rng, 24, seed)
            try:
                engine, _fake, stop = on_card(seed, edit)
                try:
                    live = D.Live(CLOSEST, n, facts, engine, share=1e9, slots=2)
                    self.right(live, n, facts)
                    for _ in range(4):
                        add, remove, facts = some_edit(rng, n, facts)
                        live.update(add, remove)
                        self.right(live, n, facts)
                finally:
                    stop()
            except (I.Fault, AssertionError, D.Unusable):
                return True
        return False

    def test_faults(self):
        self.assertFalse(self.caught(None))

        def sub(name, old, new):
            def edit(text):
                if name not in text:
                    return text
                if old not in text:
                    raise ValueError("the edit changed nothing")
                return text.replace(old, new, 1)
            return edit
        pick, write = f".entry {S.PICK_NAME}", f".entry {D.WRITE_NAME}"
        gap = f"    setp.eq.u32 %p, %p1, {D.GAP};\n    @%p bra $LINK;\n"
        for name, edit in (
            ("gaps are read", sub(pick, gap, "")),
            ("a gap ends the row", sub(pick, gap, gap.replace("$LINK", "$ANSWER"))),
            ("one link short", sub(pick, "add.u32 %end, %end, %e;", "add.u32 %end, %end, %e;\n    sub.u32 %end, %end, 1;")),
            ("the next row's start as the end", sub(pick, "add.u32 %end, %end, %e;", "ld.global.u32 %end, [%here+4];")),
            ("values by their index", sub(write, "st.global.u32 [%at], %what;", "st.global.u32 [%at], %to;")),
            ("one write short", sub(write, "setp.ge.u32 %p, %i, %items;",
                                    "add.u32 %word, %i, 1;\n    setp.ge.u32 %p, %word, %items;")),
            ("one write too many", sub(write, "setp.ge.u32 %p, %i, %items;", "setp.gt.u32 %p, %i, %items;")),
            ("only the first block", sub(write, "mov.u32 %i, %ctaid.x;", "mov.u32 %i, 0;")),
        ):
            with self.subTest(fault=name):
                self.assertTrue(self.caught(edit))

    def test_the_first_two_kernels_are_as_they_ran(self):
        """What ran on a card on 31 December and 1 January, to the letter."""
        text = S.emit_sweep_ptx(CLOSEST["sweep"]) + S.emit_pick_ptx(CLOSEST)
        self.assertEqual(hashlib.sha256(text.encode()).hexdigest(), "4d52c20e82ec1eb607e4d2219fd00de8680adb856355edfe67f9f83f3b1b6e15")

    @unittest.skipUnless(find_ptxas(), "ptxas not found")
    def test_ptxas(self):
        for text in (S.emit_pick_ptx(CLOSEST, live=True), D.emit_write_ptx()):
            ok, err = assemble_ptx(text)
            self.assertTrue(ok, err)


class RunTest(unittest.TestCase):
    """The watched run of gpu_check_diffs.py, rehearsed without a card."""

    @classmethod
    def setUpClass(cls):
        cls.place = tempfile.TemporaryDirectory()
        cls.folder = Path(cls.place.name)
        rng = random.Random(4)
        facts = [(x, rng.randint(1, x)) for x in range(2, 300) for _ in range(rng.randint(1, 3))]
        text = "child\tparent\n" + "".join(f"n{c}\tn{p}\n" for c, p in facts)
        cls.graph = cls.folder / "g.tsv"
        cls.graph.write_text(text)
        n, links, digest = G.read_links(cls.graph)
        counts, picks = walks(n, [tuple(f) for f in links.tolist()])
        cls.want = {"bytes": len(text), "sha256": digest, "counts_sha256": R.digest(counts), "picks_sha256": R.digest(picks),
                    "plan": [[1, 6, None], [10, 2, 20]]}
        cls.commit = G.git("rev-parse", "HEAD")

    @classmethod
    def tearDownClass(cls):
        cls.place.cleanup()

    def run_it(self, out, *more, **want):
        real = G.git
        args = ["run", str(self.graph), "--cpu", "--out", str(self.folder / out), "--commit", self.commit,
                "--memory-gb", "2", "--want", json.dumps({**self.want, **want}), *more]
        with mock.patch.object(G, "git", lambda *a: "" if a[0] == "status" else real(*a)), mock.patch("builtins.print"), \
                mock.patch.object(G.os, "getloadavg", lambda: (0.0,) * 3):
            try:
                code = R.main(args)
            except SystemExit as e:
                return str(e), None
        return code, json.loads((self.folder / out / "receipt.json").read_text())

    def test_1_complete(self):
        code, receipt = self.run_it("good")
        self.assertEqual((code, receipt["verdict"], receipt["why"]), (0, "complete", []))
        self.assertEqual(set(receipt["times"]), {"1", "10"})
        log = G.read_log(self.folder / "good" / "log.jsonl")
        said = next(e for e in log if e["stage"] == "small")
        self.assertTrue(all(said["ways"].get(w) for w in ("part", "whole", "tables made anew")), said)
        # the files say the same as walks over the facts that were left
        n = max(max(f) for f in G.read_links(self.graph)[1].tolist())
        facts, counts, picks = (np.fromfile(self.folder / "good" / f"{name}.u32", "<u4") for name in ("facts", "counts", "picks"))
        self.assertEqual([counts.tolist(), picks.tolist()], list(walks(n, [tuple(f) for f in facts.reshape(-1, 2).tolist()])))
        self.assertIn("exists", self.run_it("good")[0])
        # the same log judged with something missing or wrong
        args = R.argparse.Namespace(out=str(self.folder / "good"), graph=str(self.graph), commit=self.commit, cpu=True)
        real = G.git

        def verdict(lines, code=0, why=None, cpu=True):
            args.cpu = cpu
            with mock.patch.object(G, "git", lambda *a: "" if a[0] == "status" else real(*a)):
                return R.judge(args, lines, self.want, code, why)[0]

        def changed(stage, **more):
            return [{**e, **more} if e["stage"] == stage else e for e in log]
        self.assertEqual(verdict(log), "complete")
        for lines in (log[:-1], [e for e in log if e["stage"] != "end"], log + [log[-3]], changed("end", counts_sha256="0"),
                      changed("update", many=1)):
            self.assertEqual(verdict(lines), "incomplete")
        self.assertEqual(verdict(changed("started", picks_sha256="0")), "failed")
        self.assertEqual((verdict(log, 3), verdict(log, 0, "over 1 seconds"), verdict(log, cpu=False)), ("incomplete",) * 3)

    def test_2_wrong_or_not_started(self):
        code, receipt = self.run_it("wrong", picks_sha256="0" * 64)
        self.assertEqual((code, receipt["verdict"]), (1, "failed"))
        self.assertIn("aren't the ones that are known", receipt["why"][0])
        self.assertIn("another file", self.run_it("no", sha256="0" * 64)[0])

    def test_3_card_path(self):
        """What the watched process does on a card, over the interpreter."""
        fake = I.FakeDriver(1, margin=S.SweepOp.MARGIN)
        fake.cuDeviceGetName = lambda *_: (0, b"stand-in\0\0")
        fake.cuDriverGetVersion = lambda: (0, 13010)
        fake.cuDeviceGetCount = lambda: (0, 1)
        lines, patches = [], T.over(fake, 4)
        patches += [mock.patch.object(G, "CARD_SPARE", 0), mock.patch.object(R, "SMALL", 3), mock.patch.object(R, "EDITS", 2),
                    mock.patch.object(G, "Log", lambda _path=None: lambda stage, **more: lines.append((stage, more)))]
        for p in patches:
            p.start()
        try:
            args = R.argparse.Namespace(cpu=False, out=str(self.folder), graph=str(self.graph), counts=None, card="stand-in",
                                        want=json.dumps({**self.want, "plan": [[1, 2, None], [4, 1, None]]}))
            self.assertEqual(R.child(args), 0, lines[-1])
            self.assertEqual([s for s, _ in lines], ["start", "card", "small", "read", "started", *["update"] * 3, "end", "done"])
            self.assertTrue(lines[-2][1]["recounted"])
            self.assertFalse(fake.memory.buffers)
            real = D.emit_write_ptx                           # a kernel that writes beside its table
            with mock.patch.object(D, "emit_write_ptx", lambda **k: real(**k).replace(
                    "    add.u64 %at, %table, %off;", "    add.u64 %at, %table, %off;\n    sub.u64 %at, %at, 4;")):
                self.assertNotEqual(R.child(args), 0)
        finally:
            for p in reversed(patches):
                p.stop()


class RefusedTest(unittest.TestCase):
    def test_other_tables(self):
        three = {**CLOSEST, "table": "broader/3", "sweep": {**CLOSEST["sweep"], "table": "broader/3"}}
        with self.assertRaisesRegex(ValueError, "two columns"):
            D.Live(three, 3, [(1, 2)], D.NumpyEngine(three))
        inside = {**CLOSEST, "sweep": {**CLOSEST["sweep"], "own_loop": "included"}}
        with self.assertRaisesRegex(ValueError, "can read"):
            D.Live(inside, 3, [(1, 2)], D.NumpyEngine(inside))


if __name__ == "__main__":
    unittest.main()
