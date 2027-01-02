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
        self.assertEqual((rows.to[:3].tolist(), rows.used[0]), ([7, 9, 5], 3))
        apply([], [(0, 7), (0, 7)])                                           # moves, with twice the room
        self.assertEqual((rows.at[0], rows.used[0], rows.room[0], rows.end), (12, 5, 10, 22))
        to, of = D.View(rows, {2: np.array([1, 1])}).spread(np.array([0, 1, 2]))
        self.assertEqual((to.tolist(), of.tolist()), ([7, 9, 5, 7, 7, 1, 1], [0] * 5 + [2] * 2))

    def test_no_such_fact(self):
        rows = D.Rows(2, np.array([0, 0]), np.array([1, 1]), slots=2)
        with self.assertRaisesRegex(ValueError, "not as often"):
            rows.edit([(0, 1)] * 3, [])


    def test_a_damaged_edit_is_not_sound(self):
        """Any number of a proposed edit changed by a little, or any write left out, shows."""
        def reads_the_same(rows, w, pair):
            index, value = pair
            if (index < 0).any() or (index >= w.end).any() or len(set(index.tolist())) < len(index):
                return False
            to = rows.to.copy()
            to[index] = value
            if any(to[a:a + u].tolist() != rows.to[a:a + u].tolist()
                   for x, (a, u) in enumerate(zip(rows.at, rows.used)) if x not in w.lists):
                return False
            return all([y for y in to[a:a + u].tolist() if y != D.GAP] == w.lists[x].tolist()
                       for x, a, u, _room in w.place.tolist())
        rng = random.Random(6)
        tried = 0
        for seed in range(60):
            n, facts = some_graph(rng, 12, seed)
            pairs = np.array(facts, int).reshape(-1, 2) - 1
            rows = D.Rows(n, pairs[:, 0], pairs[:, 1], slots=2, spare=60)
            add, remove, _ = some_edit(rng, n, facts)
            w = rows.edit([(c - 1, p - 1) for c, p in remove], [(c - 1, p - 1) for c, p in add])
            rows.check(w)
            for name in ("to", "at", "used", "room"):
                for side in (0, 1):
                    for k in range(len(getattr(w, name)[side])):
                        for by in (-1, 1):
                            pair = [x.copy() for x in getattr(w, name)]
                            pair[side][k] += by
                            tried += 1
                            if name == "to" and side == 0 and reads_the_same(rows, w, pair):
                                continue                      # the other one of two repeats
                            with self.assertRaises(AssertionError, msg=(name, side)):
                                rows.check(w._replace(**{name: tuple(pair)}))
                for k in range(len(getattr(w, name)[0])):
                    with self.assertRaises(AssertionError, msg=name):
                        rows.check(w._replace(**{name: tuple(np.delete(x, k) for x in getattr(w, name))}))
            for k in range(len(w.place)):
                for column in (1, 2, 3):
                    place = w.place.copy()
                    place[k, column] += 1
                    with self.assertRaises(AssertionError, msg=column):
                        rows.check(w._replace(place=place))
            for end in (w.end + len(rows.to), rows.end - 1):
                with self.assertRaises(AssertionError):
                    rows.check(w._replace(end=end))
        self.assertGreater(tried, 500)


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
        self.every_call({"share": 1e9}, {"share": 0}, {"share": 1e9, "slots": 1, "spare": 1})

    def every_call(self, *hows):
        calls = ("cuMemAlloc", "cuMemFree", "cuMemsetD32", "cuMemcpyHtoD", "cuMemcpyDtoH", "cuLaunchKernel",
                 "cuCtxSynchronize", "cuCtxSetCurrent", "cuMemGetInfo")
        for how in hows:
            k, done = 0, False
            while not done:
                engine, fake, stop = on_card(k, some=how.get("plan") is not None)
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

    def test_no_space_is_said_before_a_launch(self):
        """The one failure that leaves the tables in use: no kernel has run."""
        engine, fake, stop = on_card()
        try:
            live = D.Live(CLOSEST, 8, self.FACTS, engine, share=1e9)
            engine._drop(engine.SCRATCH)
            engine.spare, launches = engine._free() - 9000, len(fake.launches)
            with self.assertRaisesRegex(D.NoSpace, "would leave less"):
                live.update(self.ADD, self.REMOVE)
            self.assertEqual(len(fake.launches), launches)
            self.right(live, 8, self.FACTS)
            engine.spare = 0
            live.update(self.ADD, self.REMOVE, number=1)
            self.right(live, 8, self.AFTER)
        finally:
            stop()

    def test_every_buffer_leaves_the_spare(self):
        """However much is free at first, never less than the spare later."""
        refused = 0
        for free in range(5 * 10 ** 5, 4 * 10 ** 6, 5 * 10 ** 5):
            engine, fake, stop = on_card(free=free)
            engine.spare, least, real = 10 ** 5, [free], fake.cuMemAlloc

            def alloc(size):
                out = real(size)
                least[0] = min(least[0], fake.cuMemGetInfo()[1])
                return out
            fake.cuMemAlloc = alloc
            try:
                live = D.Live(CLOSEST, 8, self.FACTS, engine, share=1e9)
                live.update(self.ADD, self.REMOVE)
                self.right(live, 8, self.AFTER)
            except D.NoSpace:
                refused += 1
            finally:
                stop()
            self.assertGreaterEqual(least[0], engine.spare)
        self.assertTrue(0 < refused < 7, refused)

    def test_memory_error_after_a_launch(self):
        """The host can run out of it while it reads the counts back: not a refusal."""
        for name in ("counts", "check_margins"):
            engine, fake, stop = on_card()
            try:
                live = D.Live(CLOSEST, 8, self.FACTS, engine, share=1e9)
                was, launches = self.host(live), len(fake.launches)
                with mock.patch.object(engine, name, side_effect=MemoryError("host")):
                    with self.assertRaises(D.Unusable):
                        live.update(self.ADD, self.REMOVE)
                self.assertGreater(len(fake.launches), launches)
                self.same(was, self.host(live))
                self.assertRaises(D.Unusable, live.picks)
                live.rebuild()
                self.right(live, 8, self.FACTS)
            finally:
                stop()

    def test_a_failed_question(self):
        """A table that can't be read, or isn't the host's, puts them all out of use."""
        def unread(engine):
            return mock.patch.object(engine, "read", side_effect=MemoryError("host"))

        def damaged(engine):
            engine.tables["to"][3] += 1
            return mock.patch.object(engine, "slices", 64)

        def no_answer(engine):
            engine.answers[2] = S.NO_ROW
            return mock.patch.object(engine, "slices", 64)
        for harm, ask in ((unread, "picks"), (unread, "check"), (damaged, "check"), (no_answer, "picks")):
            live = D.Live(CLOSEST, 8, self.FACTS, D.NumpyEngine(CLOSEST))
            with harm(live.engine), self.assertRaises(D.Unusable):
                getattr(live, ask)()
            for name in ("picks", "counts", "facts", "check", "update"):
                with self.assertRaises(D.Unusable, msg=name):
                    getattr(live, name)()
            live.rebuild()
            self.right(live, 8, self.FACTS)

    def test_one_engine_one_live(self):
        engine = D.NumpyEngine(CLOSEST)
        one = D.Live(CLOSEST, 8, self.FACTS, engine)
        two = D.Live(CLOSEST, 8, self.AFTER, engine)
        for name in ("picks", "counts", "update"):
            self.assertRaisesRegex(D.Unusable, "another one's", getattr(one, name))
        self.right(two, 8, self.AFTER)
        one.rebuild()
        self.right(one, 8, self.FACTS)
        self.assertRaises(D.Unusable, two.picks)

    def test_a_stale_release(self):
        """One that lost the engine can't free the tables of the one that has it."""
        for card in (False, True):
            engine, fake, stop = on_card() if card else (D.NumpyEngine(CLOSEST), None, lambda: None)
            try:
                one = D.Live(CLOSEST, 8, self.FACTS, engine)
                two = D.Live(CLOSEST, 8, self.AFTER, engine)
                self.assertRaisesRegex(D.Unusable, "not this one's to release", one.release)
                self.right(two, 8, self.AFTER)
                two.update(self.REMOVE, self.ADD)
                two.release()
                self.assertRaises(D.Unusable, two.picks)
                self.assertRaises(D.Unusable, one.release)
                two.rebuild()
                self.assertEqual(two.number, 1)
                two.check()
                one.rebuild()
                self.right(one, 8, self.FACTS)
                self.assertRaises(D.Unusable, two.release)
                # a start that is turned down takes nothing
                self.assertRaises(ValueError, D.Live, CLOSEST, 8, [(9, 1)], engine)
                self.assertRaises(ValueError, D.Live, CLOSEST, 8, self.FACTS, engine, counts=[8] * 8)
                self.right(one, 8, self.FACTS)
            finally:
                stop()

    def test_another_one_waits_for_an_update(self):
        """Whatever a second one does, it waits while the first has an update under way."""
        for step in ("sweep_rows", "write", "pick_all"):
            for what in ("start", "rebuild", "release", "picks", "update"):
                engine = D.NumpyEngine(CLOSEST)
                two = D.Live(CLOSEST, 8, self.AFTER, engine)
                one = D.Live(CLOSEST, 8, self.FACTS, engine, share=1e9)
                inside, go, log, real = threading.Event(), threading.Event(), [], getattr(engine, step)

                def slow(*args):
                    if threading.current_thread() is a and not inside.is_set():
                        inside.set()
                        go.wait(10)
                    return real(*args)

                def first():
                    with engine.lock:                         # the update and its answers, with nothing between
                        one.update(self.ADD, self.REMOVE)
                        log.append(("one", one.counts().tolist(), one.picks().tolist()))

                def second():
                    try:
                        D.Live(CLOSEST, 8, self.AFTER, engine) if what == "start" else getattr(two, what)()
                        log.append("two")
                    except D.Unusable:
                        log.append("refused")
                a, b = threading.Thread(target=first), threading.Thread(target=second)
                with self.subTest(step=step, what=what), mock.patch.object(engine, step, slow):
                    a.start()
                    self.assertTrue(inside.wait(10))
                    b.start()
                    b.join(.03)
                    self.assertEqual((log, engine.owner is one), ([], True))
                    go.set()
                    a.join(10)
                    b.join(10)
                    takes = what in ("start", "rebuild")
                    self.assertEqual(log, [("one", *walks(8, self.AFTER)), "two" if takes else "refused"])
                    if takes:
                        self.assertRaises(D.Unusable, one.picks)
                        one.rebuild()
                    self.right(one, 8, self.AFTER)

    def test_two_at_once(self):
        """Two that take the engine from each other all the time: right answers, or none."""
        engine, rng = D.NumpyEngine(CLOSEST), random.Random(12)
        problems, answered, start = [], [0, 0], threading.Barrier(2)

        def use(me, seed):
            rng, facts = random.Random(seed), list(self.FACTS)
            live = D.Live(CLOSEST, 8, facts, engine, share=1e9, slots=1, spare=3)
            start.wait(10)
            for _ in range(150):
                try:
                    add, remove, after = some_edit(rng, 8, facts)
                    live.update(add, remove)
                    facts = after
                    if live.picks().tolist() != walks(8, facts)[1] or live.counts().tolist() != walks(8, facts)[0]:
                        problems.append((me, facts))
                    answered[me] += 1
                    if not rng.randrange(4):
                        live.release()
                except D.Unusable:
                    live.rebuild()
                except Exception as e:
                    problems.append((me, repr(e)))
                    return
            with engine.lock:
                live.rebuild()
                if [live.counts().tolist(), live.picks().tolist()] != list(walks(8, facts)):
                    problems.append((me, "at the end"))
                answered[me] += 1000
        was = sys.getswitchinterval()
        sys.setswitchinterval(1e-5)
        try:
            both = [threading.Thread(target=use, args=(me, rng.random())) for me in (0, 1)]
            [t.start() for t in both]
            [t.join(60) for t in both]
        finally:
            sys.setswitchinterval(was)
        self.assertEqual(problems, [])
        self.assertTrue(all(k > 1000 for k in answered), answered)      # both got to the end, and had answers before

    def test_the_host_stops_half_way(self):
        """A write on the host fails, which it can't, and then undoing it fails too, several times."""
        for how in ({}, {"slots": 1, "spare": 1}):
            for at in range(12):
                for more in (0, 1, 2):                        # failures on the way back
                    live = D.Live(CLOSEST, 8, self.FACTS, D.NumpyEngine(CLOSEST), share=1e9, **how)
                    was, left, tables = self.host(live), [at], []

                    class Table(np.ndarray):
                        def __setitem__(self, i, v):
                            super().__setitem__(i, v)
                            if any(self is t for t in tables):        # not one that was made from it
                                left[0] -= 1
                                if left[0] < 0:
                                    raise OSError("gone")
                    for of, names in ((live, ("spans", "degree")), (live.up, ("to", "at", "used", "room")),
                                      (live.down, ("to", "at", "used", "room"))):
                        for name in names:
                            tables.append(getattr(of, name).view(Table))
                            setattr(of, name, tables[-1])
                    try:
                        live.update(self.ADD, self.REMOVE)
                        self.assertGreaterEqual(left[0], 0)
                        self.assertTrue(how or at > 9, at)    # tables made anew have fewer writes
                        left[0] = 10 ** 9
                        self.right(live, 8, self.AFTER)
                        continue
                    except OSError:
                        pass
                    for k in range(more):
                        left[0] = k
                        for ask in (live.picks, live.counts, live.facts):
                            self.assertRaises(D.Unusable, ask)
                        self.assertRaises(OSError, live.rebuild)      # it must not take that state for a good one
                    left[0] = 10 ** 9
                    live.rebuild()
                    self.same(was, self.host(live))
                    self.right(live, 8, self.FACTS)
                    live.update(self.ADD, self.REMOVE, number=1)
                    self.right(live, 8, self.AFTER)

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
        for text in (S.emit_pick_ptx(CLOSEST, live=True), D.emit_write_ptx(), D.emit_read_ptx(),
                     S.emit_pick_ptx(CLOSEST, live=True, some=True, kernel_name=D.SOME_NAME)):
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
                    "plan": [[1, 6, None], [10, 2, 20]], "categories": n, "lines": len(facts)}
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
        self.assertEqual((receipt["prepare"], receipt["library"]["source_sha256"]), ("native", G.sha256(G.N.SOURCE)))
        log = G.read_log(self.folder / "good" / "log.jsonl")
        said = next(e for e in log if e["stage"] == "small")
        self.assertTrue(all(said["ways"].get(w) for w in ("part", "whole", "tables made anew")), said)
        # the files say the same as walks over the facts that were left
        n = max(max(f) for f in G.read_links(self.graph)[1].tolist())
        facts, counts, picks = (np.fromfile(self.folder / "good" / f"{name}.u32", "<u4") for name in ("facts", "counts", "picks"))
        self.assertEqual([counts.tolist(), picks.tolist()], list(walks(n, [tuple(f) for f in facts.reshape(-1, 2).tolist()])))
        self.assertIn("exists", self.run_it("good")[0])
        # the same log judged with something missing or wrong
        args = R.argparse.Namespace(build=None, out=str(self.folder / "good"), graph=str(self.graph), commit=self.commit, cpu=True, counts=None,
                                    prepare="native", like=None, like_sha256=None)
        real = G.git

        def verdict(lines, code=0, why=None, cpu=True):
            args.cpu = cpu
            with mock.patch.object(G, "git", lambda *a: "" if a[0] == "status" else real(*a)):
                return R.judge(args, lines, self.want, code, why)[0]

        def changed(stage, k=0, **more):
            lines = [dict(e) for e in log]
            [e for e in lines if e["stage"] == stage][k].update(more)
            return lines
        first = next(i for i, e in enumerate(log) if e["stage"] == "update")
        swapped = [*log[:first], log[first + 1], log[first], *log[first + 2:]]
        renumbered = [dict(e, number=i - first + 1) if e["stage"] == "update" else e for i, e in enumerate(swapped)]
        self.assertEqual(verdict(log), "complete")
        for name, lines, due in (
            ("no end", log[:-1], "incomplete"), ("nothing but done", log[-1:], "incomplete"),
            ("an update missing", log[:first] + log[first + 1:], "incomplete"),
            ("an update twice", log[:first] + [log[first]] + log[first:], "incomplete"),
            ("one in place of another", log[:first] + [log[first + 1]] + log[first + 1:], "failed"),
            ("out of order", swapped, "failed"), ("out of order, with new numbers", renumbered, "failed"),
            ("stages out of order", [log[1], log[0], *log[2:]], "incomplete"),
            ("another size", changed("update", many=3), "failed"), ("other moves", changed("update", edit_sha256="0"), "failed"),
            ("fewer moved", changed("update", 7, moved=1), "failed"), ("fewer updates", changed("end", updates=7), "failed"),
            ("fewer small graphs", changed("small", graphs=59), "failed"), ("small updates", changed("small", updates=1), "failed"),
            ("another graph", changed("read", lines=1), "failed"), ("another start", changed("started", picks_sha256="0"), "failed"),
            ("prepared another way", changed("start", prepare="numpy"), "incomplete"),
            ("no library", [e for e in log if e["stage"] != "library"], "incomplete"),
            ("a library of other code", changed("library", source_sha256="0"), "incomplete"),
            ("a library with another interface", [dict(e, abi=2) if e["stage"] == "library" else e for e in log], "incomplete"),
            ("another the second time", changed("library", 1, library_sha256="0"), "incomplete"),
            ("other kernels", changed("start", kernels_sha256="0"), "failed"),
            ("other counts", changed("end", counts_sha256="0"), "failed"), ("other facts", changed("end", facts_sha256="0"), "failed"),
            ("a line cut off", [*log[:-2], {"stage": "end"}, log[-1]], "incomplete"),
        ):
            with self.subTest(fault=name):
                self.assertEqual(verdict(lines), due)
        self.assertEqual((verdict(log, 3), verdict(log, 0, "over 1 seconds"), verdict(log, cpu=False)), ("incomplete",) * 3)
        # another run's log to go by: one thing said otherwise there is enough
        like = self.folder / "like.jsonl"

        def by(lines):
            like.write_text("".join(json.dumps(e) + "\n" for e in lines))
            args.like, args.like_sha256 = str(like), G.sha256(like)
            self.assertEqual(R.unlike(like, self.want), [])
            return verdict(log)
        slower = [dict(e, ms={"all": 1.0}) if e["stage"] == "update" else e for e in log]
        self.assertEqual(by(slower), "complete")
        for stage, more in (("update", {"way": "another"}), ("update", {"work": 1}), ("update", {"rows": [1, 1]}),
                            ("update", {"columns": 99}), ("update", {"counts_changed": 99}), ("update", {"anew": True}),
                            ("update", {"edit_sha256": "0"}), ("end", {"counts_sha256": "0"}), ("end", {"picks_sha256": "0"}),
                            ("end", {"facts_sha256": "0"}), ("small", {"ways": {}})):
            with self.subTest(like=more):
                self.assertEqual(by(changed(stage, **more)), "failed")
        by(log)
        like.write_text(like.read_text() + "\n")
        self.assertEqual(verdict(log), "incomplete")
        args.like = None
        for short in (log[:-2], log[:first] + log[first + 1:], changed("read", sha256="0"), []):
            like.write_text("".join(json.dumps(e) + "\n" for e in short))
            self.assertEqual(len(R.unlike(like, self.want)), 1)
        on_card = [*log[:3], {"stage": "card"}, *log[3:]]
        self.assertEqual(verdict(on_card, cpu=False), "complete")
        for other in (None, "0"):
            self.assertEqual(verdict([*on_card[:-2], dict(log[-2], recount_sha256=other), log[-1]], cpu=False), "failed")
            self.assertEqual(verdict(changed("end", recount_sha256=other)), "failed")
        args.counts = "given"                                 # then there is no recount, and none may be claimed
        self.assertEqual((verdict(changed("end", recount_sha256=None)), verdict(log)), ("complete", "failed"))
        args.counts = None
        # and the files
        for name in ("start", "counts", "picks", "facts"):
            path = self.folder / "good" / f"{name}.u32"
            data = path.read_bytes()
            words = np.frombuffer(data, "<u4")
            other = words.copy()
            other[len(other) // 2] += 1
            lines = log if name == "start" else changed("end", **{f"{name}_sha256": R.digest(other)})
            longer = changed("end", **({} if name == "start" else {f"{name}_sha256": hashlib.sha256(data + b"\0").hexdigest()}))
            for fault, text, said in (("cut short", data[:-4], log), ("changed", other.tobytes(), log),
                                      *((f"{k} bytes more", data + b"\0" * k, log) for k in (1, 2, 3, 4)),
                                      ("a byte less", data[:-1], log), ("a byte more, and said so", data + b"\0", longer),
                                      ("changed, and said so", other.tobytes(), lines)):
                with self.subTest(file=name, fault=fault):
                    path.write_bytes(text)
                    # other counts that are said to be right show only where they are recounted, and by the picks
                    if (name, fault) != ("counts", "changed, and said so"):
                        self.assertEqual(verdict(said), "failed")
            path.unlink()
            self.assertEqual(verdict(log), "failed")
            path.write_bytes(data)
        self.assertEqual(verdict(log), "complete")

    def test_1b_the_ledger(self):
        """It agrees with lists that are changed the plain way."""
        rng = random.Random(3)
        for seed in range(40):
            n, facts = some_graph(rng, 30, seed)
            if not facts:
                continue
            ledger = R.Ledger(n, np.array(facts))
            for _ in range(5):
                add, remove, facts = some_edit(rng, n, facts)
                ledger.change(add, remove)
                self.assertEqual([tuple(f) for f in ledger.facts().tolist()], sorted(facts, key=lambda f: f[0]))

    def test_1a_numpy(self):
        """The same moves, answers and ways without the library."""
        self.run_it("good2")
        code, receipt = self.run_it("plain", "--prepare", "numpy", "--like", str(self.folder / "good2" / "log.jsonl"))
        self.assertEqual(receipt["like_sha256"], G.sha256(self.folder / "good2" / "log.jsonl"))
        self.assertEqual((code, receipt["verdict"], receipt["prepare"], receipt["library"]), (0, "complete", "numpy", None))
        ours, theirs = ([{k: v for k, v in e.items() if k not in ("ms", "pick_launch_ms", "t", "at", "seconds")}
                         for e in G.read_log(self.folder / out / "log.jsonl") if e["stage"] in ("small", "update", "end")]
                        for out in ("good2", "plain"))
        self.assertEqual(ours, theirs)

    def test_1c_the_run_that_is_known(self):
        """The card's run of 1 January 2027 is the one to go by, whole and with the answers that it gave."""
        self.assertEqual(G.sha256(R.LIKE), R.LIKE_SHA256)
        self.assertEqual(R.unlike(R.LIKE, {**G.FULL, "plan": R.PLAN}), [])
        said = R.steps(G.read_log(R.LIKE))
        self.assertEqual([said[-1][k][:8] for k in ("counts_sha256", "picks_sha256", "facts_sha256")], ["5f638c1e", "c240ec10", "2a2f3540"])
        self.assertEqual((len(said), sum(e["moved"] for e in said[1:-1])), (220, 3800))
        self.assertEqual(self.run_it("no2", "--like", str(R.LIKE))[1], None)          # of another graph
        self.assertIn("isn't the log", self.run_it("no3", "--like", str(R.LIKE))[0])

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
            args = R.argparse.Namespace(build=None, cpu=False, out=str(self.folder / "card"), graph=str(self.graph), counts=None, card="stand-in",
                                        prepare="native",
                                        want=json.dumps({**self.want, "plan": [[1, 2, None], [4, 1, None]]}))
            (self.folder / "card").mkdir()
            self.assertEqual(R.child(args), 0, lines[-1])
            args.prepare = "numpy"                            # the library's folder is there already
            self.assertEqual([s for s, _ in lines], ["start", "library", "library", "card", "small", "read", "started", *["update"] * 3, "end", "done"])
            self.assertEqual(lines[-2][1]["recount_sha256"], lines[-2][1]["counts_sha256"])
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
