# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""CPU checks for ptx_search.py: what the searches find, as sets, and what an update
gives by every plan, against walks that share no code with them and SWI-Prolog's
answers to the program itself. A call that fails leaves nothing behind."""

import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from collections import Counter
from pathlib import Path
from unittest import mock

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "examples" / "ptx_category_neighbours"), str(REPO / "tests"),
                str(REPO / "src" / "unifyweaver" / "targets")]

import gpu_check_diffs as R  # noqa: E402
import gpu_check_sweep as G  # noqa: E402
import test_ptx_sweep_diffs as U  # noqa: E402
from wam_circuit_py import ptx_search as Q  # noqa: E402
from wam_circuit_py import ptx_sweep as S  # noqa: E402
from wam_circuit_py import ptx_sweep_diffs as D  # noqa: E402
from wam_circuit_py import sweep_layout as N  # noqa: E402

UPDATES = [*G.PICKS, REPO / "examples" / "ptx_category_neighbours" / "updates.pl"]
NAMES = "span_after/2", "closest/2"


def declared(build, closures, span="cpu", pick="cpu", change="add, recount"):
    """updates.pl's declarations with another line for old/2 and new/2: (side, methods)."""
    side, methods = closures
    copies = "[gpu]" if pick == "gpu" else "[]"
    return f"""
run({build}, [after/2, seed/1], cpu, [rows]).         run({build}, [affected/1], cpu, [search]).
run({build}, [old/2, new/2], {side}, {methods}).       run({build}, [lost/2, won/2], {side}, [count]).
run({build}, [span_after/2], cpu, [{change}]).         run({build}, [span/2], {span}, [sweep]).
run({build}, [closest/2], {pick}, [pick]).
kept({build}, [broader/2, children/2, span/2], cpu, {copies}).
"""


def plan(build, text=""):
    return Q.plan(UPDATES, *NAMES, build, program_text=text)


CPU = plan("cpu")
CARD = plan("cpu_gpu")
COUNTS = plan("cpu_counts")
OPS = Q.HostOps(CPU, threads=3)
AGAIN, CARD_AGAIN = plan("cpu_again"), plan("gpu_again")
AGAIN_OPS = Q.HostOps(AGAIN, threads=2)


def net(before, after):
    """gone/2 and come/2: the links that are there on one side only."""
    return sorted(set(before) - set(after)), sorted(set(after) - set(before))


def oracles(predicate, cases, text=""):
    return S._swipl("oracles", {"program": [str(p) for p in UPDATES], "program_text": text, "predicate": predicate,
                                "cases": [{"facts": f, "nodes": n} for n, f in cases]})["counts"]


def facts_text(facts, gone=(), come=()):
    return " ".join(f"{name}({c},{p})." for name, ls in (("broader", facts), ("gone", gone), ("come", come)) for c, p in ls)


def from_0(links):
    return [(a - 1, b - 1) for a, b in links]


def reached(n, links, start):
    """What `start` leads to over links (x, y), by at least one of them, as sets."""
    to = [set() for _ in range(n)]
    for x, y in links:
        to[x].add(y)
    got, todo = set(), [y for y in to[start]]
    while todo:
        y = todo.pop()
        if y not in got:
            got.add(y)
            todo += to[y]
    return got


def tables(n, facts, counts=None):
    """A Live with these facts, for its rows up and down."""
    pairs = np.array(facts, np.int64).reshape(-1, 2)
    return D.Live(U.CLOSEST, n, pairs, D.NumpyEngine(U.CLOSEST), slots=2, share=1e9, counts=counts)


class SearchTest(unittest.TestCase):
    """The sets themselves: the library, the ops one by one, walks and SWI-Prolog."""

    def test_sets_and_columns(self):
        rng, cases, wants = random.Random(3), [], []
        for k in range(120):
            n, facts = U.some_graph(rng, 30, k)
            add, remove, after = U.some_edit(rng, n, facts)
            gone, come = net(facts, after)
            live = tables(n, facts)
            up = live.up.edit([(c - 1, p - 1) for c, p in remove], [(c - 1, p - 1) for c, p in add]).lists
            seeds = sorted({c - 1 for c, _ in gone + come})
            scratch, work = OPS.scratch(n), D.Work(1e9)
            u = CPU.update
            cols = scratch.set(D.View(live.down, {}), np.array(seeds, np.int64), work).tolist()
            below = [(p - 1, c - 1) for c, p in facts]
            want = sorted(set(seeds).union(*(reached(n, below, x) for x in seeds)))
            self.assertEqual(cols, want)
            self.assertEqual(sorted(Q.simulate(u["affected"], n, from_0(facts), seeds)), want)
            if cols:
                for name, view, links in (("old", D.View(live.up, {}), facts), ("new", D.View(live.up, up), after)):
                    nodes, words = scratch.bits(view, np.array(cols), work)
                    got = {x: {j for j in range(len(cols)) if w[j // 64] >> np.uint64(j % 64) & np.uint64(1)}
                           for x, w in zip(nodes.tolist(), words)}
                    walk = {}
                    for j, c in enumerate(cols):
                        for p in reached(n, from_0(links), c):
                            walk.setdefault(p, set()).add(j)
                    self.assertEqual(got, walk)
                    self.assertEqual(Q.simulate(u[name], n, from_0(links), cols), walk)
                    wants.append((name, [[cols[j] + 1 for j in sorted(walk.get(x, ()))] for x in range(n)]))
                    cases.append((n, facts_text(facts, gone, come)))
            self.assertTrue(scratch.clean())
        for name in "old", "new":                         # the program's own sets
            mine = [(c, w) for c, (k, w) in zip(cases, wants) if k == name]
            text = f"all(P, L) :- findall(D, {name}(P, D), L0), sort(L0, L)."
            self.assertEqual(oracles("all/2", [c for c, _ in mine], text), [w for _, w in mine])
        self.assertGreater(len(cases), 150)

    def test_words_of_columns(self):
        """1, 64, 65, 256, 257 and 1,024 columns: each width of the library, at its edges."""
        n = 1100
        rng = np.random.default_rng(5)
        facts = [(i, i + 1) for i in range(1, n)] + [(n, 1)] + [tuple(x) for x in rng.integers(1, n + 1, (600, 2)).tolist()]
        ring = [(i, 7 if i < 7 else 1 + (i * 5) % 90) for i in range(1, n + 1)]
        for links in facts, ring:
            live = tables(n, links)
            view = D.View(live.up, {})
            scratch = OPS.scratch(n)
            for many in 1, 64, 65, 256, 257, 1024:
                cols = np.sort(rng.choice(n, many, replace=False))
                nodes, words = scratch.bits(view, cols, D.Work(1e9))
                want = Q.simulate(CPU.update["old"], n, from_0(links), cols.tolist())
                self.assertEqual(nodes.tolist(), sorted(want))
                got = np.unpackbits(words.view(np.uint8), axis=1, bitorder="little")
                self.assertEqual([set(np.flatnonzero(r).tolist()) for r in got], [want[x] for x in nodes.tolist()])
                self.assertTrue(scratch.clean())
            with self.assertRaises(ValueError):
                scratch.bits(view, np.arange(1025), D.Work(1e9))

    def test_what_it_doesnt_take(self):
        live = tables(5, [(1, 2), (2, 3), (3, 1), (4, 1)])
        up, down = D.View(live.up, {}), D.View(live.down, {})
        scratch, one = OPS.scratch(5), np.array([1])
        for cols in [1, 1], [2, 1], [5], [], [-1]:
            with self.assertRaises(ValueError):
                scratch.change(up, up, np.array(cols, np.int64), D.Work(1e9))
        with self.assertRaises(ValueError):
            scratch.set(down, np.array([5]), D.Work(1e9))
        with self.assertRaises(ValueError):
            OPS.scratch(6).set(down, one, D.Work(1e9))
        self.assertEqual(scratch.set(down, np.zeros(0, np.int64), D.Work(1e9)).tolist(), [])
        self.assertEqual(scratch.set(down, np.array([1, 1]), D.Work(1e9), 4).tolist(), [0, 1, 2, 3])
        for most in 0, 3:
            with self.assertRaises(D.TooWide):
                scratch.set(down, one, D.Work(1e9), most)
        for much in 0, 3:
            for call in (lambda w: scratch.set(down, one, w), lambda w: scratch.change(up, up, one, w),
                         lambda w: scratch.bits(up, one, w)):
                with self.assertRaises(D.TooWide):
                    call(D.Work(much))
                self.assertTrue(scratch.clean())
        for name, value in (("at", 10 ** 6), ("at", -1), ("used", -1), ("used", 10 ** 6)):
            table = getattr(live.up, name)
            was, table[1] = table[1], value
            with self.assertRaisesRegex(AssertionError, "a row or a link"):
                scratch.change(up, up, one, D.Work(1e9))
            table[1] = was
            self.assertTrue(scratch.clean())
        live.up.to[live.up.at[1]] = 77
        with self.assertRaisesRegex(AssertionError, "a row or a link"):
            scratch.bits(up, one, D.Work(1e9))
        self.assertTrue(scratch.clean())
        scratch.close()
        with self.assertRaises(ValueError):
            scratch.set(down, one, D.Work(1e9))

    def test_one_call_at_a_time_and_each_its_own(self):
        n = 200000
        live = tables(n, [(i, i + 1) for i in range(1, n)], np.zeros(n, np.int64))
        view, first, said = D.View(live.up, {}), OPS.scratch(n), []
        others = [OPS.scratch(n) for _ in range(3)]

        def run(scratch):
            try:
                who, much = scratch.change(view, D.View(live.up, {5: np.zeros(0, np.uint32)}), np.array([0, 1, 2]), D.Work(1e9))
                said.append((who.tolist()[:1], int(much.sum())))
            except AssertionError as e:
                said.append(str(e))
        for group in ([first] * 4, others):
            said.clear()
            threads = [threading.Thread(target=run, args=(s,)) for s in group]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            right = ([6], -3 * (n - 6))
            self.assertEqual({x for x in map(str, said)} - {str(right), N.WRONG[7]}, set())
            self.assertGreaterEqual(said.count(right), len(set(group)))
        self.assertTrue(first.clean())


    def test_nobody_closes_or_looks_into_it_during_a_call(self):
        """The library's call is held up, and its answer too: a search is refused, `clean` and `close` wait."""
        live = tables(5, [(1, 2), (2, 3), (3, 1), (4, 1)])
        down, one, said = D.View(live.down, {}), np.array([1]), []
        for held in "search_set", "search_take", "search_free":
            scratch, inside, go = OPS.scratch(5), threading.Event(), threading.Event()

            class Held:
                lib = type("Lib", (), {"__getattr__": lambda _self, name: wait if name == held else getattr(OPS.lib, name)})()
                memory = OPS.memory

            def wait(*args):
                inside.set()
                self.assertTrue(go.wait(30))
                return getattr(OPS.lib, held)(*args)
            scratch.ops = Held
            said.clear()
            search = threading.Thread(target=lambda: said.append(scratch.set(down, one, D.Work(1e9)).tolist()))
            search.start()
            self.assertTrue(inside.wait(30))
            with self.assertRaisesRegex(AssertionError, "in use"):
                scratch.change(down, down, one, D.Work(1e9))
            others = [threading.Thread(target=lambda: said.append(scratch.clean())),
                      threading.Thread(target=lambda: (scratch.close(), said.append("closed")))]
            others[0].start()
            others[0].join(.05)
            others[1].start()
            others[1].join(.05)
            self.assertTrue(scratch.at and all(t.is_alive() for t in others) and not said, held)
            go.set()
            try:
                for t in (search, *others):
                    t.join(30)
                self.assertIn([0, 1, 2, 3], said)
                self.assertIn("closed", said)
                self.assertFalse(scratch.at)
                with self.assertRaises(ValueError):
                    scratch.set(down, one, D.Work(1e9))
            finally:
                scratch.close()

    def test_no_room(self):
        facts = [(i, i + 1) for i in range(1, 700) if i != 690]      # a long chain and a short one
        counts = np.r_[np.arange(690), np.arange(10)]
        for memory, call in ((3 * 28 * 100, "update"), (1000, "start")):
            ops = Q.HostOps(CPU, threads=2, memory=memory)
            if call == "start":
                with self.assertRaisesRegex(D.NoSpace, "2 threads"):
                    D.Live(CPU.pick, 700, facts, Q.HostEngine(ops), native=ops, plan=CPU)
                continue
            live = D.Live(CPU.pick, 700, facts, Q.HostEngine(ops), native=ops, plan=CPU, share=1e9, counts=counts)
            with self.assertRaisesRegex(D.NoSpace, "a search"):
                live.update(remove=[(300, 301)])
            self.assertEqual((live.number, live.counts().tolist(), live.scratch.clean()), (0, counts.tolist(), True))
            live.update(remove=[(695, 696)])
            self.assertEqual(live.counts().tolist()[690:], [0, 1, 2, 3, 4, 0, 1, 2, 3, 4])
        for bad in {"threads": 0}, {"threads": 257}, {"memory": 0}:
            with self.assertRaises(ValueError):
                Q.HostOps(CPU, **bad)


class SweepAndPickTest(unittest.TestCase):
    def test_as_the_ops_say(self):
        rng = random.Random(8)
        for k in range(60):
            n, facts = U.some_graph(rng, 40 if k % 10 else 1400, k)
            live = tables(n, facts)
            pairs = np.array(facts, np.int64).reshape(-1, 2)
            layout = OPS.layout(n, pairs[:, 1] - 1, pairs[:, 0] - 1)
            if layout.rows:
                self.assertEqual(OPS.sweep_rows(layout).tolist(), S.simulate(CPU.sweep, layout).tolist())
            self.assertEqual(OPS.pick(live.engine.tables).tolist(), live.picks().tolist())

    def test_damaged_tables(self):
        live = tables(6, [(1, 2), (3, 2), (2, 4), (5, 4)])
        for name, value in (("at", 10 ** 6), ("used", 10 ** 6), ("to", 6)):
            t = {k: x.copy() for k, x in live.engine.tables.items()}
            t[name][0] = value
            with self.assertRaisesRegex(AssertionError, "a row or a link"):
                OPS.pick(t)


class PlanTest(U.Base):
    """Updates by every plan. What the card does, NumPy does here, or the printed PTX."""

    def go(self, p, ops, engine, seed, updates=6, most=40, **how):
        rng = random.Random(seed)
        n, facts = U.some_graph(rng, most, seed)
        live = D.Live(p.pick, n, facts, engine, native=ops, plan=p, **{"share": 1e9, **how})
        self.right(live, n, facts)
        ways = []
        for k in range(updates):
            add, remove, after = U.some_edit(rng, n, facts)
            ways.append(live.update(add, remove, number=k + 1))
            self.right(live, n, after)
            self.assertTrue(live.scratch.clean())
            self.cases.append((n, facts_text(facts, *net(facts, after)), live.counts().tolist()))
            facts = after
        return ways

    def setUp(self):
        self.cases = []

    def test_all_plans(self):
        few = plan("few", declared("few", ("cpu", "[search(3), sweep]")))
        only = plan("only", declared("only", ("cpu", "[search(1024)]"), pick="gpu"))
        for p, ways in (CPU, {"search", "none"}), (CARD, {"part", "none"}), (COUNTS, {"search", "none"}), (few, {"search", "part", "none"}), (only, {"search", "none"}):
            ops = Q.HostOps(p, threads=2)
            seen = set()
            for seed in range(70):
                engine = Q.HostEngine(ops) if p.side("pick") == "cpu" else D.NumpyEngine(p.pick)
                seen |= {w["way"] for w in self.go(p, ops, engine, seed, slots=1 + seed % 8, spare=5 if seed % 3 == 0 else None)}
            self.assertEqual(seen, ways)
        some = self.cases[::3]                            # span_after/2 itself, from the facts before and the net change
        self.assertEqual(oracles("span_after/2", [c[:2] for c in some]), [c[2] for c in some])

    def test_too_much_work_is_a_recount_or_nothing(self):
        for build in "recounts", "doesnt":
            p = plan(build, declared(build, ("cpu", "[search(1024)]"), change="add, recount" if build == "recounts" else "add"))
            ops = Q.HostOps(p, threads=2)
            facts = [(i, i + 1) for i in range(1, 30)]
            live = D.Live(p.pick, 30, facts, Q.HostEngine(ops), native=ops, plan=p, share=0)
            before = live.counts()
            if build == "recounts":
                self.assertEqual(live.update(remove=[(3, 4)])["way"], "whole")
                facts.remove((3, 4))
            else:
                with self.assertRaises(D.NoMethod):
                    live.update(remove=[(3, 4)])
                self.assertEqual((live.number, live.counts().tolist()), (0, before.tolist()))
            self.right(live, 30, facts)
            few = plan("x", declared("x", ("cpu", "[search(4)]"), change="add, recount" if build == "recounts" else "add"))
            ops = Q.HostOps(few)
            live = D.Live(few.pick, 30, facts, Q.HostEngine(ops), native=ops, plan=few, share=1e9)
            self.assertEqual(live.update(add=[(3, 9)])["way"], "search")                     # 3 affected
            facts.append((3, 9))
            if build == "recounts":
                self.assertEqual(live.update(remove=[(9, 10)])["way"], "whole")
                facts.remove((9, 10))
            else:
                with self.assertRaises(D.NoMethod):
                    live.update(remove=[(9, 10)])
            self.right(live, 30, facts)

    def test_the_card_by_its_plan(self):
        """Over the printed PTX: `cpu_gpu` does as the same engine without a plan, and `cpu_counts` only picks there."""
        ops, picks_only = Q.HostOps(CARD), Q.HostOps(COUNTS)
        for seed in range(4):
            rng = random.Random(seed)
            n, facts = U.some_graph(rng, 24, seed)
            engines = [U.on_card(seed) for _ in range(3)]
            try:
                live = D.Live(CARD.pick, n, facts, engines[0][0], native=ops, plan=CARD, share=1e9)
                other = D.Live(U.CLOSEST, n, facts, engines[1][0], native=ops, share=1e9)
                third = D.Live(COUNTS.pick, n, facts, engines[2][0], native=picks_only, plan=COUNTS, share=1e9)
                for _ in range(3):
                    add, remove, facts = U.some_edit(rng, n, facts)
                    a, b = live.update(add, remove), other.update(add, remove)
                    self.assertEqual([a.get(k) for k in ("way", "columns", "rows")], [b.get(k) for k in ("way", "columns", "rows")])
                    self.right(live, n, facts)
                    self.assertIn(third.update(add, remove)["way"], ("search", "none"))
                    self.right(third, n, facts)
                    self.assertFalse(set(D.CardEngine.SCRATCH) & set(third.engine.buffers))       # nothing was swept there
            finally:
                for _e, _f, stop in reversed(engines):
                    stop()

    def test_a_failure_changes_nothing(self):
        facts = [(1, 2), (2, 3), (3, 4), (5, 3)]
        for name in "set", "change":
            live = D.Live(CPU.pick, 5, facts, Q.HostEngine(OPS), native=OPS, plan=CPU, share=1e9)

            def broken(*_a, **_k):
                raise MemoryError("none left")
            setattr(live.scratch, name, broken)
            with self.assertRaises(MemoryError):
                live.update(remove=[(1, 2)])
            delattr(live.scratch, name)
            self.right(live, 5, facts)
            live.update(remove=[(1, 2)])
            self.right(live, 5, facts[1:])

    def test_a_plan_goes_with_its_own(self):
        other = Q.HostOps(CARD)
        for engine, native, p in ((Q.HostEngine(OPS), other, CPU), (Q.HostEngine(OPS), None, CPU), (Q.HostEngine(OPS), other, CARD)):
            with self.assertRaises(ValueError):
                D.Live(p.pick, 3, [(1, 2)], engine, native=native, plan=p)
        # another pick on the right side, with a plan and without, doesn't even take the engine
        closest = (REPO / "examples/ptx_category_neighbours/closest.pl").read_text().replace("W >= 2", "W >= 3")
        other = S.lower_pick(G.PROGRAM, G.CLOSEST, program_text=closest)
        theirs = Q.HostEngine(OPS)
        theirs.identity = D.identity(other)
        for engine, how in (theirs, {"native": OPS, "plan": CPU}), (D.NumpyEngine(other), {"native": OPS, "plan": CPU}), (D.NumpyEngine(other), {}):
            with self.assertRaisesRegex(ValueError, "another pick"):
                D.Live(CPU.pick, 3, [(1, 2)], engine, **how)
            self.assertIsNone(engine.owner)
        card, _fake, stop = U.on_card()
        try:
            with self.assertRaisesRegex(ValueError, "another pick"):
                D.Live(other, 3, [(1, 2)], card)
        finally:
            stop()


class AgainTest(PlanTest):
    """A pick for some: who they are, as sets, and that everybody else's answer stands, against all picks made anew."""

    test_all_plans = test_too_much_work_is_a_recount_or_nothing = test_the_card_by_its_plan = None
    test_a_failure_changes_nothing = test_a_plan_goes_with_its_own = None

    def live(self, n, facts, p=AGAIN, ops=AGAIN_OPS, engine=None, **how):
        """A Live, and a list that gets who picks again at each update: None for everybody."""
        live = D.Live(p.pick, n, facts, engine or Q.HostEngine(ops), native=ops, plan=p, **{"share": 1e9, **how})
        said, real = [], live._again
        live._again = lambda *a: said.append(real(*a)) or said[-1]
        return live, said

    def step(self, live, said, n, facts, add, remove):
        """One update: (who picks again, 1.., whose pick is another one now). Held to walks, and to a Live of its own over the facts after."""
        after = list(facts)
        for f in remove:
            after.remove(f)
        after += add
        before = live.picks()
        said.clear()
        took = live.update(add, remove)
        self.right(live, n, after)
        anew = D.Live(U.CLOSEST, n, after, D.NumpyEngine(U.CLOSEST)).picks()
        self.assertEqual(live.picks().tolist(), anew.tolist())
        who = (said[0] + 1).tolist() if said and said[0] is not None else None
        self.assertEqual(took["picked"], n if who is None else len(who))
        moved = (np.flatnonzero(before != anew) + 1).tolist()
        if who is not None:
            self.assertLessEqual(set(moved), set(who))
        return who, moved, after

    def test_who_as_prolog_says(self):
        rng, cases, sets, moves = random.Random(12), [], [], 0
        for k in range(160):
            n, facts = U.some_graph(rng, 36, k)
            if k % 4 == 0:                                        # parent 1 at a limit of closest/2
                n = max(n, 36)
                facts = [f for f in facts if f[1] != 1] + [(x, 1) for x in range(2, 2 + rng.choice((1, 2, 3, 31, 32, 33)))]
                rng.shuffle(facts)
            live, said = self.live(n, facts, slots=1 + k % 4)
            for _ in range(3):
                add, remove, _after = U.some_edit(rng, n, facts)
                if k % 4 == 0 and rng.random() < .7:
                    add, remove = ([], [next(f for f in facts if f[1] == 1)]) if rng.random() < .5 and any(f[1] == 1 for f in facts) else ([(36, 1)], [])
                text = " ".join(f"{name}({c},{p})." for name, ls in (("removed", remove), ("added", add)) for c, p in ls)
                was = facts
                who, moved, facts = self.step(live, said, n, facts, add, remove)
                self.assertIsNotNone(who)
                moves += len(moved)
                cases.append((n, facts_text(was, *net(was, facts)) + " " + text))
                sets.append([int(x + 1 in who) for x in range(n)])
        yes = ":- mode(yes(+, -)). yes(X, Y) :- ( again(X) -> Y = 1 ; Y = 0 )."
        self.assertEqual(oracles("yes/2", cases, yes), sets)
        self.assertGreater(moves, 300)
        self.assertLess(sum(map(sum, sets)), .6 * sum(n for n, _ in cases))

    def children(self, parent, many, first):
        return [(x, parent) for x in range(first, first + many)]

    def test_named_changes(self):
        """(facts, remove, add) -> who picks again, and who has another pick for it. 50 has no other parent than 49."""
        two, n = [(3, 1), (4, 1), (3, 2), (4, 2)], 50             # two parents, each with the same two below it
        wide = [(2, 1), (3, 2), (4, 2)]
        for what, facts, remove, add, who, moved in (
            ("a tie goes to the first link, and that one goes and comes back behind the other", two, [(3, 1)], [(3, 1)], [3], [3]),
            ("a tie that stays one, with other counts", two, [], [(5, 3), (6, 4)], [3, 4, 5, 6], []),
            ("a tie broken by a count on one side", [*two, (7, 1)], [(7, 1)], [], [3, 4, 7], [3, 4, 7]),
            ("from two children to one: no offer any more", two, [(3, 1)], [], [3, 4], [3, 4]),
            ("from one child to two", [(3, 1)], [], [(4, 1)], [3, 4], [3, 4]),
            ("from 32 children to 33", self.children(1, 32, 2), [], [(40, 1)], [*range(2, 34), 40], [*range(2, 34)]),
            ("from 33 children to 32", self.children(1, 33, 2), [(2, 1)], [], [*range(2, 35)], [*range(3, 35)]),
            ("from 33 children to 34: no offer before and after", self.children(1, 33, 2), [], [(40, 1)], [40], []),
            ("another count, the same number of children", [*wide, (5, 1)], [], [(6, 3), (7, 3)], [2, 3, 4, 5, 6, 7], [6, 7]),
            ("a count that changes above a parent with one child", [(2, 1), (3, 2), (4, 2)], [(4, 2)], [], [3, 4], [3, 4]),
            ("one child goes and another comes: the same number, the same count", self.children(1, 3, 2), [(2, 1)], [(9, 1)], [2, 9], [2, 9]),
            ("one of two copies goes: a child fewer, and no count changes", [(3, 1), (3, 1), (4, 1)], [(3, 1)], [], [3, 4][:1], []),
            ("the second of two copies, from two facts to one", [(3, 1), (3, 1)], [(3, 1)], [], [3], [3]),
            ("nothing", two, [], [], [], []),
        ):
            for p, ops in (AGAIN, AGAIN_OPS), (CARD_AGAIN, Q.HostOps(CARD_AGAIN)):
                engine = None if p is AGAIN else D.NumpyEngine(p.pick)
                with self.subTest(what, build=p.build):
                    live, said = self.live(n, facts, p, ops, engine)
                    got = self.step(live, said, n, facts, add, remove)
                    self.assertEqual(got[:2], (who, moved))

    def test_over_its_limit_or_without_room(self):
        facts = self.children(1, 20, 2)
        for most, who in ((21, 21), (20, None)):
            text = (declared("lim", ("cpu", "[search(64), sweep]")).replace("run(lim, [closest/2], cpu, [pick]).", f"""
                run(lim, [children_after/2], cpu, [add]). run(lim, [other_offer/1], cpu, [compare]). run(lim, [again/1], cpu, [rows]).
                run(lim, [closest/2], cpu, [only(again/1, {most}), pick]). kept(lim, [closest/2], cpu, [])."""))
            p = plan("lim", text)
            self.assertEqual(p.only, most)
            live, said = self.live(50, facts, p, Q.HostOps(p))
            got, _moved, after = self.step(live, said, 50, facts, [(30, 1)], [])
            self.assertEqual(None if got is None else len(got), who)
            self.assertEqual(self.step(live, said, 50, after, [], [(30, 1)])[2], facts)       # and back
            self.assertTrue(live.scratch.clean())
        live, said = self.live(50, facts, slots=1, spare=0)       # a row that moves finds no room: new tables, and every pick
        who, _moved, after = self.step(live, said, 50, facts, [(2, 3), (2, 4)], [])
        self.assertEqual((who, said), (None, []))
        self.assertIsNotNone(self.step(live, said, 50, after, [], [(2, 3)])[0])

    def test_by_every_way_of_counting(self):
        ways = set()
        for share in 1e9, 0:
            for seed in range(30):
                rng = random.Random(seed)
                n, facts = U.some_graph(rng, 40, seed)
                live, said = self.live(n, facts, share=share)
                real = live.update
                live.update = lambda *a, **k: (lambda s: ways.add(s["way"]) or s)(real(*a, **k))
                for _ in range(3):
                    add, remove, _ = U.some_edit(rng, n, facts)
                    facts = self.step(live, said, n, facts, add, remove)[2]
        self.assertEqual(ways, {"search", "whole", "none"})

    def test_on_the_card(self):
        """Over the printed PTX, also in launches of 8 nodes: no sweep, and no pick for everybody after the start."""
        ops = Q.HostOps(CARD_AGAIN)
        for seed in range(8):
            rng = random.Random(seed)
            n, facts = U.some_graph(rng, 40, seed)
            engine, fake, stop = U.on_card(seed, some=True)
            try:
                with mock.patch.object(D.CardEngine, "ITEMS", 8 if seed % 2 else 2 ** 20):
                    live, said = self.live(n, facts, CARD_AGAIN, ops, engine)
                    launched = R.watched_launches(engine)
                    for _ in range(4):
                        add, remove, _ = U.some_edit(rng, n, facts)
                        facts = self.step(live, said, n, facts, add, remove)[2]
                    self.assertEqual((launched["sweep"], launched["pick"]), (0, 0))
                    self.assertGreater(launched["some"], 0)
                    self.assertEqual(launched["some"], launched["read"])
            finally:
                stop()

    FACTS, ADD, REMOVE, AFTER = (getattr(U.AllOrNothingTest, k) for k in ("FACTS", "ADD", "REMOVE", "AFTER"))
    host, same = U.AllOrNothingTest.host, U.AllOrNothingTest.same

    def test_every_call_of_the_driver(self):
        ops = Q.HostOps(CARD_AGAIN)
        U.AllOrNothingTest.every_call(self, {"share": 1e9, "native": ops, "plan": CARD_AGAIN})

    def test_a_kernel_that_is_wrong(self):
        """The places of the new answers are marked before and looked at after. So an old answer left there is noticed in the update
        itself, whose facts haven't taken yet, and ``rebuild`` makes it good."""
        ops = Q.HostOps(CARD_AGAIN)

        def caught(name, *changes):
            """At the update: why, or None. In an answer afterwards: "later"."""
            on = [True]

            def edit(text):
                if f".entry {name}(" not in text:
                    return text
                for old, new in changes:
                    self.assertIn(old, text)
                    text = text.replace(old, new, 1)
                return text
            for seed in range(12):
                rng = random.Random(seed)
                n, facts = U.some_graph(rng, 24, seed)
                engine, _fake, stop = U.on_card(seed, edit, some=True)
                try:
                    live, said = self.live(n, facts, CARD_AGAIN, ops, engine)
                    for _ in range(4):
                        add, remove, after = U.some_edit(rng, n, facts)
                        was = self.host(live)
                        try:
                            live.update(add, remove)
                        except D.Unusable as e:
                            self.same(was, self.host(live))
                            live.rebuild()                        # by the other kernel, for everybody
                            self.right(live, n, facts)
                            return f"{type(e.__cause__).__name__}: {e.__cause__}"
                        facts = after
                        try:
                            self.right(live, n, facts)
                        except (AssertionError, D.Unusable):
                            return "later"
                finally:
                    stop()
        pick, read, write = D.SOME_NAME, D.READ_NAME, D.WRITE_NAME
        for name in pick, read, write:
            self.assertIsNone(caught(name, ("$DONE:", "$DONE:")))
        store = "    st.global.u32 [%here], %best;\n"
        short = "setp.ge.u32 %p, {0}, %items;", "add.u32 %word, {0}, 1;\n    setp.ge.u32 %p, %word, %items;"
        place = "mul.wide.u32 %off, %node, 4;\n    add.u64 %here, %picks, %off;"
        for what, name, *changes in (
                ("no answer is kept", pick, (store, "")),
                ("the last isn't asked", pick, tuple(x.format("%node") for x in short)),
                ("an answer goes to the next node's place", pick, (place, "add.u32 %word, %node, 1;\n    " + place.replace("%node", "%word"))),
                ("answers go to the places of the list", pick, ("    ld.global.u32 %node, [%here];\n", "")),
                ("what is read isn't written", read, ("    st.global.u32 [%at], %what;\n", "")),
                ("the last isn't read", read, tuple(x.format("%i") for x in short))):
            with self.subTest(what):
                self.assertRegex(caught(name, *changes), "no answer written|outside|Fault")
        self.assertEqual(caught(pick, ("mov.u32 %least, %", "mov.u32 %least, 0; //%")), "later")      # a wrong pick is no damage: the tests' to see

    def test_who_has_the_kernels_for_some(self):
        engine, _fake, stop = U.on_card()
        try:
            self.assertEqual(len(engine.modules), 3)
            with self.assertRaisesRegex(ValueError, "can't pick for some"):
                self.live(3, [(1, 2)], CARD_AGAIN, Q.HostOps(CARD_AGAIN), engine)
            self.assertIsNone(engine.owner)
        finally:
            stop()
        engine, _fake, stop = U.on_card(some=True)
        self.assertEqual(len(engine.modules), 5)
        stop()

    def test_launches_of_one_update(self):
        """Nobody, as many as the limit, one more, and a table made anew: which kernels run, and what the clock says."""
        most = 21
        text = (declared("lim", ("cpu", "[search(64), sweep]"), pick="gpu").replace("run(lim, [closest/2], gpu, [pick]).", f"""
            run(lim, [children_after/2], cpu, [add]). run(lim, [other_offer/1], cpu, [compare]). run(lim, [again/1], cpu, [rows]).
            run(lim, [closest/2], gpu, [only(again/1, {most}), pick]). kept(lim, [closest/2], gpu, [])."""))
        p = plan("lim", text)
        facts = self.children(1, 20, 2)
        engine, _fake, stop = U.on_card(some=True)
        try:
            live, said = self.live(50, facts, p, Q.HostOps(p), engine, spare=8)
            launched = R.watched_launches(engine)
            for add, remove, picked, everybody, want in (
                    ([(30, 1)], [], 21, False, (0, 1, 1)), ([], [], 0, False, (0, 0, 0)), ([(31, 1)], [], 50, True, (1, 0, 0)),
                    ([(40, 41)], [], 1, False, (0, 1, 1)), ([(40, x) for x in range(2, 14)], [], 50, True, (1, 0, 0))):
                launched.clear()
                took = live.update(add, remove)
                facts = facts + add
                self.assertEqual((took["picked"], took["everybody"]), (picked, everybody))
                self.assertEqual(tuple(launched[k] for k in ("pick", "some", "read")), want)
                self.assertEqual(engine.pick_ms > 0, picked > 0)
                self.assertEqual(launched["sweep"], 0)
                self.right(live, 50, facts)
            self.assertTrue(took["anew"])
        finally:
            stop()

    def test_what_the_library_doesnt_take(self):
        facts = [(1, 2), (3, 2), (2, 4), (5, 4)]
        live = tables(5, facts)
        scratch, down = AGAIN_OPS.scratch(5), D.View(live.down, {})
        one = np.array([1])
        same, other = (np.array([2]), np.array([3])), (np.array([2]), np.array([4]))
        ask = lambda *a, work=1e9, most=5: scratch.again(down, *a, D.Work(work), most).tolist()     # noqa: E731
        none = np.zeros(0, np.int64)
        self.assertEqual(ask(one, same, other, none), [0, 2])
        self.assertEqual(ask(one, same, same, np.array([4, 4])), [4])
        self.assertEqual(ask(none, (none, none), (none, none), none), [])
        for bad in ((np.array([5]), same, other, none), (one, same, other, np.array([5])), (one, same, (other[0], none), none),
                    (one, same, other[:1], none)):
            with self.assertRaises(ValueError):
                ask(*bad)
        for how in {"most": 1}, {"work": 0}:
            with self.assertRaises(D.TooWide):
                ask(one, same, other, none, **how)
        self.assertTrue(scratch.clean())
        for who in [5], [0, 1, 2, 3, 4, 0]:
            with self.assertRaises(ValueError):
                AGAIN_OPS.pick(live.engine.tables, np.array(who))
        self.assertEqual(AGAIN_OPS.pick(live.engine.tables, np.array([4, 0])).tolist(), live.picks()[[4, 0]].tolist())

    def test_printed_lines_that_are_wrong(self):
        rng, graphs = random.Random(4), []
        for k in range(60):
            n, facts = U.some_graph(rng, 30, k)
            graphs.append((n, facts, *U.some_edit(rng, n, facts)))

        def right(a, b):
            class Wrong(Q.HostOps):
                @staticmethod
                def _build(cxx, flags, code):
                    self.assertIn(a, code.decode())
                    return Q.HostOps._build(cxx, flags, code.decode().replace(a, b).encode())
            ops = Wrong(AGAIN, threads=1, cache="")
            for n, facts, add, remove, after in graphs:
                live = D.Live(AGAIN.pick, n, facts, Q.HostEngine(ops), native=ops, plan=AGAIN, share=1e9)
                live.update(add, remove)
                if live.picks().tolist() != U.walks(n, after)[1]:
                    return False
            return True
        self.assertTrue(right("most_nodes", "most_nodes"))
        for what, a, b in (("only who has an edit", "!= offer(i, o.degree1, o.spans1) &&", "!= offer(i, o.degree1, o.spans1) && false &&"),
                           ("only by the offers", "if (!edit(edited[i]))", "if (false && !edit(edited[i]))"),
                           ("the counts before, twice", "offer(i, o.degree1, o.spans1)", "offer(i, o.degree1, o.spans0)"),
                           ("the children before, twice", "offer(i, o.degree1, o.spans1)", "offer(i, o.degree0, o.spans1)")):
            with self.subTest(what):
                self.assertFalse(right(a, b))


class ContractTest(unittest.TestCase):
    def test_python_has_what_prolog_says(self):
        goal = ("use_module(library(http/json)), M = ptx_closure_search, findall([R, S, N], ( member(X, [rows, search, search(1024), "
                "sweep, count, add, recount, compare, only(a/1, 9), pick]), "
                "member(R, [after, seed, affected, old, new, lost, won, predicate, span, degree_after, other, again, pick]), "
                "M:way(X, R, S, built), functor(X, N, _) ), W), findall(K-C, M:contract(K, C), Cs), dict_pairs(D, c, Cs), "
                "json_write_dict(current_output, _{ways:W, contracts:D}), halt")
        done = subprocess.run([shutil.which("swipl"), "-q", "-g", goal, "-t", "halt(1)",
                               str(REPO / "src/unifyweaver/targets/ptx_closure_search.pl")], capture_output=True, text=True, check=True)
        said = json.loads(done.stdout)
        self.assertEqual(said["contracts"], Q.CONTRACTS)
        self.assertEqual({tuple(w) for w in said["ways"]},
                         {(r, s, m) for r, sides in Q.WAYS.items() for s, ms in sides.items() for m in ms})

    def test_a_plan_that_says_something_else(self):
        raw = S._swipl("plan", {"program": [str(p) for p in UPDATES], "program_text": "", "predicate": NAMES[0], "pick": NAMES[1],
                                "build": "cpu_gpu"})

        def changed(f):
            p = json.loads(json.dumps(raw))
            f(p)
            return p
        Q.Plan(raw)
        for f in (lambda p: p.update(abi=1), lambda p: p["crosses"][0].update(fails="nothing"),
                  lambda p: p["crosses"][0].pop("done"), lambda p: p["kept"][0].update(version="staged"),
                  lambda p: p["runs"].pop("seed"), lambda p: p["runs"]["old"].update(methods=[["search", 64]]),
                  lambda p: p["runs"]["affected"].update(side="gpu"), lambda p: p["runs"]["pick"].update(side="cpu"),
                  lambda p: p["update"]["new"].update({"from": 2}), lambda p: p["pick"]["sweep"].update(node=1)):
            with self.assertRaises(S.Refused):
                Q.Plan(changed(f))

        def drop(*path):
            def f(p):
                for k in path[:-1]:
                    p = p[k]
                del p[path[-1]]
            return f

        def put(value, *path):
            def f(p):
                for k in path[:-1]:
                    p = p[k]
                p[path[-1]] = value
            return f
        def renamed(p):                                       # the third table and its crossing, both
            p["kept"][1]["table"] = p["crosses"][1]["what"] = "cousins/2"
        self.assertEqual((raw["degree"], raw["kept"][1]["table"]), ("children/2", "children/2"))
        every = [renamed, put([["add"], ["add"]], "runs", "predicate", "methods"), put("broader/2", "degree"), put("", "degree"),
                 put([], "crosses"), put([], "kept"), *(drop("crosses", k) for k in range(len(raw["crosses"]))),
                 *(drop("kept", k) for k in range(len(raw["kept"]))), *(drop(k) for k in raw),
                 *(drop("crosses", 0, k) for k in raw["crosses"][0]), *(drop("kept", 0, k) for k in raw["kept"][0]),
                 *(put([], "runs", r, "methods") for r in raw["runs"]), *(put("x/1", "runs", r, "predicate") for r in raw["runs"]),
                 *(put("cpu", "runs", r, "side") for r in ("old", "new", "lost", "won", "span", "pick")),
                 *(drop("update", k) for k in raw["update"]), *(drop("update", "old", k) for k in raw["update"]["old"]),
                 *(drop("pick", k) for k in raw["pick"]), lambda p: p["crosses"].append(p["crosses"][0]),
                 lambda p: p["kept"].append(p["kept"][0]), put([["sweep"], ["sweep"]], "runs", "span", "methods"),
                 put([["recount"]], "runs", "predicate", "methods"), put(["start"], "crosses", 7, "when"),
                 put([["add", "won"], ["sub", "lost"]], "update", "combine"), put("gpu", "kept", 0, "owner")]
        for k, f in enumerate(every):
            with self.subTest(k), self.assertRaises(S.Refused):
                Q.Plan(changed(f))

    def test_a_plan_with_a_pick_for_some_that_says_something_else(self):
        for build, most in ("cpu_again", 262144), ("gpu_again", 65536):
            raw = S._swipl("plan", {"program": [str(p) for p in UPDATES], "program_text": "", "predicate": NAMES[0], "pick": NAMES[1],
                                    "build": build})
            self.assertEqual(Q.Plan(raw).only, most)
            picks = next(k for k, t in enumerate(raw["kept"]) if t["table"] == "closest/2")

            def put(value, *path):
                def f(p):
                    for k in path[:-1]:
                        p = p[k]
                    p[path[-1]] = value
                return f
            some, all_ = raw["runs"]["pick"]["methods"]
            changes = [put(None, "again"), put([all_], "runs", "pick", "methods"), put([some], "runs", "pick", "methods"),
                       put([all_, some], "runs", "pick", "methods"), put([["only", "x/1", 9], all_], "runs", "pick", "methods"),
                       *(put([["only", "again/1", k], all_], "runs", "pick", "methods") for k in (0, True, 2 ** 31, "9", None)),
                       *(put("x/1", "again", k) for k in ("links", "degree_after", "other", "predicate")),
                       *(put("gone/2", "again", k) for k in raw["again"]), *(lambda p, k=k: p["again"].pop(k) for k in raw["again"]),
                       *(put("gpu" if raw["kept"][picks]["owner"] == "cpu" else "cpu", "kept", picks, "owner"),
                         put(["gpu"], "kept", picks, "copies"), put("host_keeps_the_last", "kept", picks, "fails"), lambda p: p["kept"].pop(picks)),
                       *(lambda p, r=r: p["runs"].pop(r) for r in Q.AGAIN), *(put("gpu", "runs", r, "side") for r in Q.AGAIN),
                       *(lambda p, k=k: p["crosses"].pop(k) for k in range(len(raw["crosses"])))]
            for k, f in enumerate(changes):
                p = json.loads(json.dumps(raw))
                f(p)
                with self.subTest(k, build=build), self.assertRaises(S.Refused):
                    Q.Plan(p)

    def test_a_plan_stays_as_it_was_compiled(self):
        raw = S._swipl("plan", {"program": [str(p) for p in UPDATES], "program_text": "", "predicate": NAMES[0], "pick": NAMES[1],
                                "build": "cpu"})
        p = Q.Plan(raw)
        raw["runs"]["old"]["methods"][0][1] = 1                   # the one it was made of
        self.assertEqual(p.method(64), "search")
        p.pick["degree"] = 1                                      # a copy
        self.assertEqual(p.identity, CPU.identity)
        for f in (lambda: setattr(p, "runs", {}), lambda: p.runs.update(old={}), lambda: p.runs["old"].update(side="gpu"),
                  lambda: p.runs["old"]["methods"].append(["sweep"]), lambda: p.runs["old"]["methods"][0].append(2),
                  lambda: p.update["old"].update({"from": 2}), lambda: delattr(p, "most")):
            with self.assertRaises((AttributeError, TypeError)):
                f()


class FaultsTest(unittest.TestCase):
    """The checks above see each of these."""

    def test_printed_lines_that_are_wrong(self):
        lines = {"what was passed on stays fresh": ("fresh[i] = 0", "(void)0"),
                 "a node joins the front once only": ("if (any && !had) s.next.push_back(p);", "if (any && !had && k % 2) s.next.push_back(p);"),
                 "no test for loops": ("n -= own(s, x, v, many, cols);", ""),
                 "before and after the wrong way round": ("most, -1, sums", "most, 1, sums"),
                 "slots are left behind": ("s.slot[x] = NONE;", "(void)x;")}
        rng = random.Random(1)
        graphs = []
        for k in range(40):
            n, facts = U.some_graph(rng, 14, k)
            add, remove, after = U.some_edit(rng, n, facts)
            graphs.append((n, facts, add, remove, U.walks(n, after)[0]))

        class Wrong(Q.HostOps):
            def __init__(self, a, b):
                self.fault = a, b
                super().__init__(CPU, threads=1, cache="")

            @staticmethod
            def _build(cxx, flags, code):
                a, b = fault
                text = code.decode()
                assert text.count(a) >= 1, a
                return Q.HostOps._build(cxx, flags, text.replace(a, b).encode())

        def right(ops):
            for n, facts, add, remove, want in graphs:
                live = D.Live(CPU.pick, n, facts, Q.HostEngine(ops), native=ops, plan=CPU, share=1e4)
                try:
                    live.update(add, remove)
                except AssertionError:
                    return False
                if live.counts().tolist() != want or not live.scratch.clean():
                    return False
            return True
        self.assertTrue(right(OPS))
        for what, fault in lines.items():
            with self.subTest(what):
                self.assertFalse(right(Wrong(*fault)))

    def test_under_sanitizers(self):
        cxx = shutil.which("g++") or shutil.which("clang++")
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "printed.cpp"
            source.write_text(N.SOURCE.read_text() + AGAIN_OPS.printed)
            for which in "address,undefined", "thread":
                out = Path(folder) / which
                subprocess.run([cxx, "-std=c++17", "-O1", "-g", "-Wall", "-Wextra", "-Werror", "-Wno-mismatched-new-delete", "-pthread", f"-fsanitize={which}",
                                "-fno-sanitize-recover=all", f'-DSOURCE="{source}"', str(REPO / "tests" / "ptx_search_faults.cpp"),
                                "-o", str(out)], check=True, timeout=300)
                done = subprocess.run([str(out)], capture_output=True, text=True, timeout=300)
                if which == "thread" and "unexpected memory mapping" in done.stderr:
                    self.skipTest("the thread sanitizer can't run on this kernel")
                with self.subTest(which):
                    self.assertEqual(done.returncode, 0, done.stdout[-500:] + done.stderr[-3000:])
                    self.assertRegex(done.stdout, "right, and [0-9]{4,} failures taken")


class RunTest(unittest.TestCase):
    """The watched run of gpu_check_diffs.py with --build, rehearsed without a card."""

    run_it = U.RunTest.run_it
    BUILDS = "cpu", "cpu_counts", "cpu_gpu"

    @classmethod
    def setUpClass(cls):
        U.RunTest.setUpClass.__func__(cls)

    tearDownClass = classmethod(lambda cls: U.RunTest.tearDownClass.__func__(cls))

    def test_builds(self):
        if not (self.folder / "first").exists():                  # the sweeps of #4769, which the builds are held to
            code, first = self.run_it("first")
            self.assertEqual((code, first["verdict"]), (0, "complete"), first)
        like = self.folder / "first" / "log.jsonl"
        for build in R.BUILDS:
            if build not in self.BUILDS:
                continue
            with self.subTest(build):
                code, said = self.run_it(build, "--build", build, "--threads", "2", "--like", str(like))
                self.assertEqual((code, said["verdict"], said["why"], said["build"]), (0, "complete", [], build))
                log = G.read_log(self.folder / build / "log.jsonl")
                start, launches = log[0], log[-2]
                self.assertEqual((start["plan_sha256"], start["threads"], start["search_abi"]), (plan(build).identity, 2, Q.SEARCH_ABI))
                self.assertEqual((launches["stage"], launches["hidden"], launches["sweep"]), ("launches", True, 0))
                self.assertEqual([(e["after"], e["wrong"]) for e in log if e["stage"] == "looked"], [(1, 0)])
                ways = {e["way"] for e in log if e["stage"] == "update"}      # so small a graph is swept whole instead
                self.assertEqual("search" in ways, build != "cpu_gpu", ways)
                self.assertTrue(all("answers" in e["ms"] for e in log if e["stage"] == "update"))
                self.assertIn("answers", said["times"]["1"]["parts_median_ms"])
                # the same log judged with something else in it
                a = type("A", (), {"build": build, "cpu": True, "memory_gb": 2.0})
                n = self.want["categories"]
                self.assertEqual(R.unseen(log, n, a), [])
                look = next(i for i, e in enumerate(log) if e["stage"] == "looked")
                sample = log[look]["sample"]
                for more in ({"after": 2}, {"picks": 0}, {"wrong": 99}, {"walked": {"changed": 0}}, {"walked": {"changed": 0, "any": 3}},
                             {"sample": []}, {"sample": sample[1:]}, {"sample": [[1, 2, 3], *sample[1:]]}, {"sample": [[0, 1, 1], *sample[1:]]},
                             {"seconds": float("nan")}, {"sample": None}, {"walked": None}):
                    with self.subTest(look=more):
                        self.assertEqual(R.unseen([*log[:look], {**log[look], **more}, *log[look + 1:]], n, a), ["the look before update 2 isn't one"])
                        bare = {k: v for k, v in log[look].items() if k not in more}
                        self.assertEqual(len(R.unseen([*log[:look], bare, *log[look + 1:]], n, a)), 1)
                last = len(log) - 2
                for more in ({"most_mib": None}, {"most_mib": 1908}, {"most_mib": 0}, {"kernels_compiled_seconds": 1.0}):
                    with self.subTest(end=more):
                        self.assertEqual(len(R.unseen([*log[:last], {**log[last], **more}, log[-1]], n, a)), 1)
                self.assertEqual(R.unseen([*log[:last], {**log[last], "most_mib": 1907}, log[-1]], n, a), [])
                first = next(i for i, e in enumerate(log) if e["stage"] == "update")
                for value in None, -1, float("inf"), float("nan"), "1", True:
                    ms = {**log[first]["ms"], "answers": value}
                    self.assertEqual(R.unseen([*log[:first], {**log[first], "ms": ms}, *log[first + 1:]], n, a), ["update 1 lacks a time"])
                self.assertEqual(R.unkept(log, a), [])
                one = log[first]
                self.assertEqual((one["picked"] < n, not one["everybody"], one["ms"].get("again") is not None), (build in R.SOME,) * 3)
                for more in (*({"picked": x} for x in (None, -1, n + 1, 1.0)), {"everybody": not one["everybody"]}, {"everybody": None},
                             {"launches": None}, {"launches": {}}, {"launches": {**one["launches"], "pick": 1}}):
                    self.assertEqual(len(R.unkept([*log[:first], {**one, **more}, *log[first + 1:]], a)), 1, more)
                self.assertEqual(R.other_updates(log, G.read_log(like), build), [])
                changed = [{**e, "counts_changed": -1} if e.get("number") == 3 else e for e in log]
                self.assertEqual(R.other_updates(changed, G.read_log(like), build), [3])
                for hidden in False, None:
                    launches["hidden"] = hidden
                    self.assertEqual(R.unkept(log, a), ["the cards weren't hidden from CUDA"])
        code, said = self.run_it("no", "--build", "cpu", "--prepare", "numpy")
        self.assertIsNone(said)
        other = self.folder / "other.jsonl"                       # an earlier run with another number of changed counts
        other.write_text(like.read_text().replace('"counts_changed": ', '"counts_changed": 1', 1))
        code, said = self.run_it(f"wrong_{self.BUILDS[0]}", "--build", self.BUILDS[0], "--like", str(other))
        self.assertEqual((code, said["verdict"]), (G.WRONG, "failed"))

    def test_hidden_cards(self):
        """A build without a card may import CUDA, as PyTorch does, and can't get a device. A stand-in for the driver."""
        fake = self.folder / "fake"
        (fake / "cuda" / "bindings").mkdir(parents=True)
        for p in ("cuda/__init__.py", "cuda/bindings/__init__.py"):
            (fake / p).write_text("")
        driver = """
import enum, os, sys
class CUresult(enum.IntEnum):
    CUDA_SUCCESS = 0
    CUDA_ERROR_NO_DEVICE = 100
def cuInit(flags):
    return (CUresult.CUDA_ERROR_NO_DEVICE if %s else CUresult.CUDA_SUCCESS,)
def cuGetErrorString(result):
    return 0, b"no device"
"""
        like = str(self.folder / "first" / "log.jsonl")
        if not Path(like).exists():
            self.run_it("first")
        with mock.patch.dict(os.environ, {"PYTHONPATH": os.pathsep.join([str(fake), os.environ.get("PYTHONPATH", "")])}):
            (fake / "cuda" / "bindings" / "driver.py").write_text(driver % 'os.environ.get("CUDA_VISIBLE_DEVICES") == ""')
            code, said = self.run_it("imported", "--build", "cpu", "--threads", "2", "--like", like)
            self.assertEqual((code, said["verdict"], said["cards_hidden"]), (0, "complete", "CUDA_ERROR_NO_DEVICE"), said)
            # the package did import it, and an engine for a card ends at cuInit
            tried = f"""
import json, sys
sys.path[:0] = {[str(Path(R.__file__).parent)]!r}
import gpu_check_diffs as R
assert "cuda.bindings.driver" in sys.modules
try:
    R.D.CardEngine(R.S.lower_pick(R.G.PICKS, R.G.CLOSEST))
except RuntimeError as e:
    print(e)
"""
            p = subprocess.run([sys.executable, "-c", tried], env={**os.environ, **R.HIDDEN}, capture_output=True, text=True)
            self.assertIn("no device", p.stdout, p.stderr)
            (fake / "cuda" / "bindings" / "driver.py").write_text(driver % "False")       # one that can't be hidden
            code, said = self.run_it("seen", "--build", "cpu", "--like", like)
            self.assertIn("nothing shows that the cards are hidden from CUDA: CUDA_SUCCESS", code)
            self.assertFalse((self.folder / "seen").exists())
        said = "CUDA_ERROR_NO_DEVICE", "no cuda-python", "CUDA_SUCCESS", "?", "", "ended with code 1"
        self.assertEqual([R.is_hidden(x, True) for x in said], [True, True, False, False, False, False])
        self.assertEqual([R.is_hidden(x, False) for x in said], [True, False, False, False, False, False])

    def test_launches_on_a_card(self):
        """On the printed PTX: each build launches what it declares, update by update, and another launch is noticed."""
        for p in COUNTS, CARD, CARD_AGAIN:
            ops, some, sweeps = Q.HostOps(p), p is CARD_AGAIN, p is CARD
            engine, _fake, stop = U.on_card(some=some)
            try:
                launched = R.watched_launches(engine)
                live = D.Live(p.pick, 6, [(1, 2), (2, 3), (4, 3), (5, 4)], engine, native=ops, plan=p, share=1e9)
                updates = []
                for k, (add, remove) in enumerate((([(6, 5)], [(1, 2)]), ([(1, 2)], []), ([], []))):
                    before = Counter(launched)
                    took = live.update(add, remove)
                    updates.append({"stage": "update", "number": k + 1, "picked": took["picked"], "everybody": took["everybody"],
                                    "launches": {name: launched[name] - before[name] for name in R.KERNELS}})
                a = type("A", (), {"build": p.build, "cpu": False})

                def wrong(a=a, total=(), words=2 ** 20, **change):
                    log = [{"stage": "read", "categories": 6}, {"stage": "started", "up_words": words}, {**updates[0], **change}, *updates[1:],
                           {"stage": "launches", "hidden": False, **{k: launched[k] for k in R.KERNELS}, **dict(total)}]
                    return len(R.unkept(log, a))
                self.assertEqual([u["picked"] for u in updates], [2, 3, 0] if some else [6] * 3)
                self.assertEqual((launched["sweep"] > 0, launched["pick"], launched["some"]), (sweeps, 1, 2) if some else (sweeps, 4, 0))
                self.assertEqual(wrong(), 0)
                self.assertEqual(wrong(total={"sweep": 1}), 1)
                self.assertEqual(wrong(total={"pick": 0 if some else 3}), 1)
                self.assertEqual(wrong(total={"read": 1}), 1)               # one, where two updates read; or a kernel it doesn't have
                self.assertEqual(wrong(total={"write": 1}), 1)
                self.assertEqual(wrong(words=65535), int(some))
                one = updates[0]["launches"]
                for name in R.KERNELS:
                    for more in (1, 6) if name == "write" else (1,):
                        self.assertEqual(wrong(launches={**one, name: one[name] + more}), 0 if name == "sweep" and sweeps else 1, name)
                self.assertEqual(wrong(picked=6 if some else 2, everybody=some), 2 if some else 1)
                self.assertEqual(wrong(type("A", (), {"build": "cpu", "cpu": False})), 3)
            finally:
                stop()

    def test_builds_that_pick_for_some(self):
        self.BUILDS = R.SOME
        self.test_builds()

    def test_a_look_sees_a_wrong_count(self):
        rng = random.Random(6)
        facts = [(x, rng.randint(1, x)) for x in range(2, 200) for _ in range(2)]
        links = np.array(facts, np.int64)
        said = []
        for wrong in False, True:
            ledger = R.Ledger(199, links)
            live = D.Live(CPU.pick, 199, links, Q.HostEngine(OPS), native=OPS, plan=CPU)
            before = live.counts()
            remove = [facts[5]]
            live.update(remove=remove)
            ledger.change([], remove)
            if not wrong:
                R.look(lambda stage, **more: said.append((stage, more["walked"]["any"])), 1, live, ledger, before)
                self.assertEqual(said, [("looked", R.WALKS)])
                continue
            live.spans += 1                                       # every count, by as much: the picks don't show it
            live.engine.tables["spans"] += 1
            with self.assertRaisesRegex(G.Wrong, "by a walk"):
                R.look(said.append, 1, live, ledger, before)


if __name__ == "__main__":
    unittest.main()
