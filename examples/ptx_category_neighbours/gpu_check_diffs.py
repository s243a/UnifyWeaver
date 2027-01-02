#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Check and time the updates by diffs of closest.pl's counts and picks, on a card.
See docs/proposals/PTX_SWEEP_DIFFS_DESIGN.md. From the repo root:

    G=examples/ptx_category_neighbours/gpu_check_diffs.py
    python3 $G run GRAPH.tsv --out NEW_FOLDER --commit HASH          the card, once
    python3 $G run GRAPH.tsv --out NEW_FOLDER --commit HASH --cpu    a rehearsal without one
    python3 $G run GRAPH.tsv --out NEW_FOLDER --commit HASH --build cpu          as updates.pl declares it

The links are searched and the changed part prepared in C++ (sweep_layout.py), or in
NumPy with --prepare numpy. One run has three parts, and a part starts only if the one before was right.

1. *Small graphs:* random edits, both answers compared with walks after each.
2. *The start:* the full graph's counts and picks, by the hashes that are known.
3. *The edits:* a list fixed by its seed. Categories are moved, one at a time and up
   to 1,000 together. Each update's parts are timed. One whose changed part is too
   large is a whole recount, and is logged like the others. At the end the card's
   tables are compared with the host's, the counts with a recount of the changed
   graph by the sweep as it was merged, and the picks with picks worked out from
   the facts.

The list is drawn from a ``Ledger`` of the facts that shares nothing with what is
checked. Afterwards the watcher draws it again from the graph file, and goes by it:
every update has to be there, in order, with these moves, and the facts, counts and
picks left behind have to fit. And this list ran on a card once, with NumPy: a run on
one has to do each update the same way, with the same rows, work and number of
changed counts as in that run's log, and end with the same counts, picks and facts.
A rehearsal is held to another's log with --like.

With --build the searches are the program's, and its declaration says what runs where
(docs/proposals/PTX_CLOSURE_SEARCH_DESIGN.md): `cpu` runs with every card hidden from
CUDA, and `cpu_counts` starts no sweep on the card. `cpu_again` and `gpu_again` are the same two with a pick
only for those whom an update can give another one. The list is the same, and so is the known log. But a search has no
rows and another measure of work, so each update is held to its moves, its affected
categories and its number of changed counts, and the end to all three hashes, in place
of a recount. Every update's picks are read back, on a clock of their own. And a few times on
the way all picks are worked out from the ledger, and some counts by walks over it,
of categories whose count has changed and of any others. Which ones is drawn by the counts that
are being checked, so the walks are a look and no proof; the hashes at the end are.

It runs in a process of its own under the limits and guards of gpu_check_sweep.py:
it doesn't start if the folder exists, the code isn't the named commit, or the
machine or the card is busy, and it is stopped over --minutes or --memory-gb. The
verdict is ``failed`` for a wrong answer, ``incomplete`` for any other early end,
else ``complete``. No retry. Nothing is installed, and the graph is only read.
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import json
import math
import os
import random
import statistics
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

import numpy as np

import gpu_check_sweep as G
from wam_circuit_py import ptx_search as Q
from wam_circuit_py import ptx_sweep_diffs as D

S = G.S
SEED = 20270101
SMALL = 60                                            # graphs, with EDITS updates each
EDITS = 5
# (categories moved together, how often, only those with at most so many below them)
PLAN = [(1, 200, None), (10, 10, None), (100, 5, None), (1000, 3, 512)]
BUILDS = ("cpu", "cpu_counts", "cpu_gpu", "cpu_again", "gpu_again")
CARDLESS, SOME = ("cpu", "cpu_again"), ("cpu_again", "gpu_again")        # those without a card; those that leave picks as they are
KERNELS = ("sweep", "pick", "write", "some", "read")
UPDATES = [*G.PICKS, G.HERE / "updates.pl"]
LOOKS = (1, 50, 100, 150, 200, 205, 210, 214, 216)    # before these updates, counted from 0, a build is looked at
WALKS, FAR = 20, 20000                                # of each kind, and the largest count that is walked
LINES = 9914840                                       # of the full graph's file, its first one left out
LIKE = Path(__file__).with_name("results") / "gpu_sweep_diffs.jsonl"       # that run, of 1 January 2027
LIKE_SHA256 = "a85fde8af29064bbd63a5112e6a5a081ea7f416015289291d8b178f3fe7ec42c"
PICKS_SHA256 = "210d1ff6aded5840931af0f1aa40457c860ad56094f3ba91ea524ac38ea0c3e2"      # of the run of 1 January 2027


def digest(answers: np.ndarray) -> str:
    return hashlib.sha256(np.asarray(answers).astype("<u4").tobytes()).hexdigest()


def kernels(pick: Dict[str, Any], build: Optional[str] = None) -> str:
    text = "".join((S.emit_sweep_ptx(pick["sweep"]), S.emit_pick_ptx(pick, live=True), D.emit_write_ptx(),
                    *([S.emit_pick_ptx(pick, live=True, some=True, kernel_name=D.SOME_NAME), D.emit_read_ptx()] if build in SOME else [])))
    return hashlib.sha256(text.encode()).hexdigest()


class Ledger:
    """The facts as they should be: each child's parents in order, in lists."""

    def __init__(self, n: int, links: np.ndarray) -> None:
        order = np.argsort(links[:, 0], kind="stable")
        self.n, self.parents = n, links[order, 1]
        self.start = np.searchsorted(links[order, 0], np.arange(1, n + 2))
        self.changed: Dict[int, List[int]] = {}

    def of(self, child: int) -> List[int]:
        if child in self.changed:
            return self.changed[child]
        return self.parents[self.start[child - 1]:self.start[child]].tolist()

    def draw(self, rng: np.random.Generator, links: np.ndarray, pool: np.ndarray, many: int) -> Tuple[List, List]:
        """(add, remove): up to ``many`` facts out of ``pool``, as they were at the start,
        and for each its child under the parent of another. Those gone by now are left out."""
        add, remove, taken = [], [], set()
        for a, b in zip(rng.integers(0, len(pool), many).tolist(), rng.integers(0, len(links), many).tolist()):
            fact, parent = tuple(pool[a].tolist()), int(links[b, 1])
            if fact not in taken and parent != fact[0] and fact[1] in self.of(fact[0]):
                taken.add(fact)
                remove.append(fact)
                add.append((fact[0], parent))
        return add, remove

    def change(self, add: List, remove: List) -> None:
        for child, parent in remove:
            self.changed.setdefault(child, self.of(child)).remove(parent)
        for child, parent in add:
            self.changed.setdefault(child, self.of(child)).append(parent)

    def facts(self) -> np.ndarray:
        """By child, and in order for each."""
        size = np.diff(self.start)
        for child, parents in self.changed.items():
            size[child - 1] = len(parents)
        child = np.repeat(np.arange(1, self.n + 1), size)
        old = np.ones(self.n + 1, bool)
        old[list(self.changed)] = False
        parents = np.empty(len(child), np.int64)
        was = np.repeat(np.arange(1, self.n + 1), np.diff(self.start))
        parents[old[child]] = self.parents[old[was]]
        first = np.cumsum(size) - size
        for c, row in self.changed.items():
            parents[first[c - 1]:first[c - 1] + len(row)] = row
        return np.stack([child, parents], 1)


def edits(plan: List, ledger: Ledger, links: np.ndarray, below: np.ndarray) -> Iterator[Tuple[int, List, List, str]]:
    """(how many at once, add, remove, their hash) for each update of the plan. The ledger
    has an update when the next is asked for."""
    rng = np.random.default_rng(SEED)
    for many, times, most in plan:
        pool = links if most is None else links[below[links[:, 0] - 1] <= most]
        for _ in range(times):
            add, remove = ledger.draw(rng, links, pool, many)
            yield many, add, remove, hashlib.sha256(json.dumps([add, remove]).encode()).hexdigest()
            ledger.change(add, remove)


@functools.lru_cache(maxsize=None)                     # a plan doesn't change, and asking Prolog takes a while
def plan_of(build: Optional[str]) -> Optional[Q.Plan]:
    return Q.plan(UPDATES, "span_after/2", G.CLOSEST, build) if build else None


def look(log: G.Log, after: int, live: D.Live, ledger: Ledger, before: np.ndarray) -> np.ndarray:
    """All picks by the ledger's facts and these counts, and some counts by walks over the facts. The counts."""
    t = time.perf_counter()
    facts, counts, rng = ledger.facts(), live.counts(), np.random.default_rng([SEED, after])
    G.same(f"the picks after {after} updates", live.picks(), G.picked(live.n, facts, counts))
    order = np.argsort(facts[:, 1], kind="stable")
    child, start = facts[order, 0], np.searchsorted(facts[order, 1], np.arange(1, live.n + 2))

    def reached(x: int, links: Any) -> set:
        seen, todo = set(), [x]
        while todo:
            for y in links(todo.pop()):
                if y not in seen:
                    seen.add(y)
                    todo.append(y)
        return seen
    near, walked, sample = counts <= FAR, {}, []
    for kind, pool in (("changed", np.flatnonzero(near & (counts != before))), ("any", np.flatnonzero(near))):
        some = rng.choice(pool, min(WALKS, len(pool)), replace=False).tolist() if len(pool) else []
        for x in some:
            below = reached(x + 1, lambda p: child[start[p - 1]:start[p]].tolist())
            own = reached(x + 1, ledger.of) & below if x + 1 in below else set()
            sample.append([x + 1, int(counts[x]), len(below) - len(own)])
            if len(below) - len(own) != counts[x]:
                raise G.Wrong(f"the count of {x + 1} after {after} updates: {counts[x]}, by a walk {len(below) - len(own)}")
        walked[kind] = len(some)
    log("looked", after=after, picks=live.n, walked=walked, sample=sample, wrong=0, seconds=round(time.perf_counter() - t, 2))
    return counts


def watched_launches(engine: Any) -> Counter:
    """What a card's engine launches from here on, by kernel. Nothing, for an engine without one."""
    launched: Counter = Counter()
    if isinstance(engine, D.CardEngine):
        plain, names = engine._launch, [(engine.fn, "sweep"), (engine.pick_fn, "pick"), (engine.write_fn, "write"),
                                        *([(engine.some_fn, "some"), (engine.read_fn, "read")] if engine.some else [])]

        def counted(fn: Any, *rest: Any) -> float:
            launched[next(name for f, name in names if f is fn)] += 1
            return plain(fn, *rest)
        engine._launch = counted
    return launched


def small(log: G.Log, pick: Dict[str, Any], engine: Any, native: Any = None, plan: Any = None) -> None:
    rng, ways = random.Random(SEED), Counter()
    for g in range(SMALL):
        n = rng.randint(2, 300)
        facts = [(rng.randint(1, n), rng.randint(1, n)) for _ in range(rng.randint(0, 2 * n))]
        if g % 2:
            facts = [(max(f), min(f)) for f in facts]
        # tables with little room, and every third graph swept whole each time
        live = D.Live(pick, n, facts, engine, share=0 if g % 3 == 2 else 1e9, slots=2, spare=9, native=native, plan=plan)
        for _ in range(EDITS):
            remove = rng.sample(facts, min(len(facts), rng.randint(0, 4)))
            add = [(rng.randint(1, n), rng.randint(1, n)) for _ in range(rng.randint(0, 4))] + remove[:1]
            for f in remove:
                facts.remove(f)
            facts += add
            stats = G.outside(live.update, add=add, remove=remove)
            ways[stats["way"]] += 1
            ways["tables made anew"] += stats["anew"]
            counts = G.reached(n, facts)
            G.same(f"graph {g}, counts", live.counts(), counts)
            G.same(f"graph {g}, picks", live.picks(), G.picked(n, facts, counts))
            G.outside(live.check)
    log("small", graphs=SMALL, updates=SMALL * EDITS, wrong=0, ways=dict(ways))


def whole(pick: Dict[str, Any], n: int, links: np.ndarray, card: bool) -> np.ndarray:
    """The counts by the sweep as it ran before, on NumPy's layout and an op of its own."""
    lay = G.layout(pick["sweep"], n, links)
    if not card:
        return lay.answers(S.simulate(pick["sweep"], lay, 64), "excluded")
    op = S.SweepOp(pick["sweep"], lay, spare=G.CARD_SPARE)
    try:
        return lay.answers(G.outside(op.run), "excluded")
    finally:
        op.close()


def full(log: G.Log, pick: Dict[str, Any], engine: Any, a: argparse.Namespace, want: Dict[str, Any], native: Any = None,
         plan: Any = None, launched: Optional[Counter] = None) -> None:
    t = time.perf_counter()
    n, links, found = G.read_links(Path(a.graph))
    log("read", seconds=round(time.perf_counter() - t, 2), categories=n, lines=len(links), sha256=found)
    if found != want["sha256"]:
        raise ValueError("this isn't the graph that was asked for")
    t = time.perf_counter()
    known = words_of(Path(a.counts)) if a.counts else None
    live = D.Live(pick, n, links, engine, counts=known, native=native, plan=plan)
    log("started", seconds=round(time.perf_counter() - t, 2), counts_sha256=digest(live.counts()),
        picks_sha256=digest(live.picks()), up_words=live.up.end, down_words=live.down.end,
        most_parents=int(live.up.used.max()), most_children=int(live.down.used.max()))
    below, out = live.counts(), Path(a.out)
    below.astype("<u4").tofile(out / "start.u32")
    if digest(below) != want["counts_sha256"] or digest(live.picks()) != want["picks_sha256"]:
        raise G.Wrong("the counts or picks at the start aren't the ones that are known")
    ledger, seen = Ledger(n, links), below
    for k, (many, add, remove, drawn) in enumerate(edits(want["plan"], ledger, links, below)):
        if plan and k in LOOKS:                       # the ledger has the updates before this one by now
            seen = look(log, k, live, ledger, seen)
        before = Counter(launched)
        stats = G.outside(live.update, add=add, remove=remove)
        if plan:
            stats["launches"] = {name: launched[name] - before[name] for name in KERNELS}
            t = time.perf_counter()
            G.outside(live.picks)
            stats["seconds"]["answers"] = time.perf_counter() - t
        ms = {k: round(1000 * v, 3) for k, v in stats.pop("seconds").items()}
        log("update", many=many, moved=len(add), edit_sha256=drawn, **stats, ms=ms, pick_launch_ms=round(engine.pick_ms, 3))
    G.outside(live.check)
    facts, counts, picks, number = live.facts(), live.counts(), live.picks(), live.number
    live.release()                                    # room on the card for the recount
    for name, table in (("counts", counts), ("picks", picks), ("facts", facts)):
        table.astype("<u4").tofile(out / f"{name}.u32")
    t = time.perf_counter()
    # a rehearsal leaves it to the C++ program, and a build to the hashes of the known run
    again = whole(pick, n, facts, not a.cpu) if not (a.counts or plan) else None
    if again is not None:
        G.same("the counts at the end", counts, again)
    G.same("the picks at the end", picks, G.picked(n, facts, counts))
    log("end", seconds=round(time.perf_counter() - t, 2), updates=number, facts=len(facts),
        counts_changed=int((counts != below).sum()), counts_sha256=digest(counts), picks_sha256=digest(picks),
        facts_sha256=digest(facts), recount_sha256=None if again is None else digest(again))


def cardless(a: argparse.Namespace) -> bool:
    return a.cpu or a.build in CARDLESS


def built_with(a: argparse.Namespace, plan: Q.Plan) -> Dict[str, Any]:
    return {"build": a.build, "plan_sha256": plan.identity, "threads": a.threads, "memory_bytes": Q.MEMORY, "search_abi": Q.SEARCH_ABI}


HIDDEN = {"CUDA_VISIBLE_DEVICES": ""}                  # with this cuInit finds no device, so nobody gets a context
PROBE = """
try:
    from cuda.bindings import driver as cu
except ImportError:
    print("no cuda-python")
else:
    print(getattr(cu.cuInit(0)[0], "name", "?"))
"""


def hiding() -> str:
    """What cuInit says with every card hidden, asked in a process of its own, before the timed one."""
    p = subprocess.run([sys.executable, "-c", PROBE], env={**os.environ, **HIDDEN}, capture_output=True, text=True, timeout=60)
    return p.stdout.strip() if p.returncode == 0 else f"ended with code {p.returncode}"


def is_hidden(said: str, rehearsal: bool) -> bool:
    """Whether the driver itself finds no device. Without its bindings nothing was asked, which does for a rehearsal only."""
    return said == "CUDA_ERROR_NO_DEVICE" or rehearsal and said == "no cuda-python"


def child(a: argparse.Namespace) -> int:
    log = G.Log(Path(a.out) / "log.jsonl")
    try:
        pick, want = S.lower_pick(G.PICKS, G.CLOSEST), json.loads(a.want)
        plan = plan_of(a.build)
        log("start", kernels_sha256=kernels(pick, a.build), prepare=a.prepare, numpy=np.__version__,
            python=sys.version.split()[0], **(built_with(a, plan) if plan else {}))
        make = (lambda cache: Q.HostOps(plan, threads=a.threads, cache=cache)) if plan else G.N.Native
        native = G.library(log, Path(a.out), make) if a.prepare == "native" else None
        if not cardless(a):
            G.the_card(log, a.card)
        engine = (Q.HostEngine(native) if a.build in CARDLESS else D.NumpyEngine(pick) if a.cpu else
                  D.CardEngine(pick, spare=G.CARD_SPARE, some=a.build in SOME))
        launched = watched_launches(engine)
        try:
            small(log, pick, engine, native, plan)
            full(log, pick, engine, a, want, native, plan, launched)
            if plan:
                log("launches", **{k: launched[k] for k in KERNELS},
                    hidden=os.environ.get("CUDA_VISIBLE_DEVICES") == "", most_mib=G.peak_mb(),
                    kernels_compiled_seconds=None if cardless(a) else engine.seconds["compile"])
        finally:
            engine.close()
        log("done")
        return 0
    except G.Wrong as e:
        log("wrong", what=str(e)[:3000])
        return G.WRONG
    except Exception as e:                            # the driver, memory, a file: says nothing about answers
        cause = f" ({type(e.__cause__).__name__}: {e.__cause__})" if e.__cause__ else ""
        if isinstance(e.__cause__, AssertionError):   # something outside a buffer was written
            log("wrong", what=f"{e}{cause}"[:3000])
            return G.WRONG
        log("stopped", why=f"{type(e).__name__}: {e}{cause}"[:3000])
        return G.STOPPED


def words_of(path: Path) -> np.ndarray:
    """A file of 32-bit words. ``np.fromfile`` would pass over bytes left at the end."""
    data = path.read_bytes()
    if len(data) % 4:
        raise ValueError(f"{path.name} has {len(data)} bytes, which aren't whole words")
    return np.frombuffer(data, "<u4")


def other_updates(log: List[Dict[str, Any]], like: List[Dict[str, Any]], build: Optional[str]) -> List[Any]:
    """The steps that aren't as in an earlier run. A build is held to what its searches and a sweep have alike:
    not the way, the rows or the work, nor the affected categories where one of the two didn't count them all."""
    out = []
    for e, f in zip(steps(log), steps(like)):
        if build and e["stage"] in ("small", "update"):
            keep = ("stage", "graphs", "updates", "wrong", "number", "many", "moved", "edit_sha256", "counts_changed", "anew",
                    *(["columns"] if "whole" not in (e.get("way"), f.get("way")) else []))
            e, f = ({k: x.get(k) for k in keep} for x in (e, f))
        if e != f:
            out.append(e.get("number", e["stage"]))
    return out


def unseen(log: List[Dict[str, Any]], n: int, a: argparse.Namespace) -> List[str]:
    """What the looks of a build, its clocks and its memory should say and don't. The log has every stage in its place."""
    def whole(x: Any, least: int, most: int) -> bool:
        return type(x) is int and least <= x <= most

    def clock(x: Any) -> bool:
        return type(x) in (int, float) and math.isfinite(x) and x >= 0
    short, updates = [], [e for e in log if e["stage"] == "update"]
    looks, due = [e for e in log if e["stage"] == "looked"], [k for k in LOOKS if k < len(updates)]
    for e, k in zip(looks, due):
        walked, sample = e.get("walked"), e.get("sample")
        if not (e.get("after") == k and e.get("picks") == n and e.get("wrong") == 0 and clock(e.get("seconds"))
                and isinstance(walked, dict) and set(walked) == {"changed", "any"} and whole(walked["changed"], 0, WALKS)
                and walked["any"] == min(WALKS, n) and isinstance(sample, list) and len(sample) == walked["changed"] + walked["any"]
                and all(isinstance(s, list) and len(s) == 3 and whole(s[0], 1, n) and whole(s[1], 0, FAR) and s[1] == s[2] for s in sample)):
            short.append(f"the look before update {k + 1} isn't one")
    parts = ("stage", "write", "pick", "answers", "all")
    short += [f"update {e.get('number')} lacks a time" for e in updates if not all(clock(e.get("ms", {}).get(k)) for k in parts)][:3]
    first = {e["stage"]: e for e in reversed(log)}
    compiled = first["launches"].get("kernels_compiled_seconds")
    if not (clock(first["started"].get("seconds")) and clock(first["library"].get("seconds"))
            and (compiled is None if cardless(a) else clock(compiled))):
        short.append("the start, the library or the kernels lack a time")
    most = first["launches"].get("most_mib")              # the process's own high water, where the watcher only looks now and then
    if not whole(most, 1, 2 ** 30) or most * 2 ** 20 > a.memory_gb * G.GB:
        short.append(f"{most} MiB of memory at most, for a limit of {a.memory_gb:g} GB")
    return short


def unkept(log: List[Dict[str, Any]], a: argparse.Namespace) -> List[str]:
    """What a build did that its declaration doesn't have, going by its launches."""
    got, updates = next(e for e in log if e["stage"] == "launches"), [e for e in log if e["stage"] == "update"]
    n, bad = next(e for e in log if e["stage"] == "read")["categories"], []
    if cardless(a) and got.get("hidden") is not True:     # modules don't count: PyTorch alone imports some of CUDA's
        bad.append("the cards weren't hidden from CUDA")
    if got["sweep"] and a.build != "cpu_gpu" or cardless(a) and any(got[k] for k in KERNELS) or \
            a.build not in SOME and (got["some"] or got["read"]):
        bad.append(f"kernels that this build doesn't have: {got}")
    if not cardless(a) and not (got["pick"] > sum(e.get("everybody") is True for e in updates) and got["write"]):
        bad.append(f"fewer launches than updates: {got}")
    # the small graphs, the start and each rebuild come on top of what the updates say
    short = [k for k in KERNELS if got[k] < sum(e["launches"][k] for e in updates if as_declared(e, n, a))]
    if short:
        bad.append(f"the updates launched more than the whole run: {short}")
    # `pick_some` takes as many at once as its buffer has words, which is ITEMS for a table of at least that size
    room = min(D.CardEngine.ITEMS, max(1024, next(e for e in log if e["stage"] == "started")["up_words"]))
    if a.build in SOME and not cardless(a) and plan_of(a.build).only > room:
        bad.append(f"a pick for some in lists of {room}, which this count of launches doesn't know")
    other = [e["number"] for e in updates if not as_declared(e, n, a)]
    return bad + ([f"a pick that isn't by the declared method: updates {other[:5]}, {len(other)} in all"] if other else [])


def as_declared(e: Dict[str, Any], n: int, a: argparse.Namespace) -> bool:
    """Whether an update picked for everybody or for some as its build may, by just the launches which that takes."""
    limit, all_, picked, said = plan_of(a.build).only, e.get("everybody"), e.get("picked"), e.get("launches")
    if not (type(all_) is bool and type(picked) is int and 0 <= picked <= n and isinstance(said, dict) and set(said) == set(KERNELS)
            and all(type(k) is int and k >= 0 for k in said.values())):
        return False
    if all_ and picked != n or not all_ and (limit is None or picked > limit):
        return False
    if cardless(a):
        return not any(said.values())
    some = int(not all_ and picked > 0)                   # all of them at once: `unkept` sees to the room for it
    return ((said["pick"], said["some"], said["read"]) == (int(all_), some, some) and some <= said["write"] <= 5 + some
            and (a.build == "cpu_gpu" or not said["sweep"]))


def steps(log: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """What a log says of the small part, each update and the end, but for times and how it was counted again."""
    return [{k: v for k, v in e.items() if k not in ("ms", "pick_launch_ms", "seconds", "recount_sha256", "picked", "everybody", "launches")}
            for e in log if e["stage"] in ("small", "update", "end")]


def unlike(like: Path, want: Dict[str, Any]) -> List[str]:
    """Why this can't be the log of an earlier run of the same list."""
    try:
        log = G.read_log(like)
        if [e["sha256"] for e in log if e["stage"] == "read"] == [want["sha256"]] and [
                e["stage"] for e in steps(log)] == ["small", *["update"] * sum(t for _m, t, _ in want["plan"]), "end"]:
            return []
    except (OSError, ValueError, KeyError) as e:
        return [f"{like}: {type(e).__name__}: {e}"]
    return [f"{like} isn't the log of a whole run of this list"]


def files(out: Path, log: List[Dict[str, Any]], want: Dict[str, Any], graph: Path, recounted: bool,
          build: Optional[str] = None) -> List[str]:
    """What is wrong with what a run says and leaves, going by the graph file and the plan alone.
    The log has every stage in its place by now."""
    bad = []
    first = {e["stage"]: e for e in reversed(log)}
    started, end, said = first["started"], first["end"], [e for e in log if e["stage"] == "update"]

    def hold(what: str, got: Any, due: Any) -> None:
        if got != due:
            bad.append(f"{what}: {got}, not {due}")
    hold("the kernels", first["start"]["kernels_sha256"], kernels(S.lower_pick(G.PICKS, G.CLOSEST), build))
    tried = first["small"]
    hold("the small part", (tried["graphs"], tried["updates"], tried["wrong"],
                            sum(tried["ways"].get(w, 0) for w in ("part", "search", "whole", "none"))), (SMALL, SMALL * EDITS, 0, SMALL * EDITS))
    hold("the graph read", (first["read"]["categories"], first["read"]["lines"]), (want["categories"], want["lines"]))
    hold("the start", (started["counts_sha256"], started["picks_sha256"]), (want["counts_sha256"], want["picks_sha256"]))
    hold("the numbers of the updates", [e["number"] for e in said], list(range(1, len(said) + 1)))
    hold("the updates at the end", end["updates"], len(said))
    # a rehearsal that was given the counts doesn't count again, and must not say so
    hold("the recount", end["recount_sha256"], end["counts_sha256"] if recounted else None)
    if bad:
        return bad
    n, links, _ = G.read_links(graph)
    tables = {}
    for name, words in (("start", n), ("counts", n), ("picks", n), ("facts", 2 * want["lines"])):
        path = out / f"{name}.u32"
        data = path.read_bytes() if path.exists() else b""
        hold(f"the bytes of {name}.u32", len(data), 4 * words)
        hold(f"{name}.u32", hashlib.sha256(data).hexdigest(), want["counts_sha256"] if name == "start" else end[f"{name}_sha256"])
        tables[name] = np.frombuffer(data[:len(data) // 4 * 4], "<u4")
    if bad:
        return bad
    ledger = Ledger(n, links)
    due = [(many, len(add), drawn) for many, add, _remove, drawn in edits(want["plan"], ledger, links, tables["start"])]
    got = [(e["many"], e["moved"], e["edit_sha256"]) for e in said]
    if got != due:
        bad.append(f"{sum(x != y for x, y in zip(got, due))} updates aren't the ones that were due")
    hold("the facts at the end", digest(tables["facts"]), digest(ledger.facts()))
    hold("the picks by these facts and counts", digest(tables["picks"]), digest(G.picked(n, ledger.facts(), tables["counts"])))
    return bad


def judge(a: argparse.Namespace, log: List[Dict[str, Any]], want: Dict[str, Any], code: int,
          why: Optional[str]) -> Tuple[str, List[str]]:
    """The verdict and what is behind it. A clean exit alone is not enough."""
    stages = [e["stage"] for e in log]
    wrong = [e["what"] for e in log if e["stage"] == "wrong"]
    short = [e["why"] for e in log if e["stage"] == "stopped"] + ([why] if why else [])
    plan = plan_of(a.build)
    short += G.unprepared(a, log, hashlib.sha256(G.N.SOURCE.read_bytes() + Q.cpp(plan).encode()).hexdigest() if plan else None)
    if plan and not any(e["stage"] == "start" and {k: e.get(k) for k in built_with(a, plan)} == built_with(a, plan) for e in log):
        short.append("the log is of another build")
    due = ["start", *["library"] * (2 if a.prepare == "native" else 0), *([] if cardless(a) else ["card"]), "small", "read", "started",
           *(stage for k in range(sum(t for _m, t, _ in want["plan"])) for stage in (["looked"] if plan and k in LOOKS else []) + ["update"]),
           "end", *(["launches"] if plan else []), "done"]
    if G.sha256(Path(a.graph)) != want["sha256"]:
        short.append("the graph file changed during the run")
    if a.like and (not Path(a.like).is_file() or G.sha256(Path(a.like)) != a.like_sha256):
        short.append("the log to go by changed during the run")
    if G.git("rev-parse", "HEAD") != a.commit or G.git("status", "--porcelain", "--", *G.CODE):
        short.append("the code changed during the run")
    if stages != due:
        short.append(f"the log doesn't go as it should: {dict(Counter(stages))}")
    elif plan:
        short += unseen(log, want["categories"], a)
    if not (code or short or wrong):
        try:
            wrong = files(Path(a.out), log, want, Path(a.graph), not (a.counts or plan), a.build) + (unkept(log, a) if plan else [])
            if a.like:                                # as many lines as here: `unlike` and the stages say so
                other = other_updates(log, G.read_log(Path(a.like)), a.build)
                wrong += [f"not as in the run to go by: {other[:5]}, {len(other)} in all"] if other else []
        except (KeyError, TypeError, ValueError) as e:
            short.append(f"a line of the log lacks something: {type(e).__name__}: {e}")
    if wrong:
        return "failed", wrong + short
    if code or short:
        return "incomplete", short or [f"ended with code {code}, cause not known"]
    return "complete", []


def times(log: List[Dict[str, Any]]) -> Dict[str, Any]:
    """For each size of update: how many went which way, and the milliseconds."""
    out = {}
    for many in sorted({e["many"] for e in log if e["stage"] == "update"}):
        here = [e for e in log if e["stage"] == "update" and e["many"] == many]
        ms = sorted(e["ms"]["all"] for e in here)
        out[str(many)] = {"updates": len(here), "moved": sum(e["moved"] for e in here), "ways": dict(Counter(e["way"] for e in here)), "median_picked": statistics.median(e.get("picked", 0) for e in here), "median_ms": round(statistics.median(ms), 1),
                          "90%_ms": ms[math.ceil(.9 * len(ms)) - 1], "most_ms": ms[-1],
                          "parts_median_ms": {k: round(statistics.median(e["ms"][k] for e in here), 2)
                                              for k in ("stage", "again", "write", "pick", "answers") if all(k in e["ms"] for e in here)}}
    return out


def watch(a: argparse.Namespace) -> int:
    want = {**G.FULL, "lines": LINES, "picks_sha256": PICKS_SHA256, "plan": PLAN}
    if (a.want or a.counts or a.like) and not a.cpu:
        raise SystemExit("not started: --want, --counts and --like are for --cpu")
    want.update(json.loads(a.want) if a.want else {})
    if not all(math.isfinite(x) and x > 0 for x in (a.memory_gb, a.minutes, a.max_load, a.card_free_mib)):
        raise SystemExit("not started: a limit is not a number over 0")
    if a.build and a.prepare != "native":
        raise SystemExit("not started: a build has its own library")
    bad, before = G.problems(argparse.Namespace(**{**vars(a), "cpu": cardless(a)}), want)
    a.like = a.like or (None if a.cpu else str(LIKE))
    a.like_sha256 = G.sha256(Path(a.like)) if a.like and Path(a.like).is_file() else None
    bad += unlike(Path(a.like), want) if a.like else []
    if not a.cpu and a.like_sha256 != LIKE_SHA256:
        bad.append(f"{a.like} isn't the log of the run that is known")
    graph = Path(a.graph)
    if not graph.is_file() or graph.stat().st_size != want["bytes"]:
        bad.append(f"{graph} isn't a file of {want['bytes']} bytes")
    elif not bad and G.sha256(graph) != want["sha256"]:
        bad.append(f"{graph} is another file")
    hides = hiding() if a.build and cardless(a) else None
    if hides is not None and not is_hidden(hides, a.cpu):
        bad.append(f"nothing shows that the cards are hidden from CUDA: {hides}")
    if bad:
        raise SystemExit("not started: " + "; ".join(bad))
    out = Path(a.out)
    out.mkdir(parents=True)
    receipt = {"verdict": "incomplete", "why": ["not ended"], "do": "diffs", "cpu": a.cpu, "build": a.build, "prepare": a.prepare, **before,
               "like_sha256": a.like_sha256, "cards_hidden": hides,
               "limits": {"minutes": a.minutes, "memory_gb": a.memory_gb, "card_spare_bytes": G.CARD_SPARE}}

    def save() -> None:
        (out / "part").write_text(json.dumps(receipt, indent=1) + "\n", encoding="utf-8")
        os.replace(out / "part", out / "receipt.json")
    save()                                            # before anything touches the card
    command = [sys.executable, str(Path(__file__).resolve()), "run", a.graph, "--child", "--out", str(out),
               "--commit", a.commit, "--want", json.dumps(want), "--prepare", a.prepare]
    command += (["--cpu"] if a.cpu else []) + ([] if cardless(a) else ["--card", before["card"]["name"]])
    command += ["--build", a.build, "--threads", str(a.threads)] if a.build else []
    command += ["--counts", a.counts] if a.counts else []
    begun = time.monotonic()
    code, why, most = G.watched(command, out / "errors.txt", a.memory_gb, a.minutes * 60, **(HIDDEN if hides else {}))
    log = G.read_log(out / "log.jsonl")
    receipt["verdict"], receipt["why"] = judge(a, log, want, code, why)
    receipt["recount"] = ("none: the counts at the end have the hash of the run to go by" if a.build and a.like else "none: counts.u32 is still to be held against the C++ program's" if a.counts else
                          "by the sweep as it was merged")
    receipt.update(exit=code, seconds=round(time.monotonic() - begun, 1), most_memory_gb=round(most, 2), times=times(log),
                   kernels_sha256=next((e["kernels_sha256"] for e in log if e["stage"] == "start"), None),
                   library=next((G.identity(e) for e in log if e["stage"] == "library"), None),
                   sha256={p.name: G.sha256(p) for p in sorted(out.iterdir()) if p.is_file() and p.name not in ("receipt.json", "part")})
    save()
    print(json.dumps(receipt, indent=1))
    return {"complete": 0, "failed": G.WRONG}.get(receipt["verdict"], G.STOPPED)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p = ap.add_subparsers(dest="do", required=True).add_parser("run")
    p.add_argument("graph")
    p.add_argument("--out", required=True, help="a new folder")
    p.add_argument("--commit", required=True, help="the code that was reviewed")
    p.add_argument("--minutes", type=float, default=10.0)
    p.add_argument("--memory-gb", type=float, default=6.0)
    p.add_argument("--max-load", type=float, default=1.0)
    p.add_argument("--card-free-mib", type=int, default=2500)
    p.add_argument("--cpu", action="store_true", help="a rehearsal, the simulator in the card's place")
    p.add_argument("--build", choices=BUILDS, help="the searches of updates.pl, and each part where this build has it")
    p.add_argument("--threads", type=int, default=8, help="for --build: of the processor's sweep and pick")
    p.add_argument("--counts", help="for --cpu: the counts at the start, which take the simulator minutes")
    p.add_argument("--like", help="for --cpu: the log of a run that did this list, whose updates have to be the same")
    for hidden in ("--want", "--card"):
        p.add_argument(hidden, help=argparse.SUPPRESS)
    p.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--prepare", choices=("native", "numpy"), default="native", help="what the host works out, in C++ or in NumPy")
    a = ap.parse_args(argv)
    return child(a) if a.child else watch(a)


if __name__ == "__main__":
    sys.exit(main())
