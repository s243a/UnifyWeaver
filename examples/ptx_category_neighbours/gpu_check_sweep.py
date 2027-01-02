#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Check and time span.pl's sweep, and closest.pl's pick by its counts, on NumPy
or on a card. See docs/proposals/PTX_CLOSURE_SWEEP_DESIGN.md. From the repo root:

    G=examples/ptx_category_neighbours/gpu_check_sweep.py
    python3 $G cpu                                                 no GPU, in this process
    python3 $G small --out NEW_1 --commit HASH                     the card: small graphs, both slices
    python3 $G full GRAPH.tsv --after NEW_1 --out NEW_2 --commit HASH    .. the full graph, once

Every count is compared: with walks on small graphs, with descendants.py on the
slices, and on the full graph with the hash of the counts that #4734's program
gave on a processor. Every pick is compared with one worked out here from the
facts and the counts that were right. ``full`` starts only if ``small`` was
complete, at the same commit and with the same kernels.

``small`` and ``full`` run in a process of their own, which is stopped for good
with all that it started after --minutes, or over --memory-gb, which is looked at
ten times a second and isn't a hard bound. They don't start if the folder exists,
the code isn't the named commit, memory is short, the processor or the card is
busy, or there is more than one card. receipt.json is there before the card is
touched, log.jsonl grows with every case. The verdict is ``failed`` for a wrong
answer or a write outside a buffer, ``incomplete`` for any other end (a limit, a
signal, the driver, too little memory), else ``complete``. No retry. Nothing is
installed; the graph is only read. ``--cpu`` rehearses it with the simulator.

The graph is prepared in C++ (sweep_layout.py), or in NumPy with --prepare numpy.
Without a C++ compiler the run is ``incomplete``: it never turns to NumPy by
itself. It builds the library in a folder of the run's own, and ``full`` has to get
the one that ``small`` had: source, compiler, flags and the built file. ``small``
compares every array of both ways; ``full`` proves what it used from the links, once
the time is taken. Nobody else may be able to write where --out is.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import resource
import shutil
import signal
import statistics
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path[:0] = [str(HERE), str(REPO / "src" / "unifyweaver" / "targets")]

import categories as C  # noqa: E402
import descendants as D  # noqa: E402
from wam_circuit_py import ptx_sweep as S  # noqa: E402
from wam_circuit_py import sweep_layout as N  # noqa: E402

PROGRAM = [HERE / "span.pl"]
PICKS = [*PROGRAM, HERE / "closest.pl"]
CLOSEST = "closest/2"
LEAST, MOST = 2, 32                                  # closest.pl's numbers of children
# The other counts of the same closure: with a node's own loop, and from below.
OTHERS = """:- dynamic(broader/2). :- table below/2.
below(P, D) :- broader(D, P).
below(P, D) :- broader(C, P), below(C, D).
:- mode(reach(+, -)). :- mode(above(+, -)). :- mode(around(+, -)).
reach(P, N) :- aggregate_all(count, below(P, D), N).
above(D, N) :- aggregate_all(count, ( below(P, D), \\+ below(D, P) ), N).
around(D, N) :- aggregate_all(count, below(P, D), N).
"""
SLICES = ("wide_enwiki", "wide_simplewiki")
WIDTHS = (1, 3, 64)                                  # thread blocks a launch; 3: the last launch is another size
CODE = ("src/unifyweaver/targets", "scripts/ptx_sweep.pl", "examples/ptx_category_neighbours",
        *(f"data/benchmark/{name}" for name in SLICES))
GB = 10 ** 9
SPARE_GB, CARD_SPARE = 2.0, 2 ** 30                  # left free: of the machine's memory, of the card's
# The full English category graph, and its counts from full_graph_counts.py (#4734)
FULL = {"bytes": 644735727, "sha256": "ccb45f37bb4f09c42dd6c80e3d94995fc8d85f829dd2ee20c778fe0d229fbd6a",
        "categories": 2624238, "links": 9914840, "components": 2621658, "levels": 280,
        "sum": 12328088615, "largest": 2622680, "counts_bytes": 10496952,
        "counts_sha256": "c73b3696d2fbed39395d3be8f444591c183f7c7afc8f66e7093c21e24628b24e",
        # the picks that were right in the run of #4752; #4734 kept these numbers of them
        "picks_sha256": "210d1ff6aded5840931af0f1aa40457c860ad56094f3ba91ea524ac38ea0c3e2",
        "picks": {"with_an_eligible_parent": 2157657, "with_several": 1459379, "other_pick": 318686, "tied_spans": 9209}}
WRONG = 1                                             # exit codes of the watched process
STOPPED = 3


class Wrong(Exception):
    """An answer that isn't right, or memory written that isn't the kernel's."""


# --------------------------------------------------------------------------
# Graphs and their answers
# --------------------------------------------------------------------------
# 1 linked to itself; {2, 3} and {6, 7, 8, 13} loops, with links in and out; a
# diamond over 5; a link given twice; nothing at 14.
NESTED = [(1, 1), (2, 3), (3, 2), (2, 4), (3, 4), (5, 2), (6, 7), (7, 8), (8, 6), (4, 6), (4, 8), (9, 5),
          (9, 10), (10, 5), (11, 9), (11, 10), (11, 10), (12, 1), (13, 8), (6, 13)]


def small_graphs() -> Iterator[Tuple[str, int, List[Tuple[int, int]]]]:
    """(name, nodes, (child, parent) links): the shapes that a sweep could get wrong."""
    yield "nested loops", 14, NESTED
    yield "no links", 300, []
    yield "chain", 700, [(i + 1, i) for i in range(1, 700)]
    yield "many children", 5000, [(i, 1) for i in range(2, 4900)] + [(1, 4900)]
    diamond = [(i, 1) for i in range(2, 600)] + [(600, i) for i in range(2, 600)]
    yield "wide diamond", 700, diamond + [(i, 600) for i in range(601, 701)]
    ring = [(i, i % 400 + 1) for i in range(1, 401)]
    yield "loop with parents and children", 600, ring + [(i, 401) for i in (1, 7)] + [(402, 9), (401, 403), (403, 401)]
    for n in (255, 256, 257, 512, 1000):
        rng = random.Random(n)
        yield f"random, {n}", n, [(rng.randint(1, n), rng.randint(1, n)) for _ in range(n * 6 // 5)]


def pick_graphs() -> Iterator[Tuple[str, int, List[Tuple[int, int]]]]:
    """(name, nodes, links) for the picks alone: numbers of children on both sides
    of each limit, by distinct children and by repeats; ties; a parent on a loop."""
    links, last = [], 3

    def children(parent: int, extra: int, more: Any = ()) -> None:      # so many others, each with children of its own
        nonlocal last
        for k in range(extra):
            last += 1
            links.append((last, parent))
            for below in more:
                links.append((below, last))
    below = [901, 902, 903]
    for parent, extra in ((910, 0), (911, 32), (912, 31), (913, 1)):    # parents of 1 with 1, 33, 32 and 2 children
        links.append((1, parent))
        children(parent, extra)                                         # the others have that parent only
    links += [(4, 914), (2, 920), (2, 921), (2, 921), (2, 922)]         # 921: 1 child, given twice; 922: 31, 33 with repeats
    children(922, 30)
    links += [(last, 922), (last, 922)]
    links += [(3, 933), (3, 931), (3, 932), (3, 931), (931, 933), (932, 933)]
    children(931, 1, below)
    children(932, 1, below)                                             # as many below as 931, which comes first
    yield "limits and ties", 1000, links
    # 1, 2 and 3 are on a loop with nothing else below it: 2 has no row in the sweep, 0 below it, and comes
    # after 4, which has those three. 5 and 7 link to themselves, 7 twice and with no other child.
    yield "parents on a loop", 12, [(1, 4), (2, 4), (1, 2), (3, 2), (2, 1), (2, 3), (5, 5), (8, 6), (9, 6), (10, 6), (8, 5),
                                    (9, 5), (7, 7), (7, 7)]
    yield "more links than nodes", 1, [(1, 1)] * 3
    two = [[(1, 2), (3, 2)], [(1, 4), (5, 4)]]          # alike but for their rows, one of which is row 0
    yield "two alike", 5, two[0] + two[1]
    yield "two alike, turned", 5, two[1] + two[0]
    rng = random.Random(7)
    yield "repeats", 60, [(rng.randint(1, 60), rng.randint(1, 20)) for _ in range(200)] * 2


def picked(n: int, links: Any, spans: Any) -> np.ndarray:
    """The closest parent of each node, or 0: from the facts and the right counts
    alone, in another way than the kernel and its layout."""
    x, p = np.asarray(links, np.int64).reshape(-1, 2).T
    spans, children = np.r_[0, np.asarray(spans, np.int64)], np.bincount(p, minlength=n + 1)
    fits = (children[p] >= LEAST) & (children[p] <= MOST)
    x, p = x[fits], p[fits]
    over = np.iinfo(np.int64).max                       # with repeats, a number of children can be over n
    least, first = np.full(n + 1, over), np.full(n + 1, over)
    np.minimum.at(least, x, spans[p])
    best = np.flatnonzero(spans[p] == least[x])
    np.minimum.at(first, x[best], best)                 # the first of these facts
    has = np.flatnonzero(first < over)
    out = np.zeros(n + 1, np.int64)
    out[has] = p[first[has]]
    return out[1:]


def pick_numbers(n: int, links: Any, spans: Any, picks: np.ndarray) -> Dict[str, int]:
    """What #4734's log says of its picks. ``with_several`` goes by links, a repeat too."""
    x, p = np.asarray(links, np.int64).reshape(-1, 2).T
    children = np.bincount(p, minlength=n + 1)
    fits = np.bincount(x[(children[p] >= LEAST) & (children[p] <= MOST)], minlength=n + 1)
    by_children = picked(n, links, children[1:])
    other, spans = by_children != picks, np.r_[0, np.asarray(spans, np.int64)]
    return {"with_an_eligible_parent": int((fits > 0).sum()), "with_several": int((fits > 1).sum()),
            "other_pick": int(other.sum()), "tied_spans": int((spans[by_children] == spans[picks])[other].sum())}


def reached(n: int, links: Any, up: bool = False, own: bool = False) -> List[int]:
    """By walks, one from each node: how many it reaches; without ``own``, less
    those that reach it. ``up`` counts parents and theirs, not children."""
    to, back = defaultdict(set), defaultdict(set)
    for c, p in links:
        a, b = (c, p) if up else (p, c)
        to[a].add(b)
        back[b].add(a)

    def walk(v: int, step: Dict[int, set]) -> set:
        seen, todo = set(), list(step.get(v, ()))
        while todo:
            w = todo.pop()
            if w not in seen:
                seen.add(w)
                todo += step.get(w, ())
        return seen
    return [len(walk(v, to) if own else walk(v, to) - walk(v, back)) for v in range(1, n + 1)]


PREDICATES = ("span/2", "reach/2", "above/2", "around/2")


def sweeps() -> Dict[str, Dict[str, Any]]:
    """What is lowered: a sweep for each count, and the pick with its own sweep."""
    return {"span/2": S.lower(PROGRAM, "span/2"),
            **{p: S.lower([], p, program_text=OTHERS) for p in PREDICATES[1:]},
            CLOSEST: S.lower_pick(PICKS, CLOSEST)}


def layout(sweep: Dict[str, Any], n: int, links: Any, native: Optional[N.Native] = None) -> S.Layout:
    """``links`` as the rows of broader(Child, Parent), numbered from 1."""
    columns = np.asarray(links, np.int64).reshape(-1, 2) - 1
    return (native.layout if native else S.Layout)(n, columns[:, sweep["node"] - 1], columns[:, sweep["next"] - 1])


def proved(what: str, lay: S.Layout, sweep: Dict[str, Any], links: Any, gather: Optional[S.Gather] = None,
           pick: Any = None) -> None:
    """That a layout, and what a pick reads, are of these links: by ``certify`` and ``certify_gather``."""
    facts = np.asarray(links, np.int64).reshape(-1, 2)
    try:
        N.certify(lay, facts[:, sweep["node"] - 1] - 1, facts[:, sweep["next"] - 1] - 1)
        if gather:
            N.certify_gather(pick, gather, facts)
    except AssertionError as e:
        raise Wrong(f"{what}: the prepared graph: {e}") from e


def compared(what: str, gather: Optional[S.Gather], lay: S.Layout, pick: Any, sweep: Dict[str, Any], links: Any) -> None:
    """That what the library made is what NumPy makes, launches too."""
    facts = np.asarray(links).reshape(-1, 2).astype(np.int64)
    other = S.Gather(pick, lay.n, facts) if gather else None
    plain = other.layout if other else layout(sweep, lay.n, links)
    odd = [x for x in (N.differs(lay, plain),) if x]
    if gather:
        odd += [x for x in ("at", "to", "degree", "row_of") if not np.array_equal(getattr(gather, x), getattr(other, x))]
    for slices in WIDTHS:
        ours, theirs = list(lay.launches(slices)), list(plain.launches(slices))
        if len(ours) != len(theirs) or not all(np.array_equal(x, y) for a, b in zip(ours, theirs) for x, y in zip(a, b)):
            odd.append(f"the launches of {slices} slices")
    if odd:
        raise Wrong(f"{what}: C++ and NumPy differ in {', '.join(odd)}")


def asked(n: int) -> Tuple[str, ...]:
    """The counts that a small graph of n nodes is asked for."""
    return PREDICATES if n < 1000 else PREDICATES[:1]


def cases(by: Dict[str, Dict[str, Any]]) -> Iterator[Tuple[str, str, int, Any, Any]]:
    """(graph, predicate, nodes, links, counts). For the picks too: what they go by."""
    for name, n, links in small_graphs():
        for p in asked(n):
            up, own = by[p]["node"] == 1, by[p]["own_loop"] == "included"
            want = reached(n, links, up, own)
            yield name, p, n, links, want
            if p == "span/2":
                yield name, CLOSEST, n, links, want
    for name, n, links in pick_graphs():
        yield name, CLOSEST, n, links, reached(n, links)
    for name in SLICES:
        g = C.load(name)
        want = D.spans(g.n, g.down)[1:]
        yield name, "span/2", g.n, g.links, want
        yield name, CLOSEST, g.n, g.links, want


def missing_cases(log: List[Dict[str, Any]], repeats: int, card: bool) -> List[str]:
    """What ``small`` left out or did twice, by its log. Works no answer out."""
    due = {(name, p, s): 2 for name, n, _links in small_graphs() for p in (*asked(n), CLOSEST) for s in WIDTHS}
    due.update({(name, CLOSEST, s): 2 for name, _n, _links in pick_graphs() for s in WIDTHS})
    due.update({(name, p, s): repeats for name in SLICES for p in ("span/2", CLOSEST) for s in WIDTHS})
    done = [e for e in log if e["stage"] == "case"]
    times = Counter((e["graph"], e["predicate"], e["slices"]) for e in done)
    bad = []
    if times != Counter(dict.fromkeys(due, 1)):
        bad.append(f"{len(set(times) & set(due))} of {len(due)} cases, {sum(times.values())} times in all")
    elif card and any(e["runs"] != due[e["graph"], e["predicate"], e["slices"]] for e in done):
        bad.append("a case wasn't repeated as often as asked")
    return bad


def same(what: str, got: np.ndarray, want: Any) -> None:
    want = np.asarray(want)
    if got.shape != want.shape:
        raise Wrong(f"{what}: {len(got)} answers, not {len(want)}")
    wrong = np.flatnonzero(got != want)
    if len(wrong):
        first = [(int(i) + 1, int(got[i]), int(want[i])) for i in wrong[:5]]
        raise Wrong(f"{what}: {len(wrong)} answers differ; (node, got, want): {first}")


# --------------------------------------------------------------------------
# What runs, in this process or a watched one
# --------------------------------------------------------------------------
class Log:
    def __init__(self, path: Optional[Path] = None) -> None:
        self.file = open(path, "x", encoding="utf-8") if path else None

    def __call__(self, stage: str, **more: Any) -> None:
        line = json.dumps({"stage": stage, **more})
        print(line, flush=True)
        if self.file:
            self.file.write(line + "\n")
            self.file.flush()


def rounded(seconds: Dict[str, float]) -> Dict[str, float]:
    return {k: round(v, 4) for k, v in seconds.items()}


def shape(lay: S.Layout) -> Dict[str, int]:
    return {"nodes": lay.n, "links": lay.links, "components": lay.comps, "rows": lay.rows, "levels": levels(lay)}


def levels(lay: S.Layout) -> int:
    """Levels of components, those with nothing below them (level 0) included."""
    return int(lay.level.max()) + 1 if lay.rows else 1


def kernel_hash(by: Dict[str, Dict[str, Any]]) -> str:
    return hashlib.sha256("".join(S.emit_pick_ptx(s) + S.emit_sweep_ptx(s["sweep"]) if "sweep" in s else
                                  S.emit_sweep_ptx(s) for s in by.values()).encode()).hexdigest()


def the_card(log: Log, expected: str) -> None:
    """CUDA has to see one card, and the one that nvidia-smi was asked about."""
    from cuda.bindings import driver as cu

    def ask(result: Any) -> Any:
        if result[0] != cu.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f"CUDA driver error {result[0]}")
        return result[1] if len(result) > 1 else None
    ask(cu.cuInit(0))
    count = int(ask(cu.cuDeviceGetCount()))
    name = ask(cu.cuDeviceGetName(128, ask(cu.cuDeviceGet(0))))
    name = (name.decode() if isinstance(name, bytes) else str(name)).strip("\0 ")
    log("card", name=name, cards=count, cuda=int(ask(cu.cuDriverGetVersion())))
    if count != 1 or name != expected:
        raise RuntimeError(f"CUDA sees {count} cards, the first {name}, and nvidia-smi {expected}")


def library(log: Log, out: Path, make: Callable[..., N.Native] = N.Native) -> N.Native:
    """The library, built in a new folder of this run, and then again from there. Both are logged."""
    folder = out / "library"
    folder.mkdir(mode=0o700)
    for _ in range(2):
        native = make(cache=str(folder))
        log("library", **native.about)
    return native


def identity(library: Dict[str, Any]) -> Dict[str, Any]:
    """What ``small`` and ``full`` have to have alike: what was built, from what and with what."""
    return {k: library.get(k) for k in ("abi", "compiler", "compiler_sha256", "version", "flags", "source_sha256", "library_sha256")}


def peak_mb() -> int:
    """The most memory that this process had in RAM so far."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024


def small(log: Log, by: Dict[str, Dict[str, Any]], card: bool, repeats: int, native: Optional[N.Native] = None) -> None:
    for name, predicate, n, links, spans in cases(by):
        pick = by[predicate] if predicate == CLOSEST else None
        sweep = pick["sweep"] if pick else by[predicate]
        gather = S.Gather(pick, n, np.asarray(links).reshape(-1, 2).astype(np.int64), native=native) if pick else None
        lay = gather.layout if gather else layout(sweep, n, links, native)
        proved(f"{name}, {predicate}", lay, sweep, links, gather, pick)
        if native:
            compared(f"{name}, {predicate}", gather, lay, pick, sweep, links)
        want = picked(n, links, spans) if pick else spans
        for slices in WIDTHS:
            what = f"{name}, {predicate}, {slices} slices"

            def counted(rows: np.ndarray) -> None:
                same(f"{what}, counts", lay.answers(rows, sweep["own_loop"]), spans)
            if not card:
                seen: Dict[str, int] = {}
                rows = S.simulate(sweep, lay, slices, seen)
                counted(rows)
                if pick:
                    same(what, S.simulate_pick(pick, gather, rows), want)
                log("case", graph=name, predicate=predicate, slices=slices, **shape(lay), **seen, wrong=0)
                continue
            how = {"slices": slices, "spare": CARD_SPARE}
            op = S.PickOp(pick, gather, **how) if pick else S.SweepOp(sweep, lay, **how)
            try:
                times, picking, most = [], [], 0.0
                for _ in range(repeats if name in SLICES else 2):   # the same op again: nothing left over
                    got = outside(op.run)
                    counted(op.counts() if pick else got)
                    if pick:
                        same(what, got, want)
                        picking.append(op.pick_ms)
                    if not op.state_is_clear():
                        raise Wrong(f"{what}: bits left behind")
                    times.append(sum(op.launch_ms))
                    most = max([most, *op.launch_ms, *picking])
                log("case", graph=name, predicate=predicate, slices=slices, used=op.slices, **shape(lay), wrong=0,
                    launches=len(op.launch_ms), runs=len(times), median_ms=round(statistics.median(times), 3),
                    longest_launch_ms=round(most, 3), compile_s=round(op.seconds["compile"], 3), free=op.free,
                    **({"median_pick_ms": round(statistics.median(picking), 3)} if pick else {}))
            finally:
                op.close()


def outside(run: Any, **how: Any) -> np.ndarray:
    """A run, with a write outside a buffer told apart from the driver's errors."""
    try:
        return run(**how)
    except AssertionError as e:
        raise Wrong(str(e)) from e


def read_links(path: Path) -> Tuple[int, np.ndarray, str]:
    """The links of a child<TAB>parent file, names numbered as they first come,
    and the hash of what was read."""
    ids: Dict[bytes, int] = {}
    flat: List[int] = []
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        head = fh.readline()
        if head.rstrip(b"\r\n") != b"child\tparent":
            raise ValueError("the first line is not child<TAB>parent")
        digest.update(head)
        while lines := fh.readlines(2 ** 24):
            digest.update(b"".join(lines))
            for line in lines:
                c, p = line.rstrip(b"\r\n").split(b"\t")
                flat.append(ids.setdefault(c, len(ids) + 1))
                flat.append(ids.setdefault(p, len(ids) + 1))
    return len(ids), np.array(flat, np.int32).reshape(-1, 2), digest.hexdigest()


def full(log: Log, by: Dict[str, Dict[str, Any]], card: bool, graph: Path, out: Path, want: Dict[str, Any],
         slices: int, native: Optional[N.Native] = None) -> None:
    pick = by[CLOSEST]
    sweep = pick["sweep"]
    start = time.perf_counter()
    n, links, found = read_links(graph)
    log("read", seconds=round(time.perf_counter() - start, 2), categories=n, lines=len(links), sha256=found, peak_mb=peak_mb())
    if found != want["sha256"]:
        raise ValueError("this isn't the graph that was asked for")
    began = time.perf_counter()
    gather = S.Gather(pick, n, links, native=native)
    lay = gather.layout
    known = {"nodes": want["categories"], "links": want["links"], "components": want["components"], "levels": want["levels"]}
    log("layout", seconds=round(time.perf_counter() - began, 2), parts=rounded(lay.seconds), gather_seconds=round(gather.seconds, 4),
        **shape(lay), pushes=len(lay.push), seeds=len(lay.seed_row), peak_mb=peak_mb())
    odd = {k: (shape(lay)[k], v) for k, v in known.items() if shape(lay)[k] != v}
    if odd:
        raise Wrong(f"the graph isn't laid out as it was known (got, want): {odd}")
    more: Dict[str, Any] = {}
    reached_at: Dict[str, float] = {}

    def now(what: str) -> None:                       # one clock through, not a sum of parts
        reached_at[what] = time.perf_counter()
    if card:
        op = S.PickOp(pick, gather, slices=slices, spare=CARD_SPARE)
        try:
            log("ready", seconds=round(time.perf_counter() - began, 2), free=op.free, slices=op.slices,
                state_bytes=op.buffers["state"][1], parts=rounded(op.seconds))

            def chain() -> Tuple[np.ndarray, np.ndarray]:
                op.sweep()
                now("counts_on_card")
                spans = lay.answers(op.counts(), sweep["own_loop"])
                now("counts_in_memory")
                picks = op.pick()
                op.check_margins()
                now("counts_and_picks")
                return spans, picks
            spans, picks = outside(chain)
            ms = op.launch_ms
            more = {"slices": op.slices, "launches": len(ms), "parts": rounded(op.seconds),
                    "median_launch_ms": round(statistics.median(ms), 2), "longest_launch_ms": round(max(*ms, op.pick_ms), 2),
                    "pick_ms": round(op.pick_ms, 3)}
        finally:
            op.close()
    else:
        counts = S.simulate(sweep, lay, slices, more)
        spans = lay.answers(counts, sweep["own_loop"])
        now("counts_in_memory")
        picks = S.simulate_pick(pick, gather, counts)
        now("counts_and_picks")
    if native:
        more.update(list_parts=rounded({k: lay.seconds[k] for k in ("touched", "checked")}), list_bytes_at_once=lay.list_bytes)
    log("times", seconds_from_links={k: round(v - began, 3) for k, v in reached_at.items()},
        seconds_from_file={k: round(v - start, 3) for k, v in reached_at.items()}, peak_mb=peak_mb(), **more)
    data = spans.astype("<u4").tobytes()
    (out / "counts.u32").write_bytes(data)
    found = hashlib.sha256(data).hexdigest()
    if native:
        more["lists"] = rounded({k: lay.seconds[k] for k in ("touched", "checked")})
    log("counts", bytes=len(data), sum=int(spans.sum()),
        largest=int(spans.max()), sha256=found)
    if (len(data), int(spans.sum()), int(spans.max()), found) != (
            want["counts_bytes"], want["sum"], want["largest"], want["counts_sha256"]):
        raise Wrong("the counts are not the processor's")
    right = picked(n, links, spans)                   # from the facts and the counts, which are known to be right now
    numbers = pick_numbers(n, links, spans, right)
    data = right.astype("<u4").tobytes()
    log("right picks", **numbers, bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
    data = picks.astype("<u4").tobytes()
    (out / "picks.u32").write_bytes(data)
    log("picks", bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
    same("the picks", picks, right)
    if numbers != want["picks"]:
        raise Wrong(f"the picks' numbers are not the processor's (got, want): {numbers}, {want['picks']}")
    if hashlib.sha256(data).hexdigest() != want["picks_sha256"]:
        raise Wrong("the picks are not the ones known to be right")
    t = time.perf_counter()
    proved("the full graph", lay, sweep, links, gather, pick)
    log("proved", what=["layout", "gather"], seconds=round(time.perf_counter() - t, 2), peak_mb=peak_mb())


def wanted(a: argparse.Namespace) -> Dict[str, Any]:
    """The graph and its counts. Another one than the full graph is for rehearsals."""
    if a.want and not a.cpu:
        raise SystemExit("not started: --want is for --cpu")
    return {**FULL, **json.loads(a.want)} if a.want else FULL


def child(a: argparse.Namespace) -> int:
    """The watched process: everything that touches the card."""
    out = Path(a.out)
    log = Log(out / "log.jsonl")
    try:
        by = sweeps()
        kernels = kernel_hash(by)
        log("start", kernels_sha256=kernels, prepare=a.prepare, numpy=np.__version__, python=sys.version.split()[0])
        if a.do == "full" and kernels != a.kernels:   # before anything touches the card
            raise ValueError("these aren't the kernels that small ran")
        native = library(log, out) if a.prepare == "native" else None
        if a.do == "full" and native and identity(native.about) != json.loads(a.library):
            raise ValueError("this isn't the library that small had")
        if not a.cpu:
            the_card(log, a.card)
        if a.do == "small":
            small(log, by, not a.cpu, a.repeats, native)
        else:
            full(log, by, not a.cpu, Path(a.graph), out, wanted(a), a.slices, native)
        log("done")
        return 0
    except Wrong as e:
        log("wrong", what=str(e)[:3000])
        return WRONG
    except Exception as e:                            # the driver, memory, a file: says nothing about answers
        log("stopped", why=f"{type(e).__name__}: {e}"[:3000])
        return STOPPED


# --------------------------------------------------------------------------
# The watcher
# --------------------------------------------------------------------------
def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while block := fh.read(2 ** 22):
            h.update(block)
    return h.hexdigest()


def git(*args: str) -> str:
    return subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True, check=True).stdout.strip()


def field(path: str, name: str) -> int:
    """A number of kB from /proc, in bytes; 0 if it isn't there."""
    try:
        m = re.search(rf"^{name}:\s*(\d+) kB", Path(path).read_text(), re.M)
    except (FileNotFoundError, ProcessLookupError):
        return 0
    return 1024 * int(m[1]) if m else 0


def session_bytes(session: int) -> int:
    """The memory that every process of a session has in RAM, shared pages counted each time."""
    total = 0
    for stat in Path("/proc").glob("[0-9]*/stat"):
        try:
            fields = stat.read_text().rpartition(")")[2].split()
        except (OSError, ProcessLookupError):
            continue
        if int(fields[3]) == session:
            total += int(fields[21]) * os.sysconf("SC_PAGE_SIZE")
    return total


def the_card_now() -> Dict[str, Any]:
    """What nvidia-smi says of the only card: the busiest of three looks."""
    smi = shutil.which("nvidia-smi") or "/usr/lib/wsl/lib/nvidia-smi"
    ask = "name,driver_version,memory.total,memory.free,utilization.gpu"
    looks = []
    for _ in range(3):
        done = subprocess.run([smi, f"--query-gpu={ask}", "--format=csv,noheader,nounits"],
                              capture_output=True, text=True, check=True, timeout=30)
        cards = done.stdout.strip().splitlines()
        if len(cards) != 1:
            raise ValueError(f"{len(cards)} cards, and this is for one")
        looks.append([x.strip() for x in cards[0].split(",")])
        time.sleep(1)
    name, driver, total, _free, _use = looks[0]
    return {"name": name, "driver": driver, "total_mib": int(total), "free_mib": min(int(x[3]) for x in looks),
            "busy_percent": max(int(x[4]) for x in looks)}


def watched(command: List[str], errors: Path, memory_gb: float, seconds: float, **env: str) -> Tuple[int, Optional[str], float]:
    """(exit code, why it was stopped or None, the most memory it used in GB).
    Its whole session is stopped, also when this process is interrupted. Memory
    is that of the session, looked at ten times a second."""
    def ended(*_: Any) -> None:
        raise KeyboardInterrupt

    before = signal.signal(signal.SIGTERM, ended)
    begun, why, most = time.monotonic(), None, 0
    with open(errors, "x", encoding="utf-8") as err:
        p = subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=err, start_new_session=True,
                             env=dict(os.environ, CUDA_CACHE_DISABLE="1", **env))
        try:
            while p.poll() is None and not why:
                most = max(most, session_bytes(p.pid))
                if most > memory_gb * GB:
                    why = f"over {memory_gb:g} GB of memory"
                elif field("/proc/meminfo", "MemAvailable") < SPARE_GB * GB / 2:
                    why = "the machine is nearly out of memory"
                elif time.monotonic() - begun > seconds:
                    why = f"over {seconds:g} seconds"
                time.sleep(0.1)
        except KeyboardInterrupt:
            why = "interrupted"
        finally:
            try:
                os.killpg(p.pid, signal.SIGKILL)      # the session is this command's own
            except ProcessLookupError:
                pass
            p.wait()
            signal.signal(signal.SIGTERM, before)
    return p.returncode, why, most / GB


def problems(a: argparse.Namespace, want: Dict[str, Any]) -> Tuple[List[str], Dict[str, Any]]:
    """Why not to start, and what the machine is like."""
    bad: List[str] = []
    head = git("rev-parse", "HEAD")
    if Path(a.out).exists():
        bad.append(f"{a.out} exists")
    if head != a.commit:
        bad.append(f"the code is at {head}, not {a.commit}")
    if git("status", "--porcelain", "--", *CODE):
        bad.append("files that this uses are changed")
    free, load = field("/proc/meminfo", "MemAvailable") / GB, os.getloadavg()[0]
    if free < a.memory_gb + SPARE_GB:
        bad.append(f"{free:.1f} GB of memory is free, under the limit of {a.memory_gb:g} and {SPARE_GB:g} to spare")
    if load > a.max_load:
        bad.append(f"the processor is busy: load {load:.2f}, over {a.max_load:g}")
    known: Dict[str, Any] = {"commit": head, "free_gb": round(free, 2), "load": load}
    if not a.cpu:
        try:
            known["card"] = card = the_card_now()
            if card["busy_percent"] > 10:
                bad.append(f"the card is busy: {card['busy_percent']}%")
            if card["free_mib"] < a.card_free_mib:
                bad.append(f"{card['free_mib']} MiB of the card's memory is free, under {a.card_free_mib}")
        except (OSError, subprocess.SubprocessError, ValueError) as e:
            bad.append(f"nvidia-smi: {e}")
    why = a.prepare == "native" and N.unsafe(next(p for p in Path(a.out).absolute().parents if p.exists()))
    if why:
        bad.append(f"the library can't be built at --out: {why}")
    if a.do == "full":
        folder, first = Path(a.after), {}
        try:
            first = json.loads((folder / "receipt.json").read_text())
            short = [] if first["do"] == "small" and first["verdict"] == "complete" and first["cpu"] == a.cpu else [
                f"it is {first['do']}, {first['verdict']}"]
            if first["prepare"] != a.prepare:
                short.append(f"its graphs were prepared with {first['prepare']}")
            if first["commit"] != head:
                short.append("it is of another commit")
            if first["sha256"]["log.jsonl"] != sha256(folder / "log.jsonl"):
                short.append("its log has changed")
            log = read_log(folder / "log.jsonl")
            short += missing_cases(log, first["repeats"], not a.cpu) + unprepared(a, log)
            if a.prepare == "native" and first["library"] != identity(next((e for e in log if e["stage"] == "library"), {})):
                short.append("its library isn't the one in its log")
        except (OSError, ValueError, KeyError) as e:
            short = [f"{type(e).__name__}: {e}"]
        if short:
            bad.append(f"{folder} isn't a complete run of small: {', '.join(short)}")
        known["after"] = {"folder": str(folder), **{k: first.get(k) for k in ("kernels_sha256", "library")}}
        graph = Path(a.graph)
        if not graph.is_file() or graph.stat().st_size != want["bytes"]:
            bad.append(f"{graph} isn't a file of {want['bytes']} bytes")
        elif not bad and sha256(graph) != want["sha256"]:
            bad.append(f"{graph} is another file")
    return bad, known


def read_log(path: Path) -> List[Dict[str, Any]]:
    """The lines; one that can't be read, as when a stop cuts it off, is of the stage "unreadable"."""
    out = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines() if path.exists() else ():
        try:
            entry = json.loads(line)
        except ValueError:
            entry = None
        out.append(entry if isinstance(entry, dict) and isinstance(entry.get("stage"), str) else {"stage": "unreadable"})
    return out


def results(out: Path, log: List[Dict[str, Any]], want: Dict[str, Any]) -> Tuple[List[str], List[str]]:
    """(what is wrong, what is missing) in the counts and picks that ``full`` left: each
    said once in the log, as it was known beforehand, and the files as they were said to be."""
    wrong, short, size = [], [], 4 * want["categories"]
    rows = {stage: [e for e in log if e["stage"] == stage] for stage in ("counts", "right picks", "picks")}
    short += [f"{len(found) or 'no'} {stage} in the log" for stage, found in rows.items() if len(found) != 1]
    if short:
        return wrong, short
    counts, right, picks = (found[0] for found in rows.values())
    known = {"bytes": want["counts_bytes"], "sum": want["sum"], "largest": want["largest"], "sha256": want["counts_sha256"]}
    if want["counts_bytes"] != size or {k: counts.get(k) for k in known} != known:
        wrong.append("the counts in the log aren't the processor's")
    if {k: right.get(k) for k in want["picks"]} != want["picks"]:
        wrong.append("the picks' numbers in the log aren't the processor's")
    if right.get("sha256") != want["picks_sha256"]:
        wrong.append("the right picks in the log aren't the known ones")
    if not right.get("bytes") == picks.get("bytes") == size or not right.get("sha256") or picks.get("sha256") != right["sha256"]:
        wrong.append("the picks in the log aren't the right ones")
    for name, digest in (("counts", want["counts_sha256"]), ("picks", right.get("sha256"))):
        path = out / f"{name}.u32"
        if not path.exists():
            short.append(f"no file of the {name}")
        elif path.stat().st_size != size or sha256(path) != digest:
            wrong.append(f"the {name} file isn't the right one")
    return wrong, short


def unprepared(a: argparse.Namespace, log: List[Dict[str, Any]], source: Optional[str] = None) -> List[str]:
    """What the log lacks to show that the graphs were prepared as asked. ``source``: another than sweep_layout.cpp's hash."""
    said = [e.get("prepare") for e in log if e["stage"] == "start"]
    built = [e for e in log if e["stage"] == "library"]
    short = [] if said == [a.prepare] else [f"the log says {said} of how graphs were prepared, not {a.prepare}"]
    if a.prepare != "native":
        return short + (["there was a library"] if built else [])
    if [e.get("built") for e in built] != [True, False] or identity(built[0]) != identity(built[1]) or not all(
            identity(built[0]).values()) or built[0]["source_sha256"] != (source or sha256(N.SOURCE)) or built[0]["abi"] != N.ABI:
        short.append("the library isn't one built from this source, and loaded again")
    return short


def judge(a: argparse.Namespace, log: List[Dict[str, Any]], want: Dict[str, Any], code: int,
          why: Optional[str]) -> Tuple[str, List[str]]:
    """The verdict and what is behind it. A clean exit alone is not enough."""
    stages = [e["stage"] for e in log]
    wrong = [e["what"] for e in log if e["stage"] == "wrong"]
    short = [e["why"] for e in log if e["stage"] == "stopped"] + ([why] if why else [])
    if a.do == "small":
        short += missing_cases(log, a.repeats, not a.cpu)
    else:
        bad, missing = results(Path(a.out), log, want)
        wrong, short = wrong or bad, short + missing
        if sha256(Path(a.graph)) != want["sha256"]:
            short.append("the graph file changed during the run")
        if [e.get("what") for e in log if e["stage"] == "proved"] != [["layout", "gather"]]:
            short.append("the prepared graph wasn't proved once")
    short += unprepared(a, log)
    if "unreadable" in stages:
        short.append("a line of the log can't be read")
    if git("rev-parse", "HEAD") != a.commit or git("status", "--porcelain", "--", *CODE):
        short.append("the code changed during the run")
    if wrong:                                         # said so itself; exit code 1 can be any crash
        return "failed", wrong + short
    if code or short or stages[-1:] != ["done"]:
        return "incomplete", short or [f"ended with {f'signal {-code}' if code < 0 else f'code {code}'}, cause not known"]
    return "complete", []


def watch(a: argparse.Namespace) -> int:
    want = wanted(a)
    if not all(math.isfinite(x) and x > 0 for x in (a.memory_gb, a.minutes, a.max_load, a.card_free_mib, a.repeats, a.slices)):
        raise SystemExit("not started: a limit is not a number over 0")
    bad, before = problems(a, want)
    if bad:
        raise SystemExit("not started: " + "; ".join(bad))
    out = Path(a.out)
    out.mkdir(parents=True)
    receipt = {"verdict": "incomplete", "why": ["not ended"], "do": a.do, "cpu": a.cpu, "prepare": a.prepare, "repeats": a.repeats, **before,
               "limits": {"minutes": a.minutes, "memory_gb": a.memory_gb, "card_spare_bytes": CARD_SPARE}}

    def save() -> None:
        (out / "part").write_text(json.dumps(receipt, indent=1) + "\n", encoding="utf-8")
        os.replace(out / "part", out / "receipt.json")
    save()                                            # before anything touches the card
    command = [sys.executable, str(Path(__file__).resolve()), a.do, "--child", "--out", str(out), "--commit", a.commit,
               "--repeats", str(a.repeats), "--slices", str(a.slices), "--prepare", a.prepare]
    command += ["--cpu", "--want", json.dumps(want)] if a.cpu else ["--card", before["card"]["name"]]
    command += [a.graph, "--after", a.after, "--kernels", before["after"]["kernels_sha256"],
                "--library", json.dumps(before["after"]["library"])] if a.do == "full" else []
    begun = time.monotonic()
    code, why, most = watched(command, out / "errors.txt", a.memory_gb, a.minutes * 60)
    log = read_log(out / "log.jsonl")
    receipt["verdict"], receipt["why"] = judge(a, log, want, code, why)
    launches = [e["longest_launch_ms"] for e in log if "longest_launch_ms" in e]
    receipt.update(exit=code, seconds=round(time.monotonic() - begun, 1), most_memory_gb=round(most, 2),
                   kernels_sha256=next((e["kernels_sha256"] for e in log if e["stage"] == "start"), None),
                   longest_launch_ms=max(launches, default=None),
                   library=next((identity(e) for e in log if e["stage"] == "library"), None),
                   sha256={p.name: sha256(p) for p in sorted(out.iterdir()) if p.is_file() and p.name not in ("receipt.json", "part")})
    save()
    print(json.dumps(receipt, indent=1))
    return {"complete": 0, "failed": WRONG}.get(receipt["verdict"], STOPPED)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="do", required=True)
    sub.add_parser("cpu")
    for do, minutes in (("small", 10.0), ("full", 10.0)):
        p = sub.add_parser(do)
        if do == "full":
            p.add_argument("graph")
            p.add_argument("--after", required=True, help="the folder of a complete run of small")
        p.add_argument("--out", required=True, help="a new folder")
        p.add_argument("--commit", required=True, help="the code that was reviewed")
        p.add_argument("--minutes", type=float, default=minutes)
        p.add_argument("--memory-gb", type=float, default=5.0)
        p.add_argument("--max-load", type=float, default=1.0)
        p.add_argument("--card-free-mib", type=int, default=2500)
        p.add_argument("--repeats", type=int, default=5, help="timed runs of each slice of the graph")
        p.add_argument("--slices", type=int, default=64, help="thread blocks a launch on the full graph, if they fit")
        p.add_argument("--prepare", choices=("native", "numpy"), default="native", help="the graphs in C++, or in NumPy")
        p.add_argument("--cpu", action="store_true", help="a rehearsal, the simulator in the card's place")
        for hidden in ("--want", "--kernels", "--library", "--card"):
            p.add_argument(hidden, help=argparse.SUPPRESS)
        p.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    if a.do == "cpu":
        small(Log(), sweeps(), False, 1)
        return 0
    return child(a) if a.child else watch(a)


if __name__ == "__main__":
    sys.exit(main())
