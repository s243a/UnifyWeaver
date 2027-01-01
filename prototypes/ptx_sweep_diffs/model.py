#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""A model of docs/proposals/PTX_SWEEP_DIFFS_DESIGN.md: counts and closest parents
kept right while links come and go, by sweeping the changed part of the graph only.

It runs the merged sweep and pick through their simulators, on small inputs; nothing
here prints PTX or needs a card. It is for the arithmetic: an error half-way leaves it
in between, which the design's section 7 rules out for the real thing.

`check` compares every update of small graphs with walks. `slices` does so on the two
real slices, with a whole recount at the end. `measure` takes edits on a large graph and logs how much each of them touches.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "examples/ptx_category_neighbours")]
import gpu_check_sweep as G                                              # noqa: E402

S = G.S
Link = Tuple[int, int]                                                   # (child, parent), from 0


class TooWide(ValueError):
    """More columns than asked for: nothing was changed, and a whole recount is due."""


class Side:
    """One direction of the links: for each node its others, in fact order and with
    repeats. A changed node's list is kept apart; the rest stays in two arrays."""

    def __init__(self, n: int, key: np.ndarray, val: np.ndarray) -> None:
        self.at, self.to = S._csr(n, key, val)
        self.new: Dict[int, List[int]] = {}
        self.changed = np.zeros(n, bool)

    def row(self, x: int) -> List[int]:
        return self.new[x] if x in self.new else self.to[self.at[x]:self.at[x + 1]].tolist()

    def edit(self, x: int) -> List[int]:
        if x not in self.new:
            self.new[x], self.changed[x] = self.row(x), True
        return self.new[x]

    def spread(self, nodes: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """(their others one after another, how many each has)."""
        here = self.changed[nodes]
        if not here.any():
            at, size = S._spread(self.at, nodes)
            return self.to[at], size
        old, new = nodes[~here], [self.new[x] for x in nodes[here].tolist()]
        at, a = S._spread(self.at, old)
        size = np.empty(len(nodes), np.int64)
        size[~here], size[here] = a, [len(r) for r in new]
        out = np.empty(size.sum(), np.int64)
        mine = np.repeat(here, size)
        out[~mine], out[mine] = self.to[at], np.array([y for r in new for y in r], np.int64)
        return out, size


class Padded:
    """The parents of each node as they would stay on the card: a row of `slots`
    for each, with spare room, so that an edit writes into its own row only. A
    longer list has its row at the end, with room to grow. A link that goes leaves
    a gap, which the pick skips: the others keep their order, and with it the ties."""

    GAP = 0xFFFFFFFF

    def __init__(self, side: Side, slots: int = 8, spare: int = 1 << 12) -> None:
        n = len(side.at) - 1
        size = np.diff(side.at)
        self.room = np.where(size <= slots, slots, 2 * size)
        self.at = np.r_[0, np.cumsum(self.room)]
        self.end = int(self.at[-1])
        self.at = self.at[:-1]
        self.to = np.full(self.end + spare, self.GAP, np.int64)
        self.to[np.repeat(self.at, size) + np.arange(len(side.to)) - np.repeat(side.at[:-1], size)] = side.to
        self.used, self.written, self.moved = size.copy(), 0, 0
        self.n = n

    def take(self, x: int, y: int) -> None:
        a = self.at[x]
        self.to[a + np.flatnonzero(self.to[a:a + self.used[x]] == y)[0]] = self.GAP
        self.written += 1

    def give(self, x: int, y: int) -> None:
        a, k = self.at[x], self.used[x]
        if k == self.room[x]:                            # full: close the gaps, or move to the end
            row = self.to[a:a + k][self.to[a:a + k] != self.GAP]
            if len(row) == k:
                self.at[x], self.room[x] = self.end, 2 * k
                self.end += 2 * k
                if self.end > len(self.to):
                    raise OverflowError("no spare room is left: make the table anew")
                self.moved += 1
            a, k = self.at[x], len(row)
            self.to[a:a + self.room[x]] = self.GAP
            self.to[a:a + k] = row
            self.written += int(self.room[x])
        self.to[a + k], self.used[x] = y, k + 1
        self.written += 1

    def row(self, x: int) -> List[int]:
        row = self.to[self.at[x]:self.at[x] + self.used[x]]
        return row[row != self.GAP].tolist()


class Live:
    """Facts that change, and the two answers kept right."""

    def __init__(self, pick: Dict[str, Any], n: int, links: np.ndarray, counts: np.ndarray, picks: np.ndarray) -> None:
        c, p = np.asarray(links, np.int64).reshape(-1, 2).T
        self.pick, self.n = pick, n
        self.up, self.down = Side(n, c, p), Side(n, p, c)
        self.degree = np.bincount(p, minlength=n)
        self.counts, self.picks = np.array(counts, np.int64), np.array(picks, np.int64)
        self.seen = np.zeros(n, bool)

    def reach(self, side: Side, start: np.ndarray, most: int = 1 << 62) -> np.ndarray:
        """`start` and all that is reached from it."""
        front = np.unique(start)
        found = [front]
        self.seen[front] = True
        while len(front):
            to, _ = side.spread(front)
            to = to[~self.seen[to]]
            front = np.unique(to)
            self.seen[front] = True
            found.append(front)
            if sum(map(len, found)) > most:
                break
        found = np.concatenate(found)
        self.seen[found] = False
        if len(found) > most:
            raise TooWide(f"over {most}")
        return np.sort(found)

    def part(self, cols: np.ndarray, stats: Dict[str, Any], name: str) -> Tuple[np.ndarray, np.ndarray]:
        """(rows, how many of the columns `cols` each has below it), in the graph as
        it stands now: the merged sweep on the columns and what is above them."""
        nodes = self.reach(self.up, cols)
        to, size = self.up.spread(nodes)                  # every parent is in `nodes` too
        child = np.repeat(np.arange(len(nodes)), size)
        layout = S.Layout(len(nodes), np.searchsorted(nodes, to), child)
        keep = np.zeros(len(nodes), bool)
        keep[layout.column[np.searchsorted(nodes, cols)]] = True
        narrow = np.cumsum(keep) - 1                      # the wanted columns, side by side
        s = keep[layout.seed_col]
        layout.seed_row, layout.seed_col = layout.seed_row[s], narrow[layout.seed_col[s]]
        layout.n = len(cols)                              # of columns, from here on
        slices = min(64, layout.slices)
        t = time.perf_counter()
        got = S.simulate(self.pick["sweep"], layout, slices) if layout.rows else np.zeros(0, np.uint32)
        stats["kernels_ms"] += 1000 * (time.perf_counter() - t)
        stats[name] = {"nodes": len(nodes), "links": len(to), "rows": layout.rows,
                       "levels": int(layout.level[-1]) + 1 if layout.rows else 0, "slices": layout.slices}
        return nodes, layout.answers(got, "excluded")

    def update(self, add: Iterable[Link] = (), remove: Iterable[Link] = (), most: int = 1 << 62) -> Dict[str, Any]:
        """Facts removed, then facts added at the end, as retract/1 and assertz/1 do."""
        stats: Dict[str, Any] = {"kernels_ms": 0.0}
        t = time.perf_counter()

        add, remove = list(add), list(remove)
        edited = [(side, x, y) for c, p in remove + add for side, x, y in ((self.up, c, p), (self.down, p, c))]
        old = {(side, x): list(side.edit(x)) for side, x, _ in edited}
        new = {k: list(row) for k, row in old.items()}
        for c, p in remove:
            if p not in new[self.up, c]:
                raise ValueError(f"no such fact: {(c, p)}")
            new[self.up, c].remove(p)
            new[self.down, p].remove(c)
        for c, p in add:
            new[self.up, c].append(p)
            new[self.down, p].append(c)

        def stand(rows: Dict[Any, List[int]]) -> None:
            for (side, x), row in rows.items():
                side.new[x] = row
        # 1. The links that are there on one side only. One more or one fewer repeat of a
        #    fact changes what children/2 counts, but not what is below what.
        gone = {(c, p) for c, p in remove if p not in new[self.up, c]}
        came = {(c, p) for c, p in add if p not in old[self.up, c]}
        #    The columns that can change: the child of each, and all below it over links that stay.
        stand({(side, x): [y for y in row if ((x, y) if side is self.up else (y, x)) not in gone]
               for (side, x), row in old.items()})
        try:
            cols = self.reach(self.down, np.array(sorted({c for c, _ in gone | came}), np.int64), most)
        except TooWide:
            stand(old)
            raise
        stats["columns"] = len(cols)
        # 2. The same columns before and after; the difference goes onto the counts.
        changed = np.zeros(0, np.int64)
        stand(old)
        if len(cols):
            rows0, n0 = self.part(cols, stats, "before")
        stand(new)
        if len(cols):
            rows1, n1 = self.part(cols, stats, "after")
            both = np.union1d(rows0, rows1)
            change = np.zeros(len(both), np.int64)
            change[np.searchsorted(both, rows1)] += n1
            change[np.searchsorted(both, rows0)] -= n0
            changed = both[change != 0]
            self.counts[changed] += change[change != 0]
        stats["counts_changed"] = len(changed)
        # 3. The picks that can read something that changed.
        touched = np.union1d(changed, np.array(sorted({p for _, p in remove + add}), np.int64))
        degree = self.degree[touched]
        for c, p in remove:
            self.degree[p] -= 1
        for c, p in add:
            self.degree[p] += 1
        fits = self._fits(degree) | self._fits(self.degree[touched])
        ask = np.union1d(self.down.spread(touched[fits])[0], np.array(sorted({c for c, _ in remove + add}), np.int64))
        to, size = self.up.spread(ask)
        stats["asked"], stats["links_read"] = len(ask), len(to)
        near, where = np.unique(to, return_inverse=True)
        gather = object.__new__(S.Gather)                # the arrays the kernel reads, for these askers only
        gather.n, gather.at, gather.to = len(ask), np.r_[0, np.cumsum(size)], where
        gather.degree, gather.row_of = self.degree[near], np.arange(len(near))
        k = time.perf_counter()
        got = S.simulate_pick(self.pick, gather, self.counts[near]).astype(np.int64)
        stats["kernels_ms"] += 1000 * (time.perf_counter() - k)
        got = np.r_[0, near + 1][got]                    # back to the parents' own numbers
        stats["picks_changed"] = int((self.picks[ask] != got).sum())
        self.picks[ask] = got
        stats["host_ms"] = 1000 * (time.perf_counter() - t) - stats["kernels_ms"]
        return stats

    def _fits(self, degree: np.ndarray) -> np.ndarray:
        """The clause's own limits on the number of children. A parent outside them
        both before and after can't be read by any pick."""
        ok, reg = np.ones(len(degree), bool), None
        for op, *arg in self.pick["visit"]:
            if op == "ld_count" and arg[1] == "degree":
                reg = arg[0]
            elif op == "skip_unless" and arg[1] == reg:
                ok &= ~S.OUTSIDE[arg[0]][1](degree, arg[2])
        return ok


def whole(pick: Dict[str, Any], n: int, links: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Both answers from nothing, through the merged code."""
    g = S.Gather(pick, n, np.asarray(links, np.int64).reshape(-1, 2) + 1)
    rows = S.simulate(pick["sweep"], g.layout, 8)
    return g.layout.answers(rows, "excluded"), S.simulate_pick(pick, g, rows)


def walks(n: int, facts: Sequence[Link]) -> Tuple[np.ndarray, np.ndarray]:
    """Both answers from walks over sets, sharing no code with the sweep."""
    down: List[set] = [set() for _ in range(n)]
    for c, p in facts:
        down[p].add(c)
    below = []
    for x in range(n):
        got, todo = set(), list(down[x])
        while todo:
            y = todo.pop()
            if y not in got:
                got.add(y)
                todo += down[y]
        below.append(got)
    counts = np.array([sum(x not in below[y] for y in below[x]) for x in range(n)], np.int64)
    children = [0] * n
    for _, p in facts:
        children[p] += 1
    picks = [0] * n
    for x in range(n):                                   # closest/2, goal by goal
        best = None
        for c, p in facts:
            if c == x and 2 <= children[p] <= 32 and (best is None or counts[p] < best):
                best, picks[x] = counts[p], p + 1
    return counts, np.array(picks, np.int64)


def check(pick: Dict[str, Any], seed: int, graphs: int, edits: int) -> Dict[str, int]:
    """Random small graphs, with loops, links to oneself and repeats, and random edits."""
    rng = np.random.default_rng(seed)
    seen = dict(updates=0, counts_changed=0, picks_changed=0, loops_changed=0, rows_moved=0)

    def loops(n: int, facts: Sequence[Link]) -> bytes:
        c, p = np.array(facts, np.int64).reshape(-1, 2).T
        comp = S.components(n, p, c)
        return np.bincount(comp)[comp].tobytes()

    for g in range(graphs):
        n = int(rng.integers(2, 70))
        facts = [tuple(x) for x in rng.integers(0, n, (int(rng.integers(0, 3 * n)), 2)).tolist()]
        if g % 2:                                        # mostly without loops, as in Wikipedia
            facts = [(min(f), max(f)) for f in facts]
        if g % 3 == 0:                                   # a parent near the limit of 32 children
            facts += [(x, 0) for x in range(1, min(n, 32))]
        live = Live(pick, n, np.array(facts, np.int64).reshape(-1, 2), *walks(n, facts))
        padded = Padded(live.up, slots=3)
        for _ in range(edits):
            k = int(rng.integers(0, min(4, len(facts)) + 1))
            remove = [facts[i] for i in rng.permutation(len(facts))[:k]]
            add = [tuple(x) for x in rng.integers(0, n, (int(rng.integers(0, 4)), 2)).tolist()]
            if remove and rng.random() < .3:             # taken out and put back at the end
                add.append(remove[0])
            was = loops(n, facts)
            for f in remove:
                facts.remove(f)
            facts += add
            s = live.update(add, remove)
            counts, picks = walks(n, facts)
            if not np.array_equal(live.counts, counts) or not np.array_equal(live.picks, picks):
                raise AssertionError(f"wrong after an update: graph {g}, +{add} -{remove}")
            for c, p in remove:
                padded.take(c, p)
            for c, p in add:
                padded.give(c, p)
            if any(padded.row(x) != live.up.row(x) for x in range(n)):
                raise AssertionError(f"the padded rows are not the facts: graph {g}")
            seen["updates"] += 1
            seen["loops_changed"] += was != loops(n, facts)
            for key in ("counts_changed", "picks_changed"):
                seen[key] += s[key]
        seen["rows_moved"] += padded.moved
    return seen


def edits(rng: np.random.Generator, live: Live, links: np.ndarray, many: int) -> Tuple[List[Link], List[Link]]:
    """`many` categories moved: a link taken at random goes, and its child gets the
    parent of another one. Links that are still there as they were at the start."""
    add, remove = [], []
    for a, b in rng.integers(0, len(links), (many, 2)).tolist():
        (c, p), q = links[a].tolist(), int(links[b][1])
        if p in live.up.row(c) and (c, p) not in remove and q != c:
            remove.append((c, p))
            add.append((c, q))
    return add, remove


def measure(live: Live, links: np.ndarray, seed: int, plan: Sequence[Tuple[int, int]], most: int, out: Any) -> None:
    """(edits at once, how often) for each of `plan`, one JSON line for an update."""
    rng = np.random.default_rng(seed)
    for many, times in plan:
        for _ in range(times):
            add, remove = edits(rng, live, links, many)
            try:
                line = live.update(add, remove, most)
            except TooWide as e:
                line = {"too_wide": str(e)}
            print(json.dumps({"edits": many, **{k: round(v, 3) if isinstance(v, float) else v for k, v in line.items()}}),
                  file=out, flush=True)


def main(argv: Any = None) -> int:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("what", choices=["check", "slices", "measure"])
    a.add_argument("--seed", type=int, default=1)
    a.add_argument("--graphs", type=int, default=1200)
    a.add_argument("--graph", type=Path, help="a child<TAB>parent file, for measure")
    a.add_argument("--counts", type=Path, help="its counts, u32, as full_graph_counts writes them")
    a.add_argument("--plan", default="[[1, 100]]", help="[edits at once, how often], ..")
    a.add_argument("--most", type=int, default=60000, help="columns beyond which a recount is due")
    a.add_argument("--below", type=int, help="only move categories with at most so many below them")
    o = a.parse_args(argv)
    pick = S.lower_pick(G.PICKS, G.CLOSEST)
    if o.what == "check":
        print(json.dumps(check(pick, o.seed, o.graphs, 8)))
    elif o.what == "slices":                             # the two real slices, with their loops
        import categories
        for name in ("wide_enwiki", "wide_simplewiki"):
            g = categories.load(name)
            links = np.array(g.links, np.int64) - 1
            live, rng = Live(pick, g.n, links, *whole(pick, g.n, links)), np.random.default_rng(o.seed)
            for _ in range(200):
                live.update(*edits(rng, live, links, int(rng.integers(1, 4))))
            to, size = live.up.spread(np.arange(g.n))
            counts, picks = whole(pick, g.n, np.stack([np.repeat(np.arange(g.n), size), to], 1))
            print(json.dumps({"slice": name, "updates": 200, "counts_wrong": int((counts != live.counts).sum()),
                              "picks_wrong": int((picks != live.picks).sum())}))
    else:
        n, links, _ = G.read_links(o.graph)
        counts = np.fromfile(o.counts, "<u4")
        live = Live(pick, n, links.astype(np.int64) - 1, counts, G.picked(n, links, counts))
        links = links.astype(np.int64) - 1
        pool = links if o.below is None else links[counts[links[:, 0]] <= o.below]
        measure(live, pool, o.seed, json.loads(o.plan), o.most, sys.stdout)
    return 0


if __name__ == "__main__":
    sys.exit(main())
