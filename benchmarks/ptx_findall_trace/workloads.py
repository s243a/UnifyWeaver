# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Workloads for the findall/3 trace (findall design-space doc, section 7 step 3).

A workload is a set of one-to-many facts keyed by a folder (or node) ID
plus the rows (keys) the batch asks about:

* ``child(P, C)``: the children of P, in fact order (proof order);
* ``parent(C, P)``: one parent per node (the first one seen), for the
  bounded ancestor walk ``anc/2``;
* ``placed(F, I)``: the items placed in folder F (bookmark placements), for
  the second real workload.

Synthetic families are seeded and public. The private loader reads John's
Pearltrees exports on his PC, renumbers every ID to 1..N in first-seen
order, and keeps the facts in memory only; ``summary`` gives the binned
aggregates that may leave the machine (no names, IDs, URLs, topology or
per-row values).
"""

from __future__ import annotations

import random
import statistics
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple


@dataclass
class Workload:
    name: str
    n: int                                    # ID domain 1..n (keys and child nodes)
    child: List[Tuple[int, int]]              # (parent, child) in proof order
    rows: List[int]                           # sampled keys, in batch order
    placed: List[Tuple[int, int]] = field(default_factory=list)   # (folder, item)
    trimmed: Optional[int] = None             # first k children kept per key, if trimmed
    hub: Optional[int] = None                 # width of a loaded hub outside the rows
    private: bool = False
    notes: List[str] = field(default_factory=list)
    names: Optional[Dict[int, int]] = None    # ID -> the node's ID before a renumbering

    # ---- derived tables -------------------------------------------------
    def parent_of(self) -> Dict[int, int]:
        """One parent per node: the first (parent, child) fact naming it."""
        par: Dict[int, int] = {}
        for p, c in self.child:
            if c not in par and c != p:
                par[c] = p
        # Break cycles (a multi-parent graph read as a tree can have them):
        # drop the edge that closes one, so the walk is a forest.
        for start in list(par):
            seen, x = set(), start
            while x in par:
                if x in seen:
                    del par[x]
                    break
                seen.add(x)
                x = par[x]
        return par

    def children(self) -> Dict[int, List[int]]:
        out: Dict[int, List[int]] = {}
        for p, c in self.child:
            out.setdefault(p, []).append(c)
        return out

    def items(self) -> Dict[int, List[int]]:
        out: Dict[int, List[int]] = {}
        for f, i in self.placed:
            out.setdefault(f, []).append(i)
        return out

    def max_per_key(self, table: str) -> int:
        groups = self.children() if table == "child" else self.items()
        return max((len(v) for v in groups.values()), default=0)

    def item_domain(self) -> int:
        return max((i for _f, i in self.placed), default=0)

    # ---- facts text -----------------------------------------------------
    def facts(self, table: str) -> str:
        if table == "child":
            return " ".join(f"child({p}, {c})." for p, c in self.child)
        if table == "parent":
            return " ".join(f"parent({c}, {p})." for c, p in sorted(self.parent_of().items()))
        if table == "placed":
            return " ".join(f"placed({f}, {i})." for f, i in self.placed)
        raise ValueError(table)


# --------------------------------------------------------------------------
# Synthetic families (public, seeded)
# --------------------------------------------------------------------------
def _tree_from_fanouts(fanouts: Sequence[int], name: str, rng: random.Random,
                       nodes: Optional[int] = None) -> Workload:
    """A tree whose nodes take the given fan-outs in breadth-first order, up
    to ``nodes`` nodes. A node that would leave no open node gets at least
    one child, so the tree keeps growing."""
    child: List[Tuple[int, int]] = []
    nxt, frontier = 2, [1]
    queue = list(fanouts)
    limit = nodes if nodes is not None else 1 + sum(fanouts)
    while queue and frontier and nxt <= limit:
        p = frontier.pop(0)
        k = queue.pop(0)
        if k == 0 and not frontier:
            k = 1
        k = min(k, limit - nxt + 1)
        for _ in range(k):
            child.append((p, nxt))
            frontier.append(nxt)
            nxt += 1
    n = nxt - 1
    return Workload(name=name, n=n, child=child, rows=list(range(1, n + 1)))


def synthetic(family: str, *, nodes: int = 4096, width: int = 16, seed: int = 0,
              histogram: Optional[Dict[str, int]] = None) -> Workload:
    """Seeded public families. ``width`` is the family's fan-out scale.

    * ``empty``: a star whose rows are only the leaves (every list empty);
    * ``sparse``: a random tree with fan-out 0 or 1 mostly;
    * ``dense``: every internal node has exactly ``width`` children, rows
      are the internal nodes (every row at the compiled S);
    * ``repeated``: ``dense`` with every child fact stated twice (repeated
      proofs of one witness);
    * ``hub``: a sparse tree plus one node with ``width`` children, in the
      rows (a hot key);
    * ``powerlaw``: preferential attachment (fan-out skew like a folder tree);
    * ``matched``: fan-outs drawn from a binned histogram (``summary``'s
      ``fanout_bins``), e.g. the private tree's.
    """
    rng = random.Random(seed)
    if family == "empty":
        w = synthetic("dense", nodes=nodes, width=width, seed=seed)
        internal = {p for p, _c in w.child}
        w.rows = [x for x in range(1, w.n + 1) if x not in internal]
        w.name = "empty"
        return w
    if family == "sparse":
        fan = [1 if rng.random() < 0.7 else rng.choice((0, 2)) for _ in range(nodes * 2)]
        w = _tree_from_fanouts(fan * 2, "sparse", rng, nodes)
    elif family in ("dense", "repeated"):
        internal = max(1, (nodes - 1) // max(1, width))
        w = _tree_from_fanouts([width] * internal, family, rng)
        w.rows = sorted({p for p, _c in w.child})
        if family == "repeated":
            w.child = [e for e in w.child for _ in (0, 1)]
    elif family == "hub":
        w = synthetic("sparse", nodes=nodes, seed=seed)
        hub, nxt = 1, w.n + 1
        w.child += [(hub, nxt + i) for i in range(width)]
        w.n += width
        w.rows = list(range(1, w.n + 1))
        w.name = "hub"
    elif family == "powerlaw":
        child, weight = [], [1.0]
        for c in range(2, nodes + 1):
            # attach to parent p with weight (1 + kids(p))
            r, acc = rng.random() * sum(weight), 0.0
            for i, wt in enumerate(weight):
                acc += wt
                if acc >= r:
                    break
            child.append((i + 1, c))
            weight[i] += 1.0
            weight.append(1.0)
        child.sort(key=lambda e: e[1])
        w = Workload(name="powerlaw", n=nodes, child=child, rows=list(range(1, nodes + 1)))
    elif family == "matched":
        if not histogram:
            raise ValueError("matched needs a fanout histogram")
        bins = [(_bin_range(k), v) for k, v in histogram.items()]
        total = sum(v for _r, v in bins)
        fan = []
        for _ in range(nodes * 4):
            r, acc = rng.random() * total, 0
            for (lo, hi), v in bins:
                acc += v
                if acc >= r:
                    fan.append(rng.randint(lo, hi))
                    break
        w = _tree_from_fanouts(fan * 4, "matched", rng, nodes)
    else:
        raise ValueError(f"unknown family {family}")
    return w


def add_hub(w: Workload, width: int) -> Workload:
    """Load a hub with ``width`` children that is not among the rows, so the
    compiled S grows while the sampled answers stay as they were ([dot])."""
    hub = w.n + 1
    kids = [(hub, hub + 1 + i) for i in range(width)]
    return Workload(name=w.name, n=w.n + 1 + width, child=w.child + kids, rows=list(w.rows),
                    placed=list(w.placed), trimmed=w.trimmed, hub=width, private=w.private,
                    notes=w.notes + [f"hub of {width} outside the rows"])


def trim(w: Workload, k: int) -> Workload:
    """Keep the first ``k`` facts per key (children and placements). Marked
    trimmed: its timings are not the real size's ([dot])."""
    def cut(pairs):
        seen: Dict[int, int] = {}
        out = []
        for a, b in pairs:
            if seen.get(a, 0) < k:
                out.append((a, b))
                seen[a] = seen.get(a, 0) + 1
        return out
    return Workload(name=w.name, n=w.n, child=cut(w.child), rows=list(w.rows),
                    placed=cut(w.placed), trimmed=k, hub=w.hub, private=w.private,
                    notes=w.notes + [f"trimmed to the first {k} per key"])


def sample_rows(w: Workload, r: int, seed: int = 0) -> List[int]:
    """``r`` keys drawn uniformly over every node (leaves included), repeated
    and shuffled when ``r`` is above the node count."""
    rng = random.Random(seed)
    base = list(w.rows)
    out: List[int] = []
    while len(out) < r:
        rng.shuffle(base)
        out += base
    return out[:r]


# --------------------------------------------------------------------------
# Private loader (John's PC only)
# --------------------------------------------------------------------------
def load_private(edges_path: str, placements_path: Optional[str] = None) -> Workload:
    """TSV files of string or integer IDs: ``child<TAB>parent`` per line for
    the folder tree, ``item<TAB>folder`` for placements. Line order is kept
    as proof order. Every ID is renumbered in first-seen order; nothing read
    here is written anywhere by this module."""
    ids: Dict[str, int] = {}

    def nid(s: str) -> int:
        if s not in ids:
            ids[s] = len(ids) + 1
        return ids[s]

    child: List[Tuple[int, int]] = []
    with open(edges_path, encoding="utf-8") as fh:
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 2 or not parts[0] or not parts[1]:
                continue
            c, p = nid(parts[0]), nid(parts[1])
            child.append((p, c))
    placed: List[Tuple[int, int]] = []
    if placements_path:
        items: Dict[str, int] = {}
        with open(placements_path, encoding="utf-8") as fh:
            for line in fh:
                parts = line.rstrip("\n").split("\t")
                if len(parts) < 2 or not parts[0] or not parts[1]:
                    continue
                if parts[0] not in items:
                    items[parts[0]] = len(items) + 1
                placed.append((nid(parts[1]), items[parts[0]]))
    n = len(ids)
    return Workload(name="pearltrees", n=n, child=child, rows=list(range(1, n + 1)),
                    placed=placed, private=True)


# --------------------------------------------------------------------------
# Aggregates that may leave the machine
# --------------------------------------------------------------------------
BIN_EDGES = [0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096]


def _bin_label(k: int) -> str:
    if k <= 1:
        return str(k)
    for lo, hi in zip(BIN_EDGES[1:], BIN_EDGES[2:]):
        if lo < k <= hi:
            return str(hi) if lo + 1 == hi else f"{lo + 1}-{hi}"
    return f">{BIN_EDGES[-1]}"


def _bin_range(label: str) -> Tuple[int, int]:
    if label.startswith(">"):
        lo = int(label[1:]) + 1
        return lo, lo
    if "-" in label:
        a, b = label.split("-")
        return int(a), int(b)
    return int(label), int(label)


def binned(counts: Iterable[int]) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for k in counts:
        lab = _bin_label(k)
        out[lab] = out.get(lab, 0) + 1
    order = {lab: i for i, lab in enumerate(["0", "1"] + [_bin_label(e + 1) for e in BIN_EDGES[1:]])}
    return dict(sorted(out.items(), key=lambda kv: order.get(kv[0], 99)))


def live_stats(per_row: Sequence[int]) -> Dict[str, float]:
    """Live answers per row: total A, min/median/p90/p99/max, share empty."""
    if not per_row:
        return {"rows": 0}
    s = sorted(per_row)
    def q(p):
        return s[min(len(s) - 1, int(p * (len(s) - 1)))]
    return {"rows": len(s), "A": sum(s), "min": s[0], "median": q(0.5), "p90": q(0.9),
            "p99": q(0.99), "max": s[-1], "mean": round(sum(s) / len(s), 3),
            "share_empty": round(sum(1 for v in s if v == 0) / len(s), 4)}


def depths(w: Workload) -> Dict[int, int]:
    par = w.parent_of()
    memo: Dict[int, int] = {}
    def d(x):
        path = []
        while x in par and x not in memo:
            path.append(x)
            x = par[x]
        base = memo.get(x, 0)
        for y in reversed(path):
            base += 1
            memo[y] = base
        return memo.get(path[0], base) if path else base
    return {x: d(x) for x in range(1, w.n + 1)}


def summary(w: Workload) -> Dict[str, object]:
    """Counts only: sizes, binned fan-out over every key, depth stats."""
    kids = w.children()
    fan = [len(kids.get(x, [])) for x in range(1, w.n + 1)]
    out: Dict[str, object] = {
        "workload": w.name, "private": w.private, "trimmed": w.trimmed, "hub": w.hub,
        "nodes": w.n, "child_facts": len(w.child),
        "multi_parent_nodes": len(w.child) - len(w.parent_of()),
        "fanout_bins": binned(fan), "fanout": live_stats(fan),
        "depth": live_stats(list(depths(w).values())),
    }
    if w.placed:
        items = w.items()
        per = [len(items.get(x, [])) for x in range(1, w.n + 1)]
        distinct = [len(set(items.get(x, []))) for x in range(1, w.n + 1)]
        out.update({"placements": len(w.placed), "items": w.item_domain(),
                    "placed_bins": binned(per), "placed": live_stats(per),
                    "repeated_placements": sum(per) - sum(distinct)})
    return out
