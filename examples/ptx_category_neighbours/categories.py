# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Wikipedia category links as facts for neighbours.pl, and the expected answers.

``load`` reads a public slice under ``data/benchmark`` (child, parent; IDs
1..N in first-seen order, links in file order). ``shuffled`` renumbers the
same graph at random; ``even`` spreads the same number of links evenly.
``Reference`` works every answer out in Python, apart from the Prolog.
"""

from __future__ import annotations

import collections
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
UNIT = 5040                   # V = UNIT // W, exact for W up to 10
PLACES = 32                   # K = PLACES * W + place
FOUND, NONE, TOO_WIDE = 1, 0, 2


@dataclass
class Graph:
    name: str
    names: List[str]                          # names[i] is category i + 1
    links: List[Tuple[int, int]]              # (child, parent), in fact order
    source: Optional["Graph"] = None          # shuffled: the graph it renumbers ..
    relabel: Dict[int, int] = field(default_factory=dict)     # .. and its IDs' new ones

    def __post_init__(self) -> None:
        self.up: Dict[int, List[int]] = collections.defaultdict(list)
        self.down: Dict[int, List[int]] = collections.defaultdict(list)
        for c, p in self.links:
            self.up[c].append(p)
            self.down[p].append(c)
        self.size = {p: len(v) for p, v in self.down.items()}

    @property
    def n(self) -> int:
        return len(self.names)

    @property
    def max_children(self) -> int:
        return max(self.size.values(), default=0)

    @property
    def max_parents(self) -> int:
        return max((len(v) for v in self.up.values()), default=1)

    def facts(self, cap: int) -> str:
        """The facts for neighbours.pl, as one text."""
        if self.max_parents > PLACES:
            raise ValueError(f"over {PLACES} parents: ranked/4's key would not be one per link")
        place: Dict[int, int] = collections.Counter()
        broader, ranked, narrower = [], [], []
        for c, p in self.links:
            w = self.size[p]
            broader.append(f"broader({c}, {p}, {w}, {UNIT // w}).")
            ranked.append(f"ranked({c}, {p}, {w}, {PLACES * w + place[c]}).")
            place[c] += 1
            if w <= cap:
                narrower.append(f"narrower({p}, {c}).")
        return " ".join(broader + ranked + narrower)

    def program(self, cap: int, groups: Optional[str] = None) -> str:
        """neighbours.pl under the directives these facts need; ``groups`` is a
        text with the ptx_table directives to use instead (width_groups.py)."""
        s = self.max_parents
        tables = groups if groups is not None else f""":- ptx_table(broader/4, [max_answers({s}), ids([2])]).
:- ptx_table(ranked/4, [max_answers({s}), ids([2])]).
:- ptx_table(narrower/2, [max_answers({cap}), ids([2])]).
"""
        return f""":- dynamic(broader/4). :- dynamic(ranked/4). :- dynamic(narrower/2).
:- ptx_id_domain({self.n}).
{tables}narrow(W) :- W =< {cap}.
""" + (HERE / "neighbours.pl").read_text(encoding="utf-8")

    def reference(self, cap: int) -> "Reference":
        return Reference(self, cap)


def load(name: str) -> Graph:
    """A slice by its folder name, e.g. ``wide_enwiki``."""
    ids: Dict[str, int] = {}
    links = []
    with open(REPO / "data" / "benchmark" / name / "category_parent.tsv", encoding="utf-8") as fh:
        next(fh)                                                       # child, parent
        for line in fh:
            c, p = line.rstrip("\n").split("\t")
            links.append((ids.setdefault(c, len(ids) + 1), ids.setdefault(p, len(ids) + 1)))
    return Graph(name, list(ids), links)


def shuffled(g: Graph, seed: int = 0) -> Graph:
    """The same links in the same order, under random IDs."""
    new = list(range(1, g.n + 1))
    random.Random(seed).shuffle(new)
    to = dict(zip(range(1, g.n + 1), new))
    names = [""] * g.n
    for old, k in to.items():
        names[k - 1] = g.names[old - 1]
    return Graph(f"{g.name}, IDs shuffled", names, [(to[c], to[p]) for c, p in g.links], g, to)


def even(g: Graph, cap: int, seed: int = 0) -> Graph:
    """As many categories, parents, children and links as ``g``, spread evenly.
    Then links are moved, none added, to give one child ``g``'s most parents
    and one parent ``cap`` children, so that the kernels are as wide."""
    rng = random.Random(seed)
    parents = rng.sample(range(1, g.n + 1), len(g.down))
    children = sorted(rng.sample(range(1, g.n + 1), len(g.up)))
    base, extra = divmod(len(g.links), len(children))
    more = set(rng.sample(children, extra))
    links, at = [], 0
    for c in children:
        mine: set = set()
        while len(mine) < base + (c in more):
            p = parents[at % len(parents)]
            at += 1
            if p != c and p not in mine:
                mine.add(p)
                links.append((c, p))
    have, ups, downs = set(links), collections.Counter(), collections.Counter()
    for c, p in links:
        ups[c] += 1
        downs[p] += 1
    child, parent = children[0], next(p for c, p in reversed(links) if c != children[0])
    spare = list(range(len(links)))
    rng.shuffle(spare)

    def move(i: int, to: Tuple[int, int]) -> None:
        have.remove(links[i])
        have.add(to)
        links[i] = to

    for i in spare:                           # from a child that has another parent
        c, p = links[i]
        if ups[child] < g.max_parents and ups[c] > 1 and c != child != p and (child, p) not in have:
            ups[c] -= 1
            ups[child] += 1
            move(i, (child, p))
    for i in spare:                           # from a parent that has another child
        c, p = links[i]
        if downs[parent] < cap and downs[p] > 1 and p != parent != c and (c, parent) not in have:
            downs[p] -= 1
            downs[parent] += 1
            move(i, (c, parent))
    return Graph(f"{g.name}, spread evenly", [f"c{i}" for i in range(1, g.n + 1)], links)


class Reference:
    """What each predicate must answer, as the values of its output arguments."""

    def __init__(self, g: Graph, cap: int) -> None:
        self.g, self.cap = g, cap

    def edges(self) -> list:
        """Tests for further rows that a check should pick."""
        return []

    def closest(self, x: int, least: int = 1):
        """(parent, its size), the first link winning a tie, or None."""
        g = self.g
        ps = [(p, g.size[p]) for p in g.up.get(x, []) if g.size[p] >= least]
        return min(ps, key=lambda e: e[1]) if ps else None

    def related(self, x: int, y: int) -> int:
        g = self.g
        other = g.up.get(y, [])
        return sum(UNIT // g.size[p] for p in g.up.get(x, []) for q in other if p == q)

    def near(self, x: int) -> List[int]:
        got = self.closest(x, 2)
        if got is None:
            return [NONE, 0, 0]
        p, w = got
        if w > self.cap:
            return [TOO_WIDE, 0, w]
        return [FOUND, next(y for y in self.g.down[p] if y != x), w]

    def scored(self, x: int) -> List[Tuple[int, int]]:
        """near3's candidates with their scores, in order."""
        got = self.closest(x, 2)
        if got is None or got[1] > self.cap:
            return []
        return [(y, self.related(x, y)) for y in self.g.down[got[0]] if y != x]

    def near3(self, x: int) -> List[int]:
        code = self.near(x)[0]
        best = sorted(self.scored(x), key=lambda e: -e[1])[:3]         # stable: first wins a tie
        flat = [v for e in best for v in e]
        return [code] + flat + [0] * (6 - len(flat))

    def want(self, pred: str, row: Sequence[int]):
        """The outputs of ``pred`` on ``row``, or None where it fails."""
        x = row[0]
        if pred in ("closest/3", "closest_agg/3"):
            got = self.closest(x)
            return list(got) if got else None
        if pred in ("related/3", "related_facts/3"):
            return [self.related(x, row[1])]
        if pred in ("near/4", "near_join/4"):
            return self.near(x)
        if pred == "near3/8":
            return self.near3(x)
        raise ValueError(pred)


def coverage(g: Graph, cap: int) -> Dict[str, int]:
    """How many categories near/4 and near3/8 answer, and why not the others."""
    ref, out = Reference(g, cap), collections.Counter()
    for x in range(1, g.n + 1):
        code = ref.near(x)[0]
        if code == FOUND:
            out["found"] += 1
        elif code == TOO_WIDE:
            out["closest shared parent over the cap"] += 1
        elif x not in g.up:
            out["no parent"] += 1
        else:
            out["an only child of every parent"] += 1
    return dict(out)


def quality(g: Graph, cap: int) -> Dict[str, float]:
    """near3/8 against a search of every parent's children, scored with the
    exact 1 / W. A pick counts if its exact score is at least the true
    third best (or the best, for the first pick), so ties count."""
    ref = Reference(g, cap)
    out: Dict[str, float] = collections.Counter()
    for x in range(1, g.n + 1):
        full: Dict[int, float] = collections.Counter()
        for p in g.up.get(x, []):
            for y in g.down[p]:
                if y != x:
                    full[y] += 1.0 / g.size[p]
        if not full:
            continue
        out["with a neighbour"] += 1
        best = sorted(full.values(), reverse=True)[:3]
        out["true top three"] += len(best)
        code, *flat = ref.near3(x)
        if code != FOUND:
            continue
        picks = [y for y in flat[::2] if y]
        out["answered"] += 1
        out["answered, true top three"] += len(best)
        out["first right"] += full[picks[0]] >= best[0] - 1e-9
        out["top three right"] += sum(full[y] >= best[-1] - 1e-9 for y in picks)
    return dict(out)
