# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Links to cut and parents to pick by meaning: distance between titles, and breadth
(how many categories lie below, and over how many topics they spread). The rules are in
docs/proposals/CATEGORY_PARENT_MEANING_DESIGN.md, and the section numbers here are its.

Opt-in, beside descendants.py and cycle_cuts.py; nothing there changes. The number of
links cut is always the smallest possible, as in the baseline: meaning only chooses among
the smallest sets. Needs numpy, and one unit vector for each title (encode_titles.py).
"""

from __future__ import annotations

import functools
import math
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import categories as C
import cycle_cuts as K
import descendants as D
import numpy as np

TOPICS = 64
PARTS = 10_000                # a cost of 0..1 as a whole number for the kernels
EQUAL_SIZE = 100              # entropy at equal size looks at no more categories than this
DIGITS = 9                    # numbers are ranked, and totals compared, after rounding to this


# --------------------------------------------------------------------------
# Topics (section 6): spherical k-means that gives the same answer every time
# --------------------------------------------------------------------------
def unit(x: np.ndarray) -> np.ndarray:
    """Rows scaled to length 1; a row of zeros stays."""
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.where(n == 0, 1, n)


def fit_topics(titles: Sequence[str], vectors: np.ndarray, k: int = TOPICS, seed: int = 0,
               rounds: int = 100) -> np.ndarray:
    """The k centres. Titles are sorted first, so their order doesn't matter. k-means++
    start; a tie goes to the lower topic; an empty topic gets the title furthest from its
    centre, the first in the alphabet if several are."""
    order = sorted(range(len(titles)), key=lambda i: titles[i])
    x = unit(np.asarray(vectors, dtype=np.float64)[order])
    k = min(k, len(np.unique(x, axis=0)))
    rng = np.random.default_rng(seed)
    centres = [x[rng.integers(len(x))]]
    far = 1 - x @ centres[0]
    while len(centres) < k:
        weight = np.where(far > 1e-12, far, 0).cumsum()
        centres.append(x[int(np.searchsorted(weight, rng.random() * weight[-1], side="right"))])
        far = np.minimum(far, 1 - x @ centres[-1])
    c, last = np.array(centres), None
    for _ in range(rounds):
        close = x @ c.T
        at = close.argmax(axis=1)
        if last is not None and (at == last).all():
            break
        last = at.copy()
        own = close[np.arange(len(x)), at].copy()
        for empty in sorted(set(range(k)) - set(at.tolist())):
            size = np.bincount(at, minlength=k)
            i = int(np.where(size[at] > 1, own, np.inf).argmin())
            at[i], own[i] = empty, np.inf
        sums = np.zeros_like(c)
        np.add.at(sums, at, x)
        c = np.where((np.linalg.norm(sums, axis=1) > 1e-12)[:, None], unit(sums), c)
    return c


def topic_of(vectors: np.ndarray, centres: np.ndarray) -> List[int]:
    return (unit(np.asarray(vectors, dtype=np.float64)) @ centres.T).argmax(axis=1).tolist()


# --------------------------------------------------------------------------
# Entropy (section 3)
# --------------------------------------------------------------------------
def entropy(counts: Sequence[int]) -> float:
    """Of the shares of ``counts``, in nats; 0 for nothing. Added up in order of size,
    so that the topics' numbers don't show in the last digit."""
    n = sum(counts)
    return max(0.0, -sum(c / n * math.log(c / n) for c in sorted(counts) if c)) if n else 0.0


@functools.lru_cache(maxsize=None)
def _share_at(n: int, c: int, m: int) -> float:
    """The part of ``entropy_at`` from a topic with ``c`` of the ``n``."""
    log_choose = lambda a, b: math.lgamma(a + 1) - math.lgamma(b + 1) - math.lgamma(a - b + 1)  # noqa: E731
    all_ways = log_choose(n, m)
    return -math.fsum(math.exp(log_choose(c, i) + log_choose(n - c, m - i) - all_ways) * i / m * math.log(i / m)
                      for i in range(max(1, m - (n - c)), min(c, m) + 1) if i < m)


def entropy_at(counts: Sequence[int], m: int) -> float:
    """The entropy to expect of ``m`` of the things counted, drawn without repeats.
    Each topic's number among them is hypergeometric, so nothing is drawn."""
    n = sum(counts)
    if m <= 1 or n == 0:
        return 0.0
    return entropy(counts) if m >= n else max(0.0, sum(_share_at(n, c, m) for c in sorted(counts)))


# --------------------------------------------------------------------------
# What lies below, with every link inside a cycle's group out
# --------------------------------------------------------------------------
class Below:
    """The distinct categories below each one, as bitsets, once the links inside every
    group are out. So no choice of links to cut can change it."""

    def __init__(self, g: C.Graph, topic: Sequence[int]) -> None:
        """``topic[i]`` is the topic of category ``i + 1``."""
        self.g = g
        self.arcs = [(p, c) for c, p in g.links]
        self.inside = {k for _, own in K.cyclic_parts(g.n, self.arcs) for k in own}
        self.down: Dict[int, List[int]] = defaultdict(list)
        for k, (p, c) in enumerate(self.arcs):
            if k not in self.inside:
                self.down[p].append(c)
        self.whole = [0] * (g.n + 1)                   # with the category itself
        for (v,) in D.components(g.n, self.down):      # no cycle left, so one each, children first
            self.whole[v] = 1 << v
            for c in self.down.get(v, ()):
                self.whole[v] |= self.whole[c]
        self.masks = [0] * (max(topic, default=-1) + 1)
        for i, t in enumerate(topic, 1):
            self.masks[t] |= 1 << i

    def bits(self, v: int) -> int:
        return self.whole[v] & ~(1 << v)

    def bits_without(self, k: int) -> int:
        """Below the parent of link ``k`` once that link is out."""
        p, c = self.arcs[k]
        out = 0
        for q in self.down[p]:
            if q != c:
                out |= self.whole[q]
        return out

    def counts(self, bits: int) -> List[int]:
        """How many of them each topic has, topics without any left out."""
        return [n for m in self.masks if (n := (bits & m).bit_count())]


@dataclass
class Free:
    """The links that say which end is broader (section 3): outside every group, the link
    taken out, and no other way down to the child, or the parent would have all it has."""
    links: List[int]
    parents: np.ndarray
    size: np.ndarray           # log(1 + n) of the parent less that of the child
    topics: np.ndarray         # H of the parent less that of the child
    equal: np.ndarray          # the same, of as many categories at both ends
    another_way: int


def free_links(b: Below) -> Free:
    own: Dict[int, List[int]] = {}
    links, parents, rows, skipped = [], [], [], 0
    for k, (p, c) in enumerate(b.arcs):
        if k in b.inside:
            continue
        rest = b.bits_without(k)
        if rest >> c & 1:
            skipped += 1
            continue
        up = b.counts(rest)
        low = own[c] if c in own else own.setdefault(c, b.counts(b.bits(c)))
        n, m = sum(up), sum(low)
        same = min(n, m, EQUAL_SIZE)
        links.append(k)
        parents.append(p)
        rows.append((math.log1p(n) - math.log1p(m), entropy(up) - entropy(low),
                     entropy_at(up, same) - entropy_at(low, same)))
    x = np.array(rows, dtype=np.float64).reshape(len(rows), 3)
    return Free(links, np.array(parents, dtype=np.int64), x[:, 0], x[:, 1], x[:, 2], skipped)


class NoFit(ValueError):
    """The weights can't be trusted, so none are given."""


def fit(x: np.ndarray, rounds: int = 100) -> np.ndarray:
    """Logistic regression with no constant, as swapping the ends must swap the answer.
    Every row is an example whose first end is the parent. The first weight must be positive.
    Refuses numbers that are not finite, columns that say the same or nothing, a search
    that doesn't settle, and a first weight that isn't positive."""
    x = np.asarray(x, dtype=np.float64)
    if not len(x):
        raise NoFit("no links to fit on")
    if not np.isfinite(x).all():
        raise NoFit("a value is not finite")
    if np.linalg.matrix_rank(x) < x.shape[1]:
        raise NoFit("the columns don't tell the weights apart")
    w = np.zeros(x.shape[1])
    for _ in range(rounds):
        q = 1 / (1 + np.exp(np.clip(x @ w, -700, 700)))
        h = (x * (q * (1 - q))[:, None]).T @ x
        if not np.isfinite(h).all() or np.linalg.cond(h) > 1e12:
            raise NoFit("the fit is singular, for instance because every example is right")
        step = np.linalg.solve(h, x.T @ q)
        w += step
        if abs(step).max() < 1e-9:
            break
    else:
        raise NoFit(f"not settled after {rounds} rounds")
    if w[0] <= 0:
        raise NoFit("the first weight is not positive")
    return w


def right(s: np.ndarray) -> np.ndarray:
    """1 where the parent comes out broader, a half on a tie."""
    return (s > 1e-12) + 0.5 * (abs(s) <= 1e-12)


# --------------------------------------------------------------------------
# The two signals, on one scale
# --------------------------------------------------------------------------
class Rank:
    """The share of a list below a value, those equal to it counting half. Two values with
    nothing of the list between them tie, and stay tied."""

    def __init__(self, values: Sequence[float]) -> None:
        self.sorted = np.sort(np.round(np.asarray(values, dtype=np.float64), DIGITS))

    def __call__(self, x):
        if not len(self.sorted):
            return np.full(np.shape(x), 0.5)
        x = np.round(x, DIGITS)
        low, high = (np.searchsorted(self.sorted, x, side) for side in ("left", "right"))
        return (low + high) / (2 * len(self.sorted))


@dataclass
class Weights:
    """For the cuts, frozen before a test. ``size`` and ``topics`` are w_n and w_H of
    section 3, fitted; ``distance`` is distance's share against direction."""
    size: float = 1.0
    topics: float = 0.0
    distance: float = 0.5


@dataclass(frozen=True)
class Shares:
    """For the pick (section 5): fixed shares of three ranks, adding up to 1. The fitted
    weights are not used here: which end of a link is the parent, and which of several
    parents says most, are different questions."""
    distance: float = 0.5
    size: float = 0.25
    topics: float = 0.25


@dataclass
class Choice:
    """The links one arm cuts, and the groups where its scores tied. ``collapsed`` are
    those of them where breadth did differ, but no free link lay between."""
    links: List[int]
    tied: List[int] = field(default_factory=list)
    collapsed: List[int] = field(default_factory=list)


class Meaning:
    """Scores on one graph. ``vectors[i]`` is the unit vector of category ``i + 1``."""

    def __init__(self, g: C.Graph, vectors: np.ndarray, topic: Sequence[int]) -> None:
        if len(vectors) != g.n or len(topic) != g.n:
            raise ValueError("one vector and one topic for each category, in their order")
        self.g, self.vectors = g, unit(np.asarray(vectors, dtype=np.float64))
        self.below = Below(g, topic)
        self.free = free_links(self.below)
        self.cuts = K.cuts(g.n, self.below.arcs)
        if any(c.optimal is None for c in self.cuts):
            raise ValueError("a group's smallest cuts were not all found, so the number cut isn't fixed")
        arcs = np.array(self.below.arcs, dtype=np.int64).reshape(-1, 2) - 1
        self.distance = 1 - np.einsum("ij,ij->i", self.vectors[arcs[:, 0]], self.vectors[arcs[:, 1]])
        self.far = Rank([d for k, d in enumerate(self.distance) if k not in self.below.inside])

    def breadth(self, bits: int, w: Weights) -> float:
        n = self.below.counts(bits)
        return w.size * math.log1p(sum(n)) + w.topics * entropy(n)

    # ---- Part 1: which links to cut (section 4)
    def keep(self, w: Weights) -> Dict[int, float]:
        """How much each link of a smallest cut deserves to stay, 0..1."""
        rank = Rank(w.size * self.free.size + w.topics * self.free.topics)
        return {k: float(w.distance * (1 - self.far(self.distance[k])) + (1 - w.distance) * rank(d))
                for k, d in self.broader(w).items()}

    def broader(self, w: Weights) -> Dict[int, float]:
        """For each link of a smallest cut, the parent's breadth less the child's."""
        wide = lambda v: self.breadth(self.below.bits(v), w)  # noqa: E731
        return {k: wide(self.below.arcs[k][0]) - wide(self.below.arcs[k][1])
                for k in sorted({k for c in self.cuts for s in c.optimal for k in s})}

    def cut(self, w: Optional[Weights]) -> Choice:
        """One smallest set for each group: the one whose links deserve least to stay,
        the first in the file on a tie. ``None`` is the baseline, file order alone."""
        if w is None:
            return Choice(sorted(k for c in self.cuts for k in c.links))
        keep, broader, out, tied, collapsed = self.keep(w), self.broader(w), [], [], []
        for i, c in enumerate(self.cuts):
            total = [round(math.fsum(keep[k] for k in s), DIGITS) for s in c.optimal]
            out += c.optimal[total.index(min(total))]
            if total.count(min(total)) > 1:
                tied.append(i)
                raw = {round(math.fsum(broader[k] for k in s), DIGITS)
                       for s, t in zip(c.optimal, total) if t == min(total)}
                if w.distance < 1 and len(raw) > 1:
                    collapsed.append(i)
        return Choice(sorted(out), tied, collapsed)

    # ---- Part 2: which parent to pick (section 5)
    def costs(self, cut: Sequence[int], cap: int, shares: Shares = Shares()) -> List[int]:
        """For each link, the parent's cost for that child, 0..PARTS: the shares of its
        ranks in distance, in categories below and in entropy, among the links to an
        eligible parent. Any other link has PARTS, and is never picked. What is below is
        counted on the graph without ``cut``. Rounded to a whole number, a half to the
        even one."""
        g, arcs, gone = self.g, self.below.arcs, set(cut)
        if not K.acyclic(g.n, arcs, cut):
            raise ValueError("the links cut leave a cycle")
        down: Dict[int, List[int]] = defaultdict(list)
        for k, (p, c) in enumerate(arcs):
            if k not in gone:
                down[p].append(c)
        whole = [0] * (g.n + 1)
        for (v,) in D.components(g.n, down):
            whole[v] = 1 << v
            for c in down.get(v, ()):
                whole[v] |= whole[c]
        out = [PARTS] * len(arcs)
        fits = [k for k, (p, _) in enumerate(arcs) if 2 <= g.size[p] <= cap]
        if not fits:
            return out
        counts = {p: self.below.counts(whole[p] & ~(1 << p)) for p in {arcs[k][0] for k in fits}}
        cost = np.zeros(len(fits))
        for share, values in ((shares.distance, self.distance[fits]),
                              (shares.size, [sum(counts[arcs[k][0]]) for k in fits]),
                              (shares.topics, [entropy(counts[arcs[k][0]]) for k in fits])):
            if share:
                cost += share * Rank(values)(values)
        for k, v in zip(fits, cost):
            out[k] = int(round(v * PARTS))
        return out


# --------------------------------------------------------------------------
# Part 2 for descendants.pl: the cost stands where the span did
# --------------------------------------------------------------------------
@dataclass
class CostGraph(D.SpanGraph):
    """A graph whose ``spans/4`` holds a cost for each link instead of the parent's span.
    ``closest_span/3``, ``near_span/4`` and ``near3_span/8`` are used as they are: they
    only look for the smallest."""
    cost: Sequence[int] = ()

    def facts(self, cap: int) -> str:
        more = [f"spans({c}, {p}, {self.size[p]}, {v})." for (c, p), v in zip(self.links, self.cost, strict=True)]
        return " ".join([C.Graph.facts(self, cap)] + more)

    def reference(self, cap: int) -> "CostReference":
        return CostReference(self, cap)


class ByCost(D.BySpan):
    def closest(self, x: int, least: int = 1) -> Optional[Tuple[int, int]]:
        ps = D.eligible(self.g, self.cap, x)
        if ps:
            p = min(ps, key=lambda q: self.span[x, q])
            return p, self.g.size[p]
        return C.Reference.closest(self, x, 2) if least == 2 else None


class CostReference(D.SpanReference):
    def __init__(self, g: CostGraph, cap: int) -> None:
        C.Reference.__init__(self, g, cap)
        self.by_span = ByCost(g, cap, {link: v for link, v in zip(g.links, g.cost, strict=True)})

    def edges(self):
        return [lambda x: (e := self.by_span.closest(x)) and e != self.closest(x, 2)]


def with_costs(g: C.Graph, cost: Sequence[int]) -> CostGraph:
    return CostGraph(g.name, g.names, g.links, g.source, g.relabel, cost=cost)
