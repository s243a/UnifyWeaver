#!/usr/bin/env python3
"""How close a category is to the other things that a parent holds. See docs/proposals/PARENT_CONTENT_FEATURE_PLAN.md.

    content = 1 - mean over s of cosine(category, s),   s = the parent's other direct subcategories

Nothing of the category that's being placed may be among them: not itself, nothing that can be reached below it in the full
graph, and nothing that reads the same as one of those. They're taken out before any are chosen, and for every parent alike.
"""
from __future__ import annotations

import hashlib
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "pearltrees_parent_rules")]
import parent_rules as rules  # noqa: E402
from public_examples import housekeeping  # noqa: E402

MOST, LEAST = 64, 2             # names used for one parent, and the fewest that count as content
ORDER = "parent-content-1\n"    # fixed, so the choice has no order of the file and no size in it


def reads(title):
    """What two names have in common when they read the same."""
    return rules.clean_title(title).casefold()


def rank(title):
    return hashlib.sha256((ORDER + reads(title)).encode()).hexdigest()


class Down:
    """The links from a category to its direct subcategories, from a `category_pool.Graph`."""

    def __init__(self, graph):
        self.names, n = graph.names, len(graph.names)
        size = sum(len(ps) for ps in graph.up.values())
        child, parent = np.empty(size, np.int32), np.empty(size, np.int32)
        at = 0
        for c, ps in graph.up.items():
            child[at:at + len(ps)], parent[at:at + len(ps)] = c, ps
            at += len(ps)
        order = np.argsort(parent, kind="stable")
        self.child, self.start = child[order], np.zeros(n + 1, np.int64)
        np.cumsum(np.bincount(parent, minlength=n), out=self.start[1:])
        first, self.alike = {}, defaultdict(set)        # name as it reads -> every category that reads so, if several do
        for i, t in enumerate(self.names):
            j = first.setdefault(reads(t), i)
            if j != i:
                self.alike[reads(t)] |= {i, j}

    def children(self, i):
        return self.child[self.start[i]:self.start[i + 1]]

    def under(self, i):
        """True for the category and for all that can be reached below it. Loops end, since nothing is visited twice."""
        seen = np.zeros(len(self.names), bool)
        seen[i], todo = True, np.array([i])
        while len(todo):
            a, n = self.start[todo], self.start[todo + 1] - self.start[todo]
            at = np.repeat(a - np.r_[0, np.cumsum(n)[:-1]], n) + np.arange(n.sum())
            below = np.unique(self.child[at])
            todo = below[~seen[below]]
            seen[todo] = True
        return seen

    def others(self, parent, barred):
        """Names of the parent's subcategories that may be used, each once as it reads, in the fixed order. `barred` is
        what `under` gave for the category that's being placed."""
        out = {}
        for s in self.children(parent):
            t = self.names[s]
            if s == parent or barred[s] or housekeeping(t) or any(barred[j] for j in self.alike.get(reads(t), ())):
                continue
            out[reads(t)] = min(t, out.get(reads(t), t))
        return sorted(out.values(), key=rank)


def rosters(down, category, parents):
    """For each parent (the names to use, how many there were to choose from)."""
    barred = down.under(category)
    out = []
    for p in parents:
        names = down.others(p, barred)
        out.append((names[:MOST], len(names)))
    return out


class Encoder:
    """Each text is encoded once and alone. `near` is the plain cosine."""

    def __init__(self, encode):
        self.encode, self.seen = encode, {}

    def unit(self, text):
        if text not in self.seen:
            v = rules.checked(self.encode(text))
            self.seen[text] = np.array(v) / math.sqrt(math.fsum(x * x for x in v))
        return self.seen[text]

    def near(self, category, other):
        a, b = self.unit("query: " + rules.clean_title(category)), self.unit("passage: " + rules.clean_title(other))
        return math.fsum(a * b)


def distance(encoder, category, names, stand_in):
    """(the feature, whether the distance between the two names had to stand in for it)."""
    if len(names) < LEAST:
        return stand_in, True
    return round(1 - math.fsum(encoder.near(category, s) for s in names) / len(names), rules.DECIMALS), False
