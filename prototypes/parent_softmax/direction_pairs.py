#!/usr/bin/env python3
"""Pairs of categories that the direction layer learns from and is tested on. Links only, no encoder.

See docs/proposals/PARENT_DIRECTION_AND_INTRO_PLAN.md. Every category that the public examples use is left out of both sides.
Three in ten of the others are for the test, by a hash of the name, and a pair never mixes the two sides.

    python3 direction_pairs.py      prints the totals
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict, deque

import public_examples as pe

HOPS = 4
KINDS = ("parent", "2 up", "3 up", "4 up", "sibling", "unrelated")


def number(*words):
    return int(hashlib.sha256("\n".join(words).encode()).hexdigest(), 16)


def side(name):
    return "test" if number("direction", name) % 10 < 3 else "fit"


def clean(up):
    """child -> parents, without labels for editors and links to itself."""
    return {c: [p for p in ps if p != c and not pe.housekeeping(p)] for c, ps in up.items() if not pe.housekeeping(c)}


def above(up, c, hops=HOPS):
    """{category: fewest steps up to it}, with c itself at 0."""
    seen, queue = {c: 0}, deque([c])
    while queue:
        x = queue.popleft()
        if seen[x] < hops:
            for p in up.get(x, ()):
                if p not in seen:
                    seen[p] = seen[x] + 1
                    queue.append(p)
    return seen


def pairs(up, held):
    """[{child, other, kind, group}]. At most one of each kind for a child, chosen by a hash. The group is its chosen parent.

    Two categories that lie above each other, as in a loop, are never a pair: neither direction is right there."""
    up = clean(up)
    names = sorted((set(up) | {p for ps in up.values() for p in ps}) - set(held))
    here = {s: [n for n in names if side(n) == s] for s in ("fit", "test")}
    free, up_from, down = set(names), {n: above(up, n) for n in names}, defaultdict(list)
    for c, ps in up.items():
        for p in ps:
            down[p].append(c)
    out = []
    for c in names:
        mine, same = up_from[c], side(c)
        fits = lambda x: x in free and side(x) == same and x != c
        first = lambda xs, kind: min(xs, key=lambda x: (number(kind, c, x), x), default=None)
        level = {h: [x for x, k in mine.items() if k == h and fits(x) and c not in up_from[x]] for h in range(1, HOPS + 1)}
        parent = first(level[1], "parent")
        if parent is None:
            continue
        add = lambda x, kind: x is not None and out.append({"child": c, "other": x, "kind": kind, "group": parent})
        add(parent, "parent")
        for h in range(2, HOPS + 1):
            add(first(level[h], f"{h} up"), f"{h} up")
        add(first([s for s in down[parent] if fits(s) and s not in mine and c not in up_from[s]], "sibling"), "sibling")
        pool, near = here[same], {x for x, k in mine.items() if k <= 2}
        start = number("unrelated", c) % len(pool)
        for i in range(len(pool)):
            x = pool[(start + i) % len(pool)]
            if x not in mine and c not in up_from[x] and not near & {y for y, k in up_from[x].items() if k <= 2}:
                add(x, "unrelated")
                break
    return out


def build():
    rows = pe.build()
    held = {r["category"] for r in rows} | {p for r in rows for p in r["candidates"]}
    return pairs(pe.read(pe.ENGLISH), held)


def totals(rows):
    out = {}
    for s in ("fit", "test"):
        mine = [r for r in rows if side(r["child"]) == s]
        out[s] = {"children": len({r["child"] for r in mine}), "groups": len({r["group"] for r in mine}),
                  **{k: Counter(r["kind"] for r in mine)[k] for k in KINDS}}
    return out


if __name__ == "__main__":
    print(json.dumps(totals(build()), indent=1))
