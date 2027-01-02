#!/usr/bin/env python3
"""Pairs of categories that the direction layer learns from and is tested on. Links only, no encoder.

See docs/proposals/PARENT_DIRECTION_AND_INTRO_PLAN.md. Every category that the public examples use is left out of both sides, and
so is any other whose name has the same family as one of those. A family is the name without its numbers, months and capitals, so
"1950s in robotics" and "1960s in robotics" are one. Three in ten families are for the test, by a hash, and a pair never mixes the
two sides.

    python3 direction_pairs.py      prints the totals
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from collections import Counter, defaultdict, deque
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "pearltrees_parent_rules")]
import public_examples as pe  # noqa: E402
import softmax as sm  # noqa: E402
from parent_rules import clean_title  # noqa: E402

HOPS = 4                # the furthest step up that is learned. What lies above what is followed all the way
KINDS = ("parent", "2 up", "3 up", "4 up", "sibling", "unrelated")


def number(*words):
    return int(hashlib.sha256("\n".join(words).encode()).hexdigest(), 16)


MONTHS = re.compile(r"\b(january|february|march|april|may|june|july|august|september|october|november|december)\b")


def family(name):
    """What stays of a name, as the encoder gets it, without what only says when or which number."""
    t = re.sub(r"\d+(st|nd|rd|th|s)?", "#", clean_title(pe.plain(name)).casefold())
    return " ".join(re.findall(r"[\w#]+", MONTHS.sub("#", t)))


def side(name):
    return "test" if number("direction", family(name)) % 10 < 3 else "fit"


def clean(up):
    """child -> parents, without labels for editors and links to itself."""
    return {c: [p for p in ps if p != c and not pe.housekeeping(p)] for c, ps in up.items() if not pe.housekeeping(c)}


def above(up, c):
    """{category: fewest steps up to it} for everything above c, however far, with c itself at 0."""
    seen, queue = {c: 0}, deque([c])
    while queue:
        x = queue.popleft()
        for p in up.get(x, ()):
            if p not in seen:
                seen[p] = seen[x] + 1
                queue.append(p)
    return seen


def pairs(up, held):
    """[{child, other, kind, group}]. At most one of each kind for a child, chosen by a hash. The group is its chosen parent.

    Two categories that lie above each other, in a loop of any length, are never a pair: neither direction is right there. A sibling
    or an unrelated category lies neither above nor below the child, at any distance. "Unrelated" means only that it's far off in
    this graph. Two names that read the same to the encoder are never a pair either."""
    up, barred = clean(up), {family(h) for h in held}
    names = sorted(n for n in set(up) | {p for ps in up.values() for p in ps} if family(n) not in barred)
    sides = {n: side(n) for n in names}
    here = {s: [n for n in names if sides[n] == s] for s in ("fit", "test")}
    free, up_from, down = set(names), {n: above(up, n) for n in names}, defaultdict(list)
    for c, ps in up.items():
        for p in ps:
            down[p].append(c)
    out = []
    for c in names:
        mine, same = up_from[c], sides[c]
        said = clean_title(pe.plain(c)).casefold()
        fits = lambda x: x in free and sides[x] == same and clean_title(pe.plain(x)).casefold() != said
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
            if fits(x) and x not in mine and c not in up_from[x] and not near & {y for y, k in up_from[x].items() if k <= 2}:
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
        by = {k: [r for r in mine if r["kind"] == k] for k in KINDS}
        out[s] = {"children": len({r["child"] for r in mine}), "families": len({family(r["child"]) for r in mine}),
                  **{k: {"pairs": len(v), "parents": len({r["group"] for r in v}),
                         "effective parents": round(sm.effective([r["group"] for r in v]), 1) if v else 0} for k, v in by.items()}}
    return out


if __name__ == "__main__":
    print(json.dumps(totals(build()), indent=1))
