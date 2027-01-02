#!/usr/bin/env python3
"""Public examples: which of its English parents does Simple English Wikipedia keep for a category?

See "Examples to learn from" in docs/proposals/PARENT_SOFTMAX_DESIGN.md. Only the links of the two slices in this
repository are read. Nothing here looks at a feature or a rule.

    python3 public_examples.py            prints the totals
    python3 public_examples.py OUT.jsonl  writes one line for each example, without features
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

DATA = Path(__file__).resolve().parents[2] / "data" / "benchmark"
ENGLISH, SIMPLE = "wide_enwiki", "wide_simplewiki"

# Labels for editors. They say nothing about a category's subject. Fixed in the design, before any score. Underscores and
# runs of spaces become one space, and capitals don't matter.
HOUSEKEEPING = re.compile(r"(Categories requiring diffusion|Container categories)$"
                          r"|(Templates?|Wikipedia|Wikipedians|Articles|Pages|Commons)\b"
                          r"|.*\b(hidden|tracking) categories\b", re.I)


def plain(name):
    return " ".join(name.replace("_", " ").split())


def housekeeping(name):
    return HOUSEKEEPING.match(plain(name)) is not None


def read(slice_name):
    """child -> its parents, each once and in file order."""
    up = defaultdict(dict)
    with open(DATA / slice_name / "category_parent.tsv", encoding="utf-8") as f:
        if next(f).split() != ["child", "parent"]:
            raise SystemExit("the slice has another header")
        for line in f:
            child, parent = line.rstrip("\n").split("\t")
            up[child][parent] = None
    return {c: list(p) for c, p in up.items()}


def examples(english, simple):
    """[{category, candidates, kept}], sorted by category. Simple English keeps some of the candidates, and not all."""
    there = set(simple) | {p for ps in simple.values() for p in ps}
    out = []
    for c in sorted(set(english) & set(simple)):
        if housekeeping(c):
            continue
        cand = [p for p in english[c] if p != c and p in there and not housekeeping(p)]
        kept = [p for p in cand if p in set(simple[c])]
        if 0 < len(kept) < len(cand):
            out.append({"category": c, "candidates": sorted(cand), "kept": sorted(kept)})
    return out


def groups(rows):
    """Examples that share a candidate belong together. Each group is named by its first category."""
    root = {}

    def find(a):
        while root.setdefault(a, a) != a:
            root[a] = root[root[a]]
            a = root[a]
        return a
    for r in rows:
        for p in r["candidates"]:
            a, b = find(("child", r["category"])), find(("parent", p))
            root[a] = b
    first = {}
    for r in rows:
        first.setdefault(find(("child", r["category"])), r["category"])        # rows are sorted
    return [first[find(("child", r["category"]))] for r in rows]


def side(group):
    """A third of the groups are for the test, by a hash of the name."""
    return "test" if int(hashlib.sha256(group.encode()).hexdigest(), 16) % 3 == 0 else "fit"


def build():
    rows = examples(read(ENGLISH), read(SIMPLE))
    for r, g in zip(rows, groups(rows)):
        r.update(group=g, side=side(g))
    return rows


def totals(rows):
    size = Counter(r["group"] for r in rows)
    return {"examples": len(rows), "exactly one kept": sum(len(r["kept"]) == 1 for r in rows),
            "candidates per example": dict(sorted(Counter(len(r["candidates"]) for r in rows).items())),
            "groups": len(size), "largest groups": sorted(size.values(), reverse=True)[:4],
            "fit": sum(r["side"] == "fit" for r in rows), "test": sum(r["side"] == "test" for r in rows),
            "test groups": len({r["group"] for r in rows if r["side"] == "test"})}


if __name__ == "__main__":
    got = build()
    print(json.dumps(totals(got), indent=1))
    if len(sys.argv) > 1:
        with open(sys.argv[1], "x", encoding="utf-8") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in got)
