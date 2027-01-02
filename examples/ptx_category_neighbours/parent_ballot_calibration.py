#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""How often would parent_ballot.py find a difference that isn't there, or miss one that is, when answers
hang together? Made-up answers on the real draw: no title and no judgment. CPU, about half a minute:

    python3 examples/ptx_category_neighbours/parent_ballot_calibration.py > results/parent_ballot_calibration.json

What decides an answer is a sum of normal numbers: a part that all judges share for one item, of which ``share``
is common to the items that hang together, a part of the judge's own, and the lean towards one rule. An answer
is "same" when the sum is near 0. An item is decided if both judges name the same rule. The kinds of hanging together:

    none       every item for itself
    linked     items joined by a link
    near       items joined by a link or a common parent with at most 32 children
    topics     10 topics of 30 items, each item wholly in one
    packets    the items that one judge gets in one packet, for each judge apart
"""

import json

import numpy as np
import parent_ballot as P

RUNS, SEED = 4000, 0
KINDS = [("none", 0.0), ("linked", 0.3), ("linked", 0.6), ("near", 0.3), ("near", 0.6), ("topics", 0.1), ("topics", 0.2),
         ("packets", 0.1), ("packets", 0.3)]
LEANS = {"none": 0.0, "60%": 0.6, "65%": 0.65, "70%": 0.7, "75%": 0.75}
JUDGE, SAME = 0.5, (0.25, 0.8)                          # the judge's own part; how near to 0 is "same"


def smooth(square):
    """Rows that turn independent numbers into ones shared by what is near, each of variance 1."""
    return square / np.sqrt(square.sum(1, keepdims=True))


def answers(rng, kind, share, lean, n, squares, same, runs=RUNS):
    """Two judges' answers for ``runs`` made-up tests: 1, -1 or 0."""
    alone = rng.normal(size=(runs, n))
    if kind in squares:
        alone = np.sqrt(1 - share) * alone + np.sqrt(share) * rng.normal(size=(runs, n)) @ smooth(squares[kind]).T
    elif kind == "topics":
        alone = np.sqrt(1 - share) * alone + np.sqrt(share) * rng.normal(size=(runs, 10))[:, np.arange(n) % 10]
    out = []
    for _ in range(2):
        own = rng.normal(size=(runs, n))
        if kind == "packets":
            packet = rng.permutation(n) % 8
            own = np.sqrt(1 - share) * own + np.sqrt(share) * rng.normal(size=(runs, 8))[:, packet]
        y = alone + np.sqrt(JUDGE) * own + lean
        out.append(np.sign(y) * (abs(y) > same))
    return out


def tried(rng, kind, share, lean, n, squares, same, runs=RUNS):
    """(decided, won) of each made-up test."""
    a, b = answers(rng, kind, share, lean, n, squares, same, runs)
    return ((a == b) & (a != 0)).sum(1), ((a == b) & (a > 0)).sum(1)


def lean_for(share_won, n, squares, same):
    """The lean at which that share of the decided items is won."""
    low, high = 0.0, 3.0
    for _ in range(25):
        mid = (low + high) / 2
        m, w = tried(np.random.default_rng(SEED), "none", 0, mid, n, squares, same, 400)
        low, high = (mid, high) if w.sum() / m.sum() < share_won else (low, mid)
    return mid


def main():
    g = P.C.load(P.DATA)
    drawn = P.draw(P.pool(g, set(P.C.load(P.OTHER).names))[0])
    n = len(drawn)
    squares = {"linked": P.near(g, drawn, 0).astype(float), "near": P.near(g, drawn).astype(float)}
    rng, rows = np.random.default_rng(SEED), []
    p = np.array([P.B.sign_test(m, 0)["wins_needed"] or m + 1 for m in range(n + 1)])
    for same in SAME:
        leans = {k: lean_for(v, n, squares, same) if v else 0.0 for k, v in LEANS.items()}
        for kind, share in KINDS:
            row = {"same_when_under": same, "kind": kind, "share": share}
            for name, lean in leans.items():
                m, w = tried(rng, kind, share, lean, n, squares, same)
                most, enough = np.maximum(w, m - w), m >= P.FLOOR
                row[name] = {"clear": round(float((enough & (most >= P.CLEAR * m - 1e-9)).mean()), 4),
                             "by_the_sign_test": round(float((enough & (most >= p[m])).mean()), 4),
                             "decided": round(float(m.mean()), 1)}
            rows.append(row)
    print(json.dumps({"kind": "parent_ballot_calibration", "runs": RUNS, "seed": SEED, "items": n, "judge": JUDGE,
                      "numpy": np.__version__, "clear_at": P.CLEAR, "floor": P.FLOOR,
                      "most_false": max(r["none"]["clear"] for r in rows), "rows": rows}, indent=1))


if __name__ == "__main__":
    main()
