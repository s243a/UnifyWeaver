#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""Can the error of a set of rules be foreseen from which rules are in it?

    python3 rule_sets.py PRACTICE.json

For sets of rules drawn by chance: the share of wrong answers among those that the set gives, on actions the gates never
saw, against what the gates foresee for them. A sentence that the set doesn't read is counted apart and is no error.
"""
import json
import random
import statistics
import sys

import gate


def only(row, some):
    return {**row, **{w: [x for x in row[w] if x[0] in some and x[1] in some] for w in gate.WAYS}}


def main(practice, sets=60, parts=4):
    rows = json.load(open(practice))
    actions, rng = sorted({r['relation'] for r in rows}), random.Random(0)
    rng.shuffle(actions)
    drawn = [frozenset(gate.RULES)] + [frozenset(rng.sample(gate.RULES, rng.randint(3, 11))) for _ in range(sets)]
    seen = {s: [] for s in drawn}
    for i in range(parts):
        away = set(actions[i::parts])
        near = [r for r in rows if r['relation'] not in away]
        gates = gate.learn(near)
        p = gate.error(near, gates, 'none')
        flat = 1 - gate.chance(gate.error(near, None, 'none'), near[0], 'by')
        for s in drawn:
            for r, w, y in gate.items([only(r, s) for r in rows if r['relation'] in away]):
                if r[w]:
                    seen[s].append((1 - gate.chance(p, r, w), 1 - y, flat))
    table = [(statistics.mean(a for a, *_ in v), statistics.mean(b for _, b, _ in v), statistics.mean(c for *_, c in v), len(v)) for v in seen.values() if len(v) >= 40]
    print(len(table), 'sets that read at least 40 sentences one way or the other')
    print(f"wrong answers: from {min(b for _, b, *_ in table):.0%} to {max(b for _, b, *_ in table):.0%} of what a set reads, all 12 rules {table[0][1]:.0%}")
    print(f"foreseen from the rules: off by {statistics.mean(abs(a - b) for a, b, *_ in table):.1%} on average, correlation {statistics.correlation([a for a, *_ in table], [b for _, b, *_ in table]):.2f}")
    print(f"one rate for every set:  off by {statistics.mean(abs(c - b) for _, b, c, _ in table):.1%}")


if __name__ == '__main__':
    main(*sys.argv[1:])
