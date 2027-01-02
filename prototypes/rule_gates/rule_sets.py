#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""Can the error of a set of rules be foreseen from which rules are in it?

    python3 rule_sets.py PRACTICE.json          # trained on some actions, tried on the others
    python3 rule_sets.py new                    # after the test: the frozen gate on the new sentences, a description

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


def drawn(rng, sets=60):
    return [frozenset(gate.RULES)] + [frozenset(rng.sample(gate.RULES, rng.randint(3, 11))) for _ in range(sets)]


def look(rows, p, flat, seen):
    for s in seen:
        for r, w, y in gate.items([only(r, s) for r in rows]):
            if r[w]:
                seen[s].append((1 - gate.chance(p, r, w), 1 - y, 1 - gate.chance(flat, r, w)))


def main(practice, parts=4):
    rng = random.Random(0)
    if practice == 'new':
        import result
        errors, votes = result.load('run/trained.json')['errors'], result.judge.settled(*result.unpack(result.load('run/votes.json')))
        seen = {s: [] for s in drawn(rng)}
        look(result.labelled(result.rows(result.load('frozen.json')), votes), errors['gate'], errors['one rate for all'], seen)
        return say(seen)
    rows = json.load(open(practice))
    actions = sorted({r['relation'] for r in rows})
    rng.shuffle(actions)
    seen = {s: [] for s in drawn(rng)}
    for i in range(parts):
        away = set(actions[i::parts])
        near = [r for r in rows if r['relation'] not in away]
        look([r for r in rows if r['relation'] in away], gate.error(near, gate.learn(near), 'none'), gate.error(near, None, 'none'), seen)
    return say(seen)


def say(seen):
    table = [(*map(statistics.mean, zip(*v)), len(v)) for v in seen.values() if len(v) >= 40]
    print(len(table), 'sets that read at least 40 sentences one way or the other')
    print(f"wrong answers: from {min(b for _, b, *_ in table):.0%} to {max(b for _, b, *_ in table):.0%} of what a set reads, all 12 rules {table[0][1]:.0%}")
    print(f"foreseen from the rules: off by {statistics.mean(abs(a - b) for a, b, *_ in table):.1%} on average, correlation {statistics.correlation([a for a, *_ in table], [b for _, b, *_ in table]):.2f}")
    print(f"one rate for every set:  off by {statistics.mean(abs(c - b) for _, b, c, _ in table):.1%}")


if __name__ == '__main__':
    main(*sys.argv[1:])
