#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""Does it help to know that the other party is of the right kind, on top of knowing who did it to whom?

    python3 kind_arms.py try       # on the used sentences: trained on some actions, tried on the others
    python3 kind_arms.py train     # run/trained.json

One item is a sentence with one of its two statements, as in ../direction_check. Every arm sums a few signs:

    model      the language model's score of the statement and of the reverse, and how far the statement is ahead
    direction  and whether Prolog reads this direction, the reverse, or both
    anywhere   direction, and whether any phrase but X in the sentence is of the right kind, whatever its place
    kind       direction, and what is known of the party that Prolog reads in this direction: right, likely, doubtful or wrong
    both       anywhere and kind

anywhere is the cheap rival: it needs a list of kinds, but no grammar to say who the other party is.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, f'{HERE}/../direction_check']
import direction_arms as before  # noqa: E402

gates, actions, OTHER = before.gates, before.actions, before.OTHER
items, right, reversed_, fit, cutoff, KEEP = before.items, before.right, before.reversed_, before.fit, before.cutoff, before.KEEP
ARMS, LEVELS = ('model', 'direction', 'anywhere', 'kind', 'both'), ('right', 'likely', 'doubt', 'wrong')     # "open" is left as the ordinary case
PAIRS = {'FIRST': ('kind', 'direction'), 'SECOND': ('both', 'anywhere'), 'THIRD': ('direction', 'model')}


def level(row, way):
    """The best that is known of a party that Prolog reads in this direction, or None without a reading."""
    return min((gates.gate.level(x) for x in row[way]), key=gates.gate.LEVELS.index) if row[way] else None


def signs(row, way, arm):
    out = before.signs(row, way, 'model' if arm == 'model' else 'prolog')
    if arm in ('anywhere', 'both'):
        out += [float(row['somewhere'])]
    if arm in ('kind', 'both'):
        out += [float(level(row, way) == n) for n in LEVELS]
    return out


def matrix(some, arm):
    return np.array([signs(r, w, arm) for r, w in some])


def cross(some, arm, seed, parts=10):
    """The log odds of every item, by numbers that never saw its action."""
    x, y, f, out = matrix(some, arm), right(some), gates.folds(some, parts, seed), np.zeros(len(some))
    for i in range(parts):
        out[f == i] = x[f == i] @ fit(x[f != i], y[f != i])
    return out


def practice():
    """The sentences that ../topic_gates and ../direction_check judged. Their labels are used up."""
    import direction_result
    somewhere = actions.read(f'{HERE}/run/practice_somewhere.json')
    return [{**r, 'somewhere': somewhere[f"{r['pair']} {r['sentence']}"]} for r in before.practice() + direction_result.rows()]


def attempt():
    some = items(practice())
    y, back, seen = right(some), reversed_(some), {}
    print(len(some), 'statements,', y.sum(), 'right,', back.sum(), 'the wrong way round,', (~y & ~back).sum(), 'others')
    for a in ARMS:
        z = cross(some, a, 1)
        seen[a], t = gates.loss(z, y), cutoff(z, y)
        print(f'{a:9} log loss {seen[a].mean():.4f}; with {KEEP:.0%} of the right kept, accepted {(z[back] >= t).mean():.1%} the wrong way round, {(z[~y & ~back] >= t).mean():.1%} of the others')
    for n, (b, a) in PAIRS.items():
        low, high = gates.interval(seen[a] - seen[b], some)
        print(f'  {n}, {b} over {a}: log loss lower by {(seen[a] - seen[b]).mean():+.4f} ({low:+.4f} to {high:+.4f})')
    ways = [level(r, w) for r, w in some]
    for n in gates.gate.LEVELS:
        m = np.array([w == n for w in ways])
        print(f'  the party read is {n}: {m.sum()} statements, {y[m].mean():.0%} right')


def trained():
    some = items(practice())
    y = right(some)
    return {a: {'numbers': [round(float(v), 6) for v in fit(matrix(some, a), y)], 'cutoff': round(cutoff(cross(some, a, 0), y), 6)} for a in ARMS}


def train():
    if os.path.exists(f'{HERE}/frozen.json'):
        raise SystemExit('the test is frozen')
    actions.write(f'{HERE}/run/trained.json', trained())


if __name__ == '__main__':
    {'try': attempt, 'train': train}[sys.argv[1]]()
