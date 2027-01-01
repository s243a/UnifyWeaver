#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""The language model says that a sentence supports a statement. Does Prolog's direction tell when that is the wrong way round?

    python3 direction_arms.py try       # on the judged sentences of ../topic_gates: trained on some actions, tried on the others
    python3 direction_arms.py train     # run/trained.json

One item is a sentence with one of its two statements, "X beat at least one of the countries" or "at least one of the countries beat X". Every arm sums a few signs:

    one        the model's score of the statement
    model      and its score of the reverse, and how far the statement is ahead: the model checks itself
    order      and the plain word order, with "by" and "was" turning it round
    prolog     model, and whether Prolog reads this direction, the reverse, or both
    all        order and prolog
    kinds      prolog, and whether the other party is surely or likely of the right kind

A cutoff is fixed in practice so that KEEP of the right statements are kept.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, f'{HERE}/../topic_gates']
import gates  # noqa: E402
import actions  # noqa: E402

OTHER, ARMS, KEEP, PULL = gates.gate.OTHER, ('one', 'model', 'order', 'prolog', 'all', 'kinds'), .9, 1.


def sure(row, way):
    return any(gates.gate.level(x) in ('right', 'likely') for x in row[way])


def signs(row, way, arm):
    this, back = row['model'][way] / 3, row['model'][OTHER[way]] / 3
    out = [1., this]
    if arm != 'one':
        out += [back, max(this - back, 0.)]
    if arm in ('order', 'all'):
        says, passive = row['order'][0] * (1 if way == 'by' else -1), row['order'][1]
        out += [float(says > 0), float(says < 0), float(says > 0 and passive), float(says < 0 and passive)]
    if arm in ('prolog', 'all', 'kinds'):
        here, there = bool(row[way]), bool(row[OTHER[way]])
        out += [float(here), float(there), float(here and there)]
    if arm == 'kinds':
        out += [float(sure(row, way)), float(sure(row, OTHER[way]))]
    return out


def matrix(some, arm):
    return np.array([signs(r, w, arm) for r, w in some])


def fit(x, y):
    return gates.fit(x, y.astype(float), ['start'] * x.shape[1], PULL, PULL)


def items(rows):
    """Every statement with a label, also those that Prolog doesn't read that way round. An unsure one says nothing."""
    return [(r, w) for r in rows for w in gates.WAYS if r['label'][w] != 'unsure']


def right(some):
    return np.array([r['label'][w] == 'yes' for r, w in some])


def reversed_(some):
    """The statements that are wrong while their reverse is right."""
    return np.array([r['label'][w] == 'no' and r['label'][OTHER[w]] == 'yes' for r, w in some])


def cross(some, arm, seed, parts=10):
    """The log odds of every item, by numbers that never saw its action."""
    x, y, f, out = matrix(some, arm), right(some), gates.folds(some, parts, seed), np.zeros(len(some))
    for i in range(parts):
        out[f == i] = x[f == i] @ fit(x[f != i], y[f != i])
    return out


def cutoff(z, y):
    return float(np.quantile(z[y], 1 - KEEP))


def practice():
    order = actions.read(f'{HERE}/run/practice_order.json')
    return [{**r, 'order': order[f"{r['pair']} {r['sentence']}"]} for w in ('practice', 'test') for r in gates.rows(w)]


def attempt():
    some = items(practice())
    y, back, seen = right(some), reversed_(some), {}
    print(len(some), 'statements,', y.sum(), 'right,', back.sum(), 'the wrong way round')
    for a in ARMS:
        z = cross(some, a, 1)
        seen[a] = gates.loss(z, y)
        t = cutoff(z, y)
        print(f'{a:7} log loss {seen[a].mean():.4f}; with {KEEP:.0%} of the right kept, accepted the wrong way round {(z[back] >= t).mean():.1%}, other wrong ones {(z[~y & ~back] >= t).mean():.1%}')
    for b, a in (('prolog', 'model'), ('all', 'order'), ('order', 'model'), ('kinds', 'prolog'), ('model', 'one')):
        low, high = gates.interval(seen[a] - seen[b], some)
        print(f'  {b} over {a}: log loss lower by {(seen[a] - seen[b]).mean():+.4f} ({low:+.4f} to {high:+.4f})')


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
