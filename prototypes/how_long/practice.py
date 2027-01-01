#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""The practice numbers, from run/practice.jsonl. The rules were changed after reading the mistakes of set 1. Set 2 changed nothing."""
import collections
import json
import os

import numpy as np

import arms

HERE = os.path.dirname(os.path.abspath(__file__))
SAY = {1: 'yes', -1: 'no', 0: 'unknown'}


def rows():
    with open(f'{HERE}/run/practice.jsonl') as f:
        out = [json.loads(x) for x in f]
    return [{**x, 'right': x['A'] == 'yes'} for x in out if x['A'] != 'broken' and x.get('B', x['A']) == x['A']]          # where two readers differ, none


def tenfold(R):
    fold, out = np.random.default_rng(0).permutation(len(R)) % 10, {}
    for a in arms.ARMS:
        out[a] = np.zeros(len(R))
        for k in range(10):
            w = arms.fit([x for x, f in zip(R, fold) if f != k], a)
            out[a][fold == k] = arms.chance([x for x, f in zip(R, fold) if f == k], a, w)
    return out


def report(name, R, p):
    y = np.array([x['right'] for x in R], float)
    print(f'{name}: {len(R)} statements, {int(y.sum())} right')
    for a in arms.ARMS:
        print(f'  {a:6} log loss {arms.loss(p[a], y).mean():.3f}; with 90% of the right ones shown, {arms.shown(p[a], y):.0%} of the others shown')
    for b, a in arms.COMPARED:
        d = arms.loss(p[a], y) - arms.loss(p[b], y)
        print(f'  {b} over {a}: {d.mean():+.3f} (standard error {d.std() / len(d) ** .5:.3f})')


def main():
    R = rows()
    one, two = ([x for x in R if x['set'] == k] for k in (1, 2))
    report('Weights and rules from set 1, tried on set 2', two, {a: arms.chance(two, a, arms.fit(one, a)) for a in arms.ARMS})
    report('Ten-fold on both', R, tenfold(R))
    for name, say in (('Prolog', lambda x: x['prolog']), ('the nearest length', lambda x: SAY[x['walled']])):
        c = collections.Counter((say(x), x['A']) for x in two)
        print(f'Set 2, {name}: ' + '; '.join(f"says {s}, of them {', '.join(f'{c[s, t]} {t}' for t in ('yes', 'no', 'unknown'))}" for s in ('yes', 'no', 'unknown')))


if __name__ == '__main__':
    main()
