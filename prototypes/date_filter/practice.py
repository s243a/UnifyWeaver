#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""The practice numbers: ten-fold, on 336 used sentences. The rules were changed after reading these, so they flatter Prolog."""
import json
import os

import numpy as np

import arms

HERE = os.path.dirname(os.path.abspath(__file__))
NATURAL = 99, 984     # how many of the 1,083 used statements had years that disagree, and how many didn't


def rows():
    out = [json.loads(x) for x in open(f'{HERE}/run/practice.jsonl')]
    return [dict(x, right=x['A'] == 'yes') for x in out if x['A'] != 'broken']


def main():
    R = rows()
    y = np.array([x['right'] for x in R], float)
    mixed = np.array([x['all'] == 0 for x in R])
    weight = np.where(mixed, NATURAL[0] / mixed.sum(), NATURAL[1] / (~mixed).sum())
    fold, lost = np.random.default_rng(0).permutation(len(R)) % 10, {}
    print(f'{len(R)} statements, {mixed.sum()} with years that disagree; {int(y.sum())} right')
    for a in arms.ARMS:
        p = np.zeros(len(R))
        for k in range(10):
            w = arms.fit([x for x, f in zip(R, fold) if f != k], a)
            p[fold == k] = arms.chance([x for x, f in zip(R, fold) if f == k], a, w)
        lost[a] = arms.loss(p, y)
        line = f'{a:12}'
        for name, m, u in (('natural mix', mixed | True, weight), ('years disagree', mixed, weight * 0 + 1)):
            t = np.sort(p[m & (y == 1)])
            c = t[int(.1 * len(t))]
            line += f'  {name}: log loss {np.average(lost[a][m], weights=u[m]):.3f}, wrong ones shown with 90% of the right ones {np.average(p[m & (y == 0)] >= c, weights=u[m & (y == 0)]):.0%}'
        print(line)
    for a, b in (('cheap', 'model'), ('prolog', 'model'), ('both', 'cheap')):
        d = lost[b] - lost[a]
        e = d[mixed]
        print(f'{a} over {b}: natural mix {np.average(d, weights=weight):+.3f}; years disagree {e.mean():+.3f} (standard error {e.std() / len(e) ** .5:.3f})')


if __name__ == '__main__':
    main()
