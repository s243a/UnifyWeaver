#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""The practice numbers: ten-fold, on two sets of used sentences. The rules were changed after reading both, so they flatter Prolog.

run/second_untouched.txt is the fairer one: the second set before any rule was changed for it, with weights from the first."""
import json
import os

import numpy as np

import arms

HERE = os.path.dirname(os.path.abspath(__file__))
NATURAL = 99 + 161, 984 + 2002     # how many of the used statements had years that disagree, and how many didn't


def rows():
    out = [json.loads(x) for x in open(f'{HERE}/run/practice.jsonl')]
    return [dict(x, right=x['A'] == 'yes') for x in out if x['A'] != 'broken' and x.get('B', x['A']) == x['A']]          # where two readers differ, none


def weights(R):
    mixed = np.array([x['years'] == 0 for x in R])
    return np.where(mixed, NATURAL[0] / mixed.sum(), NATURAL[1] / (~mixed).sum())


def main():
    R = rows()
    import result
    y = np.array([x['right'] for x in R], float)
    mixed = np.array([x['years'] == 0 for x in R])
    weight = weights(R)
    fold, lost = np.random.default_rng(0).permutation(len(R)) % 10, {}
    print(f'{len(R)} statements, {mixed.sum()} with years that disagree; {int(y.sum())} right')
    for a in arms.ARMS:
        p = np.zeros(len(R))
        for k in range(10):
            w = arms.fit([x for x, f in zip(R, fold) if f != k], a)
            p[fold == k] = arms.chance([x for x, f in zip(R, fold) if f == k], a, w)
        lost[a] = arms.loss(p, y)
        line = f'{a:7}'
        for name, m, u in (('natural mix', mixed | True, weight), ('years disagree', mixed, weight * 0 + 1)):
            c = result.keeping(p[m], y[m], .9, u[m])
            line += f'  {name}: log loss {np.average(lost[a][m], weights=u[m]):.3f}, wrong ones shown with 90% of the right ones {np.average(p[m & (y == 0)] >= c, weights=u[m & (y == 0)]):.0%}'
        print(line)
    for a, b in (('cheap', 'model'), ('both', 'model'), ('both', 'cheap'), ('direct', 'cheap'), ('tree', 'cheap'), ('logic', 'tree')):
        d = lost[b] - lost[a]
        e = d[mixed]
        print(f'{a} over {b}: natural mix {np.average(d, weights=weight):+.3f}; years disagree {e.mean():+.3f} (standard error {e.std() / len(e) ** .5:.3f})')


if __name__ == '__main__':
    main()
