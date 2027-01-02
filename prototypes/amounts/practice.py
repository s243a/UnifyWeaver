#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""The practice numbers, from run/practice.jsonl, which has no sentences. Set 1 is from used sentences. Set 2 is another sentence of each article.

Each row also has what was seen *before* set 2 was read, when the rules had been mended on set 1 only. Only that is a look at new sentences."""
import collections
import json
import os

import numpy as np

import arms

HERE = os.path.dirname(os.path.abspath(__file__))
COMPARED = ('converted', 'model'), ('both', 'cheap'), ('cheap', 'converted'), ('cheap', 'sums')


def rows():
    with open(f'{HERE}/run/practice.jsonl') as f:
        return [{**x, 'right': x['label'] == 'yes'} for x in map(json.loads, f) if x['label'] != 'broken']


def out_of_fold(R, arm, folds=10, times=10):
    """Mean chances from fits that saw no row of the same article."""
    names, out = sorted({x['article'] for x in R}), np.zeros(len(R))
    for t in range(times):
        part = dict(zip(names, np.random.default_rng(t).permutation(len(names)) % folds))
        mine = np.array([part[x['article']] for x in R])
        for k in range(folds):
            w = arms.fit([x for x, m in zip(R, mine) if m != k], arm)
            out[mine == k] += arms.chance([x for x, m in zip(R, mine) if m == k], arm, w) / times
    return out


def report(name, R, p):
    y = np.array([x['right'] for x in R], float)
    print(f'{name}: {len(R)} statements, {int(y.sum())} right')
    for a in arms.ARMS:
        print(f'  {a:9} log loss {arms.loss(p[a], y).mean():.3f}; with 90% of the right ones shown, {arms.shown(p[a], y, arms.keeping(p[a], y))[1]:.0%} of the others shown')
    for b, a in COMPARED:
        d = arms.loss(p[a], y) - arms.loss(p[b], y)
        print(f'  {b} over {a}: {d.mean():+.3f} (standard error {d.std() / len(d) ** .5:.3f}; with 600 statements about {d.std() / 600 ** .5:.3f})')


def main():
    R = rows()
    one, two = ([x for x in R if x['set'] == k] for k in (1, 2))
    first, then = ([{**x, **x['before']} for x in some] for some in (one, two))
    report('NEW SENTENCES: rules and weights from set 1, tried on set 2', then, {a: arms.chance(then, a, arms.fit(first, a)) for a in arms.ARMS})
    report('RESUBSTITUTION for the rules, which were then mended on set 2 too: weights from set 1, tried on set 2', two, {a: arms.chance(two, a, arms.fit(one, a)) for a in arms.ARMS})
    report('RESUBSTITUTION for the rules: ten folds by article, ten times, on both', R, {a: out_of_fold(R, a) for a in arms.ARMS})
    for k, some in ((1, one), (2, two)):
        sure = [x for x in some if x['label'] != 'unknown']
        for name, a, b in (('as asked', 'asked', 'swapped'), ("in the sentence's unit", 'asked_conv', 'swapped_conv')):
            print(f'Set {k}, "more" from "less", {name}: {sum((x[a] > x[b]) == x["right"] for x in sure)} of {len(sure)}')
        for when, said in (('now', lambda x: x['prolog']), ('before its rules were mended on set 2', lambda x: x['before']['prolog'])):
            if k == 2 or when == 'now':
                c = collections.Counter((said(x), x['label']) for x in some)
                print(f'Set {k}, amounts.pl {when}: ' + '; '.join(f"says {s}, of them {', '.join(f'{c[s, t]} {t}' for t in ('yes', 'no', 'unknown'))}" for s in ('yes', 'no', 'unknown')))


if __name__ == '__main__':
    main()
