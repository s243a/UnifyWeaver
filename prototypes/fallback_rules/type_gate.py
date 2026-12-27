#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""When is a pronoun's attention strong enough to overrule the parser's type? A one-input gate, learned.

python type_gate.py run/type_conflicts.jsonl
Each row is a name that a pronoun points at and whose type speaks against the pronoun. "link right" was labelled by
Claude without seeing the attention. The gate is fitted on "fit" and checked on "test".
"""
import json
import sys

import numpy as np


def logit(p):
    p = np.clip(p, 1e-3, 1 - 1e-3)
    return np.log(p / (1 - p))


def fit(x, y, ridge=0.1):
    """Bias and slope of sigmoid(bias + slope * x), by Newton's method."""
    X, w, r = np.c_[np.ones(len(x)), x], np.zeros(2), np.diag([1e-6, ridge])
    for _ in range(50):
        p = 1 / (1 + np.exp(-X @ w))
        w -= np.linalg.solve(X.T * (p * (1 - p)) @ X + r, X.T @ (p - y) + r @ w)
    return w


def ahead(x, y):
    """How often a right link scores above a wrong one."""
    d = x[y == 1][:, None] - x[y == 0]
    return float(((d > 0) + .5 * (d == 0)).mean())


def main():
    with open(sys.argv[1], encoding='utf-8') as f:
        rows = [json.loads(line) for line in f]
    part = {}
    for s in ('fit', 'test'):
        some = [r for r in rows if r['set'] == s]
        part[s] = [np.array([r[k] for r in some], float) for k in ('attention', 'share of nouns', 'link right')]
    w = fit(logit(part['fit'][0]), part['fit'][2])
    print(f'gate: sigmoid({w[0]:.2f} + {w[1]:.2f} * logit(attention)), even at {1 / (1 + np.exp(w[0] / w[1])):.3f}')
    for s, (a, share, y) in part.items():
        p = 1 / (1 + np.exp(-(w[0] + w[1] * logit(a))))
        print(f'\n{s}: {len(y)} conflicts, attention right in {int(y.sum())}')
        print(f'  right link ahead of wrong: attention {ahead(a, y):.2f}, share of nouns {ahead(share, y):.2f}')
        print(f'  right decisions: always attention {int(y.sum())}, always the type {int((1 - y).sum())}, the gate {int(((p > .5) == y).sum())}')
        print(f'  log loss: gate {-np.mean(np.log(np.where(y == 1, p, 1 - p))):.2f}, one fixed trust '
              f"{-np.mean(np.log(np.where(y == 1, part['fit'][2].mean(), 1 - part['fit'][2].mean()))):.2f}")
        for low, high in ((0, .5), (.5, .8), (.8, .95), (.95, 1.01)):
            m = (p >= low) & (p < high)
            print(f'  trust {low} to {min(high, 1)}: right {int(y[m].sum())} of {int(m.sum())}')
        m = share >= .8
        print(f'  the old cut-off, 80% of the attention on nouns: right {int(y[m].sum())} of {int(m.sum())}')


if __name__ == '__main__':
    main()
