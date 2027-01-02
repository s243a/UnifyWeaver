# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""The arms of PLAN.md: each is a logistic fit with a ridge, on the signs that it may see. A row is right if the readers say yes."""
import math

import numpy as np

SUMS = ('all', 'near', 'near_far', 'far', 'many')
# the scores of the language model: on the statement, on the swapped one, and on both again in the sentence's unit
ARMS = {'model': ('asked', 'swapped'), 'converted': ('asked_conv', 'swapped_conv'), 'sums': SUMS, 'cheap': ('asked_conv', 'swapped_conv', *SUMS),
        'both': ('asked_conv', 'swapped_conv', *SUMS, 'prolog')}
SCORES = 'asked', 'swapped', 'asked_conv', 'swapped_conv'
RIDGE, LEAST = 1.0, .001


def fits(way, n, lo, hi):
    """1 if every size between the bounds is more (or less) than n, -1 if none is, 0 if it can't be told."""
    more = 1 if lo >= n else -1 if hi <= n else 0
    return more if way == 'more' else -more


def sums(x, amounts):
    """What can be told without rules about whose amount it is. amounts: from read.py."""
    some = sorted((abs(f - x['thing']), f, fits(x['way'], x['n'], lo, hi)) for f, _, d, lo, hi, *_ in amounts if d == x['dim'])
    every, (far, _, near) = {a for *_, a in some}, some[0]
    return {'all': every.pop() if len(every) == 1 else 0, 'near': near, 'near_far': round(near / (1 + far / 5), 4), 'far': round(math.log1p(far) / 3, 4), 'many': round(math.log(len(some)), 4)}


def features(x, arm):
    """Prolog's answer is two signs, yes and no, and unknown is neither."""
    v = [1.0]
    for k in ARMS[arm]:
        v += [float(x[k] == 'yes'), float(x[k] == 'no')] if k == 'prolog' else [x[k] / 5 if k in SCORES else float(x[k])]
    return v


def fit(rows, arm, ridge=RIDGE):
    X, y = np.array([features(x, arm) for x in rows]), np.array([x['right'] for x in rows], float)
    w, R = np.zeros(X.shape[1]), ridge * np.eye(X.shape[1])
    R[0, 0] = 1e-6
    for _ in range(100):
        p = 1 / (1 + np.exp(-X @ w))
        step = np.linalg.solve((X * (p * (1 - p))[:, None]).T @ X + R, X.T @ (y - p) - R @ w)
        w += step
        if abs(step).max() < 1e-9:
            return w
    raise ValueError('no fit')


def chance(rows, arm, w):
    """Never below LEAST or above 1 - LEAST."""
    return np.clip(1 / (1 + np.exp(-np.array([features(x, arm) for x in rows]) @ w)), LEAST, 1 - LEAST)


def loss(p, y):
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def keeping(p, y, share=.9):
    """The highest cutoff at which at least this share of the right ones is shown."""
    return float(np.sort(p[y == 1])[::-1][math.ceil(share * y.sum() - 1e-9) - 1])


def shown(p, y, cut):
    """(share of the right ones, share of the others) at or above the cutoff"""
    return float((p[y == 1] >= cut).mean()), float((p[y == 0] >= cut).mean())
