# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""The arms: each is a logistic fit with a ridge, on the numbers it may see. A row is right if the readers say yes."""
import numpy as np

RULES = ('own', 'as_of', 'later', 'noun', 'named', 'front', 'life', 'whichever')
SURE = ('own', 'as_of', 'later')
ARMS = {'model': ('m',), 'cheap': ('m', 'c'), 'prolog': ('m', 'p'), 'both': ('m', 'c', 'p'), 'cheap_only': ('c',), 'prolog_only': ('p',)}
RIDGE = 1.0


def features(x, arm):
    v = [1.0]
    for k in ARMS[arm]:
        if k == 'm':
            v += [s / 4 for s in x['model']]
        elif k == 'c':
            v += [x['all'], x['near']]
        else:
            s = {'yes': 1, 'no': -1, 'unknown': 0}[x['prolog']]
            rule = x['rule'].split('(')[0]
            sure = rule in SURE
            v += [s * sure, s * (not sure), float(s == 0)]
    return v


def fit(rows, arm, ridge=RIDGE):
    X = np.array([features(x, arm) for x in rows])
    y = np.array([x['right'] for x in rows], float)
    w = np.zeros(X.shape[1])
    R = ridge * np.eye(len(w))
    R[0, 0] = 1e-6
    for _ in range(100):
        p = 1 / (1 + np.exp(-X @ w))
        step = np.linalg.solve((X * (p * (1 - p))[:, None]).T @ X + R, X.T @ (y - p) - R @ w)
        w += step
        if abs(step).max() < 1e-9:
            return w
    raise ValueError('no fit')


def chance(rows, arm, w):
    return 1 / (1 + np.exp(-np.array([features(x, arm) for x in rows]) @ w))


def loss(p, y):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))
