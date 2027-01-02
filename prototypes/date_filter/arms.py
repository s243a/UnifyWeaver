# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""The arms: each is a logistic fit with a ridge, on the signs that it may see. A row is right if the readers say yes.

Every arm, the model's too, is told whether the sentence's years disagree, because the right ones are more common there."""
import numpy as np

ARMS = {'model': ('model',),
        'years': ('model', 'years'),                       # bare years as numbers, for description
        'cheap': ('model', 'dates'),                       # the rival: the same periods as Prolog, and distance
        'both': ('model', 'dates', 'prolog'),
        'direct': ('model', 'dates', 'direct'),            # Prolog without "ten years later", life dates and named events
        'tree': ('model', 'dates', 'tree'),                # the rival with spaCy's links, without Prolog's rules
        'logic': ('model', 'dates', 'tree', 'prolog')}
SIGNS = {'years': ('years', 'year_near'), 'dates': ('all', 'near', 'walled'), 'tree': ('tree',)}
RIDGE = 1.0


def features(x, arm):
    v = [1.0, float(x['years'] == 0)]
    for k in ARMS[arm]:
        if k == 'model':
            v += [s / 4 for s in x['model']]
        elif k in SIGNS:
            v += [float(x[n]) for n in SIGNS[k]]
        else:
            v += [float(x[k] == 'yes'), float(x[k] == 'no')]          # unknown is neither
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
