# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""The arms: each is a logistic fit with a ridge, on the signs that it may see. A row is right if the readers say yes."""
import numpy as np

CHEAP = ('apart', 'all', 'near', 'walled', 'near_far', 'walled_far', 'inside', 'none_inside', 'inside_far', 'lengths', 'clauses')
ARMS = {'model': (), 'apart': ('apart',), 'cheap': CHEAP, 'both': (*CHEAP, 'prolog'), 'tree': (*CHEAP, 'tree', 'tree_far'), 'logic': (*CHEAP, 'tree', 'tree_far', 'prolog')}
COMPARED = (('apart', 'model'), ('cheap', 'model'), ('both', 'cheap'), ('tree', 'cheap'), ('logic', 'tree'), ('both', 'model'))
RIDGE = 1.0


def features(x, arm):
    v = [1.0, *(s / 4 for s in x['model'])]
    for k in ARMS[arm]:
        v += [float(x[k] == 'yes'), float(x[k] == 'no')] if k == 'prolog' else [float(x[k])]          # unknown is neither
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
    return 1 / (1 + np.exp(-np.array([features(x, arm) for x in rows]) @ w))


def loss(p, y):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def shown(p, y, keep=.9):
    """The share of the others that is shown when at least this share of the right ones is."""
    cut = np.sort(p[y == 1])[::-1][int(np.ceil(keep * y.sum() - 1e-9)) - 1]
    return float((p[y == 0] >= cut).mean())
