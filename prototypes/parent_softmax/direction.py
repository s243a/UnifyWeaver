#!/usr/bin/env python3
"""The direction layer: does b lie above a? A logistic layer on the fixed encoder's vectors. Needs numpy only.

    f(a, b) = -f(b, a),   target d(a, b) = gamma^(steps - 1) upwards, the same with a minus sign downwards, 0 for siblings
    and unrelated categories.   gamma = 1 - (mean distance to a parent) / (mean distance to an unrelated category)

f is a logit, and tanh(f / 2) is the layer's estimate of d. The drift is set by the distances themselves, and nothing is tuned for
it. That meaning fades by the same share at each step is an assumption, and the test shows how well it holds. f is linear in
features that change sign when a and b change places, so it never puts each of two categories above the other. It can still learn
which kinds of names tend to be broad.
See docs/proposals/PARENT_DIRECTION_AND_INTRO_PLAN.md.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

LAMBDAS = (1e-3, 1e-2, 1e-1, 1.0)
STEPS = {"parent": 1, "2 up": 2, "3 up": 3, "4 up": 4}


def drift(to_parent, to_unrelated):
    """What is left of the meaning after one step up."""
    g = 1 - float(np.mean(to_parent)) / float(np.mean(to_unrelated))
    if not 0 < g < 1:
        raise ValueError("a parent isn't closer than an unrelated category")
    return g


def target(kind, gamma):
    return gamma ** (STEPS[kind] - 1) if kind in STEPS else 0.0


def features(q, p, a, b):
    """`q` and `p` are the unit vectors of each name as a question and as a passage, `a` and `b` are row numbers."""
    return np.hstack([q[a] - q[b], p[b] - p[a], q[a] * p[b] - q[b] * p[a]])


@dataclass(frozen=True)
class Layer:
    w: np.ndarray
    scale: np.ndarray
    lam: float

    def score(self, q, p, a, b):
        return (features(q, p, np.asarray(a), np.asarray(b)) / self.scale) @ self.w


def loss(x, d, w, lam):
    """Mean cross-entropy to the soft answer (1 + d) / 2, and the penalty."""
    z = x @ w
    return float(np.mean(np.logaddexp(0, z) - (1 + d) / 2 * z) + lam / 2 * (w @ w))


def fit(x, d, lam, steps=60):
    """Newton's method with step halving on a strictly convex loss. Columns are scaled and not centred, which keeps the sign rule."""
    scale = np.sqrt((x ** 2).mean(0))
    scale[scale <= 1e-12] = 1.0
    x, w = x / scale, np.zeros(x.shape[1])
    for _ in range(steps):
        s = 1 / (1 + np.exp(-np.clip(x @ w, -500, 500)))
        grad = x.T @ (s - (1 + d) / 2) / len(x) + lam * w
        if np.abs(grad).max() <= 1e-8:
            return Layer(w, scale, lam)
        step, a, now = np.linalg.solve((x * (s * (1 - s))[:, None]).T @ x / len(x) + lam * np.eye(len(w)), grad), 1.0, loss(x, d, w, lam)
        while loss(x, d, w - a * step, lam) > now - 1e-4 * a * (grad @ step) + 1e-14 and a > 1e-10:
            a /= 2
        w = w - a * step
    raise ValueError("the fit didn't settle")


def choose(x, d, x_held, d_held):
    """The penalty with the lowest loss on the rows held back, from fits on the others. A tie goes to the larger one."""
    if not len(x_held):
        raise ValueError("no row is held back to choose the penalty on")
    miss = {lam: loss(x_held / m.scale, d_held, m.w, 0.0) for lam in LAMBDAS for m in [fit(x, d, lam)]}
    return min(LAMBDAS, key=lambda lam: (round(miss[lam], 9), -lam)), miss


def acyclic(links, score):
    """(links to keep, links to cut). The strongest go in first, and one that would close a loop is cut. Ties go by name.

    Only a link whose two ends reach each other can be cut, so every link outside a loop stays."""
    up, keep, cut = defaultdict(list), [], []
    for c, p in sorted(set(links), key=lambda l: (-score[l], l)):
        seen, todo = {p}, [p]
        while todo and c not in seen:
            for x in up[todo.pop()]:
                if x not in seen:
                    seen.add(x)
                    todo.append(x)
        if c in seen:
            cut.append((c, p))
        else:
            up[c].append(p)
            keep.append((c, p))
    return keep, cut
