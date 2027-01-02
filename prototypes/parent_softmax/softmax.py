#!/usr/bin/env python3
"""A softmax over the parents of a category. See docs/proposals/PARENT_SOFTMAX_DESIGN.md.

    z_ij = x_ij . w,   P_ij = exp(z_ij) / sum_k exp(z_ik),   loss = mean_i CE(q_i, P_i) + (lam/2) ||w||^2

The model of auto-search-grammar (src/traversal/trackg_softmax.py), written again from its definition for sets of
candidates that differ in size. Needs numpy only. There is no random step in the fit.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

LAM = 0.01
GTOL = 1e-10
DECIMALS = 9            # probabilities are compared after rounding, so equal features tie everywhere


@dataclass(frozen=True)
class Example:
    """One category. `x` has a row per candidate, `q` is the share of the answer that each candidate holds."""
    key: str
    x: np.ndarray
    q: np.ndarray
    group: str = ""

    def __post_init__(self):
        x, q = np.asarray(self.x, float), np.asarray(self.q, float)
        if x.ndim != 2 or len(x) != len(q) or not len(x):
            raise ValueError("an example needs one row of features and one share for each candidate")
        if not np.isfinite(x).all() or not np.isfinite(q).all():
            raise ValueError("a feature or a share isn't a finite number")
        if (q < 0).any() or abs(q.sum() - 1) > 1e-9:
            raise ValueError("the shares of an answer have to add up to 1")
        object.__setattr__(self, "x", x)
        object.__setattr__(self, "q", q)


@dataclass(frozen=True)
class Model:
    w: np.ndarray
    mean: np.ndarray
    sd: np.ndarray
    columns: tuple
    examples: int
    gradient: float

    def logits(self, e):
        return ((e.x[:, self.columns] - self.mean) / self.sd) @ self.w


def log_softmax(z):
    z = z - z.max()
    return z - np.log(np.exp(z).sum())


def useful(examples):
    """Those with two or more candidates. One candidate has probability 1 whatever the weights."""
    return [e for e in examples if len(e.q) > 1]


def loss(w, xs, qs, lam):
    """(value, gradient, Hessian) on scaled features."""
    k, n = len(w), len(xs)
    val, grad, hess = 0.0, np.zeros(k), np.zeros((k, k))
    for x, q in zip(xs, qs):
        lp = log_softmax(x @ w)
        p = np.exp(lp)
        m = p @ x
        val -= q @ lp
        grad += (p - q) @ x
        hess += (x * p[:, None]).T @ x - np.outer(m, m)
    return val / n + lam / 2 * (w @ w), grad / n + lam * w, hess / n + lam * np.eye(k)


def fit(examples, columns=None, lam=LAM, steps=100):
    """Newton's method with step halving. The loss is strictly convex, so the answer is the only one."""
    kept = useful(examples)
    if not kept:
        raise ValueError("no example has two candidates")
    columns = tuple(range(kept[0].x.shape[1])) if columns is None else tuple(columns)
    rows = np.concatenate([e.x[:, columns] for e in kept])
    mean, sd = rows.mean(0), rows.std(0)
    if (sd <= 1e-12).any():
        raise ValueError("a feature has the same value everywhere")
    xs, qs = [(e.x[:, columns] - mean) / sd for e in kept], [e.q for e in kept]
    w = np.zeros(len(columns))
    for _ in range(steps):
        val, grad, hess = loss(w, xs, qs, lam)
        if not (np.isfinite(w).all() and np.isfinite(grad).all()):
            break
        if np.abs(grad).max() <= GTOL:
            return Model(w, mean, sd, columns, len(kept), float(np.abs(grad).max()))
        d, a = np.linalg.solve(hess, grad), 1.0
        while loss(w - a * d, xs, qs, lam)[0] > val - 1e-4 * a * (grad @ d) + 1e-15 and a > 1e-10:
            a /= 2
        w = w - a * d
    raise ValueError("the fit didn't settle")


def probabilities(model, e):
    return np.exp(log_softmax(model.logits(e)))


def pick(p):
    """Every candidate with the highest probability, so that a tie can share the credit."""
    r = np.round(p, DECIMALS)
    return np.flatnonzero(r == r.max())


def credit(chosen, e):
    """Share of the picked candidates that are an answer. With one answer this is 1, 0 or a tie's share."""
    return float((e.q[chosen] > 0).mean())


def log_loss(p, e):
    return float(-(e.q @ np.log(np.maximum(p, 1e-300))))


def out_of_group(examples, columns=None, lam=LAM):
    """Probabilities for each example from a model that saw nothing of its group."""
    groups = defaultdict(list)
    for i, e in enumerate(examples):
        groups[e.group].append(i)
    if len(groups) < 2:
        raise ValueError("leaving a group out needs two groups")
    out = [None] * len(examples)
    for inside in groups.values():
        held = set(inside)
        m = fit([e for i, e in enumerate(examples) if i not in held], columns, lam)
        for i in inside:
            out[i] = probabilities(m, examples[i])
    return out


def sure(p):
    """The top probability, or 0 if it's tied. A tied top is never a suggestion."""
    return float(p.max()) if len(pick(p)) == 1 else 0.0


def threshold(top, right, groups, wanted=0.7, least=20, spread=5):
    """The lowest probability from which on `wanted` of the suggestions are right, or None. The lowest one makes the most
    suggestions. It needs at least `least` of them, from at least `spread` groups."""
    best = None
    for t in sorted(set(top) - {0.0}, reverse=True):
        said = [(r, g) for p, r, g in zip(top, right, groups) if p >= t]
        if len(said) >= least and len({g for _, g in said}) >= spread and sum(r for r, _ in said) >= wanted * len(said):
            best = t
    return best


def effective(groups):
    """How many equal groups would be as uneven as these."""
    n = np.array([groups.count(g) for g in set(groups)], float)
    return float(n.sum() ** 2 / (n ** 2).sum())


def interval(lead, groups, draws=10000, seed=0):
    """95% interval of the mean lead per example. Whole groups are drawn, and one drawn twice counts twice."""
    names = sorted(set(groups))
    total = np.array([sum(d for d, g in zip(lead, groups) if g == n) for n in names], float)
    size = np.array([groups.count(n) for n in names], float)
    i = np.random.default_rng(seed).integers(0, len(names), (draws, len(names)))
    means = total[i].sum(1) / size[i].sum(1)
    return tuple(float(v) for v in np.quantile(means, (0.025, 0.975)))


def without_largest(lead, groups):
    """The mean lead with the largest group left out. Of equally large ones, the first by name."""
    big = min(set(groups), key=lambda g: (-groups.count(g), g))
    rest = [d for d, g in zip(lead, groups) if g != big]
    return float(np.mean(rest)) if rest else None
