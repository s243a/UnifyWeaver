# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""The arms: how a gate gets its number, and how the numbers are trained.

A reading weighs the product of its gates, and a gate is the logistic function of
a sum. Each arm only says which features are in that sum. With one gate in a
reading this is plain logistic regression. ``test_arms.py`` checks `rule` and
`types` against RuleGates, the code that would use the numbers."""
import hashlib

import numpy as np

RULES = ['transitive', 'passive', 'motion', 'motion_purpose', 'rel_transitive', 'rel_passive', 'rel_motion', 'rel_motion_purpose', 'rel_object']
PARTS = {'constant': ['constant'], 'rule': ['rule'], 'sum': ['rule', 'kind'], 'shuffled': ['rule', 'kind'], 'inherit': ['rule', 'kind', 'cross'],
         'types': ['rule', 'kind', 'type'], 'link': ['rule', 'kind', 'type', 'strength'], 'embedding': ['constant', 'embedding'],
         'plain': ['rule', 'kind']}


def features(items, part, kinds=None):
    """[(reading, name)] of each use: what a part of the sum looks at. ``kinds``
    is {verb: kind} where verbs are dealt out anew."""
    def kind(verb, own):
        return own if kinds is None else kinds[verb]
    out = []
    for x in items:
        for u in x['uses']:
            if part == 'constant':
                out.append(['all'])
            elif part == 'rule':
                out.append([u['rule']])
            elif part == 'kind':
                out.append([kind(*v) for v in u['verbs']])
            elif part == 'cross':
                out.append([(u['rule'], kind(*v)) for v in u['verbs']])
            elif part == 'type':
                out.append([(u['rule'], role, t) for role, t in u['types']])
    return out


def deal(items, n):
    """Deal number n: the kinds dealt out again among the verbs, each as often as before."""
    kinds = {v: k for x in items for u in x['uses'] for v, k in u['verbs']}
    verbs = sorted(kinds)
    order = sorted(verbs, key=lambda v: hashlib.sha256(f'deal {n} {v}'.encode()).hexdigest())
    return dict(zip(order, (kinds[v] for v in verbs)))


class Table:
    """The features of some readings as one matrix, a row for each use."""

    def __init__(self, items, arm, penalty, kinds=None):
        self.of = np.repeat(np.arange(len(items)), [len(x['uses']) for x in items])
        if arm in ('embedding', 'plain'):               # one number for a reading, and no product
            self.whole = True
        else:
            self.whole = False
        blocks, costs = [], []
        for part in PARTS[arm]:
            if part in ('strength', 'embedding'):
                continue                                # these are fitted, so they come with the fold
            said = features(items, part, kinds)
            names = sorted({f for fs in said for f in fs}, key=str)
            at, block = {f: n for n, f in enumerate(names)}, np.zeros((len(said), len(names)))
            for row, fs in enumerate(said):
                for f in fs:
                    block[row, at[f]] += 1
            blocks.append(block)
            costs += [penalty['rule' if part == 'constant' else part]] * len(names)
        self.x, self.cost = np.hstack(blocks), np.array(costs)
        if self.whole:
            self.x = np.add.reduceat(self.x, np.flatnonzero(np.r_[True, np.diff(self.of) > 0]), axis=0)
            if arm == 'embedding':
                self.x = np.ones((len(items), 1))
            self.of = np.arange(len(items))

    def add(self, columns, cost):
        """The same table with more columns, one row for each use."""
        new = object.__new__(Table)
        new.of, new.whole = self.of, self.whole
        new.x, new.cost = np.hstack([self.x, columns]), np.r_[self.cost, np.full(columns.shape[1], cost)]
        return new


def log_weight(z):
    return -np.logaddexp(0, -z)


def add_up(rows, of, n):
    """The sum over the uses of each reading."""
    if len(rows) == n:                                  # one use each
        return rows
    out = np.zeros((n,) + rows.shape[1:])
    np.add.at(out, of, rows)
    return out


def train(table, use, y, steps=40):
    """Numbers for the chance of `right`, from the readings in ``use`` (bool) with
    answers ``y``: log loss plus cost times squares, by Fisher's scoring."""
    rows = use[table.of]
    of = np.cumsum(use)[table.of[rows]] - 1
    x, y, n = table.x[rows], y[use], int(use.sum())
    b = np.zeros(x.shape[1])

    def loss(b):
        logp = np.minimum(add_up(log_weight(x @ b), of, n), -1e-15)
        return -(y * logp + (1 - y) * np.log(-np.expm1(logp))).sum() + (table.cost * b * b).sum() / 2
    now = loss(b)
    for _ in range(steps):
        z = x @ b
        logp = np.minimum(add_up(log_weight(z), of, n), -1e-15)
        p, no = np.exp(logp), -np.expm1(logp)
        g = add_up(x / (1 + np.exp(z))[:, None], of, n)
        slope = g.T @ ((p - y) / no) + table.cost * b
        step = np.linalg.solve((g * (p / no)[:, None]).T @ g + np.diag(table.cost), slope)
        size = 1.0
        while (new := loss(b - size * step)) > now and size > 1e-6:
            size /= 2
        b = b - size * step
        if now - new < 1e-9 * (1 + abs(now)):
            break
        now = new
    return b


def losses(table, b, y):
    """The log loss of every reading."""
    logp = np.minimum(add_up(log_weight(table.x @ b), table.of, len(y)), -1e-15)
    return -(y * logp + (1 - y) * np.log(-np.expm1(logp)))


def chances(table, b, n):
    return np.exp(add_up(log_weight(table.x @ b), table.of, n))


def link_columns(items, embeddings, use, k, ridge):
    """John's link. Which rules go together is learned from the readings in ``use``
    (the top k singular vectors), and so is a linear map from a sentence's embedding
    to its place along them. A use then gets its rule's place times the foreseen one."""
    valid = np.zeros((len(items), len(RULES)))
    for n, x in enumerate(items):
        for u in x['uses']:
            valid[n, RULES.index(u['rule'])] = 1
    centre, mean = valid[use].mean(0), embeddings[use].mean(0)
    _, _, rows = np.linalg.svd(valid[use] - centre, full_matrices=False)
    basis = rows[:k].T
    e = embeddings[use] - mean
    matrix = np.linalg.solve(e.T @ e + ridge * np.eye(e.shape[1]), e.T @ ((valid[use] - centre) @ basis))
    place = (embeddings - mean) @ matrix
    return np.array([place[n] * basis[RULES.index(u['rule'])] for n, x in enumerate(items) for u in x['uses']])
