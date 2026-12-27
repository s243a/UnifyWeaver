#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Train the vote, starting from the borrowing rule.

python whose_train.py practice.pt [practice.pt ...] weights.pt
score(noun) = 2 if the rule picks it + sum over heads of weight * log(attention + 0.001) + what the grammar says of the noun
The heads and the grammar's five facts start at 0, so it starts as the rule. The facts are weighed apart for each kind of joining. A softmax over the candidates gives the trust in each. The answers to
learn from are spaCy's, and a pull towards the start keeps 308 numbers from fitting the noise.
"""
import sys

import torch

import artifacts

START, FOLDS, HEADS = 2.0, 6, 288
KINDS = [('short_passive', 'short_ing', 'relative'), ('and_verb', 'and_passive', 'and_active', 'and_base'), ('to_verb', 'to_passive'), ('ing', 'opening')]
FACTS = 5                                       # the rule's pick, subject before, object before, nearest noun before, any noun after
SIZE = HEADS + FACTS * len(KINDS)


def facts(r):
    c, v = r['candidates'], r['v']
    near = max((x for x in c if x < v), default=None)
    out = torch.zeros(len(c), FACTS * len(KINDS))
    at = FACTS * next(i for i, k in enumerate(KINDS) if r['rule'] in k)
    out[:, at:at + FACTS] = torch.tensor([[x == r['pick'], x in r['before'][:1], x in r['before'][1:], x == near, x > v] for x in c]).float()
    return out


def pack(rows):
    """One line per candidate: its features and the number of its clause. Then the answer's line for each clause."""
    X, group, y, at = [], [], [], 0
    for i, r in enumerate(rows):
        m = len(r['candidates'])
        X.append(torch.cat([(r['heads'].float().T + .001).log(), facts(r)], 1))
        group += [i] * m
        y.append(at + r['candidates'].index(r['spaCy']) if r['spaCy'] in r['candidates'] else -1)
        at += m
    return torch.cat(X), torch.tensor(group), torch.tensor(y)


def start():
    w = torch.zeros(SIZE)
    w[HEADS::FACTS] = START
    return w


def log_trust(w, X, group):
    """A softmax over each clause's own candidates."""
    z, n = X @ w, int(group[-1]) + 1
    top = torch.full((n,), -1e9).scatter_reduce(0, group, z.detach(), 'amax')
    total = torch.zeros(n).index_add(0, group, (z - top[group]).exp())
    return z - top[group] - total.log()[group]


def fit(X, group, y, pull, use=None):
    """use: a mask of the numbers that may move. The loss has one lowest point, so L-BFGS finds it in a few steps."""
    free = torch.ones(SIZE) if use is None else use.float()
    move = torch.zeros(SIZE, requires_grad=True)
    opt = torch.optim.LBFGS([move], max_iter=40, line_search_fn='strong_wolfe')

    def step():
        opt.zero_grad()
        loss = -log_trust(start() + move * free, X, group)[y].mean() + pull * move.square().sum()
        loss.backward()
        return loss
    opt.step(step)
    return (start() + move * free).detach()


def some(rows, keep):
    return pack([r for r, k in zip(rows, keep) if k])


def usable(rows):
    return [r for r in rows if isinstance(r['spaCy'], int) and r['spaCy'] in r['candidates'] and len(r['candidates']) > 1]


def measure(w, D):
    X, group, y = D
    t = log_trust(w, X, group)
    best = torch.full((len(y),), -1e9).scatter_reduce(0, group, t, 'amax')
    return (t[y] == best).sum().item(), -t[y].sum().item()


def main():
    rows = [r for p in sys.argv[1:-1] for r in usable(artifacts.data(p)['rows'])]
    # One sentence stays in one fold.
    fold = [r['k'] % FOLDS for r in rows]
    D = pack(rows)
    parts = [(some(rows, [x != f for x in fold]), some(rows, [x == f for x in fold])) for f in range(FOLDS)]
    right, loss = measure(start(), D)
    print(f'{len(rows)} joined clauses. The rule: {right / len(rows):.1%}, log loss {loss / len(rows):.3f}')
    only = torch.arange(SIZE) >= HEADS
    best = None
    for name, use, pulls in (('grammar facts alone', only, (.001,)), ('heads alone', ~only, (.1, .03, .01)), ('heads and facts', None, (.1, .03, .01, .003))):
        for pull in pulls:
            right = loss = 0
            for a, b in (measure(fit(*rest, pull, use), part) for rest, part in parts):
                right, loss = right + a, loss + b
            print(f'{name}, pull {pull}: {right / len(rows):.1%}, log loss {loss / len(rows):.3f}', flush=True)
            if use is None:
                best = min(best or (9e9, 0), (loss, pull))
    w = fit(*D, best[1])
    top = w[:HEADS].abs().argsort(descending=True)[:8].tolist()
    print('pull', best[1], {f"{i % 144 // 12 + 1}-{i % 12 + 1} {'to' if i < 144 else 'from'} the noun": round(w[i].item(), 2) for i in top})
    print('facts', [[round(x, 1) for x in w[HEADS + FACTS * i:HEADS + FACTS * (i + 1)].tolist()] for i in range(len(KINDS))])
    torch.save({'weights': w.clone(), 'pull': best[1]}, sys.argv[-1])


if __name__ == '__main__':
    main()
