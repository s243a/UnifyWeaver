#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Train the mix of heads on the "fit" pronouns, from head 10-2 alone, and check it on "test".

python train.py FEATURES.json          # features.py's output; a few seconds
"""
import json
import os
import random
import sys

import torch
from model import HEADS, loss_of, score, start_weights

HERE = os.path.dirname(os.path.abspath(__file__))
PULL = 0.1          # how hard the weights are held at their start: the best of 0.003 to 3 in 8-fold checks on "fit"


def pack(rows):
    most = max(len(r['good']) for r in rows)
    a = torch.zeros(len(rows), len(rows[0]['attention']), most, dtype=torch.float64)
    good = torch.zeros(len(rows), most, dtype=torch.bool)
    exists = good.clone()
    for i, r in enumerate(rows):
        n = len(r['good'])
        a[i, :, :n], good[i, :n], exists[i, :n] = torch.tensor(r['attention']), torch.tensor(r['good']), True
    return a, good, exists


def train(a, good, exists, pull=PULL):
    start = start_weights()
    change = torch.zeros_like(start, requires_grad=True)
    step = torch.optim.LBFGS([change], max_iter=150, line_search_fn='strong_wolfe')

    def closure():
        step.zero_grad()
        loss = loss_of(score(start + change, a, exists), good).mean() + pull * (change ** 2).sum()
        loss.backward()
        return loss
    step.step(closure)
    return (start + change).detach()


def right(z, good):
    return good[torch.arange(len(z)), z.argmax(1)]


def line(name, z, good):
    return f'{name:22} right {int(right(z, good).sum())} of {len(z)}, log loss {float(loss_of(z, good).mean()):.3f}'


def folds(data, pull, k=8):
    """Each pronoun scored by weights that were trained without it."""
    order = list(range(len(data[0])))
    random.Random(0).shuffle(order)
    out = torch.zeros_like(data[1], dtype=torch.float64)
    for f in range(k):
        hold = order[f::k]
        keep = [i for i in order if i not in set(hold)]
        out[hold] = score(train(*(d[keep] for d in data), pull), data[0][hold], data[2][hold])
    return out


def main():
    with open(sys.argv[1], encoding='utf-8') as f:
        rows = json.load(f)
    fit, test = (pack([r for r in rows if (r['set'] == 'test') == want]) for want in (False, True))
    print(line('fit, head 10-2', score(start_weights(), fit[0], fit[2]), fit[1]))
    for pull in (.003, .01, .03, .1, .3, 1., 3.):
        print(line(f'fit, 8 folds, {pull}', folds(fit, pull), fit[1]))
    w = train(*fit)
    with open(f'{HERE}/run/weights.json', 'w') as f:
        json.dump([round(float(x), 4) for x in w], f)
    z = score(w, test[0], test[2])
    print(line('test, head 10-2', score(start_weights(), test[0], test[2]), test[1]))
    print(line('test, trained mix', z, test[1]))
    trust, ok = z.softmax(1).max(1).values, right(z, test[1])
    for low, high in ((0, .5), (.5, .8), (.8, 1.01)):
        m = (trust >= low) & (trust < high)
        print(f'  trust {low} to {min(high, 1)}: right {int(ok[m].sum())} of {int(m.sum())}')
    top = w.abs().argsort(descending=True)[:8].tolist()
    print('largest weights', {f'{h // HEADS + 1}-{h % HEADS + 1}': round(float(w[h]), 2) for h in top})


if __name__ == '__main__':
    main()
