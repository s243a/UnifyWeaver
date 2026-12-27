#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""A small layer on BERT that scores a word's use. Its lessons are the words with one use only.

python use_layer.py fit.json fit.pt layer.pt [layer number]
John: "the word also may imply the type". "Wrote" can only be a past verb and "committee" only a noun, so they teach
the layer what each use looks like in a sentence. Nobody labels anything, and spaCy's tags are not used.
"""
import collections
import json                                                              # noqa: F401
import sys

import torch

import artifacts
import check
from bert_uses import CLASSES, LAYERS, content


def lessons(docs, states, layer, teacher='one use'):
    """(states, class numbers). teacher 'spaCy' is for comparison only."""
    X, y = [], []
    for k, d in enumerate(docs):
        for t in d:
            u = content(t.text, t.i == 0)
            if teacher == 'spaCy':
                c = check.TAG.get(t.tag_) if u else None
            else:
                c = next(iter(u)) if len(u) == 1 and t.i else None
            if c in CLASSES:
                X.append(states[k][layer, t.i])
                y.append(CLASSES.index(c))
    return torch.stack(X).float(), torch.tensor(y)


def fit(X, y, decay=3e-3, steps=150):
    """Softmax regression. Each class counts by the square root of its size, so that names don't drown the rest."""
    torch.manual_seed(0)
    mean, sd = X.mean(0), X.std(0) + 1e-3
    n = torch.bincount(y, minlength=len(CLASSES)).float()
    w = torch.where(n > 0, 1 / n.clamp(min=1).sqrt(), torch.zeros(()))
    net = torch.nn.Linear(X.shape[1], len(CLASSES))
    opt = torch.optim.AdamW(net.parameters(), lr=.01, weight_decay=0)
    Z = (X - mean) / sd
    for _ in range(steps):
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(net(Z), y, weight=w) + decay * net.weight.square().sum()
        loss.backward()
        opt.step()
    return {'mean': mean, 'sd': sd, 'weight': net.weight.detach(), 'bias': net.bias.detach(), 'classes': n}


def scores(layer, X):
    out = ((X.float() - layer['mean']) / layer['sd']) @ layer['weight'].T + layer['bias']
    out[:, layer['classes'] == 0] = -30
    return out.softmax(-1)


def main():
    docs = [d for _, d in check.count.load(sys.argv[1])]
    n = int(sys.argv[4]) if len(sys.argv) > 4 else 8
    X, y = lessons(docs, artifacts.data(sys.argv[2])['states'], LAYERS.index(n))
    print({CLASSES[k]: v for k, v in sorted(collections.Counter(y.tolist()).items())})
    torch.save({**fit(X, y), 'layer': LAYERS.index(n)}, sys.argv[3])


if __name__ == '__main__':
    main()
