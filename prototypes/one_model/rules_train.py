#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Train the word-use layer through the Prolog rules.

python rules_train.py out.pt practice.json practice.pt sentences.json sentences.pt [more.json more.pt ...]
(the .pt files are from ../clause_rules/bert_uses.py. Write out.pt outside run/, whose files are pinned by hash.)

Prolog lists the readings of a sentence and the word uses that each one rests on, down to uses with a share of 0.003 and
readings with a strength of 0.001. The list stays as it is during training. PyTorch works out the strengths again
(rule_loss.py), so the loss reaches the shares and the layer. Prolog's search isn't differentiated and no rule is learned.
The answers are spaCy's: who did what to whom. Nothing tells the layer what use a word has, but where no reading says the
answer, it learns that the word is a verb. A borrowed subject isn't checked, only the object.
"""
import sys

import torch

from reader import CLASSES, CONTENT, HERE, tables, uses                    # first: it finds the folders
import artifacts
import check
import joined
import rule_loss
import use_layer
import words

LEAST = .003                                                               # rarer uses than when reading, so that they can come back
PULL = .003                                                                # how hard the layer is held where it was


def content(t):
    u = {k: s for k, s in words.uses(t.text.replace('’', "'"), t.i == 0) if k.split('(')[0] in CONTENT}
    return u if len(u) > 1 else {}


def load(path, states):
    docs = [d for _, d in check.count.load(path)]
    return docs, artifacts.data(states)['states']


def lines(docs, states, layer, least=None):
    out = []
    for k, d in enumerate(docs):
        S = use_layer.scores(layer, states[k][layer['layer']])
        out.append([(t.lower_, uses(t.text, t.i == 0, S[t.i], *([least] if least else []))) for t in d])
    return out


def measure(name, docs, states, layer):
    """What Prolog reads with these word uses, its own borrowing rule choosing the subjects."""
    return joined.report(name, docs, [a for a, _ in tables(lines(docs, states, layer))])


class Lessons:
    """The readings of all sentences as flat arrays: word -> uses -> readings -> verbs."""

    def __init__(self, docs, states, layer):
        X, prior, row = [], [], {}
        rests, reading, fixed = [], [], []
        verb, good, other = [], [], []
        self.source = []                                                   # (sentence, Prolog's reading), in the order of the strengths
        given = lines(docs, states, layer, LEAST)
        for k, (d, some) in enumerate(zip(docs, tables(given, ('readings',)), strict=True)):
            answer = joined.truth(d)

            def place(i):
                if (k, i) not in row:
                    u = content(d[i])
                    if not u:
                        return None
                    row[k, i] = len(X)
                    X.append(states[k][layer['layer'], i])
                    prior.append(torch.tensor([u.get(c, 0.) for c in CLASSES]))
                return row[k, i]
            by = {}
            for r in some:
                by.setdefault(r[1] - 1, []).append(r)
            for v, rs in by.items():
                if place(v) is None and v not in answer:
                    continue                                               # "is" and the like can only be a verb
                for r, g in zip(rs, rule_loss.labels(rs, answer.get(v))):
                    uses_, low = rule_loss.split(r, lambda i: dict(given[k][i - 1][1]) if place(i - 1) is not None else None, CLASSES)
                    rests += [(place(i - 1), a, b) for i, a, b in uses_]
                    reading += [len(verb)] * len(uses_)
                    fixed.append(low)
                    verb.append(len(other))
                    good.append(g)
                    self.source.append((k, r))
                other.append((row.get((k, v), -1), v not in answer))
        self.X, self.prior = torch.stack(X).float(), torch.stack(prior)
        self.rests, self.reading = torch.tensor(rests).T, torch.tensor(reading)
        self.fixed, self.verb, self.good = torch.tensor(fixed), torch.tensor(verb), torch.tensor(good)
        self.word, self.none = (torch.tensor(x) for x in zip(*other))
        self.isverb = torch.tensor([c.startswith('verb') for c in CLASSES])

    def shares(self, layer):
        p = use_layer.scores(layer, self.X) * self.prior
        return p / p.sum(1, keepdim=True).clamp(min=1e-30)

    def strengths(self, P):
        return rule_loss.strengths(P, *self.rests, self.reading, self.fixed)

    def loss(self, layer):
        """One number per verb."""
        P = self.shares(layer)
        rest = torch.where(self.word < 0, rule_loss.OTHER, P[self.word][:, ~self.isverb].sum(1))
        return rule_loss.verb_loss(self.strengths(P), self.good, self.verb, rest, self.none)


def train(lessons, layer, pull, steps=60):
    """L-BFGS from the layer as it is. pull: how hard it is held there."""
    start = {k: layer[k].clone() for k in ('weight', 'bias')}
    move = {k: torch.zeros_like(v, requires_grad=True) for k, v in start.items()}
    opt = torch.optim.LBFGS(list(move.values()), max_iter=steps, line_search_fn='strong_wolfe')
    n = sum(len(x.word) for x in lessons)

    def new():
        return {**layer, **{k: start[k] + move[k] for k in start}}

    def step():
        opt.zero_grad()
        loss = sum(x.loss(new()).sum() for x in lessons) / n + pull * sum(m.square().sum() for m in move.values())
        loss.backward()
        return loss
    opt.step(step)
    return {k: v.detach() if torch.is_tensor(v) else v for k, v in new().items()}


def main():
    out, *paths = sys.argv[1:]
    layer = artifacts.learned(f'{HERE}/../clause_rules/run/use_layer.pt', 'use_layer')
    data = [load(*paths[i:i + 2]) for i in range(0, len(paths), 2)]
    practice, rest = data[0], data[1:]
    held, lessons = Lessons(*practice, layer), [Lessons(*x, layer) for x in rest]
    print(sum(len(x.word) for x in lessons), 'verbs to learn from,', sum(len(x.verb) for x in lessons), 'readings;', len(held.word), 'verbs held out')
    print(f'loss before: {float(held.loss(layer).mean()):.3f}')
    measure('before', *practice, layer)
    new = train(lessons, layer, PULL)
    print(f'loss after: {float(held.loss(new).mean()):.3f}')
    measure('through the rules', *practice, new)
    torch.save(new, out)
    X, y = zip(*[use_layer.lessons(d, x, layer['layer'], 'spaCy') for d, x in rest])
    told = use_layer.fit(torch.cat(X), torch.cat(y)) | {'layer': layer['layer']}
    measure('told each use by spaCy', *practice, told)
    torch.save(told, out.replace('.pt', '_told.pt'))


if __name__ == '__main__':
    main()
