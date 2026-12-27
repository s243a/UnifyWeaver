#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Train the word-use layer through the Prolog rules.

python rules_train.py out.pt practice.json practice.pt sentences.json sentences.pt [more.json more.pt ...]
(the .pt files are from ../clause_rules/bert_uses.py)

Prolog lists every reading of a sentence and the word uses that each one rests on. PyTorch works out the strength of a
reading again, as the smallest share among those uses, so the loss on readings reaches the shares and the layer.
The answers say only who did what to whom. Nothing tells the layer what use any word has.

For each verb the readings compete: loss = -log(share of the total strength that the right readings have). "Not a verb
here" competes too, with the strength of the word's other uses.
"""
import sys

import torch

from reader import CLASSES, CONTENT, HERE, tables, uses                    # first: it finds the folders
import check
import joined
import use_layer
import words

LEAST = .003                                                               # rarer uses than when reading, so that they can come back
SHARP = 0.25                                                               # below 1, a weak reading still gets a lesson. Best of 0.12 to 4 in practice
PULL = .003                                                                # how hard the layer is held where it was
OTHER = .1                                                                 # for a word that can only be a verb, so that a weak right reading is raised


def content(t):
    u = {k: s for k, s in words.uses(t.text.replace('’', "'"), t.i == 0) if k.split('(')[0] in CONTENT}
    return u if len(u) > 1 else {}


def load(path, states):
    docs = [d for _, d in check.count.load(path)]
    return docs, torch.load(states)['states']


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
    """All readings of all sentences as flat arrays: word -> uses -> readings -> verbs."""

    def __init__(self, docs, states, layer):
        X, prior, row = [], [], {}
        rests, reading = [], []                                            # one line per use that a reading rests on
        fixed = []                                                         # the smallest share that isn't up to the layer
        verb, good = [], []                                                # of each reading
        other = []                                                         # of each verb: the word's row
        for k, (d, some) in enumerate(zip(docs, tables(lines(docs, states, layer, LEAST), ('readings',)))):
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
                ok = [right(r, answer.get(v)) for r in rs]
                if place(v) is None and v not in answer:
                    continue                                               # "is" and the like can only be a verb
                if v in answer and not any(ok):
                    ok = [True] * len(rs)                                  # the grammar can't read it, but something happens here
                for r, g in zip(rs, ok):
                    n, low = len(verb), 1.0
                    for i, c, s in r[5]:
                        p = place(i - 1)
                        if p is None or c not in CLASSES:
                            low = min(low, s)
                        else:
                            rests.append((p, CLASSES.index(c)))
                            reading.append(n)
                    fixed.append(low)
                    verb.append(len(other))
                    good.append(g)
                other.append((row.get((k, v), -1), v not in answer))
        self.X, self.prior = torch.stack(X).float(), torch.stack(prior)
        self.rests, self.reading = torch.tensor(rests).T, torch.tensor(reading)
        self.fixed, self.verb, self.good = torch.tensor(fixed), torch.tensor(verb), torch.tensor(good)
        self.word, self.none = (torch.tensor(x) for x in zip(*other))
        self.isverb = torch.tensor([c.startswith('verb') for c in CLASSES])

    def shares(self, layer):
        p = use_layer.scores(layer, self.X) * self.prior
        return p / p.sum(1, keepdim=True).clamp(min=1e-30)

    def loss(self, layer):
        """One number per verb."""
        P = self.shares(layer)
        s = torch.scatter_reduce(self.fixed, 0, self.reading, P[self.rests[0], self.rests[1]], 'amin')
        s = (s + 1e-4) ** SHARP
        zero = torch.zeros(len(self.word))
        ours = zero.index_add(0, self.verb, s * self.good)
        total = zero.index_add(0, self.verb, s)
        rest = torch.where(self.word < 0, OTHER, P[self.word][:, ~self.isverb].sum(1) + 1e-4) ** SHARP
        return (total + rest).log() - torch.where(self.none, rest, ours).log()


def right(r, a):
    """Does the reading say what the answer says? A borrowed subject isn't known yet, so only the object counts."""
    if a is None:
        return False
    _, _, s, o, _, _ = r
    s, o = (x - 1 if isinstance(x, int) else None for x in (s, o))
    return o == a[1] and (r[2] == 'borrowed' or a[0] in (joined.ANY, s))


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
    layer = torch.load(f'{HERE}/../clause_rules/run/use_layer.pt')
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
