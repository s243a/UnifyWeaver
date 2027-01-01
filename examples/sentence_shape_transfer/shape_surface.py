# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""What sentence shapes give away without BERT: two partner readouts of the surface, and roles from places.

They see places, small words, marks and order. People, verbs and adverbs are only kinds of word, so
a shape gives one sentence, whatever the set of people. Each is trained on the eight training shapes.
"""

from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np
import torch
from torch.nn.functional import softplus

import shape_pool as S

KIND_OF = {w: k for v, (base, adverb) in S.ALL.items() for w, k in ((v, "V"), (base, "V"), (S.GERUND.get(v, v), "V"), (adverb, "A"))}


def shapes(use, kinds=S.FIVE):
    """{(kind, shape): one sentence} of one use."""
    p = next(p for p in S.load() if S.GROUP[p.split] == use)
    return {(k, sh): S.sentence(p, k, sh, 0) for k, v in kinds.items() if v.use == use for sh in S.SHAPES}


def bare(s):
    return ["P" if i in s.at else KIND_OF.get(w, w) for i, w in enumerate(s.words)]


def asks(s):
    """(asker, partner, the other candidate) for the four people."""
    return [(x, s.partner[x], next(y for y in range(4) if (y in s.doers) != (x in s.doers) and y != s.partner[x])) for x in range(4)]


def features(s, x, y):
    words, at = bare(s), s.at
    lo, hi = sorted((at[x], at[y]))
    way, between = "forward" if at[x] < at[y] else "back", words[lo + 1:hi]
    grams = lambda ws: [" ".join(ws[i:i + n]) for n in (1, 2, 3) for i in range(len(ws) - n + 1)]  # noqa: E731
    yield from (f"between {way} {g}" for g in {*grams(between), " ".join(between)})
    yield f"places {x} {y}"
    yield f"people between {way} {between.count('P')}"
    yield from (f"places {x} {y} with {g}" for g in {*grams(words), " ".join(words)})


def simple(use, steps=2000, lr=0.05, l2=1e-3):
    """{(kind, shape): share right} of a linear readout. A feature that training never had has no weight."""
    fit, new = shapes("fit"), shapes(use)
    rows = {k: [(list(features(s, x, a)), list(features(s, x, b))) for x, a, b in asks(s)] for k, s in {**fit, **new}.items()}
    names = {n: i for i, n in enumerate(sorted({g for k in fit for a, b in rows[k] for g in (*a, *b)}))}

    def matrix(k):
        A = np.zeros((4, len(names)))
        for i, (a, b) in enumerate(rows[k]):
            for g, d in [(g, 1) for g in a] + [(g, -1) for g in b]:
                if g in names:
                    A[i, names[g]] += d
        return A
    A, w = np.concatenate([matrix(k) for k in fit]), np.zeros(len(names))
    for _ in range(steps):
        w += lr * (A.T @ (1 / (1 + np.exp(A @ w))) / len(A) - l2 * w)
    return {k: float(np.mean([0.5 if abs(m) < 1e-9 else m > 0 for m in matrix(k) @ w])) for k in rows}


class Small(torch.nn.Module):
    def __init__(self, words, width=64, rank=32, longest=40):
        super().__init__()
        self.word = torch.nn.Embedding(words, width, padding_idx=0)
        t, k = torch.arange(longest)[:, None], torch.arange(0, width, 2)
        angle = t / 10000 ** (k / width)
        self.register_buffer("place", torch.stack([angle.sin(), angle.cos()], -1).flatten(1))
        self.layers = torch.nn.ModuleList(torch.nn.TransformerEncoderLayer(width, 4, 2 * width, dropout=0.0, batch_first=True) for _ in range(2))
        self.ask, self.cand = (torch.nn.Linear(width, rank, bias=False) for _ in range(2))

    def forward(self, ids, q):
        """ids: (sentence, word), 0 where it has ended; q: (sentence, 4, 3) word places -> margins (sentence, 4)."""
        h = self.word(ids) + self.place[:ids.shape[1]]
        for f in self.layers:
            h = f(h, src_key_padding_mask=ids == 0)
        n = torch.arange(len(ids))[:, None]
        a, r, w = (h[n, q[..., i]] for i in range(3))
        return (self.ask(a) * (self.cand(r) - self.cand(w))).sum(-1)


def strong(use, seeds=8, steps=400, lr=1e-3, swap=0.1):
    """{(kind, shape): share right, a mean over the seeds}, and every seed's mean over the new shapes."""
    fit, new = shapes("fit"), shapes(use)
    names = {w: i + 2 for i, w in enumerate(sorted({w for s in fit.values() for w in bare(s)}))}           # 0 is the end, 1 is unknown

    def table(ss):
        ids = torch.zeros((len(ss), max(len(s.words) for s in ss)), dtype=torch.long)
        for i, s in enumerate(ss):
            ids[i, :len(s.words)] = torch.tensor([names.get(w, 1) for w in bare(s)])
        return ids, torch.tensor([[[s.at[j] for j in a] for a in asks(s)] for s in ss])
    (x, q), (xn, qn) = table(list(fit.values())), table(list(new.values()))
    small = (x > 1) & (x != names["P"]) & (x != names["V"]) & (x != names["A"])
    got = []
    for seed in range(seeds):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            net = Small(len(names) + 2)
            opt = torch.optim.Adam(net.parameters(), lr=lr)
            for _ in range(steps):
                many = x.repeat(8, 1)
                many[small.repeat(8, 1) & (torch.rand(many.shape) < swap)] = 1
                opt.zero_grad()
                softplus(-net(many, q.repeat(8, 1, 1))).mean().backward()
                opt.step()
            net.eval()
            with torch.no_grad():
                got.append(torch.cat([(net(a, b) > 0).double().mean(1) for a, b in ((x, q), (xn, qn))]))
    got = torch.stack(got)
    return {k: float(v) for k, v in zip((*fit, *new), got.mean(0))}, [round(float(v), 5) for v in got[:, len(fit):].mean(1)]


def role_by_place(use):
    """{(kind, shape): share right} when a person's role is read from places in WordPieces: the most frequent role
    in training at the person's own place, and at that place given all four. One half where training never had it."""
    fit, new, out = shapes("fit"), shapes(use), {}
    spots = lambda s: [S.pieces(s)[1][i] for i in s.at]  # noqa: E731
    for what, key in (("own place", lambda at, x: at[x]), ("all four places", lambda at, x: (x, *at))):
        seen = defaultdict(Counter)
        for s in fit.values():
            for x in range(4):
                seen[key(spots(s), x)][x in s.doers] += 1

        def right(s):
            c = [(seen[key(spots(s), x)], x in s.doers) for x in range(4)]                                  # noqa: B023
            return float(np.mean([0.5 if n[True] == n[False] else (n[True] > n[False]) == did for n, did in c]))
        out[what] = {k: right(s) for k, s in {**fit, **new}.items()}
    return out
