# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""What sentence shapes give away without BERT: two partner readouts of the surface, and roles from places.

They see places, small words, marks and order. People, verbs and adverbs are only kinds of word, so
a shape gives one sentence, whatever the set of people. learn() sees the eight training shapes and nothing
else, in the development run. apply() trains nothing.
"""

from __future__ import annotations

import json
from collections import Counter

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


def credit(m):
    """As for the readouts: a tie counts one half. Sums that differ from 0 by rounding alone are ties."""
    m = np.round(np.asarray(m, dtype=float), 9)
    return (m > 0) + 0.5 * (m == 0)


def spots(s):
    return [S.pieces(s)[1][i] for i in s.at]


PLACES = {"own place": lambda at, x: str(at[x]), "all four places": lambda at, x: " ".join(map(str, (x, *at)))}


def learn_simple(fit, steps=2000, lr=0.05, l2=1e-3):
    """{feature: weight} of a linear readout."""
    rows = [Counter(features(s, x, a)) for s in fit for x, a, _ in asks(s)], [Counter(features(s, x, b)) for s in fit for x, _, b in asks(s)]
    names = sorted({g for c in (*rows[0], *rows[1]) for g in c})
    A, w = np.array([[a[g] - b[g] for g in names] for a, b in zip(*rows)], dtype=float), np.zeros(len(names))
    for _ in range(steps):
        w += lr * (A.T @ (1 / (1 + np.exp(A @ w))) / len(A) - l2 * w)
    return dict(zip(names, w.tolist()))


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


def table(sents, words):
    ids = torch.zeros((len(sents), max(len(s.words) for s in sents)), dtype=torch.long)
    for i, s in enumerate(sents):
        ids[i, :len(s.words)] = torch.tensor([words.get(w, 1) for w in bare(s)])                 # 0 is the end, 1 is unknown
    return ids, torch.tensor([[[s.at[j] for j in a] for a in asks(s)] for s in sents])


def learn_strong(fit, words, seeds=8, steps=400, lr=1e-3, swap=0.1):
    """[one trained net's weights per seed]"""
    x, q = table(fit, words)
    small, out = (x > 1) & (x != words["P"]) & (x != words["V"]) & (x != words["A"]), []
    for seed in range(seeds):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            net = Small(len(words) + 2)
            opt = torch.optim.Adam(net.parameters(), lr=lr)
            for _ in range(steps):
                many = x.repeat(8, 1)
                many[small.repeat(8, 1) & (torch.rand(many.shape) < swap)] = 1
                opt.zero_grad()
                softplus(-net(many, q.repeat(8, 1, 1))).mean().backward()
                opt.step()
        out.append({k: v.detach().clone() for k, v in net.state_dict().items()})
    return out


def learn(**strong):
    """Everything the controls know, as arrays: the roster lists them by digest beside the readouts."""
    fit = list(shapes("fit").values())
    words = {w: i + 2 for i, w in enumerate(sorted({w for s in fit for w in bare(s)}))}
    seen = {what: {} for what in PLACES}
    for what, key in PLACES.items():
        for s in fit:
            for x in range(4):
                n = seen[what].setdefault(key(spots(s), x), [0, 0])
                n[x in s.doers] += 1
    nets = learn_strong(fit, words, **strong)
    text = json.dumps({"simple": learn_simple(fit), "words": words, "places": seen}, sort_keys=True).encode()
    return {"text": np.frombuffer(text, dtype=np.uint8).copy(), **{f"{i}|{k}": v.numpy() for i, net in enumerate(nets) for k, v in net.items()}}


def apply(learned, use):
    """{control: {(kind, shape): share right}} on the training shapes and those of one use, and each seed's mean over the new ones."""
    sents, known = {**shapes("fit"), **shapes(use)}, json.loads(learned["text"].tobytes())
    weight = known["simple"]
    score = lambda s, x, y: sum(weight.get(g, 0.0) for g in features(s, x, y))  # noqa: E731
    simple = {k: float(np.mean(credit([score(s, x, a) - score(s, x, b) for x, a, b in asks(s)]))) for k, s in sents.items()}
    (ids, q), got = table(list(sents.values()), known["words"]), []
    for i in sorted({int(k.split("|")[0]) for k in learned if "|" in k}):
        net = Small(len(known["words"]) + 2)
        net.load_state_dict({k.split("|")[1]: torch.from_numpy(v) for k, v in learned.items() if k.startswith(f"{i}|")})
        net.eval()
        with torch.no_grad():
            got.append(credit(net(ids, q).numpy()).mean(1))
    got, new = np.array(got), [i for i, k in enumerate(sents) if S.EVERY[k[0]].use != "fit"]
    places = {}
    for what, key in PLACES.items():
        n = {k: [(known["places"][what].get(key(spots(s), x), [0, 0]), x in s.doers) for x in range(4)] for k, s in sents.items()}
        places[what] = {k: float(np.mean(credit([(c[1] - c[0]) * (1 if did else -1) for c, did in v]))) for k, v in n.items()}
    return {"simple": simple, "strong": dict(zip(sents, got.mean(0).tolist())), "strong, mean over the new shapes by seed": got[:, new].mean(1).tolist(),
            "role from places": places}
