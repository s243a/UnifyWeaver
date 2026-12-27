#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""The clause rules with each word's use scored by BERT, against WordNet's shares alone.

python choose.py sentences.json sentences.pt layer.pt [more.pt ...]
"""
import collections
import sys

import torch

import artifacts
import check
import use_layer
from bert_uses import CLASSES, content


def given(docs, data, layer=None, prior=1, least=.03, guess=False):
    """{(sentence, place): {use: share}} for the words with several uses. Only uses that the word table allows can win."""
    out = {}
    for k, d in enumerate(docs):
        S = use_layer.scores(layer, data['states'][k][layer['layer']]) if layer else None
        for t in d:
            u = content(t.text, t.i == 0)
            if len(u) < 2:
                continue
            p = torch.ones(len(CLASSES))
            if layer:
                p = p * S[t.i]
            if guess:
                p = p * (data['guess'][k, t.i] + .01)
            v = {c: float(p[CLASSES.index(c)]) * s ** prior for c, s in u.items()}
            total = sum(v.values())
            v = {c: x / total for c, x in v.items()} if total else u
            top = max(v.values())
            out[k, t.i] = {c: x for c, x in v.items() if x >= min(least, top)}
    return out


def report(name, docs, g, tags=False):
    right = n = 0
    for k, d in enumerate(docs):
        for t in d:
            u = content(t.text, t.i == 0)
            want = check.TAG.get(t.tag_)
            if len(u) > 1 and want in u:
                v = g[k, t.i] if g else u
                n += 1
                right += max(v, key=v.get) == want or tags
    rows = check.compare(docs, check.prolog(docs, tags, g))
    ours, theirs = [r for r in rows if r[3]], [r for r in rows if r[2]]
    plain = [r for r in theirs if r[2][2] <= check.SIMPLE]
    same = sum(r[4] == 'same' for r in ours)
    c = collections.Counter(r[4] for r in ours)
    print(f"{name:34} word uses {right / n:.1%} of {n} | read {len(ours)}, same {same / len(ours):.1%}, no such action {c['no such action'] / len(ours):.1%}"
          f" | within the rules {sum(r[4] == 'same' for r in plain) / len(plain):.1%} | all {same / len(theirs):.1%}", flush=True)
    return rows


def main():
    docs = [d for _, d in check.count.load(sys.argv[1])]
    data = artifacts.data(sys.argv[2])
    report('WordNet alone', docs, None)
    report('BERT fills the blank', docs, given(docs, data, guess=True))
    for path in sys.argv[3:]:
        layer = artifacts.learned(path, 'use_layer')
        report(f'layer {path}', docs, given(docs, data, layer))
        report(f'layer {path} and blank', docs, given(docs, data, layer, guess=True))
    report("spaCy's tags", docs, None, tags=True)


if __name__ == '__main__':
    main()
