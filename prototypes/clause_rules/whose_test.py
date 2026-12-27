#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""python whose_test.py sentences.json clauses.pt weights.pt [changes.json]      # clauses.pt from whose.py"""
import collections
import json
import random
import sys

import torch

import artifacts
import check
import joined
import whose_train as T


def vote(rows, w):
    """(noun, trust) for each clause."""
    X, group, _ = T.pack(rows)
    p, at, out = T.log_trust(w, X, group).exp(), 0, []
    for r in rows:
        q = p[at:at + len(r['candidates'])]
        at += len(q)
        out.append((r['candidates'][int(q.argmax())], float(q.max())))
    return out


def main():
    docs = [d for _, d in check.count.load(sys.argv[1])]
    data, w = artifacts.data(sys.argv[2]), artifacts.learned(sys.argv[3], 'whose')['weights']
    rows = data['rows']
    votes = vote(rows, w)
    new = {(r['k'], r['v'] + 1): b + 1 for r, (b, _) in zip(rows, votes)}
    acts = [[[a[0], a[1], new.get((k, a[1]), a[2]), *a[3:]] for a in x] for k, x in enumerate(data['acts'])]
    joined.report('the borrowing rule', docs, data['acts'])
    joined.report('attention votes', docs, acts)
    known = [(r, *v) for r, v in zip(rows, votes) if isinstance(r['spaCy'], int)]
    print(f"{len(known)} joined clauses with a subject in spaCy: the rule {sum(r['pick'] == r['spaCy'] for r, _, _ in known) / len(known):.1%}, attention {sum(b == r['spaCy'] for r, b, _ in known) / len(known):.1%}")
    moved = [(r, b, p) for r, b, p in known if b != r['pick']]
    print(len(moved), 'changed:', sum(b == r['spaCy'] for r, b, _ in moved), 'to spaCy\'s,', sum(r['pick'] == r['spaCy'] for r, b, _ in moved), 'away from it')
    for lo, hi in ((0, .5), (.5, .7), (.7, .9), (.9, 1.01)):
        x = [b == r['spaCy'] for r, b, p in known if lo <= p < hi]
        print(f'  trust {lo} to {min(hi, 1)}: {sum(x)} of {len(x)}')
    by = collections.defaultdict(lambda: [0, 0, 0])
    for r, b, _ in known:
        by[r['rule']] = [x + y for x, y in zip(by[r['rule']], (1, r['pick'] == r['spaCy'], b == r['spaCy']))]
    print({k: f'{a} to {b} of {n}' for k, (n, a, b) in by.items()})
    if len(sys.argv) > 4:                                   # for a reader who must not know which is which
        rnd, out = random.Random(8), []
        for r, (b, _) in zip(rows, votes):
            if b != r['pick']:
                pair = [(r['pick'], 'rule'), (b, 'attention')]
                rnd.shuffle(pair)
                out.append({'k': r['k'], 'v': r['v'], 'pair': pair})
        rnd.shuffle(out)
        json.dump(out, open(sys.argv[4], 'w'))


if __name__ == '__main__':
    main()
