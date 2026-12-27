#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""Packets for the blind readers, and their answers put together. One answer covers both searches of a pair.

    python3 judge.py packets PAIRS.json CAND_DIR OUT_DIR SIZE        # for readers A and B, SIZE pairs to a file
    python3 judge.py third PAIRS.json CAND_DIR ANSWER_DIR OUT_DIR    # where A and B differ or can't tell
    python3 judge.py labels PAIRS.json CAND_DIR ANSWER_DIR VOTES.json

A packet has no rank and no score, and each reader gets another order. An answer is "t07.12 by", with the words of
codebook.md.
"""
import collections
import glob
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import relations  # noqa: E402

SEED = 20261228
SAYS = ('by', 'to', 'both', 'none', 'unsure')


def shuffled(cand, reader, pair):
    rows = sorted(json.load(open(f"{cand}/{pair['id']}.json"))['top'], key=lambda r: r['id'])
    random.Random(f"{SEED} {reader} {pair['id']}").shuffle(rows)
    return list(enumerate(rows, 1))


def write(path, blocks):
    with open(path, 'w') as f:
        for p, rows in blocks:
            said = relations.statements(p['relation'], p['x'])
            f.write(f"PAIR {p['id']}: X = {p['x']}\n   by: {said['by']}\n   to: {said['to']}\n"
                    + ''.join(f"{p['id']}.{n} {r['text']}\n" for n, r in rows) + '\n')


def packets(pairs, cand, target, size):
    pairs = json.load(open(pairs))
    for reader in 'AB':
        for i in range(0, len(pairs), int(size)):
            write(f'{target}/{reader}_{i:02}.txt', [(p, shuffled(cand, reader, p)) for p in pairs[i:i + int(size)]])


def answers(pairs, cand, folder, reader, only=None):
    """{(pair, sentence): answer}. Stops unless every sentence asked has exactly one."""
    said, out = collections.defaultdict(list), {}
    for path in sorted(glob.glob(f'{folder}/{reader}_*.ans')):
        for line in filter(str.strip, open(path)):
            n, a = line.split()
            said[n].append(a)
    for p in pairs:
        for n, r in shuffled(cand, reader, p):
            if only is None or (p['id'], r['id']) in only:
                got = said.pop(f"{p['id']}.{n}", [])
                if len(got) != 1 or got[0] not in SAYS:
                    raise ValueError(f"{reader} {p['id']}.{n}: {got}")
                out[p['id'], r['id']] = got[0]
    if said:
        raise ValueError(f'{reader} answered what was not asked: {list(said)[:5]}')
    return out


def open_pairs(a, b):
    return {k for k in a if a[k] != b[k] or a[k] == 'unsure'}


def third(pairs, cand, folder, target):
    pairs = json.load(open(pairs))
    asked = open_pairs(*(answers(pairs, cand, folder, x) for x in 'AB'))
    blocks = [(p, [(n, r) for n, r in shuffled(cand, 'C', p) if (p['id'], r['id']) in asked]) for p in pairs]
    write(f'{target}/C_00.txt', [b for b in blocks if b[1]])
    print(len(asked), 'sentences for the third reader')


def settle(votes):
    """Each direction by itself: yes when two of three say so, unsure when no two agree."""
    out = {}
    for way in ('by', 'to'):
        says = collections.Counter('unsure' if v == 'unsure' else 'yes' if v in (way, 'both') else 'no' for v in votes if v)
        top, n = says.most_common(1)[0]
        out[way] = top if n >= 2 else 'unsure'
    return out


def labels(pairs, cand, folder, target):
    pairs = json.load(open(pairs))
    a, b = (answers(pairs, cand, folder, x) for x in 'AB')
    c = answers(pairs, cand, folder, 'C', open_pairs(a, b))
    votes = {'settled': {k: settle((a[k], b[k], c.get(k))) for k in a}, 'A': a, 'B': b, 'C': c}
    json.dump({name: {' '.join(k): v for k, v in votes[name].items()} for name in votes}, open(target, 'w'), indent=0)
    n = len(a)
    same = sum(a[k] == b[k] for k in a) / n
    chance = sum(sum(x == s for x in a.values()) * sum(x == s for x in b.values()) for s in SAYS) / n ** 2
    kinds = collections.Counter(' '.join(f'{w}:{v}' for w, v in s.items()) for s in votes['settled'].values())
    print(n, 'sentences; A and B agree on', f'{same:.1%}, kappa {(same - chance) / (1 - chance):.2f};', len(c), 'to C;', dict(kinds))


if __name__ == '__main__':
    {'packets': packets, 'third': third, 'labels': labels}[sys.argv[1]](*sys.argv[2:])
