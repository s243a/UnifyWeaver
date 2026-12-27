#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""Packets for the blind readers, and their answers put together. One answer covers both searches of a pair.

    python3 judge.py packets PAIRS.json CAND_DIR OUT_DIR SIZE        # for readers A and B, SIZE pairs to a file
    python3 judge.py third PAIRS.json CAND_DIR ANSWER_DIR OUT_DIR    # where A and B differ or can't tell
    python3 judge.py labels PAIRS.json CAND_DIR ANSWER_DIR VOTES.json
    python3 judge.py audit PAIRS.json CAND_DIR OUT.txt               # 60 sentences for an outside reader, whatever the votes

With test.json every step first checks that the pairs, the codebook and the texts are the frozen ones. A packet has no rank and no score, and each reader gets another order. An answer is "t07.12 by", with the words of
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

SEED, AUDITED = 20261228, 60
SAYS = ('by', 'to', 'both', 'none', 'unsure')


def start(pairs, cand):
    """The pairs. For the test itself, only when they, the codebook and every text are as frozen."""
    rows = json.load(open(pairs))
    if any(p['id'][0] == 't' for p in rows):
        import freeze
        freeze.before_reading(pairs, cand)
    return rows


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
    pairs = start(pairs, cand)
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
    pairs = start(pairs, cand)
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


def settled(a, b, c):
    """Every sentence settled from the raw votes. Stops unless C has exactly the ones where A and B differ or can't tell."""
    if set(a) != set(b) or set(c) != open_pairs(a, b):
        raise ValueError('the votes of A, B and C do not fit together')
    return {k: settle((a[k], b[k], c.get(k))) for k in a}


def labels(pairs, cand, folder, target):
    """Writes the raw votes only. result.py settles them itself."""
    pairs = start(pairs, cand)
    a, b = (answers(pairs, cand, folder, x) for x in 'AB')
    c = answers(pairs, cand, folder, 'C', open_pairs(a, b))
    json.dump({name: {' '.join(k): v for k, v in votes.items()} for name, votes in (('A', a), ('B', b), ('C', c))}, open(target, 'w'), indent=0)
    n = len(a)
    same = sum(a[k] == b[k] for k in a) / n
    chance = sum(sum(x == s for x in a.values()) * sum(x == s for x in b.values()) for s in SAYS) / n ** 2
    kinds = collections.Counter(' '.join(f'{w}:{v}' for w, v in s.items()) for s in settled(a, b, c).values())
    print(n, 'sentences; A and B agree on', f'{same:.1%}, kappa {(same - chance) / (1 - chance):.2f};', len(c), 'to C;', dict(kinds))


def audit(pairs, cand, target):
    """A fixed random sample, one sentence of every pair, drawn without looking at a vote or a score."""
    pairs = start(pairs, cand)
    write(target, [(p, random.Random(f"{SEED} audit {p['id']}").sample(shuffled(cand, 'audit', p), 1)) for p in pairs][:AUDITED])


if __name__ == '__main__':
    {'packets': packets, 'third': third, 'labels': labels, 'audit': audit}[sys.argv[1]](*sys.argv[2:])
