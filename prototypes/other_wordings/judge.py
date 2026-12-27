#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""Packets for the blind readers, and their answers put together.

    python3 judge.py packets CAND_DIR OUT_DIR READER FIRST LAST     # searches FIRST..LAST-1 of searches.json
    python3 judge.py third CAND_DIR ANSWER_DIR OUT_DIR              # the pairs where A and B differ or can't tell
    python3 judge.py labels CAND_DIR ANSWER_DIR VOTES.json          # every reader's votes, and what two of three say
    python3 judge.py audit CAND_DIR VOTES.json AUDIT.txt            # 60 pairs for an outside reader

A packet shows a search and its sentences in an order drawn for that reader, with no rank and no score. A reader
answers one line per sentence: "14.3 yes", "14.4 no" or "14.5 unsure".
"""
import collections
import glob
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SEED = 20261227
SAYS = {'yes', 'no', 'unsure'}


def events():
    return [str(r['event_id']) for r in json.load(open(f'{HERE}/searches.json'))]


def shuffled(cand, reader, event):
    d = json.load(open(f'{cand}/{event}.json'))
    rows = sorted(d['top'], key=lambda r: r['id'])
    random.Random(f'{SEED} {reader} {event}').shuffle(rows)
    return d['query'], rows


def write(path, blocks):
    with open(path, 'w') as f:
        for event, query, rows in blocks:
            f.write(f'SEARCH {event}: {query}\n' + ''.join(f'{event}.{n} {t}\n' for n, t in rows) + '\n')


def packets(cand, target, reader, first, last):
    blocks = []
    for e in events()[int(first):int(last)]:
        query, rows = shuffled(cand, reader, e)
        blocks.append((e, query, [(n, r['text']) for n, r in enumerate(rows, 1)]))
    write(f'{target}/{reader}_{int(first):03}.txt', blocks)


def answers(cand, folder, reader, only=None):
    """{(search, sentence): answer}. Stops unless every sentence asked has exactly one."""
    said = collections.defaultdict(list)
    for path in sorted(glob.glob(f'{folder}/{reader}_*.ans')):
        for line in open(path):
            if line.strip():
                n, a = line.split()
                said[n].append(a)
    out = {}
    for e in events():
        for n, r in enumerate(shuffled(cand, reader, e)[1], 1):
            if only is not None and (e, r['id']) not in only:
                continue
            got = said.pop(f'{e}.{n}', [])
            if len(got) != 1 or got[0] not in SAYS:
                raise ValueError(f'{reader} {e}.{n}: {got}')
            out[e, r['id']] = got[0]
    if said:
        raise ValueError(f'{reader} answered what was not asked: {list(said)[:5]}')
    return out


def open_pairs(a, b):
    return {k for k in a if a[k] != b[k] or a[k] == 'unsure'}


def third(cand, folder, target, size=300):
    asked, count = open_pairs(answers(cand, folder, 'A'), answers(cand, folder, 'B')), 0
    parts = [[]]
    for e in events():
        query, rows = shuffled(cand, 'C', e)
        mine = [(n, r['text']) for n, r in enumerate(rows, 1) if (e, r['id']) in asked]
        if mine:
            if count + len(mine) > size:
                parts.append([])
                count = 0
            parts[-1].append((e, query, mine))
            count += len(mine)
    for i, blocks in enumerate(parts):
        write(f'{target}/C_{i:03}.txt', blocks)
    print(len(asked), 'pairs for the third reader, in', len(parts), 'packets')


def settle(a, b, c):
    top, n = collections.Counter(x for x in (a, b, c) if x).most_common(1)[0]
    return top if n >= 2 else 'unsure'


def labels(cand, folder, target):
    a, b = answers(cand, folder, 'A'), answers(cand, folder, 'B')
    c = answers(cand, folder, 'C', open_pairs(a, b))
    out = {k: settle(a[k], b[k], c.get(k)) for k in a}
    votes = {'settled': out, 'A': a, 'B': b, 'C': c}
    json.dump({name: {f'{e} {s}': x for (e, s), x in v.items()} for name, v in votes.items()}, open(target, 'w'), indent=0)
    n = len(a)
    chance = sum(sum(x == v for x in a.values()) * sum(x == v for x in b.values()) for v in SAYS) / n ** 2
    same = sum(a[k] == b[k] for k in a) / n
    print(n, 'pairs; A and B agree on', f'{same:.1%}, kappa {(same - chance) / (1 - chance):.2f};', dict(collections.Counter(out.values())))


def audit(cand, votes, target, each=30):
    """A fixed sample for someone outside this model family: 30 settled as right and 30 as not, from different searches."""
    said, rng, blocks, used = json.load(open(votes))['settled'], random.Random(SEED), [], set()
    for kind in ('yes', 'no'):
        pool = sorted(k for k, v in said.items() if v == kind)
        rng.shuffle(pool)
        kept = 0
        for k in pool:
            e = k.split(' ')[0]
            if e not in used and kept < int(each):
                used.add(e)
                kept += 1
                blocks.append(k)
    rng.shuffle(blocks)
    with open(target, 'w') as f:
        for k in blocks:
            e, s = k.split(' ')
            query, rows = shuffled(cand, 'audit', e)
            f.write(f'SEARCH {e}: {query}\n' + ''.join(f"{e}.{n} {r['text']}\n" for n, r in enumerate(rows, 1) if r['id'] == s) + '\n')


if __name__ == '__main__':
    {'packets': packets, 'third': third, 'labels': labels, 'audit': audit}[sys.argv[1]](*sys.argv[2:])
