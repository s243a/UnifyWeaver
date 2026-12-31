#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""Packets for the blind readers, and their answers put together, with the words of ../who_did_what/codebook.md.

    python3 list_readers.py packets WORK_DIR SIZE     # for readers A and B, once the test is frozen and committed
    python3 list_readers.py third   WORK_DIR          # where A and B differ or can't tell
    python3 list_readers.py votes   WORK_DIR          # run/votes.json and run/attested.json

A packet has no reading, no kind and no score.
"""
import collections
import glob
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import list_arms as arms  # noqa: E402

who, read, topic = arms.judge, arms.read, arms.seek.topic
VOTES, SAID = f'{HERE}/run/votes.json', 'every line written by myself'


def places(work):
    import list_result
    who.relations.TEST, who.relations.PRACTICE = arms.seek.actions(), {}   # the older script writes the two statements, and knows only its own actions
    list_result.check(work)
    list_result.sealed()
    for name, frozen in (('HOW.md', f'{HERE}/HOW.md'), ('codebook.md', f'{HERE}/../who_did_what/codebook.md')):
        if not os.path.exists(f'{work}/judge/{name}'):
            raise SystemExit(f'put {name} beside the packets first')
        with open(f'{work}/judge/{name}') as a, open(frozen) as b:
            if a.read() != b.read():
                raise SystemExit(f'not the frozen {name}')
    return read(f'{HERE}/pairs.json'), f'{work}/cand', f'{work}/judge'


def packets(work, size):
    pairs, cand, folder = places(work)
    for reader in 'AB':
        block, n, k = [], 0, 0
        for p in pairs:
            rows = who.shuffled(cand, reader, p)
            block, n = block + [(p, rows)], n + len(rows)
            if n >= int(size) or p is pairs[-1]:
                who.write(f'{folder}/{reader}_{k:02}.txt', block)
                block, n, k = [], 0, k + 1
        print(reader, k, 'packets')


def third(work):
    pairs, cand, folder = places(work)
    asked = who.open_pairs(*(who.answers(pairs, cand, folder, x) for x in 'AB'))
    blocks = [(p, [(n, r) for n, r in who.shuffled(cand, 'C', p) if (p['id'], r['id']) in asked]) for p in pairs]
    who.write(f'{folder}/C_00.txt', [b for b in blocks if b[1]])
    print(len(asked), 'sentences for the third reader')


def votes(work):
    pairs, cand, folder = places(work)
    if os.path.exists(VOTES):
        raise SystemExit('the votes are there already')
    a, b = (who.answers(pairs, cand, folder, x) for x in 'AB')
    c = who.answers(pairs, cand, folder, 'C', who.open_pairs(a, b))
    said = {}
    for path in sorted(glob.glob(f'{folder}/*.ans')):                    # what each reader said at the end about how the answers were written
        done = path[:-3] + 'done'
        said[os.path.basename(path)[:-4]] = open(done).read().strip() if os.path.exists(done) else 'MISSING'
    topic.write(f'{HERE}/run/attested.json', said)
    print('readers who said that they wrote every line themselves:', sum(v == SAID for v in said.values()), 'of', len(said))
    topic.write(VOTES, {n: {' '.join(k): v for k, v in x.items()} for n, x in (('A', a), ('B', b), ('C', c))})
    print(agreement(a, b), f'{len(c)} to C;', dict(collections.Counter(a.values())))


def agreement(a, b):
    same = sum(a[k] == b[k] for k in a) / len(a)
    chance = sum(sum(x == s for x in a.values()) * sum(x == s for x in b.values()) for s in who.SAYS) / len(a) ** 2
    return f'A and B agree on {same:.1%}, kappa {(same - chance) / (1 - chance):.2f};'


def labels():
    """{(pair, sentence): {way: yes, no or unsure}}"""
    return who.settled(*({tuple(k.split()): a for k, a in x.items()} for x in map(read(VOTES).get, 'ABC')))


if __name__ == '__main__':
    what, *rest = sys.argv[1:]
    {'packets': packets, 'third': third, 'votes': votes}[what](*rest)
