#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""Packets for the blind readers, and their answers put together, with the words of ../who_did_what/codebook.md.

    python3 kind_readers.py packets WORK_DIR SIZE     # for readers A and B, once the test is frozen and committed
    python3 kind_readers.py third   WORK_DIR          # where A and B differ or can't tell
    python3 kind_readers.py votes   WORK_DIR          # run/votes.json and run/attested.json

A packet has no reading, no kind and no score.
"""
import collections
import glob
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SAID = 'every line written by myself'
sys.path[:0] = [HERE, f'{HERE}/../direction_check']
import kind_harvest  # noqa: E402

spec = importlib.util.spec_from_file_location('topic_readers', f'{HERE}/../topic_gates/readers.py')
last = importlib.util.module_from_spec(spec)
spec.loader.exec_module(last)
actions, who, VOTES = kind_harvest.actions, last.who, f'{HERE}/run/votes.json'


def places(work):
    import kind_result
    kind_result.check(work)
    kind_result.sealed()
    os.makedirs(f'{work}/judge', exist_ok=True)
    for name, frozen in (('HOW.md', f'{HERE}/HOW.md'), ('codebook.md', f'{HERE}/../who_did_what/codebook.md')):
        if not os.path.exists(f'{work}/judge/{name}'):
            raise SystemExit(f'put {name} beside the packets first')
        with open(f'{work}/judge/{name}') as a, open(frozen) as b:
            if a.read() != b.read():
                raise SystemExit(f'not the frozen {name}')
    return actions.read(f'{HERE}/run/kind_pairs.json'), f'{work}/cand', f'{work}/judge'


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
    for path in sorted(glob.glob(f'{folder}/*.ans')):           # what each reader said at the end about how the answers were written
        done = path[:-3] + 'done'
        said[os.path.basename(path)[:-4]] = open(done).read().strip() if os.path.exists(done) else 'MISSING'
    actions.write(f'{HERE}/run/attested.json', said)
    print('readers who said that they wrote every line themselves:', sum(v == SAID for v in said.values()), 'of', len(said))
    actions.write(VOTES, {n: {' '.join(k): v for k, v in x.items()} for n, x in (('A', a), ('B', b), ('C', c))})
    same = sum(a[k] == b[k] for k in a) / len(a)
    chance = sum(sum(x == s for x in a.values()) * sum(x == s for x in b.values()) for s in who.SAYS) / len(a) ** 2
    print(f'A and B agree on {same:.1%}, kappa {(same - chance) / (1 - chance):.2f}; {len(c)} to C;', dict(collections.Counter(a.values())))


def labels():
    v = {n: {tuple(k.split()): a for k, a in x.items()} for n, x in actions.read(VOTES).items()}
    return {' '.join(k): s for k, s in who.settled(v['A'], v['B'], v['C']).items()}


if __name__ == '__main__':
    what, *rest = sys.argv[1:]
    {'packets': packets, 'third': third, 'votes': votes}[what](*rest)
