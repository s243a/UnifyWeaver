#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""Packets for the blind readers, and their answers put together, with the words of ../who_did_what/codebook.md.

    python3 readers.py packets WORK_DIR practice|test READERS SIZE     # READERS: A for practice, AB for the test
    python3 readers.py third   WORK_DIR test                           # where A and B differ or can't tell
    python3 readers.py votes   WORK_DIR practice|test                  # run/practice_votes.json or run/test_votes.json

A packet has no reading, no rule, no topic and no score. Nobody tells a reader that Prolog read these sentences.
"""
import collections
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import actions  # noqa: E402
sys.path.insert(1, f'{HERE}/../who_did_what')
import relations  # noqa: E402
relations.TEST, relations.PRACTICE = actions.everything(), {}


def old():
    """../who_did_what/judge.py, which this file would hide under its own name."""
    import importlib.util
    spec = importlib.util.spec_from_file_location('who_judge', f'{HERE}/../who_did_what/judge.py')
    out = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(out)
    return out


who = old()


def places(work, which):
    """Where everything is. For the test only once it is frozen, and only while everything is as it was then."""
    if which == 'test':
        import topic_result as result
        result.check(work)
        result.sealed()
    return actions.read(f'{HERE}/{which}_pairs.json'), f'{work}/{which}_cand', f'{work}/{which}_judge'


def packets(work, which, readers, size):
    pairs, cand, folder = places(work, which)
    os.makedirs(folder, exist_ok=True)
    for reader in readers:
        block, n, k = [], 0, 0
        for p in pairs:
            rows = who.shuffled(cand, reader, p)
            block, n = block + [(p, rows)], n + len(rows)
            if n >= int(size) or p is pairs[-1]:
                who.write(f'{folder}/{reader}_{k:02}.txt', block)
                block, n, k = [], 0, k + 1
        print(reader, k, 'packets')


def third(work, which):
    pairs, cand, folder = places(work, which)
    asked = who.open_pairs(*(who.answers(pairs, cand, folder, x) for x in 'AB'))
    blocks = [(p, [(n, r) for n, r in who.shuffled(cand, 'C', p) if (p['id'], r['id']) in asked]) for p in pairs]
    who.write(f'{folder}/C_00.txt', [b for b in blocks if b[1]])
    print(len(asked), 'sentences for the third reader')


def votes(work, which):
    pairs, cand, folder = places(work, which)
    if os.path.exists(f'{HERE}/run/{which}_votes.json'):
        raise SystemExit('the votes are there already')
    out = {'A': who.answers(pairs, cand, folder, 'A')}
    if which == 'test':
        out['B'] = who.answers(pairs, cand, folder, 'B')
        out['C'] = who.answers(pairs, cand, folder, 'C', who.open_pairs(out['A'], out['B']))
        a, b = out['A'], out['B']
        same = sum(a[k] == b[k] for k in a) / len(a)
        chance = sum(sum(x == s for x in a.values()) * sum(x == s for x in b.values()) for s in who.SAYS) / len(a) ** 2
        print(f'A and B agree on {same:.1%}, kappa {(same - chance) / (1 - chance):.2f}; {len(out["C"])} to C')
    actions.write(f'{HERE}/run/{which}_votes.json', {n: {' '.join(k): v for k, v in x.items()} for n, x in out.items()})
    print(collections.Counter(out['A'].values()))


def labels(which):
    """{'pair sentence': {by: yes, no or unsure, to: ...}}"""
    v = {n: {tuple(k.split()): a for k, a in x.items()} for n, x in actions.read(f'{HERE}/run/{which}_votes.json').items()}
    if which == 'test':
        return {' '.join(k): s for k, s in who.settled(v['A'], v['B'], v['C']).items()}
    return {' '.join(k): {w: 'unsure' if a == 'unsure' else 'yes' if a in (w, 'both') else 'no' for w in ('by', 'to')} for k, a in v['A'].items()}


if __name__ == '__main__':
    what, *rest = sys.argv[1:]
    {'packets': packets, 'third': third, 'votes': votes}[what](*rest)
