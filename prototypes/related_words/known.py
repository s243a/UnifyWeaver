#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""The practice sentences: those of ../rule_gates and its own test, which is used up. No Wikipedia text is kept.

    python3 known.py make FRAMES.json     # run/practice.json and run/practice_frames.json, from [[pair, sentence, frames], ...] and run/practice_closeness.json
    python3 known.py check
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, f'{HERE}/../who_did_what']
import judge  # noqa: E402
import related  # noqa: E402

GATES = '../rule_gates/'
SOURCES = tuple(GATES + n for n in ('run/practice.json', 'run/readings.json', 'run/model.json', 'run/votes.json', 'frozen.json', 'pairs.json'))


def read(name):
    with open(f'{HERE}/{name}') as f:
        return json.load(f)


def before():
    """The rows of ../rule_gates: its practice sentences, and the sentences of its test with their settled votes."""
    votes, model, texts = read(GATES + 'run/votes.json'), read(GATES + 'run/model.json'), read(GATES + 'frozen.json')['texts']
    said = judge.settled(*({tuple(k.split(' ')): a for k, a in votes[n].items()} for n in 'ABC'))
    rows = read(GATES + 'run/practice.json')
    for r in read(GATES + 'run/readings.json'):
        k = f"{r['pair']} {r['sentence']}"
        rows.append({'pair': r['pair'], 'relation': r['relation'], 'sentence': r['sentence'], 'cosine': texts[k][0], 'model': model[k],
                     'label': said[r['pair'], r['sentence']], 'by': r['by'], 'to': r['to']})
    return rows


def lines(rows):
    return '[\n' + ',\n'.join(json.dumps(r, ensure_ascii=False) for r in rows) + '\n]\n'


def with_related():
    """The earlier rows with their related readings, made again from the kept frames and their closeness."""
    kept, table, rows = read('run/practice_frames.json'), read('run/practice_closeness.json'), before()
    found = {(p, s): v for p, s, v in kept}
    if len(found) != len(kept) or {(r['pair'], r['sentence']) for r in rows} != set(found) or not all(related.eligible(f) for v in found.values() for f in v):
        raise SystemExit('not the frames of these sentences')
    return [{**r, 'related': related.closest(found[r['pair'], r['sentence']], table.get(r['relation'], {}))} for r in rows]


def make(frames):
    with open(frames) as f:
        some = [[p, s, [x for x in v if related.eligible(x)]] for p, s, v in json.load(f)]
    with open(f'{HERE}/run/practice_frames.json', 'w') as f:
        f.write(lines(some))
    with open(f'{HERE}/run/practice.json', 'w') as f:
        f.write(lines(with_related()))
    check()


def check():
    """Stops unless the practice rows are what the earlier rows, the kept frames and their closeness give."""
    rows = read('run/practice.json')
    if rows != with_related():
        raise SystemExit('not the sentences of the earlier tests with their frames')
    print(len(rows), 'practice sentences, as in the earlier tests')


if __name__ == '__main__':
    {'make': make, 'check': check}[sys.argv[1]](*sys.argv[2:])
