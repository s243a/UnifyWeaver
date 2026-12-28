#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""The practice sentences: those of ../rule_gates and its own test, which is used up. No Wikipedia text is kept.

    python3 known.py make FRAMES.json     # run/practice.json, from [[pair, sentence, frames], ...] and run/practice_closeness.json
    python3 known.py check
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, f'{HERE}/../who_did_what']
import judge  # noqa: E402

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


def make(frames):
    import related
    with open(frames) as f:
        found = {(p, s): v for p, s, v in json.load(f)}
    table, rows = read('run/practice_closeness.json'), before()
    if {(r['pair'], r['sentence']) for r in rows} != set(found):
        raise SystemExit('not the frames of these sentences')
    for r in rows:
        r['related'] = related.closest(found[r['pair'], r['sentence']], table.get(r['relation'], {}))
    with open(f'{HERE}/run/practice.json', 'w') as f:
        f.write('[\n' + ',\n'.join(json.dumps(r, ensure_ascii=False) for r in rows) + '\n]\n')
    check()


def check():
    """Stops unless the practice rows are the earlier ones with nothing but the related readings added, and those have their closeness."""
    rows, table = read('run/practice.json'), read('run/practice_closeness.json')
    if [{k: v for k, v in r.items() if k != 'related'} for r in rows] != before():
        raise SystemExit('not the sentences of the earlier tests')
    if any(x[0] not in table[r['relation']][x[2]] for r in rows for x in r['related'].values()):
        raise SystemExit('a closeness that is not in the table')
    print(len(rows), 'practice sentences, as in the earlier tests')


if __name__ == '__main__':
    {'make': make, 'check': check}[sys.argv[1]](*sys.argv[2:])
