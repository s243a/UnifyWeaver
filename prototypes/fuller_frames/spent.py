#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""The practice sentences: those of ../related_words and its own test, which is used up. No Wikipedia text is kept.

    python3 spent.py make      # run/practice.json, from the earlier files, run/practice_frames.json and run/practice_own.json
    python3 spent.py check
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import meaning  # noqa: E402

sys.path.insert(0, f'{HERE}/../who_did_what')
import judge  # noqa: E402

LAST = '../related_words/'
SOURCES = tuple(LAST + n for n in ('run/practice.json', 'run/readings.json', 'run/model.json', 'run/votes.json', 'frozen.json', 'pairs.json', 'run/practice_closeness.json',
                                   'run/closeness.json', 'run/trained.json'))


def read(name):
    return meaning.read(f'{HERE}/{name}')


def before():
    """The rows of ../related_words: its practice sentences, and the sentences of its test with their settled votes."""
    votes, model, texts = read(LAST + 'run/votes.json'), read(LAST + 'run/model.json'), read(LAST + 'frozen.json')['texts']
    said = judge.settled(*({tuple(k.split(' ')): a for k, a in votes[n].items()} for n in 'ABC'))
    rows = [{k: v for k, v in r.items() if k != 'related'} for r in read(LAST + 'run/practice.json')]
    for r in read(LAST + 'run/readings.json'):
        k = f"{r['pair']} {r['sentence']}"
        rows.append({'pair': r['pair'], 'relation': r['relation'], 'sentence': r['sentence'], 'cosine': texts[k][0], 'model': model[k],
                     'label': said[r['pair'], r['sentence']], 'by': r['by'], 'to': r['to']})
    return rows


def bare():
    """How closely the older frames mean their actions, as it was scored for ../related_words."""
    out = {}
    for name in ('run/practice_closeness.json', 'run/closeness.json'):
        for action, table in read(LAST + name).items():
            out.setdefault(action, {}).update(table)
    return out


def with_frames():
    found, own, old, rows = read('run/practice_frames.json'), read('run/practice_own.json'), bare(), before()
    kept = {(p, s): v for p, s, v in found}
    if len(kept) != len(found) or {(r['pair'], r['sentence']) for r in rows} != set(kept):
        raise SystemExit('not the frames of these sentences')
    return [{**r, **meaning.closest(kept[r['pair'], r['sentence']], old.get(r['relation'], {}), own.get(r['relation'], {}))} for r in rows]


def make():
    meaning.lines(f'{HERE}/run/practice.json', with_frames())
    check()


def check():
    """Stops unless the practice rows are what the earlier files and the kept frames give."""
    rows, older = read('run/practice.json'), {(r['pair'], r['sentence']): r['related'] for r in read(LAST + 'run/practice.json')}
    if rows != with_frames():
        raise SystemExit('not the sentences of the earlier tests with their frames')
    for r in rows:                                               # the bare frames give exactly what they gave there
        was = older.get((r['pair'], r['sentence']))
        if was is not None and {w: v[:2] for w, v in was.items()} != r['bare']:
            raise SystemExit(f"{r['pair']} {r['sentence']}: not the closeness of ../related_words")
    print(len(rows), 'practice sentences, as in the earlier tests')


if __name__ == '__main__':
    {'make': make, 'check': check}[sys.argv[1]]()
