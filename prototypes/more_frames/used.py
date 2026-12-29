#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""The practice sentences: those of ../fuller_frames and its own test, which is used up. No Wikipedia text is kept.

    python3 used.py make      # run/practice.json, from the earlier files and run/practice_added.json
    python3 used.py check

run/practice_added.json has only what ../fuller_frames doesn't count: the added frames and those with the searched word, with their closeness.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import closer  # noqa: E402

sys.path.insert(0, f'{HERE}/../who_did_what')
import judge  # noqa: E402

meaning, LAST = closer.meaning, '../fuller_frames/'
SOURCES = tuple(LAST + n for n in ('run/practice.json', 'run/readings.json', 'run/model.json', 'run/votes.json', 'frozen.json', 'pairs.json', 'run/frames.json',
                                   'run/bare.json', 'run/own.json', 'run/trained.json'))


def read(name):
    return meaning.read(f'{HERE}/{name}')


def filled_in():
    """The 46 pairs of two answer files in which a script wrote "none" (../fuller_frames/sensitivity.py). Nothing here is trained on them."""
    ids = [p['id'] for p in read(LAST + 'pairs.json')]
    return {p for start in (69, 138) for p in ids[start:start + 23]}


def before(everything=False):
    """The rows of ../fuller_frames: its practice sentences, and the sentences of its test with their settled votes. everything: with the 46 pairs too."""
    votes, model, texts, bare, own = (read(LAST + n) for n in ('run/votes.json', 'run/model.json', 'frozen.json', 'run/bare.json', 'run/own.json'))
    said = judge.settled(*({tuple(k.split(' ')): a for k, a in votes[n].items()} for n in 'ABC'))
    frames, rows = {f'{p} {s}': x for p, s, x in read(LAST + 'run/frames.json')}, read(LAST + 'run/practice.json')
    for r in read(LAST + 'run/readings.json'):
        k = f"{r['pair']} {r['sentence']}"
        rows.append({'pair': r['pair'], 'relation': r['relation'], 'sentence': r['sentence'], 'cosine': texts['texts'][k][0], 'model': model[k], 'label': said[r['pair'], r['sentence']],
                     'by': r['by'], 'to': r['to'], **meaning.closest(frames[k], bare.get(r['relation'], {}), own.get(r['relation'], {}))})
    return rows if everything else [r for r in rows if r['pair'] not in filled_in()]


def with_added():
    new, rows, out = read('run/practice_added.json'), before(), []
    frames = {(p, s): x for p, s, x in new['frames']}
    if len(frames) != len(new['frames']) or not set(frames) <= {(r['pair'], r['sentence']) for r in rows}:
        raise SystemExit('not the added frames of these sentences')
    closer.well_formed(new['frames'], new['bare'], new['own'], {r['pair']: r['relation'] for r in rows}, closer.RULES)
    for r in rows:
        found = closer.closest(frames.get((r['pair'], r['sentence']), []), new['bare'].get(r['relation'], {}), new['own'].get(r['relation'], {}))
        out.append({**r, 'more': closer.better(r['fuller'], found['more'])})
    return out


def make():
    meaning.lines(f'{HERE}/run/practice.json', with_added())
    check()


def check():
    """Stops unless the practice rows are what the earlier files and the added frames give."""
    rows = read('run/practice.json')
    if rows != with_added():
        raise SystemExit('not the sentences of the earlier tests with their frames')
    print(len(rows), 'practice sentences, as in the earlier tests')


if __name__ == '__main__':
    {'make': make, 'check': check}[sys.argv[1]]()
