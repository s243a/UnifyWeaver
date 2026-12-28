#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""Puts the practice sentences together from the three earlier tests, and checks them against those tests' own files.

    python3 practice.py make READINGS.json ... MODEL.json COSINES.json     # run/practice.json

READINGS are what ../other_party/look.py finds in the earlier sentences. MODEL and COSINES are for ../noun_rules, which
kept neither: {"pair sentence": {"by": s, "to": s}} and {"pair sentence": cosine}.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, f'{HERE}/../who_did_what']
import judge  # noqa: E402

VOTES = ('../noun_rules/run/votes.json', '../who_did_what/run/practice_votes.json', '../who_did_what/run/votes.json')
ROWS = ('../who_did_what/run/practice_rows.json', '../who_did_what/run/rows.json')
PAIRS = ('../noun_rules/pairs.json', '../who_did_what/practice.json', '../who_did_what/test.json')
SOURCES = VOTES + ROWS + PAIRS


def read(name):
    with open(f'{HERE}/{name}') as f:
        return json.load(f)


def labels():
    out = {}
    for name in VOTES:
        votes = read(name)
        for (pair, sentence), said in judge.settled(*({tuple(k.split(' ')): a for k, a in votes[n].items()} for n in 'ABC')).items():
            out[f'{pair} {sentence}'] = said
    return out


def make(*files):
    *readings, model, cosine = [json.load(open(f)) for f in files]
    said = labels()
    for name in ROWS:
        for r in read(name):
            model[f"{r['pair']} {r['sentence']}"], cosine[f"{r['pair']} {r['sentence']}"] = r['model'], r['cosine']
    rows = [{'pair': r['pair'], 'relation': r['relation'], 'sentence': r['sentence'], 'cosine': cosine[k], 'model': model[k], 'label': said[k], 'by': r['by'], 'to': r['to']}
            for part in readings for r in part for k in [f"{r['pair']} {r['sentence']}"]]
    with open(f'{HERE}/run/practice.json', 'w') as f:
        f.write('[\n' + ',\n'.join(json.dumps(r, ensure_ascii=False) for r in rows) + '\n]\n')
    check()


def check():
    """Stops unless the practice sentences are exactly the earlier ones, with their settled votes, actions, scores and cosines."""
    rows, said = read('run/practice.json'), labels()
    action = {p['id']: p['relation'] for name in PAIRS for p in read(name)}
    known = {f"{r['pair']} {r['sentence']}": r for name in ROWS for r in read(name)}
    keys = [f"{r['pair']} {r['sentence']}" for r in rows]
    if len(set(keys)) != len(keys) or set(keys) != set(said):
        raise SystemExit('not the sentences of the earlier tests')
    for k, r in zip(keys, rows, strict=True):
        if r['label'] != said[k] or r['relation'] != action[r['pair']] or k in known and (r['model'], r['cosine']) != (known[k]['model'], known[k]['cosine']):
            raise SystemExit(f'{k}: not as in the earlier test')
    print(len(rows), 'practice sentences, as in the earlier tests')


if __name__ == '__main__':
    {'make': make, 'check': check}[sys.argv[1]](*sys.argv[2:])
