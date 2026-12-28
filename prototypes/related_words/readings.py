#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""What Prolog reads in the new sentences. No label is read.

    NAMES=... WNDB=... BERT_DIR=... python3 readings.py exact PAIRS.json CAND_DIR run/readings.json     # the searched word, as in ../rule_gates
    NAMES=... WNDB=...              python3 readings.py frames CAND_DIR run/frames.json                 # every bare frame
                                    python3 readings.py jobs run/frames.json JOBS.json                  # what closeness.py has to score
    MNLI_DIR=...                    python3 readings.py close JOBS.json PART.json K N
                                    python3 readings.py join run/closeness.json PART.json ...
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import closeness  # noqa: E402
import seek  # noqa: E402  (first of all: it notes the older actions before anything replaces them)


def exact(*args):
    sys.path.insert(0, f'{HERE}/../other_party')
    import look
    import relations
    look.ACTIONS = seek.actions()
    relations.TEST, relations.PRACTICE = look.ACTIONS, {}
    look.main(*args)


def frames(cand, target):
    import spacy

    import frames as F
    with open(f'{HERE}/pairs.json') as f:
        pairs = json.load(f)
    rows = [(p, r) for p in pairs for r in json.load(open(f"{cand}/{p['id']}.json"))['top']]
    docs = list(spacy.load('en_core_web_md').pipe(r['text'] for _, r in rows))
    found = F.find([(d, p['anchor'], seek.NEW[p['relation']][1], seek.NEW[p['relation']][0]) for d, (p, _) in zip(docs, rows, strict=True)])
    with open(target, 'w') as f:
        f.write('[\n' + ',\n'.join(json.dumps([p['id'], r['id'], x], ensure_ascii=False) for (p, r), x in zip(rows, found, strict=True)) + '\n]\n')
    print(len(rows), 'sentences,', sum(map(bool, found)), 'with a frame')


def jobs(source, target):
    action = {p['id']: p['relation'] for p in json.load(open(f'{HERE}/pairs.json'))}
    out = sorted({(action[p], x['frame']) for p, _, some in json.load(open(source)) for x in some if x['careful'] in ('right', 'unknown') and not x['exact']})
    with open(target, 'w') as f:
        json.dump(out, f, ensure_ascii=False)
    print(len(out), 'pairs of an action and a frame')


if __name__ == '__main__':
    {'exact': exact, 'frames': frames, 'jobs': jobs, 'close': lambda *a: closeness.score(seek.NEW, *a), 'join': closeness.join}[sys.argv[1]](*sys.argv[2:])
