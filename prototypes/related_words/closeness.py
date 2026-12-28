#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""How closely does a bare frame mean the searched action? "A lost to B" means "B beat A", and not "A beat B".

    MNLI_DIR=... python3 closeness.py score JOBS.json OUT.json K N     # JOBS: [[action, frame], ...], every Nth from the Kth
    python3 closeness.py join OUT.json PART.json ...

The language model reads the frame alone, with two pairs of names of the right kind for A and B, never the sentence and never the
searched name. {action: {frame: [same way, other way round]}}, each the mean log odds that the frame implies the statement, rounded to 3 places. The two
ways are judged apart, so a frame can mean both ("A merged with B") or neither.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, f'{HERE}/../other_wordings']
STAND_INS = {'countries': (('Norway', 'Kenya'), ('Peru', 'Japan')), 'companies': (('Siemens', 'Nestlé'), ('Philips', 'Danone')),
             'organizations': (('Oxfam', 'Interpol'), ('Greenpeace', 'UNESCO'))}


def fill(frame, a, b):
    return ' '.join({'A': a, 'B': b, 'B.': b + '.', "A's": a + "'s", "B's": b + "'s"}.get(w, w) for w in frame.split(' '))


def asked(actions, action, frame):
    """Four pairs of texts: for each two names, the action the same way and the other way round."""
    _, kind, past, before, _ = actions[action]
    return [(fill(frame, a, b), f'{x} {past} {before}{y}.') for a, b in STAND_INS[kind] for x, y in ((a, b), (b, a))]


def score(actions, jobs, target, k, n):
    import wording
    jobs = [tuple(j) for j in json.load(open(jobs))][int(k)::int(n)]
    jobs.sort(key=lambda j: len(j[1]))
    said = wording.Entail(os.environ['MNLI_DIR'])([t for j in jobs for t in asked(actions, *j)])
    with open(target, 'w') as f:
        json.dump([[*j, round((s[0] + s[2]) / 2, 3), round((s[1] + s[3]) / 2, 3)] for i, j in enumerate(jobs) for s in [said[4 * i:4 * i + 4]]], f, ensure_ascii=False)


def join(target, *parts):
    out = {}
    for part in parts:
        for action, frame, same, other in json.load(open(part)):
            if frame in out.setdefault(action, {}):
                raise SystemExit(f'{action}, {frame}: scored twice')
            out[action][frame] = [same, other]
    with open(target, 'w') as f:
        json.dump(out, f, indent=0, sort_keys=True, ensure_ascii=False)
