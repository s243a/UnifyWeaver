#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""spaCy links the words; times.pl does the rest. 

answers([(doc, verb, from_day, to_day), ...]) gives for each: Prolog's answer, the rule, the answer from the rules that only link a date
to the verb, and {first word of a date: its answer} for every date of the sentence, whoever it belongs to."""
import os
import subprocess
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ENDS = -10 ** 9, 10 ** 9


def day(y, m=1, d=1):
    return y * 372 + (m - 1) * 31 + d


def atom(s):
    return "'" + s.replace('\\', '\\\\').replace("'", "\\'").replace('\n', ' ') + "'"


def facts(k, doc):
    for t in doc:
        yield f'word({k}, {t.i}, {atom(t.lower_)}, {t.pos_.lower()}, {atom(t.dep_.lower())}, {t.head.i}).\n'


def answers(asked):
    docs = {}
    for d, *_ in asked:
        docs.setdefault(id(d), (len(docs), d))
    with tempfile.TemporaryDirectory() as f:
        with open(f'{f}/facts.pl', 'w') as out:
            for k, d in docs.values():
                out.writelines(facts(k, d))
            for q, (d, v, a, b) in enumerate(asked):
                out.write(f'ask({q}, {docs[id(d)][0]}, {v}, {a}, {b}).\n')
        p = subprocess.run(['swipl', '-q', '-g', 'main', '-t', 'halt', f'{HERE}/times.pl', '--', f'{f}/facts.pl'],
                           capture_output=True, text=True, timeout=600, stdin=subprocess.DEVNULL)
    if p.returncode or p.stderr.strip():
        raise RuntimeError(p.stderr[-2000:])
    rows = [x.split('\t') for x in p.stdout.splitlines()]
    if [int(r[0]) for r in rows] != list(range(len(asked))):
        raise RuntimeError('an answer is missing')
    return [(r[1], r[2], r[3], {int(k): v for k, v in (m.split('=') for m in r[4].strip('[]').split(',') if m)}) for r in rows]
