#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""spaCy links the words; amounts.pl does the rest."""
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))


def atom(s):
    return "'" + s.replace('\\', '\\\\').replace("'", "\\'").replace('\n', ' ') + "'"


def run(goal, docs, asked=()):
    with tempfile.TemporaryDirectory() as f:
        with open(f'{f}/facts.pl', 'w') as out:
            for k, d in enumerate(docs):
                out.writelines(f'word({k}, {t.i}, {atom(t.lower_)}, {t.pos_.lower()}, {atom(t.dep_.lower())}, {t.head.i}).\n' for t in d)
            out.writelines(f'ask({q}, {k}, {t}, {p}, {way}, {n!r}).\n' for q, (k, t, p, way, n) in enumerate(asked))
        p = subprocess.run(['swipl', '-q', '-g', goal, '-t', 'halt', f'{HERE}/amounts.pl', '--', f'{f}/facts.pl'], capture_output=True, text=True, timeout=300, stdin=subprocess.DEVNULL)
    if p.returncode or p.stderr.strip():
        raise RuntimeError(p.stderr[-2000:])
    return [x.split('\t') for x in p.stdout.splitlines()]


def amounts(docs):
    """For each doc [(first word, last word, dimension, least, most, its unit at least, its unit at most)] in metres, square metres, kilograms or metres a second. 0 or inf is no bound."""
    out = [[] for _ in docs]
    for k, f, e, d, lo, hi, _, k1, k2 in run('amounts', docs):
        out[int(k)].append((int(f), int(e), d, float(lo), float(hi), float(k1), float(k2)))
    return [sorted(a) for a in out]


def answers(docs, asked):
    """asked: [(doc number, head of the thing, property, more or less, number in the base unit)] -> [(yes, no or unknown, the rule)]"""
    rows = run('answers', docs, asked)
    if [int(r[0]) for r in rows] != list(range(len(asked))):
        raise RuntimeError('an answer is missing')
    return [tuple(r[1:]) for r in rows]


if __name__ == '__main__':
    import spacy
    docs = [spacy.load('en_core_web_md')(t) for t in sys.argv[1:]]
    a, o = run('amounts', docs), run('owners', docs)
    for k, d in enumerate(docs):
        print(d.text, *[x[1:] for x in a if x[0] == str(k)], *[x[1:] for x in o if x[0] == str(k)], sep='\n   ')
