#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""spaCy links the words; lengths.pl does the rest."""
import importlib.util
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, f'{HERE}/../{path}.py')
    out = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(out)
    return out


dates = sys.modules.setdefault('read', load('dates_of_lengths', 'date_filter/read'))          # date_filter/statements.py asks for it by this name


def run(goal, docs, asked=()):
    with tempfile.TemporaryDirectory() as f:
        with open(f'{f}/facts.pl', 'w') as out:
            for k, d in enumerate(docs):
                out.writelines(dates.facts(k, d))
                out.writelines(f'person({k}, {t.i}).\n' for t in d if t.ent_type_ == 'PERSON')
            out.writelines(f'ask({q}, {k}, {v}, {way}, {n}).\n' for q, (k, v, way, n) in enumerate(asked))
        p = subprocess.run(['swipl', '-q', '-g', goal, '-t', 'halt', f'{HERE}/lengths.pl', '--', f'{f}/facts.pl'], capture_output=True, text=True, timeout=900, stdin=subprocess.DEVNULL)
    if p.returncode or p.stderr.strip():
        raise RuntimeError(p.stderr[-2000:])
    return [x.split('\t') for x in p.stdout.splitlines()]


def lengths(docs):
    """For each sentence: [(word, (lower bound, whether it is out, upper bound, whether it is out), rule)], in years."""
    out = [[] for _ in docs]
    for s, p, lo, a, hi, b, rule in run('lengths', docs):
        out[int(s)].append((int(p), (float(lo), a == 'open', float(hi), b == 'open'), rule))
    return out


def answers(docs, asked):
    """asked: [(number of the sentence, verb, 'more' or 'less', years)]"""
    rows = run('answers', docs, asked)
    if [int(r[0]) for r in rows] != list(range(len(asked))):
        raise RuntimeError('an answer is missing')
    return [(a, rule) for _, a, rule in rows]


if __name__ == '__main__':
    import spacy
    docs = [spacy.load('en_core_web_md')(t) for t in sys.argv[1:]]
    for d, x in zip(docs, lengths(docs)):
        print(d.text, x)
