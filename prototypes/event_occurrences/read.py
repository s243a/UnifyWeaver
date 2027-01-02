#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""spaCy links the words, occurrences.pl does the rest.

    python3 read.py "She sang in Oslo in 1999 and in Bergen in 2012."      # the occurrences under every verb

The words that say which event is meant come from ../date_filter/statements.py, which cuts a sentence down to one event without its dates."""
import importlib.util
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, f'{HERE}/../date_filter')


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, f'{HERE}/../{path}.py')
    out = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(out)
    return out


dates = load('dates_read', 'date_filter/read')
statements = load('dates_statements', 'date_filter/statements')


def words(doc, verb):
    """The words of the event, as in statements.clause."""
    s = statements.subject(doc[verb])
    first = statements.kept(s) if s is not None else []
    return sorted({t.i for t in first} | {t.i for t in statements.kept(doc[verb]) if s is None or t.i > s.i})


def facts(docs):
    yield ':- discontiguous word/6, person/2, asked/6, given/4.\n'
    for k, d in enumerate(docs):
        yield from dates.facts(k, d)
        yield from (f'person({k}, {t.i}).\n' for t in d if t.ent_type_ == 'PERSON')


def run(text, goal='replies', rules='occurrences.pl', timeout=600):
    with tempfile.TemporaryDirectory() as f:
        with open(f'{f}/facts.pl', 'w') as out:
            out.writelines(text)
        p = subprocess.run(['swipl', '-q', '-f', 'none', '-g', goal, '-t', 'halt', rules, '--', f'{f}/facts.pl'], cwd=HERE, capture_output=True, text=True, timeout=timeout, stdin=subprocess.DEVNULL)
    if p.returncode or p.stderr.strip():
        raise RuntimeError(p.stderr[-2000:])
    return [x.split('\t') for x in p.stdout.splitlines()]


def replies(docs, asked, goal='replies', rules='occurrences.pl'):
    """asked: [(number of the doc, verb, what, any, this or ever)] -> [(state, why)]"""
    ask = [f'asked({q}, {k}, {v}, {words(docs[k], v)}, {what}, {reading}).\n' for q, (k, v, what, reading) in enumerate(asked)]
    rows = run([*facts(docs), *ask], goal, rules)
    if [int(r[0]) for r in rows] != list(range(len(asked))):
        raise RuntimeError('an answer is missing')
    return [tuple(r[1:]) for r in rows]


if __name__ == '__main__':
    import spacy
    doc = spacy.load('en_core_web_md')(sys.argv[1])
    goal = "current_prolog_flag(argv, [F|_]), consult(F), forall(( verb(0, V), occurs(0, V, when(0, 0), Os), member(occ(Id, A, B, Ks), Os) ), format('~w\\t~w\\t~w\\t~w~n', [Id, A, B, Ks]))"
    for name, a, b, ks in run(facts([doc]), goal):
        v = int(name.split('-')[0])
        print(name, doc[v].text, '|', doc[int(a):int(b) + 1].text, '|', ks)
