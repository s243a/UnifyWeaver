#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""Dates, lengths and amounts: today's answers beside the marks, and beside everything that every rule finds.

    python3 others.py ROWS.json KIND      # dates, lengths, amounts or amounts_learned

ROWS holds the sentences, which are not in this folder: {kind: [[sentence, the question for ask/3 and up without its number and sentence,
[words to mark], today's answer, the judged answer], ...]}. It counts on sentences that were used before. It scores no model and changes no rule."""
import collections
import json
import os
import subprocess
import sys
import tempfile

import marks

UP = os.path.dirname(os.path.dirname(marks.HERE))
KINDS = {'dates': ('dates', 'date_filter/times.pl'), 'lengths': ('lengths_all', 'how_long/lengths.pl'), 'amounts': ('amounts_all', 'amounts/amounts.pl'),
         'amounts_learned': ('amounts_all', 'amounts_learned/amounts.pl')}


def atom(s):
    return "'" + s.replace('\\', '\\\\').replace("'", "\\'").replace('\n', ' ') + "'"


def witnesses(kind, docs, asked):
    """[(today's answer, [(rule, yes, no or unknown), ...])]"""
    goal, rules = KINDS[kind]
    with tempfile.TemporaryDirectory() as f:
        with open(f'{f}/facts.pl', 'w') as out:
            out.write(':- discontiguous word/6, person/2.\n')
            for k, d in enumerate(docs):
                out.writelines(f'word({k}, {t.i}, {atom(t.lower_)}, {t.pos_.lower()}, {atom(t.dep_.lower())}, {t.head.i}).\n' for t in d)
                out.writelines(f'person({k}, {t.i}).\n' for t in d if t.ent_type_ == 'PERSON')
            out.writelines(f'ask({q}, {k}, {a}).\n' for q, (k, a) in enumerate(asked))
        p = subprocess.run(['swipl', '-q', '-g', f"consult('{marks.HERE}/witness.pl'), {goal}", '-t', 'halt', f'{UP}/{rules}', '--', f'{f}/facts.pl'],
                           capture_output=True, text=True, timeout=300, stdin=subprocess.DEVNULL)
    rows = [x.split('\t') for x in p.stdout.splitlines()]
    if p.returncode or p.stderr.strip() or len(rows) != len(asked):
        raise RuntimeError(p.stderr[-2000:] or 'an answer is missing')
    return [(a, [tuple(x.split('=')) for x in w.strip('[]').split(',') if x]) for _, a, _, w in rows]


def main():
    import spacy
    rows = json.load(open(sys.argv[1]))[sys.argv[2]]
    texts = sorted({r[0] for r in rows})
    at = {t: i for i, t in enumerate(texts)}
    docs = list(spacy.load('en_core_web_md').pipe(texts))
    found = witnesses(sys.argv[2], docs, [(at[r[0]], r[1]) for r in rows])
    if [a for a, _ in found] != [r[3] for r in rows]:
        raise RuntimeError("these are not today's answers")
    ask = [(n, at[r[0]], i) for n, r in enumerate(rows) for i in r[2]]
    mark = collections.defaultdict(list)
    for (n, *_), m in zip(ask, marks.marks(docs, [x[1:] for x in ask])):
        mark[n].append(m)
    by_mark, by_sign = collections.Counter(), collections.Counter()
    for n, ((_, _, _, today, judged), (_, w)) in enumerate(zip(rows, found)):
        signs = {x for _, x in w} & {'yes', 'no'}
        ok = 'no answer' if today == 'unknown' else 'right' if today == judged else 'wrong'
        by_sign['both signs' if len(signs) == 2 else 'one sign' if signs else 'no sign', ok] += 1
        if today != 'unknown':
            by_mark['claimed' if any(m[1] == 'pos' for m in mark[n]) else mark[n][0][2], ok] += 1
    print(f'{sys.argv[2]}: {len(rows)} questions')
    for name, c in (("today's yes or no, by what the sentence says of the event", by_mark), ('what all the rules find, and what today makes of it', by_sign)):
        print(f'  {name}')
        for k in sorted({k for k, _ in c}):
            print(f'    {k:11}' + ''.join(f'  {o} {c[k, o]:4}' for o in ('right', 'wrong', 'no answer') if c is by_sign or o != 'no answer'))


if __name__ == '__main__':
    main()
