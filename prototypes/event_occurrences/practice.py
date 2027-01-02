#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""Today's rules and occurrences.pl on the practice sentences. It prints counts and no sentence.

    python3 practice.py ROWS.json OPPOSITE_SIGNS.json

ROWS is the private input of ../evidence_controls/beside (its README has the SHA-256). Only the rows that were practice from the start are read: the
rows of the locked tests #4740 and #4753 lie outside PRACTICE. The rule was written after reading these very sentences, so the counts flatter it."""
import collections
import json
import sys

import read

PRACTICE = {'dates': (583, 1128), 'lengths': (0, 460)}
SAYS = {'for': 'yes', 'against': 'no'}


def grade(answer, judged):
    return 'abstains' if answer not in ('yes', 'no') else 'right' if answer == judged else 'wrong'


def line(c):
    return ', '.join(f'{c[k]} {k}' for k in ('right', 'wrong', 'abstains'))


def main():
    import spacy
    nlp = spacy.load('en_core_web_md')
    rows, opposite = (json.load(open(p)) for p in sys.argv[1:3])
    both = {(x['kind'], x['row']) for x in opposite if x['part'] == 'practice'}
    moved, among = collections.Counter(), collections.Counter()
    for kind, (a, b) in PRACTICE.items():
        R = rows[kind][a:b]
        docs, asked = list(nlp.pipe(r[0] for r in R)), []
        for k, r in enumerate(R):
            v, x, y = r[1].split(', ')
            asked.append((k, int(v), f'when({x}, {y})' if kind == 'dates' else f'lasted({x}, {y})', 'this'))
        new = read.replies(docs, asked)
        pooled = read.replies(docs, asked, "consult('wrong.pl'), wrong(one_verb_one_event), replies")
        before = collections.Counter(grade(r[3], r[4]) for r in R)
        after = collections.Counter(grade(SAYS.get(s), r[4]) for r, (s, _) in zip(R, new))
        print(f'{kind}: {len(R)} practice questions\n  today        {line(before)}\n  occurrences  {line(after)}')
        print('  why it abstains: ' + ', '.join(f'{n} {w}' for w, n in collections.Counter(w.split('(')[0] for s, w in new if s in ('silent', 'unclear')).most_common()))
        print(f"  called a contradiction: {sum(s == 'contradiction' for s, _ in new)}, and {sum(s == 'contradiction' for s, _ in pooled)} by the wrong version that takes one verb for one event")
        for k, (r, (s, _)) in enumerate(zip(R, new)):
            g = grade(r[3], r[4]), grade(SAYS.get(s), r[4])
            if g[0] != g[1]:
                moved[kind, *g] += 1
            if (kind, a + k) in both:
                among[g] += 1
    print('answers that change (today -> occurrences)')
    for (kind, x, y), n in sorted(moved.items()):
        print(f'  {kind:8} {x:8} -> {y:8} {n}')
    print(f'the {sum(among.values())} of them for which the rules find both signs')
    for (x, y), n in sorted(among.items()):
        print(f'  {x:8} -> {y:8} {n}')


if __name__ == '__main__':
    main()
