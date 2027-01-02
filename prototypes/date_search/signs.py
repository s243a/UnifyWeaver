#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""What each arm may see of a sentence and a period, without any text.

    python3 signs.py QUESTIONS.json TRUTH.json OUT.json SCORES.json ...

SCORES are lists of [question, sentence, the language model's score of the statement with its period]. TRUTH is [[question, sentence, answer], ...]
for the sentences that are right without the period; all others are wrong with it too.

    model, asked   the language model's score without the period (both directions) and with it
    years          is one of the bare years in the period? No reading, only numbers compared
    found          the same for every date as events.pl reads it: "from 1969 to 1974", "in the 1970s", "since 1990"
    near           found, for the date nearest to the searched name
    event          the date that Prolog ties to the event: the first verb above the searched name"""
import collections
import json
import os
import re
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
if __name__ == '__main__':
    import questions
    dates, periods = questions.periods_read, questions.periods


def answers(asked):
    """[(Prolog's answer, {first word of a date: its answer})] by events.pl"""
    docs = {}
    for d, *_ in asked:
        docs.setdefault(id(d), (len(docs), d))
    with tempfile.TemporaryDirectory() as f:
        with open(f'{f}/facts.pl', 'w') as out:
            for k, d in docs.values():
                out.writelines(dates.facts(k, d))
            out.writelines(f'ask({q}, {docs[id(d)][0]}, {v}, {a}, {b}).\n' for q, (d, v, a, b) in enumerate(asked))
        p = subprocess.run(['swipl', '-q', '-g', 'run', '-t', 'halt', f'{HERE}/events.pl', '--', f'{f}/facts.pl'], capture_output=True, text=True, timeout=600, stdin=subprocess.DEVNULL)
    rows = [x.split('\t') for x in p.stdout.splitlines()]
    if p.returncode or p.stderr.strip() or [int(r[0]) for r in rows] != list(range(len(asked))):
        raise RuntimeError(p.stderr[-2000:] or 'an answer is missing')
    return [(r[1], {int(k): v for k, v in (m.split('=') for m in r[4].strip('[]').split(',') if m)}) for r in rows]


def names(doc, anchor):
    spans = [doc.char_span(m.start(), m.end(), alignment_mode='expand') for m in re.finditer(rf'\b(?:{anchor})', doc.text, re.I)]
    return [s.root for s in spans if s is not None]


def events(doc, found):
    """The first verb above each mention of the name; without one, the sentence's own."""
    out = [next((a.i for a in [t, *t.ancestors] if a.pos_ in ('VERB', 'AUX') and not a.dep_.startswith('aux')), None) for t in found]
    return list(dict.fromkeys(v for v in out if v is not None)) or [next(t.i for t in doc if t.dep_ == 'ROOT')]


def one(said):
    return next((a for a in ('yes', 'no') if a in said), 'unknown')


def table(asked, truth, scores):
    import spacy
    texts = sorted({s['text'] for q in asked for s in q['list']})
    docs = dict(zip(texts, spacy.load('en_core_web_md').pipe(texts), strict=True))
    jobs = [(q, s, docs[s['text']], names(docs[s['text']], q['anchor'])) for q in asked for s in q['list']]
    flat = [(d, v, q['from'], q['to']) for q, s, d, m in jobs for v in events(d, m)]
    said, at = answers(flat), 0
    for q, s, d, m in jobs:
        n = len(events(d, m))
        mine, at = said[at:at + n], at + n
        found, k = mine[0][1], (q['id'], s['id'])
        bare = ['yes' if q['from'] <= dates.day(int(y), 7) <= q['to'] else 'no' for y in questions.YEAR.findall(s['text'])]
        back = questions.lists.OTHER[q['way']]
        yield {'question': q['id'], 'relation': q['relation'], 'x': q['x'], 'when': q['when'], 'sentence': s['id'], 'cosine': s['cosine'], 'model': [s['model'][q['way']], s['model'][back]],
               'asked': scores[k], 'years': one(bare) if bare else 'none', 'found': one(found.values()) if found else 'none', 'mixed': len(set(found.values()) & {'yes', 'no'}) == 2,
               'near': periods.nearest(found, lambda i: min((abs(i - t.i) for t in m), default=99)), 'event': one([a for a, _ in mine]), 'truth': truth[k] if s['right'] == 'yes' else 'other'}


def main():
    source, answered, target, *parts = sys.argv[1:]
    asked = questions.read(source)
    truth, scores = {(q, s): a for q, s, a in questions.read(answered)}, {(q, s): v for p in parts for q, s, v in questions.read(p)}
    rows = list(table(asked, truth, scores))
    questions.lists.seek.lines(target, rows)
    print(len(rows), 'rows;', collections.Counter(r['truth'] for r in rows))


if __name__ == '__main__':
    main()
