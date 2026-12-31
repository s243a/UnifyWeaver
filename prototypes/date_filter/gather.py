#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""python gather.py sentences.json out.json mixed plain [seed]     sentences.json from ../missing_rules/sample.py

Draws one statement a sentence and one sentence an article, with their ids, and leaves out every text that an earlier test held."""
import json
import os
import random
import sys

import spacy

import read
import statements

HERE = os.path.dirname(os.path.abspath(__file__))
digest = statements.digest


def earlier():
    """Normalized digests of all texts of the earlier tests, those of ../search_lists itself, and practice."""
    said = json.load(open(f'{HERE}/run/earlier_texts.json'))
    return set(json.load(open(f'{HERE}/../search_lists/run/seen_texts.json'))) | set(said) | {json.loads(x)['text'] for x in open(f'{HERE}/run/practice.jsonl')}


def once(rows, seen):
    """The rows whose text, article and id are new here and whose text is in no earlier test."""
    out, there = [], set()
    for r in rows:
        mine = {('text', digest(r['text'])), ('title', r['title']), ('id', r['id'])}
        if digest(r['text']) not in seen and not mine & there:
            there |= mine
            out.append(r)
    return out


def gather(rows, nlp, seed, seen):
    rows = [r for r in once(rows, seen) if 6 <= len(r['text'].split()) <= 60 and any(statements.YEAR.match(w.strip('.,;()')) for w in r['text'].split())]
    docs = list(nlp.pipe([r['text'] for r in rows], batch_size=128))
    kept = [(r, d, x) for r, d in zip(rows, docs) for x in [statements.draw(d, statements.rng(seed, digest(d.text)))] if x]
    said = read.answers([(d, x['verb'], x['from'], x['to']) for _, d, x in kept])
    out = []
    for (r, d, x), (a, rule, direct, m) in zip(kept, said):
        parts = ({'id': r['id'], 'title': r['title'], 'text': digest(d.text), 'verb_word': d[x['verb']].text}, x,
                 statements.rivals(d, x['verb'], m, x['from'], x['to']), {'prolog': a, 'rule': rule, 'direct': direct})
        out.append({k: v for p in parts for k, v in p.items()})
        if len(out[-1]) != sum(map(len, parts)):          # a sign once took the place of the clause
            raise ValueError('two things have the same name')
    return len(rows), out


def pick(rows, mixed, plain, seed):
    r = random.Random(seed)
    groups = [x for x in rows if x['years'] == 0], [x for x in rows if x['years'] != 0]          # by the bare years alone
    out = [x for g, n in zip(groups, (mixed, plain)) for x in r.sample(g, min(n, len(g)))]
    r.shuffle(out)
    return out


def main():
    source, target, mixed, plain, *seed = sys.argv[1:]
    seed = seed[0] if seed else '2027'
    dated, R = gather(json.load(open(source)), spacy.load('en_core_web_md'), seed, earlier())
    found, out = [sum(x['years'] == 0 for x in R), sum(x['years'] != 0 for x in R)], pick(R, int(mixed), int(plain), seed)
    json.dump({'with a year': dated, 'found': found, 'items': out}, open(target, 'x'), ensure_ascii=False)
    print('with a year', dated, 'found', found, 'kept', len(out))


if __name__ == '__main__':
    main()
