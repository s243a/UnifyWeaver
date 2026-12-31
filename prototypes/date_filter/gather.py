#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""python gather.py sentences.json out.json mixed plain [seed]     sentences.json from ../missing_rules/sample.py

Draws one statement a sentence, one sentence an article, and leaves out every text that an earlier test held."""
import hashlib
import json
import os
import random
import sys

import spacy

import statements

HERE = os.path.dirname(os.path.abspath(__file__))


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def gather(texts, nlp, seed, seen=()):
    texts = [t for t in dict.fromkeys(texts) if sha(t) not in seen and 6 <= len(t.split()) <= 60
             and any(statements.YEAR.match(w.strip('.,;()')) for w in t.split())]
    out = []
    for d in nlp.pipe(texts, batch_size=128):
        x = statements.draw(d, statements.rng(seed, d.text))
        if x:
            x['all'], x['near'] = statements.cheap(d, x['verb'], x['from'], x['to'])
            out.append(x)
    return out


def main():
    source, target, mixed, plain, *seed = sys.argv[1:]
    seed = seed[0] if seed else '2027'
    seen = set(json.load(open(f'{HERE}/../search_lists/run/seen_texts.json')))
    seen |= {json.loads(x)['sha'] for x in open(f'{HERE}/run/practice.jsonl')}
    R = gather([r['text'] for r in json.load(open(source))], spacy.load('en_core_web_md'), seed, seen)
    r = random.Random(seed)
    groups = [x for x in R if x['all'] == 0], [x for x in R if x['all'] != 0]
    out = [x for g, n in zip(groups, (int(mixed), int(plain))) for x in r.sample(g, min(n, len(g)))]
    r.shuffle(out)
    json.dump({'found': [len(g) for g in groups], 'items': out}, open(target, 'w'), ensure_ascii=False)
    print('found', [len(g) for g in groups], 'kept', len(out))


if __name__ == '__main__':
    main()
