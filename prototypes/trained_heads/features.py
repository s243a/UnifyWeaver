#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""The attention of all 144 heads from each labelled pronoun to the nouns before it.

BERT_DIR=... python features.py RELEVER_DIR OUT.json      # about a minute
Paragraphs are cut after `chars` characters, as in pronouns.json.
"""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, f'{HERE}/../attention_links')


def nouns_before(doc, words, i):
    return [t for t in doc[:i] if words[t.i] and t.pos_ in ('NOUN', 'PROPN') and t.dep_ not in ('compound', 'amod', 'nmod')]


def name(t):
    return t.lower_.split('[')[0]


def one(item):
    import links
    import numpy as np
    doc, _, words, _, attention = links._read(item)
    i, right = item['pronoun'], set(item['right'].split())
    a = np.concatenate([links.by_word(x[0].astype(float), words)[:, i] for x in attention])
    nouns = nouns_before(doc, words, i)
    good = [name(t) in right for t in nouns]
    assert any(good), item['title']
    return {'set': item['set'], 'title': item['title'], 'pronoun': doc[i].text, 'names': [name(t) for t in nouns], 'good': good,
            'attention': a[:, [t.i for t in nouns]].round(6).tolist()}


def items(relever):
    import links
    out = [r | {'text': r['text'][:r['chars']]} for r in links.sample(relever, f'{HERE}/pronouns.json')]
    for path in ('../attention_links/sample.json', '../fallback_rules/fresh_pronouns.json'):
        out += [r | {'set': 'fit'} for r in links.sample(relever, f'{HERE}/{path}') if r.get('right')]
    return out


if __name__ == '__main__':
    with ProcessPoolExecutor(4) as pool:
        rows = list(pool.map(one, items(sys.argv[1]), chunksize=4))
    with open(sys.argv[2], 'w', encoding='utf-8') as f:
        json.dump(rows, f, ensure_ascii=False)
    print(len(rows))
