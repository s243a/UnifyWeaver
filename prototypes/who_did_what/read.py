#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""What each arm needs, for both directions of every candidate: words, the model's scores and Prolog's answers. No label is read.

    BERT_DIR=... MNLI_DIR=... python3 read.py PAIRS.json CAND_DIR OUT.json

"by" asks what X did, "to" asks what was done to X.
"""
import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, f'{HERE}/../other_wordings']
import relations  # noqa: E402
import wording  # noqa: E402  (puts the neighbouring prototypes on the path)

WAYS = ('by', 'to')


def words(pair, way):
    forms, *_, (receives, does) = {**relations.PRACTICE, **relations.TEST}[pair['relation']]
    mine, other = (does, receives) if way == 'by' else (receives, does)
    return {'anchor': pair['anchor'], 'thing': None, 'actions': [[forms, mine, [], other]]}


def prolog(nlp, pairs, cand):
    """{(pair, way, sentence): [answer, why]} from spaCy's parse and rules.pl. Sentences without the words are left out."""
    import from_spacy
    asked = {f"{p['id']}.{w}": words(p, w) for p in pairs for w in WAYS}
    kind = {p['id']: {**relations.PRACTICE, **relations.TEST}[p['relation']][1] for p in pairs}
    with tempfile.TemporaryDirectory() as d:
        for key in asked:
            i = key.split('.')[0]
            json.dump({'query': f'{kind[i].capitalize()} did it.', 'top': json.load(open(f'{cand}/{i}.json'))['top']}, open(f'{d}/{key}.json', 'w'))
        lines, found, _ = from_spacy.facts(nlp, asked, d, {})
        told = from_spacy.run(lines)
    return {(*e.split('.'), s): told[n][:2] for n, (e, s, *_) in enumerate(found)}


def main(pairs, cand, target):
    import spacy
    pairs = json.load(open(pairs))
    if any(p['id'][0] == 't' for p in pairs):              # the test itself, not the practice pairs
        import freeze
        freeze.check(cand)
    told = prolog(spacy.load('en_core_web_md'), pairs, cand)
    rows, asks = [], []
    for p in pairs:
        said = relations.statements(p['relation'], p['x'])
        for r in json.load(open(f"{cand}/{p['id']}.json"))['top']:
            rows.append({'pair': p['id'], 'sentence': r['id'], 'cosine': r['cosine'], 'words': int((p['id'], 'by', r['id']) in told),
                         'prolog': {w: told.get((p['id'], w, r['id']), ['no words', '']) for w in WAYS}})
            asks += [(r['text'], said[w]) for w in WAYS]
    scores = wording.Entail(os.environ['MNLI_DIR'])(asks)
    for n, r in enumerate(rows):
        r['model'] = dict(zip(WAYS, scores[2 * n:2 * n + 2]))
    with open(target, 'w') as f:
        f.write('[\n' + ',\n'.join(json.dumps(r) for r in rows) + '\n]\n')
    print(len(pairs), 'pairs,', len(rows), 'sentences')


if __name__ == '__main__':
    main(*sys.argv[1:])
