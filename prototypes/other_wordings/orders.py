#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""What each arm needs to order the candidates: the word check, Prolog's answer and the model's score. No label is read.

    BERT_DIR=... MNLI_DIR=... ENCODER_DIR=... QUICK_DIR=... python3 orders.py CAND_DIR OUT.json
"""
import json
import os
import sys

import freeze
import wording  # noqa: F401  (puts the neighbouring prototypes on the path)

OPENING = 'one'
MATCH = 1.75      # what a match in Prolog adds to the model's score, from the old searches


def orders(rows):
    """Every arm's order of one search's candidates, best first. Ties go to the higher cosine, then the lower id."""
    def by(*keys):
        return [r['sentence'] for r in sorted(rows, key=lambda r: (*(-k(r) for k in keys), -r['cosine'], r['sentence']))]
    return {'encoder': by(),
            'words': by(lambda r: r['words']),
            'words + Prolog': by(lambda r: r['words'], lambda r: r['answer'] == 'match'),
            'model': by(lambda r: r['model']),
            'model + Prolog': by(lambda r: r['model'] + MATCH * (r['answer'] == 'match'))}


def main(words, questions, cand, target):
    import spacy
    import arms
    import from_spacy
    words, questions = json.load(open(words)), json.load(open(questions))
    if set(words) != set(questions):
        raise ValueError('the words and the questions are not for the same searches')
    lines, found, _ = from_spacy.facts(spacy.load('en_core_web_md'), words, cand, {})
    told = from_spacy.run(lines)
    answer = {(e, sid): told[i][0] for i, (e, sid, *_) in enumerate(found)}
    out = []
    for e, w in words.items():
        for r in json.load(open(f'{cand}/{e}.json'))['top']:
            out.append({'query': e, 'sentence': r['id'], 'cosine': r['cosine'], 'words': int(arms.has_words(w, r['text'])),
                        'answer': answer.get((e, r['id']), 'no words'), 'text': r['text']})
    model = wording.Entail(os.environ['MNLI_DIR'])
    for r, s in zip(out, model([(r['text'], wording.statement(questions[r['query']], OPENING)) for r in out])):
        r['model'] = s
        del r['text']
    with open(target, 'w') as f:
        f.write('[\n' + ',\n'.join(json.dumps(r) for r in out) + '\n]\n')
    print(len(words), 'searches,', len(out), 'candidates')


if __name__ == '__main__':
    freeze.check(sys.argv[1])
    main(f'{freeze.HERE}/words.json', f'{freeze.HERE}/questions.json', *sys.argv[1:])
