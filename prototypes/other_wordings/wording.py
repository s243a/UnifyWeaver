#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""How strongly does a sentence say what a search says, whatever words it uses? Two ready-made models, nothing trained.

entail   RoBERTa large, trained by its publishers on MNLI: does the sentence imply the statement?
         Score: log odds of "implied" against the other two answers.
answer   BERT large, trained by its publishers on SQuAD 1.1: how strongly do some words answer the question?
         Score: best start plus end. It always points somewhere, so only the order means anything.

Both read the same question, "Which automakers sell vehicles in Australia?". The statement is the question without
"Which", with an opening from OPENINGS.
"""
import json
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [f'{HERE}/../attention_links', f'{HERE}/../sentence_structure_test', f'{HERE}/../fallback_rules']
import bert  # noqa: E402
import qa  # noqa: E402

SHA256 = {'weights.bin': '5a7be848f7dd81983947515b3209f9b4960d06eac3dde368b1aa7a4b8c0b08b7',
          'vocab.json': '9e7f63c2d15d666b52e21d250d2e513b87c9b713cfa6987a82ed89e5e6e50655',
          'merges.txt': '1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5',
          'config.json': '8257a87d5b4677a17c727ffcd4d1bbc9f0dd4b6ec4e0e2a5af30f94a5e253464'}
OPENINGS = {'plain': '', 'some': 'some ', 'one': 'at least one of the '}


def statement(question, opening='some'):
    if not (question.startswith('Which ') and question.endswith('?')):
        raise ValueError(question)
    s = OPENINGS[opening] + question[len('Which '):-1]
    return s[0].upper() + s[1:] + '.'


def read(folder):
    """The pinned weights, read as plain numbers: bert.py's reader runs nothing from the file."""
    keep = os.environ.get('BERT_DIR'), dict(bert.SHA256)
    os.environ['BERT_DIR'] = folder
    bert.SHA256.update(SHA256)
    try:
        for name in SHA256:
            if name != 'weights.bin':
                bert.pinned(name)
        return bert.read_weights()
    finally:
        bert.SHA256.clear()
        bert.SHA256.update(keep[1])
        os.environ.pop('BERT_DIR') if keep[0] is None else os.environ.__setitem__('BERT_DIR', keep[0])


class Entail:
    def __init__(self, folder):
        weights = read(folder)
        from tokenizers import ByteLevelBPETokenizer
        from transformers import RobertaConfig, RobertaForSequenceClassification
        c = json.load(open(f'{folder}/config.json'))
        self.yes = c['label2id']['ENTAILMENT']
        self.tok = ByteLevelBPETokenizer(f'{folder}/vocab.json', f'{folder}/merges.txt')
        self.model = RobertaForSequenceClassification(RobertaConfig(**{k: v for k, v in c.items() if k[0] != '_'}))
        missing, unused = self.model.load_state_dict(weights, strict=False)
        if any('position_ids' not in k for k in missing) or any('pooler' not in k and 'position_ids' not in k
                                                                for k in unused):
            raise ValueError(f'missing {missing}, unused {unused}')
        self.model.eval()
        good, bad = self([('The dog was chased by a cat.', 'A cat chased the dog.'),
                          ('The dog was chased by a cat.', 'The dog chased a cat.')])
        if not good > 2 > -2 > bad:
            raise ValueError((good, bad))

    def __call__(self, pairs, batch=16):
        ids = [[0, *self.tok.encode(a).ids, 2, 2, *self.tok.encode(b).ids, 2] for a, b in pairs]
        if max(map(len, ids)) > 512:
            raise ValueError('too long')
        order, out = sorted(range(len(ids)), key=lambda i: len(ids[i])), [None] * len(ids)
        for k in range(0, len(order), batch):
            part = order[k:k + batch]
            wide = max(len(ids[i]) for i in part)
            x = torch.tensor([ids[i] + [1] * (wide - len(ids[i])) for i in part])
            with torch.inference_mode():
                p = self.model(x, attention_mask=(x != 1).long()).logits.log_softmax(-1)
            for i, row in zip(part, p):
                rest = torch.logsumexp(torch.cat([row[:self.yes], row[self.yes + 1:]]), 0)
                out[i] = round(float(row[self.yes] - rest), 3)
        return out


class Answer:
    def __init__(self):
        self.model = qa.model()

    def __call__(self, pairs):
        return [qa.answer(self.model, q, t)['score'] for t, q in pairs]
