#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Run BERT, the trained heads and the parser's table as one model, and check that training could reach all of it.

BERT_DIR=... python whole.py
"""
import json
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, f'{HERE}/../attention_links')
import bert  # noqa: E402
import features  # noqa: E402
import links  # noqa: E402
import spacy  # noqa: E402
from model import PronounLinks, loss_of  # noqa: E402

EXAMPLES = [('The blue table is my favorite. It is very fancy.', 'It', 'table'),
            ('I have a blue table. It is my favorite.', 'It', 'table'),
            ('Maria thanked the driver because he had waited.', 'he', 'driver'),
            ('The company sold the old plant after it lost money for years.', 'it', 'company')]


def tables(nlp, text, pronoun):
    """What the parser gives the model: the pronoun's pieces and one row of pieces for each noun before it."""
    doc, e = nlp(text), bert.tokenizer().encode(text)
    words = links.pieces(doc, e)
    i = next(t.i for t in doc if t.text == pronoun)
    nouns = features.nouns_before(doc, words, i)
    looks, rows = torch.zeros(len(e.ids), dtype=torch.float64), torch.zeros(len(nouns), len(e.ids), dtype=torch.float64)
    looks[words[i]] = 1 / len(words[i])
    for n, t in enumerate(nouns):
        rows[n, words[t.i]] = 1
    return torch.tensor([e.ids]), looks, rows, [t.text for t in nouns]


def main():
    with open(f'{HERE}/run/weights.json') as f:
        weights = torch.tensor(json.load(f), dtype=torch.float64)
    nlp, model = spacy.load('en_core_web_md'), PronounLinks(bert.model().bert, weights)
    for text, pronoun, right in EXAMPLES:
        ids, looks, rows, names = tables(nlp, text, pronoun)
        model.zero_grad()
        z = model(ids, looks, rows)
        good = torch.tensor([n in right.split() for n in names])
        loss_of(z[None], good[None]).sum().backward()
        reached = float(model.bert.encoder.layer[0].attention.self.query.weight.grad.abs().max())
        print(text, '|', pronoun, {n: round(float(p), 2) for n, p in zip(names, z.detach().softmax(0))},
              '| only one noun, nothing to learn' if len(names) == 1 else f'| training reaches the heads and BERT: {float(model.weights.grad.abs().max()) > 0 and reached > 0}')
    print('numbers in the model:', f'{sum(p.numel() for p in model.parameters()):,}')


if __name__ == '__main__':
    main()
