# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""WNDB=... BERT_DIR=... python -m pytest test_uses.py      # BERT scores a word's use, and the rules read it"""
import os

import spacy
import torch

import artifacts
import check
import choose
import bert_uses

CASES = {'The truck carried long-range fuel tanks.': ('truck', 'carried', 'tanks'),
         'The company plans a new store.': ('company', 'plans', 'store')}


@torch.inference_mode()
def test_reads_with_bert():
    import bert
    tok, net = bert.tokenizer(), bert.model()
    docs = [spacy.blank('en')(s) for s in CASES]
    layer = artifacts.learned(os.path.join(check.HERE, 'run', 'use_layer.pt'), 'use_layer')
    states = {}
    for k, d in enumerate(docs):
        ids, spans = bert_uses.pieces(tok, d)
        h = net.bert(torch.tensor([ids]), output_hidden_states=True).hidden_states
        states[k] = torch.stack([torch.stack([h[n][0, a:b].mean(0) for a, b in spans]) for n in bert_uses.LAYERS])
    for d, acts in zip(docs, check.prolog(docs, given=choose.given(docs, {'states': states}, layer))):
        assert [(d[s - 1].text, d[v - 1].text, d[o - 1].text) for _, v, s, o, _ in acts] == [CASES[d.text]]


def test_only_allowed_uses_win():
    assert set(bert_uses.content('athlete', False)) == {'noun'}
    assert not bert_uses.content('the', False)
