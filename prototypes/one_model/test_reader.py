# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""python -m pytest test_reader.py      # needs torch, swipl, spacy (rules only), WNDB and BERT_DIR"""
import os
import shutil

import pytest

pytest.importorskip('torch')
pytest.importorskip('spacy')
if not shutil.which('swipl') or not {'WNDB', 'BERT_DIR'} <= set(os.environ):
    pytest.skip('needs swipl, WNDB and BERT_DIR', allow_module_level=True)
import torch  # noqa: E402
from reader import Reader, tables  # noqa: E402


@pytest.fixture(scope='module')
def net():
    return Reader.load()


def said(t, acts, links):
    def name(i):
        return None if i is None else t.doc[links[i][0] if i in links else i].text
    return {t.doc[v].text: (name(s), name(o)) for _, v, s, o, _, _ in acts}


def test_table_has_the_head_only():
    s = [['the', [['det', 1]]], ['fuel', [['noun', 1]]], ['tank', [['noun', 1]]], ['ran', [['verb(past)', 1]]]]
    (acts, nouns), = tables([s])
    assert [n[0] for n in nouns] == [3] and acts[0][1:3] == [4, 3]


def test_reads_across_sentences(net):
    with torch.inference_mode():
        out, = net(["Maria thanked the driver because he had waited. Milan's scheme closed and reopened in 2010. It allows people to rent bicycles."])
    a = said(*out)
    assert a['thanked'] == ('Maria', 'driver') and a['waited'][0] == 'driver'
    assert a['reopened'][0] == 'scheme' and a['allows'] == ('scheme', 'people') and a['rent'] == ('people', 'bicycles')


def test_training_reaches_bert_and_the_heads(net):
    t = net.look('The company sold the old plant after it lost money for years.')
    from reader import fill
    fill([t])
    i = next(w.i for w in t.doc if w.text == 'it')
    n = net.nouns_before(t, i)
    z = net.pronoun_scores(t, i, n)
    (-z.log_softmax(0)[[t.doc[x].text for x in n].index('company')]).backward()
    assert net.pronoun.grad.abs().max() > 0 and net.bert.encoder.layer[0].attention.self.query.weight.grad.abs().max() > 0
    net.zero_grad()
