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


def test_training_goes_through_the_rules(net):
    """A reading's strength in PyTorch is Prolog's, and learning from who did what lowers the loss."""
    spacy = pytest.importorskip('spacy')
    if not spacy.util.is_package('en_core_web_md'):
        pytest.skip('the answers come from en_core_web_md')
    import rules_train as R
    text = ['The old fuel tanks leaked in the rain.', 'He plans the attack on Milan and cut the ropes.']
    docs = list(spacy.load('en_core_web_md').pipe(text))
    at = net.at
    states = [torch.stack([net.look(x).states] * (at + 1)).detach() for x in text]
    layer = net.layer | {'layer': at}
    x = R.Lessons(docs, states, layer)
    # Each strength is that of the same reading in Prolog: same sentence, verb and uses.
    ours = R.tables(R.lines(docs, states, layer, R.LEAST), ('readings',))
    assert len(x.source) == len(x.verb) and all(r in ours[k] for k, r in x.source)
    assert x.strengths(x.shares(layer)).tolist() == pytest.approx([r[4] for _, r in x.source], abs=1e-5)
    for n, (_, r) in enumerate(x.source):
        rests = x.rests[:, x.reading == n].T.tolist()
        assert [R.CLASSES[a] for _, a, _ in rests] == [c for i, c, _ in r[5] if c in R.CLASSES and R.content(docs[x.source[n][0]][i - 1])]
    before, after = x.loss(layer).mean(), x.loss(R.train([x], layer, .003, 20)).mean()
    assert after < before
