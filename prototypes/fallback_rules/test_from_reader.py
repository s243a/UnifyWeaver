# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""WNDB=... BERT_DIR=... python -m pytest test_from_reader.py      # needs torch, swipl and spaCy with its trained model"""
import os
import shutil

import pytest

pytest.importorskip('torch')
pytest.importorskip('en_core_web_md')
if not shutil.which('swipl') or not {'WNDB', 'BERT_DIR'} <= set(os.environ):
    pytest.skip('needs swipl, WNDB and BERT_DIR', allow_module_level=True)
import torch  # noqa: E402

import from_reader as F  # noqa: E402
import from_spacy  # noqa: E402


@pytest.fixture(scope='module')
def net():
    return F.reader.Reader.load()


def links(net, text):
    with torch.inference_mode():
        x = F.Sentence(*net([text])[0])
    return {(x.doc[c].text, n, x.doc[h].text) for c, n, h in x.links}, x


@pytest.mark.parametrize('text, want', [
    ('Uganda exports gold, tea and fish to Germany.',
     {('Uganda', 'nsubj', 'exports'), ('gold', 'dobj', 'exports'), ('tea', 'conj', 'gold'), ('to', 'prep', 'exports'), ('to', 'prep', 'fish'), ('Germany', 'pobj', 'to')}),
    ('The elections were not overseen by the commission in Ghana.',
     {('elections', 'nsubjpass', 'overseen'), ('not', 'neg', 'overseen'), ('by', 'agent', 'overseen'), ('commission', 'pobj', 'by'), ('in', 'prep', 'overseen'), ('in', 'prep', 'commission')}),
    ("Nike and Gatorade hold agreements with Peru's athletes.",
     {('Nike', 'conj', 'Gatorade'), ('Gatorade', 'nsubj', 'hold'), ('Peru', 'poss', 'athletes'), ('athletes', 'pobj', 'with'), ('with', 'prep', 'agreements')}),
    ('The town got a boost from exports from Peru to Germany.', {('to', 'prep', 'Peru'), ('to', 'prep', 'exports')}),
    ('The company will sell cars.', {('will', 'aux', 'sell')})])
def test_links(net, text, want):
    assert want <= links(net, text)[0]


def test_and_is_not_or(net):
    assert ('tea', 'conj', 'coffee') in links(net, 'Uganda exports coffee and tea.')[0]
    assert ('tea', 'conj', 'coffee') not in links(net, 'Uganda exports coffee or tea.')[0]


def test_unsure(net):
    _, x = links(net, 'Uganda sold coffee from Peru.')                     # sold from Peru, or coffee from Peru
    assert {x.doc[i].text for i in x.unsure} == {'Peru'}
    _, x = links(net, 'Uganda is a country. It sold coffee.')
    assert {x.doc[i].text for i in x.unsure} == {'Uganda'}


WORDS = {'anchor': 'Germany', 'thing': 'coffee', 'actions': [['export', ['to'], ['acted'], ['doer', 'from']]]}


def answer(net, before, text):
    seen = {(('to',), ('acted',), ('doer', 'from')): 0}
    whole = f'{before} {text}'.strip()
    lines = ["kind('e', ['country']).", "wants('e', 0, side, [destination]).", "wants('e', 0, thing, [theme]).", "wants('e', 0, other, [agent, source])."]
    with torch.inference_mode():
        got = net([whole])[0]
    return from_spacy.run(sorted(set(lines + F.facts(WORDS, *got, 0, 'e', len(whole) - len(text), seen))))[0][:2]


def test_answers(net):
    assert answer(net, '', 'Uganda exports coffee to Germany.')[0] == 'match'
    assert answer(net, '', 'Germany exports coffee to Peru.')[0] == 'mismatch'
    assert answer(net, '', 'It exports coffee to Germany.') == ['partial', 'who_is(it)']
    assert answer(net, 'Germany is a country in Europe.', 'It exports coffee to Peru.')[0] == 'unknown'    # not a mismatch on a pronoun's word
    assert answer(net, 'Uganda is a country in Africa.', 'It exports coffee to Germany.')[0] == 'match'


PARTS = [('peru', 'PROPN'), ('exported', 'VERB'), ('coffee', 'NOUN'), ('to', 'ADP'), ('germany', 'PROPN'), ('not', 'PART')]
DENIED = ["kind('e', ['country']).", "asks(0, 'e').", 'action(0, 1, 0).', 'hit(0, side, 4).', 'hit(0, thing, 2).', "wants('e', 0, side, [destination]).",
          "wants('e', 0, thing, [theme]).", "wants('e', 0, other, [agent]).", "link(0, 0, 'nsubj', 1).", "link(0, 2, 'dobj', 1).", "link(0, 3, 'prep', 1).",
          "link(0, 4, 'pobj', 3).", "link(0, 5, 'neg', 1)."] + [f"word(0, {i}, '{w}', '{w}', '{p}')." for i, (w, p) in enumerate(PARTS)]


@pytest.mark.parametrize('unsure, want', [([], 'mismatch'), ([4], 'unknown'), ([2], 'unknown')])
def test_a_denial_needs_sure_roles(unsure, want):
    """Peru did not export coffee to Germany: with sure words, with Germany unsure, with coffee unsure."""
    assert from_spacy.run(sorted(DENIED + [f'unsure(0, {i}).' for i in unsure]))[0][0] == want


def test_unsure_words_still_match():
    lines = [x for x in DENIED if 'neg' not in x] + ['unsure(0, 4).', 'unsure(0, 2).']
    assert from_spacy.run(sorted(lines))[0][0] == 'match'


def test_two_heads_and_a_circle():
    """A way up that meets itself ends."""
    lines = ["kind('e', ['country']).", "asks(0, 'e').", 'action(0, 1, 0).', 'hit(0, side, 3).', "wants('e', 0, side, [destination]).", "wants('e', 0, thing, []).",
             "wants('e', 0, other, [agent])."]
    lines += [f"word(0, {i}, '{w}', '{w}', '{p}')." for i, (w, p) in enumerate([('peru', 'PROPN'), ('exports', 'VERB'), ('to', 'ADP'), ('germany', 'PROPN')])]
    lines += ["link(0, 0, 'nsubj', 1).", "link(0, 2, 'prep', 1).", "link(0, 3, 'pobj', 2).", "link(0, 2, 'prep', 3).", "link(0, 2, 'prep', 0)."]
    assert from_spacy.run(sorted(lines))[0][0] == 'match'
