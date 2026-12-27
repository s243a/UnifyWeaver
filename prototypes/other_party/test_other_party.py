# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""python3 -m pytest prototypes/other_party (the tests on sentences need spaCy, WordNet at $WNDB and SWI-Prolog)."""
import json
import os
import shutil
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import names  # noqa: E402


@pytest.mark.parametrize('title, text, noun', [
    ('Goldman Sachs', 'The Goldman Sachs Group, Inc. (/sæks/ SAKS) is an American multinational investment bank and financial services company. Founded', 'company'),
    ('NASA', 'The National Aeronautics and Space Administration (NASA) is an independent agency of the US federal government', 'agency'),
    ('Turing', 'Turing was a scientist, and a runner', 'scientist'),
    ('Kuwait', 'Its capital is a city. Kuwait is large', None),                    # another thing's "is a"
    ('Boeing', '. The company is a manufacturer', None)])                        # not an article's opening
def test_the_noun_of_an_opening_sentence(title, text, noun):
    got = names.article(title, f'{title}\n\n{text}')
    assert (got and got[0]) == noun


def test_a_short_name_has_to_be_the_initials():
    assert names.article('World Health Organization', 'World Health Organization\n\nThe World Health Organization (WHO) is a specialized agency of the UN')[1] == ['WHO']
    assert names.article('Air Force', 'Air Force\n\nThe Air Force (EU) is a branch of the army')[1] == []


def test_plain_names():
    assert names.plain('The Walt Disney Company') == 'walt disney' and names.plain("Tesla, Inc.") == 'tesla' and names.plain('Iran’s') == 'iran'


needs = pytest.mark.skipif('WNDB' not in os.environ or not shutil.which('swipl') or not os.environ.get('BERT_DIR'), reason='needs WordNet, SWI-Prolog and BERT')
TABLE = {'nasa': ['agency'], 'spotify': ['service'], 'sony': ['conglomerate'], 'amazon': ['river', 'company'], 'mercury': ['', 'planet', 'company'], 'haze': ['']}


@pytest.fixture(scope='module')
def nlp(tmp_path_factory):
    path = tmp_path_factory.mktemp('names') / 'names.json'
    path.write_text(json.dumps(TABLE))
    os.environ['NAMES'] = str(path)
    return pytest.importorskip('spacy').load('en_core_web_md')


@needs
@pytest.mark.parametrize('sentence, word, kind, fit', [
    ('Boeing inspected the aircraft.', 'aircraft', 'companies', 'wrong'),
    ('Boeing inspected the supplier.', 'supplier', 'companies', 'right'),
    ('Boeing audited NASA.', 'NASA', 'companies', 'wrong'),
    ('Boeing audited NASA.', 'NASA', 'organizations', 'right'),
    ('Boeing audited Sony.', 'Sony', 'companies', 'right'),
    ('Russia shelled Ukraine.', 'Ukraine', 'countries', 'right'),
    ('Russia shelled Ukraine.', 'Ukraine', 'companies', 'wrong'),
    ('Boeing audited Haze.', 'Haze', 'companies', 'unknown'),                    # nobody knows: never wrong, whatever spaCy calls it
    ('Boeing audited the retailer Haze.', 'Haze', 'companies', 'right'),
    ('It received the Nobel Prize in 1954.', 'Prize', 'organizations', 'wrong')])
def test_the_kind_of_the_other_party(nlp, sentence, word, kind, fit):
    import kinds
    kinds.table.cache_clear()
    token = next(t for t in nlp(sentence) if t.text == word)
    assert kinds.fits(token, kind)[0] == fit


@needs
@pytest.mark.parametrize('sentence, kept', [
    ('Boeing inspected the supplier.', ['right']),
    ('Boeing inspected the aircraft.', ['wrong']),
    ('Boeing inspected Haze.', ['unknown']),
    ('Boeing inspected it.', ['nobody'])])
def test_readings_carry_the_kind(nlp, tmp_path, sentence, kept):
    sys.argv = ['look.py']
    import look
    (tmp_path / 'c').mkdir()
    (tmp_path / 'c' / 'x.json').write_text(json.dumps({'top': [{'id': 's', 'cosine': 0, 'text': sentence}]}))
    (tmp_path / 'p.json').write_text(json.dumps([{'id': 'x', 'relation': 'supply', 'x': 'Boeing', 'anchor': 'boeing'}]))
    look.ACTIONS['supply'] = look.relations.direct(r'inspect\w*', look.relations.COMPANY, 'inspected')
    look.relations.TEST = look.ACTIONS
    look.main(str(tmp_path / 'p.json'), str(tmp_path / 'c'), str(tmp_path / 'o.json'))
    got = json.load(open(tmp_path / 'o.json'))[0]
    assert sorted({x[2] for x in got['by']}) == kept and not got['to']


def row(rules, fit, old=(1, 0)):
    return {'pair': 'c00', 'relation': 'inspect', 'sentence': 's', 'kind_somewhere': True, 'old': list(old), 'by': [[*rules, fit, 'w', None, 'noun']], 'to': []}


def test_an_answer_needs_both_rules_and_no_answer_is_not_an_error():
    import sets
    r = row(('clause', 'received'), 'right')
    assert sets.answer(r, ['clause', 'received'], True) == 'by' and sets.answer(r, ['clause'], True) is None
    assert sets.answer(row(('clause', 'clause'), 'wrong'), ['clause'], True) is None and sets.answer(row(('clause', 'clause'), 'wrong'), ['clause'], False) == 'by'
    rows = [(r, {'by': 'yes', 'to': 'no'}), (r, {'by': 'no', 'to': 'no'})]
    assert dict(sets.count(rows, ['clause', 'received'], True)) == {'right': 1, 'wrong': 1}
    assert dict(sets.count(rows, ['clause'], True)) == {'none': 1}


def test_gain_is_zero_when_a_check_drops_by_chance():
    import result
    some = [('a', right, {'x': keep}) for right in (True, False) for keep in (True, False)]
    assert result.gain(some, 'x') == 0
    assert result.gain([('a', True, {'x': True}), ('a', False, {'x': False})], 'x') == 1
    assert result.lift({'old': [1, 1]}) is None and result.lift({'old': [0, 1]}) == 'to'


def test_no_action_of_an_earlier_test():
    import fresh
    assert not set(fresh.NEW) & set(fresh.OLD_NAMES) and {p['relation'] for p in json.load(open(f'{HERE}/pairs.json'))} <= set(fresh.NEW)
