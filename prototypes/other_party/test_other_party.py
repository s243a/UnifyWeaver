# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""python3 -m pytest prototypes/other_party (the tests on sentences need spaCy, WordNet at $WNDB and SWI-Prolog)."""
import importlib.util
import json
import os
import shutil
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import names  # noqa: E402
import result  # noqa: E402,F401  (first, because ../who_did_what has a result.py too)

encoder = pytest.mark.skipif(not (importlib.util.find_spec('numpy') and importlib.util.find_spec('spacy')), reason='needs numpy and spaCy')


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
TABLE = {'nasa': ['agency'], 'spotify': ['service'], 'sony': ['conglomerate'], 'amazon': ['river', 'company'], 'haze': [''], 'mayo clinic': ['hospital'], 'gates foundation': ['foundation'], 'bank of japan': ['bank']}


@pytest.fixture(scope='module')
def nlp(tmp_path_factory):
    path = tmp_path_factory.mktemp('names') / 'names.json'
    path.write_text(json.dumps(TABLE))
    os.environ['NAMES'] = str(path)
    return pytest.importorskip('spacy').load('en_core_web_md')


@needs
@pytest.mark.parametrize('sentence, word, kind, careful, guess', [
    ('Boeing inspected the aircraft.', 'aircraft', 'companies', 'wrong', 'wrong'),
    ('Boeing inspected the supplier.', 'supplier', 'companies', 'right', 'right'),
    ('Boeing audited NASA.', 'NASA', 'companies', 'unknown', 'wrong'),           # an agency can be a firm
    ('Boeing audited Sony.', 'Sony', 'companies', 'right', 'right'),
    ('Russia shelled Ukraine.', 'Ukraine', 'countries', 'right', 'right'),
    ('Russia shelled Ukraine.', 'Ukraine', 'companies', 'wrong', 'wrong'),
    ('Boeing audited Haze.', 'Haze', 'companies', 'unknown', None),              # nobody knows, whatever spaCy calls it
    ('Boeing audited the retailer Haze.', 'Haze', 'companies', 'right', 'right'),
    ('It paid $5 million.', 'million', 'companies', 'wrong', 'wrong'),
    ('Nike hired Michael Jordan.', 'Jordan', 'countries', 'unknown', None),
    ('Nike hired Michael Jordan.', 'Jordan', 'companies', 'unknown', None),
    ('Russia invaded Georgia.', 'Georgia', 'countries', 'unknown', 'right'),     # the state or the country
    ('Russia invaded Georgia.', 'Georgia', 'companies', 'unknown', 'wrong'),
    ('Boeing sued the bank.', 'bank', 'companies', 'unknown', 'right'),          # it may be a central bank
    ('Boeing sued the hospital.', 'hospital', 'companies', 'unknown', 'wrong'),
    ('Boeing sued the Gates Foundation.', 'Foundation', 'companies', 'unknown', 'wrong'),
    ('Iran condemned the German court.', 'court', 'countries', 'unknown', None),
    ('Iran condemned the German army.', 'army', 'countries', 'right', 'right'),
    ('Iran condemned the army.', 'army', 'countries', 'unknown', 'right'),       # whose?
    ('Iran bought it from German firms.', 'firms', 'countries', 'unknown', 'wrong')])
def test_the_kind_of_the_other_party(nlp, sentence, word, kind, careful, guess):
    import kinds
    kinds.table.cache_clear()
    token = next(t for t in nlp(sentence) if t.text == word)
    got = kinds.fits(token, kind)
    assert got[0] == careful and guess in (None, got[1])


@needs
@pytest.mark.parametrize('sentence, word, same, careful', [
    ('Mexico warned Mexico.', 'Mexico', r'mexic(o\b|an)', 'same'),
    ('Mexico warned New Mexico.', 'Mexico', r'mexic(o\b|an)', None),             # another place with the word in its name
    ('Airbus sold the Airbus A320.', 'A320', 'airbus', 'unknown'),
    ('Samsung sued Samsung Electronics.', 'Electronics', 'samsung', 'unknown')])
def test_the_searched_name_again(nlp, sentence, word, same, careful):
    import kinds
    token = [t for t in nlp(sentence) if t.text == word][-1]
    got = kinds.fits(token, 'companies', same)[0]
    assert got == careful if careful else got != 'same'


@needs
@pytest.mark.parametrize('sentence, kept', [
    ('Boeing inspected the supplier.', ['right']),
    ('Boeing inspected the aircraft.', ['wrong']),
    ('Boeing inspected Haze.', ['unknown']),
    ('Boeing inspected it.', ['unresolved'])])
def test_readings_carry_the_kind(nlp, tmp_path, sentence, kept):
    import look
    (tmp_path / 'c').mkdir()
    (tmp_path / 'c' / 'x.json').write_text(json.dumps({'top': [{'id': 's', 'cosine': 0, 'text': sentence}]}))
    (tmp_path / 'p.json').write_text(json.dumps([{'id': 'x', 'relation': 'inspect', 'x': 'Boeing', 'anchor': 'boeing'}]))
    look.ACTIONS['inspect'] = look.relations.direct(r'inspect\w*', look.relations.COMPANY, 'inspected')
    look.main(str(tmp_path / 'p.json'), str(tmp_path / 'c'), str(tmp_path / 'o.json'))
    got = json.load(open(tmp_path / 'o.json'))[0]
    assert sorted({x[2] for x in got['by']}) == kept and not got['to']


def row(rules, fit, old=(1, 0), sentence='s'):
    return {'pair': 'c00', 'relation': 'inspect', 'sentence': sentence, 'kind_somewhere': True, 'old': list(old), 'by': [[*rules, fit, fit, 'w', None]], 'to': []}


def test_an_answer_needs_both_rules_and_no_answer_is_not_an_error():
    import sets
    r = row(('clause', 'received'), 'right')
    assert sets.answer(r, ['clause', 'received'], True) == 'by' and sets.answer(r, ['clause'], True) is None
    assert sets.answer(row(('clause', 'clause'), 'wrong'), ['clause'], True) is None and sets.answer(row(('clause', 'clause'), 'wrong'), ['clause'], False) == 'by'
    rows = [(r, {'by': 'yes', 'to': 'no'}), (r, {'by': 'no', 'to': 'no'})]
    assert dict(sets.count(rows, ['clause', 'received'], True)) == {'right': 1, 'wrong': 1}
    assert dict(sets.count(rows, ['clause'], True)) == {'none': 1}


def some(right_kept, right_lost, false_kept, false_lost, actions=20):
    out = [(ok, keep) for ok, keep, n in ((True, True, right_kept), (True, False, right_lost), (False, True, false_kept), (False, False, false_lost)) for _ in range(n)]
    return [(f'a{i % actions}', ok, {'the check': keep}) for i, (ok, keep) in enumerate(out)]


def test_gain_and_verdict(monkeypatch):
    import result
    monkeypatch.setattr(result, 'DRAWS', 300)
    assert result.gain(some(50, 50, 50, 50), 'the check') == 0
    assert result.gain(some(50, 0, 0, 0), 'the check') is None                   # one class is missing: no value, not 0
    assert result.verdict(some(95, 5, 40, 60)) == 'the check helps'
    assert 'loses too many right ones' in result.verdict(some(60, 40, 5, 95))
    assert result.verdict(some(50, 50, 50, 50)) == 'no gain shown'
    assert result.verdict(some(20, 10, 40, 60)).startswith('inconclusive') and result.verdict(some(95, 5, 40, 60, actions=5)).startswith('inconclusive')
    assert result.lift({'old': [1, 1]}) is None and result.lift({'old': [0, 1]}) == 'to'


@pytest.mark.parametrize('lifts, says', [(some(50, 0, 0, 0), 'none'), (some(0, 0, 30, 20), 'none'), ([], 'inconclusive'), (some(95, 5, 40, 60), 'the check helps')])
def test_the_report_prints_with_a_class_missing(monkeypatch, capsys, lifts, says):
    import result
    monkeypatch.setattr(result, 'DRAWS', 100)
    result.report(lifts)
    out = capsys.readouterr().out
    assert says in out and ('inconclusive' in out) == (says != 'the check helps')


def pool(tmp_path, change=lambda rows, texts: None):
    import fresh
    texts = [{'id': f's{i}', 'text': f'text {i}'} for i in range(70)]
    rows = [{**row(('clause', 'clause'), 'right', (int(i < 5), 0)), 'sentence': f's{i}'} for i in range(70)]
    change(rows, texts)
    (tmp_path / 'pool').mkdir()
    (tmp_path / 'pool' / 'c00.json').write_text(json.dumps({'top': texts}))
    (tmp_path / 'read.json').write_text(json.dumps(rows))
    (tmp_path / 'pairs.json').write_text(json.dumps([{'id': 'c00', 'relation': 'inspect', 'x': 'Boeing', 'anchor': 'boeing'}]))
    fresh.lifted(*(str(tmp_path / n) for n in ('pairs.json', 'pool', 'read.json', 'cand', 'mine.json', 'selection.json')))
    return json.load(open(tmp_path / 'selection.json'))


@encoder
def test_the_draw_records_the_whole_pool(tmp_path):
    got = pool(tmp_path)
    assert set(got['lifts'].values()) == {'by'} and got['pairs']['c00'] == {'pool': 70, 'one direction': 5, 'both directions': 0, 'drawn': 5}
    assert len(got['others']) == 60 and len(got['sha256 of every old answer in the pool']) == 64


@encoder
@pytest.mark.parametrize('change', [
    lambda rows, texts: rows.append(rows[0]), lambda rows, texts: texts.append(texts[0]), lambda rows, texts: rows.pop(),
    lambda rows, texts: rows[0].update(relation='hire'), lambda rows, texts: rows[0].update(old=[1])])
def test_the_draw_refuses_a_pool_that_does_not_fit(tmp_path, change):
    with pytest.raises(SystemExit):
        pool(tmp_path, change)


def good():
    rows = [row(('clause', 'clause'), 'right', sentence='s'), row(('clause', 'clause'), 'wrong', (0, 0), 't')]
    return {'c00 s': 'x', 'c00 t': 'y'}, rows, {'c00 s': {'by': 1.0, 'to': 0.5}, 'c00 t': {'by': 1.0, 'to': 0.5}}, {'lifts': {'c00 s': 'by'}, 'others': ['c00 t']}, {'c00': 'inspect'}


def test_nothing_is_counted_on_missing_doubled_or_changed_rows(tmp_path, monkeypatch):
    import result
    result.whole(*good())

    def stops(change):
        parts = good()
        change(*parts)
        with pytest.raises(SystemExit):
            result.whole(*parts)
    stops(lambda t, rows, m, c, a: rows.pop())
    stops(lambda t, rows, m, c, a: rows.append(rows[0]))
    stops(lambda t, rows, m, c, a: rows[0].update(old=[0, 1]))
    stops(lambda t, rows, m, c, a: rows[1].update(old=[1, 0]))
    stops(lambda t, rows, m, c, a: rows[1].update(old=[2, 0]))
    stops(lambda t, rows, m, c, a: rows[1].update(relation='hire'))
    stops(lambda t, rows, m, c, a: m.pop('c00 t'))
    stops(lambda t, rows, m, c, a: m.update({'c00 u': {'by': 1, 'to': 1}}))
    stops(lambda t, rows, m, c, a: m['c00 s'].update(by=float('nan')))
    stops(lambda t, rows, m, c, a: m['c00 s'].pop('to'))
    monkeypatch.setattr(result, 'HERE', str(tmp_path))
    (tmp_path / 'x.json').write_text('{"a": 1, "a": 2}')
    with pytest.raises(SystemExit):
        result.load('x.json')


@encoder
def test_no_action_of_an_earlier_test():
    import fresh
    assert not set(fresh.NEW) & set(fresh.OLD_NAMES) and {p['relation'] for p in json.load(open(f'{HERE}/pairs.json'))} <= set(fresh.NEW)
    for f in ('who_did_what/practice.json', 'who_did_what/test.json', 'noun_rules/pairs.json'):
        assert not {p['relation'] for p in json.load(open(f'{HERE}/../{f}'))} & set(fresh.NEW)
