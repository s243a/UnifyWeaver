# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
import json
import os
import re
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import judge  # noqa: E402
import pick_pairs  # noqa: E402
import relations  # noqa: E402
import result  # noqa: E402


def freeze():
    import importlib.util
    spec = importlib.util.spec_from_file_location('who_freeze', f'{HERE}/freeze.py')
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def load(name):
    return json.load(open(f'{HERE}/{name}'))


def row(n, model=(0., 0.), by='unknown', to='unknown', words=1, cosine=.5):
    return {'pair': 'p00', 'sentence': f's{n}', 'cosine': cosine, 'words': words, 'prolog': {'by': [by, ''], 'to': [to, '']},
            'model': dict(zip(('by', 'to'), model))}


def test_the_pairs_come_from_the_counts_and_share_nothing(tmp_path):
    pick_pairs.pick(f'{HERE}/counts.json', tmp_path / 't.json', tmp_path / 'p.json')
    test, practice = load('test.json'), load('practice.json')
    for made, kept in ((tmp_path / 't.json', test), (tmp_path / 'p.json', practice)):
        assert json.load(open(made)) == [{k: r[k] for k in ('id', 'relation', 'x')} for r in kept]
    assert len(test) == 60 and len(practice) == 20
    assert not {r['relation'] for r in test} & {r['relation'] for r in practice} and not {r['x'] for r in test} & {r['x'] for r in practice}
    assert not set(relations.TEST) & set(relations.PRACTICE)


def test_every_name_fits_its_own_pattern():
    for r in load('test.json') + load('practice.json'):
        assert re.match(r['anchor'], r['x'], re.I), r


def test_statements_go_both_ways():
    assert relations.statements('occupy', 'Italy') == {'by': 'Italy occupied at least one of the countries.',
                                                       'to': 'At least one of the countries occupied Italy.'}
    assert relations.statements('invest', 'Chile')['to'] == 'At least one of the countries invested in Chile.'
    assert relations.statements('lend', 'Kenya')['by'] == 'Kenya lent money to at least one of the countries.'


def test_direction_needs_one_way_only():
    assert result.direction(row(1, by='match', to='mismatch'), 'by') == 1
    assert result.direction(row(1, by='match', to='mismatch'), 'to') == -1
    assert result.direction(row(1, by='match', to='match'), 'by') == 0
    r = row(1)
    r['prolog']['to'] = ['partial', 'other_kind(troops)']
    assert result.direction(r, 'to') == 1
    r['prolog']['to'] = ['partial', 'only_planned']
    assert result.direction(r, 'to') == 0


def test_an_arm_that_ignores_direction_orders_both_searches_alike():
    rows = [row(n, cosine=c, words=w) for n, c, w in ((1, .2, 1), (2, .9, 0), (3, .4, 1))]
    assert result.order(rows, 'by', 'words') == result.order(rows, 'to', 'words')
    assert [r['sentence'] for r in result.order(rows, 'by', 'words')] == ['s3', 's1', 's2']


def test_prolog_moves_a_sentence_up_for_one_search_and_down_for_the_other():
    rows = [row(1, (1., 1.), 'match', 'mismatch'), row(2, (2., 2.))]
    assert [r['sentence'] for r in result.order(rows, 'by', 'model + Prolog')] == ['s1', 's2']
    assert [r['sentence'] for r in result.order(rows, 'to', 'model + Prolog')] == ['s2', 's1']


def test_average_precision():
    assert result.average_precision([True, False, True, False]) == pytest.approx((1 + 2 / 3) / 2)
    assert result.average_precision([False, False]) is None


def test_measure_and_votes():
    rows = [row(1, (3., 2.)), row(2, (1., 4.)), row(3, (2., 3.))]
    votes = {'p00 s1': {'by': 'yes', 'to': 'no'}, 'p00 s2': {'by': 'no', 'to': 'yes'}, 'p00 s3': {'by': 'unsure', 'to': 'no'}}
    m = result.measure(rows, votes)['model']
    assert m['average precision'] == {('p00', 'by'): 1., ('p00', 'to'): 1.} and m['right above reversed'][('p00', 'by')] == 1.
    single = {'p00 s1': 'by', 'p00 s2': 'to', 'p00 s3': 'unsure'}
    assert result.measure(rows, single)['model'] == m
    assert result.measure(rows, votes, 'yes')['model']['right in top 5'][('p00', 'by')] == 2


def test_right_above_reversed_counts_pairs():
    rows = [row(1, (1., 0.)), row(2, (2., 0.)), row(3, (3., 0.))]
    votes = {'p00 s1': 'by', 'p00 s2': 'to', 'p00 s3': 'by'}
    assert result.measure(rows, votes)['model']['right above reversed'][('p00', 'by')] == .5


def test_settling_each_direction_by_itself():
    assert judge.settle(('by', 'both', 'by')) == {'by': 'yes', 'to': 'no'}
    assert judge.settle(('by', 'to', 'none')) == {'by': 'no', 'to': 'no'}
    assert judge.settle(('by', 'none', 'unsure')) == {'by': 'unsure', 'to': 'no'}
    assert judge.settle(('none', 'none', None)) == {'by': 'no', 'to': 'no'}


def test_answers_must_cover_every_sentence_once(tmp_path):
    pairs = [{'id': 'p00', 'relation': 'buy', 'x': 'Nokia'}]
    json.dump({'top': [{'id': 'a#1', 'text': 'One.'}, {'id': 'a#2', 'text': 'Two.'}]}, open(tmp_path / 'p00.json', 'w'))
    for said, good in ((['p00.1 by', 'p00.2 none'], True), (['p00.1 by'], False), (['p00.1 by', 'p00.1 by', 'p00.2 none'], False),
                       (['p00.1 by', 'p00.2 yes'], False), (['p00.1 by', 'p00.2 none', 'p00.3 none'], False)):
        (tmp_path / 'A_00.ans').write_text('\n'.join(said))
        if good:
            assert len(judge.answers(pairs, tmp_path, tmp_path, 'A')) == 2
        else:
            with pytest.raises(ValueError):
                judge.answers(pairs, tmp_path, tmp_path, 'A')


def test_only_the_frozen_sentences_are_scored():
    shorts = {'t00': [['s1', .5, 'x'], ['s2', .4, 'y']]}
    rows = [dict(row(1), pair='t00'), dict(row(2, cosine=.4), pair='t00')]
    votes = {'settled': {k: {'by': 'yes', 'to': 'no'} for k in ('t00 s1', 't00 s2')}, 'A': {'t00 s1': 'by', 't00 s2': 'none'},
             'B': {'t00 s1': 'by', 't00 s2': 'none'}}
    complete = freeze().complete
    complete(rows, votes, shorts)
    for bad in (rows[:1], rows + rows[:1], [rows[0], dict(rows[1], cosine=.3)], [rows[0], dict(rows[1], model={'by': float('nan'), 'to': 0.})]):
        with pytest.raises(ValueError):
            complete(bad, votes, shorts)
    with pytest.raises(ValueError):
        complete(rows, dict(votes, A={'t00 s1': 'by'}), shorts)


def test_the_practice_result_is_what_the_plan_quotes():
    said = result.report(load('practice.json'), load('run/practice_rows.json'), load('run/practice_votes.json'))
    assert said + '\n' == open(f'{HERE}/run/practice_result.txt').read()
    assert 'model + Prolog over model: +0.091' in said
