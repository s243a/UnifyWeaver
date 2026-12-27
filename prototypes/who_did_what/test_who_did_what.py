# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
import json
import os
import re
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import freeze  # noqa: E402
import judge  # noqa: E402
import pick_pairs  # noqa: E402
import relations  # noqa: E402
import result  # noqa: E402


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


SHORTS = {'t00': [['s1', .5, 'x'], ['s2', .4, 'y']]}


def test_only_the_frozen_sentences_are_scored():
    rows = [dict(row(1), pair='t00'), dict(row(2, cosine=.4), pair='t00')]
    votes = {'A': {'t00 s1': 'by', 't00 s2': 'none'}, 'B': {'t00 s1': 'by', 't00 s2': 'to'}, 'C': {'t00 s2': 'to'}}
    freeze.complete(rows, votes, SHORTS)
    for bad in (rows[:1], rows + rows[:1], [rows[0], dict(rows[1], cosine=.3)], [rows[0], dict(rows[1], model={'by': float('nan'), 'to': 0.})]):
        with pytest.raises(ValueError):
            freeze.complete(bad, votes, SHORTS)
    for bad in (dict(votes, A={'t00 s1': 'by'}), dict(votes, B={'t00 s1': 'by', 't00 s2': 'yes'}), dict(votes, settled={})):
        with pytest.raises(ValueError):
            freeze.complete(rows, bad, SHORTS)


def test_votes_are_settled_here_and_c_has_exactly_the_open_ones():
    a, b = {'k1': 'by', 'k2': 'none', 'k3': 'unsure'}, {'k1': 'by', 'k2': 'to', 'k3': 'unsure'}
    assert judge.settled(a, b, {'k2': 'to', 'k3': 'by'})['k2'] == {'by': 'no', 'to': 'yes'}
    for c in ({'k2': 'to'}, {'k1': 'by', 'k2': 'to', 'k3': 'by'}, {}):
        with pytest.raises(ValueError):
            judge.settled(a, b, c)
    with pytest.raises(ValueError):
        judge.settled(a, {'k1': 'by'}, {})


@pytest.fixture
def frozen(tmp_path, monkeypatch):
    """A small frozen test: one pair, two sentences."""
    (tmp_path / 'test.json').write_text(json.dumps([{'id': 't00', 'relation': 'own', 'x': 'Nokia', 'anchor': 'nokia'}]))
    (tmp_path / 'codebook.md').write_text('rules')
    (tmp_path / 't00.json').write_text(json.dumps({'top': [{'id': 's1', 'cosine': .5, 'text': 'One.'}, {'id': 's2', 'cosine': .4, 'text': 'Two.'}]}))
    for name, value in (('HERE', str(tmp_path)), ('PAIRS', 1), ('DEPTH', 2)):
        monkeypatch.setattr(freeze, name, value)
    (tmp_path / 'frozen.json').write_text(json.dumps({'shortlist': freeze.shortlist(tmp_path), 'code': {
        n: freeze.sha(tmp_path / n) for n in ('test.json', 'codebook.md')}}))
    return tmp_path


def test_no_packet_unless_everything_is_as_frozen(frozen):
    pairs = frozen / 'test.json'
    assert judge.start(pairs, frozen)[0]['id'] == 't00'
    judge.packets(pairs, frozen, frozen, 5)
    assert 'Two.' in (frozen / 'A_00.txt').read_text()
    for name, old, new in (('t00.json', 'Two.', 'Two!'), ('test.json', 'own', 'fund'), ('codebook.md', 'rules', 'other rules')):
        kept = (frozen / name).read_text()
        (frozen / name).write_text(kept.replace(old, new))
        for step in (lambda: judge.packets(pairs, frozen, frozen, 5), lambda: judge.third(pairs, frozen, frozen, frozen),
                     lambda: judge.labels(pairs, frozen, frozen, frozen / 'v.json'), lambda: judge.audit(pairs, frozen, frozen / 'a.txt')):
            with pytest.raises(ValueError, match='not the frozen'):
                step()
        (frozen / name).write_text(kept)


def test_a_key_given_twice_and_a_changed_file_stop_a_run(tmp_path):
    (tmp_path / 'v.json').write_text('{"A": {"k": "by", "k": "to"}}')
    with pytest.raises(ValueError, match='twice'):
        freeze.strict(tmp_path / 'v.json')
    (tmp_path / 'v.json').write_text('{}')
    freeze.receipt(tmp_path / 'r.json', [tmp_path / 'v.json'])
    freeze.receipt(tmp_path / 'r.json', [tmp_path / 'v.json'])
    (tmp_path / 'v.json').write_text('{"A": 1}')
    with pytest.raises(ValueError, match='first run'):
        freeze.receipt(tmp_path / 'r.json', [tmp_path / 'v.json'])


def test_only_prolog_can_turn_the_way_a_sentence_leans():
    rows = [row(1, (1., 2.), 'match', 'mismatch'), row(2, (2., 1.)), row(3, (1., 1.)), row(4, (1., 2.))]
    votes = {f'p00 s{n}': {'by': 'yes', 'to': 'no'} for n in (1, 2, 3)} | {'p00 s4': {'by': 'yes', 'to': 'yes'}}
    assert result.flips(rows, votes) == ['level by the model, level with Prolog: 1', 'right way by the model, right way with Prolog: 1',
                                         'wrong way by the model, right way with Prolog: 1']


def test_nothing_right_is_inconclusive():
    pairs = [{'id': 'p00', 'relation': 'buy', 'x': 'Nokia'}]
    said = result.report(pairs, [row(1), row(2)], {'A': {'p00 s1': 'none', 'p00 s2': 'none'}, 'B': {'p00 s1': 'none', 'p00 s2': 'none'}, 'C': {}})
    assert said.count('no search has a right sentence: inconclusive') == 4
    one = {'A': {'p00 s1': 'by', 'p00 s2': 'none'}, 'B': {'p00 s1': 'by', 'p00 s2': 'none'}, 'C': {}}
    assert result.report(pairs, [row(1), row(2)], one).count('inconclusive') == 12


def test_the_practice_result_is_what_the_plan_quotes():
    said = result.report(load('practice.json'), load('run/practice_rows.json'), load('run/practice_votes.json'))
    assert said + '\n' == open(f'{HERE}/run/practice_result.txt').read()
    assert 'model + Prolog over model: +0.091' in said
