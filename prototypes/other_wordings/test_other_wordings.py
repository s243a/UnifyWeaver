# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
import json
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import judge  # noqa: E402
import orders  # noqa: E402
import pick_searches  # noqa: E402
import result  # noqa: E402
import wording  # noqa: E402
import arms  # noqa: E402

FIRST = f'{HERE}/../sentence_structure_test'


def row(s, cosine, words, answer, model):
    return {'query': 'q', 'sentence': s, 'cosine': cosine, 'words': words, 'answer': answer, 'model': model}


ROWS = [row('a', .9, 0, 'no words', -3.), row('b', .8, 1, 'mismatch', 2.), row('c', .7, 1, 'match', 1.),
        row('d', .6, 0, 'no words', 4.), row('e', .6, 1, 'unknown', 2.)]


def test_each_arm_orders_the_same_candidates():
    made = orders.orders(ROWS)
    assert made == {'encoder': list('abcde'), 'words': list('bcead'), 'words + Prolog': list('cbead'),
                    'model': list('dbeca'), 'model + Prolog': list('dcbea')}


def test_prolog_only_lifts():
    for answer in ('mismatch', 'unknown', 'partial', 'no words'):
        same = [{**r, 'answer': answer} for r in ROWS]
        made = orders.orders(same)
        assert made['model + Prolog'] == made['model'] and made['words + Prolog'] == made['words']


def test_measures_by_hand(monkeypatch):
    monkeypatch.setattr(result, 'TOP', 2)
    labels = {'q a': 'no', 'q b': 'no', 'q c': 'yes', 'q d': 'yes', 'q e': 'unsure'}
    m = result.measure(ROWS, labels)
    assert m['model + Prolog'] == {'precision': {'q': 1.}, 'recall': {'q': 1.}, 'wins': {'q': 1.}, 'wrong brought in': {'q': 0}}
    assert m['model']['wins']['q'] == 4 / 6 and m['model']['precision']['q'] == .5
    assert m['encoder']['wrong brought in']['q'] == 1
    assert result.measure(ROWS, labels, 'yes')['model']['recall']['q'] == 1 / 3


def test_decisions():
    assert result.decision(.01, .06, .11, .05) == 'gain'
    assert result.decision(.01, .04, .11, .05) == 'inconclusive'
    assert result.decision(-.01, .06, .11, .05) == 'inconclusive'
    assert result.decision(-.05, .0, .04, .05) == 'no useful gain'


def test_the_interval_covers_the_mean():
    low, high = result.interval([0, .1] * 50)
    assert low < .05 < high and result.interval([.1] * 9) == pytest.approx((.1, .1))


def test_statements():
    ask = 'Which automakers sell vehicles in Australia?'
    assert wording.statement(ask, 'one') == 'At least one of the automakers sell vehicles in Australia.'
    assert wording.statement(ask, 'plain') == 'Automakers sell vehicles in Australia.'
    with pytest.raises(ValueError):
        wording.statement('Who sells cars?')


def test_the_searches_are_new_and_each_has_words_that_fit_its_own_text():
    rows = json.load(open(f'{HERE}/searches.json'))
    ids = [r['event_id'] for r in rows]
    used = {r['event_id'] for r in json.load(open(f'{FIRST}/eligible_queries.json'))} | set(json.load(open(f'{HERE}/opened.json')))
    assert len(ids) == len({r['family'] for r in rows}) == 100 and not used & set(ids)
    words, asks = json.load(open(f'{HERE}/words.json')), json.load(open(f'{HERE}/questions.json'))
    assert list(words) == list(asks) == [str(i) for i in ids]
    for e, w in words.items():
        assert arms.has_words(w, asks[e]), e
        for _, side, thing, other in w['actions']:
            assert side and other and bool(thing) == bool(w['thing']) and {*side, *thing, *other} <= set(arms.SLOTS), e


def test_the_picking_rule():
    def q(i, relation):
        return {'event_id': i, 'relation': relation}
    queries = [q(1, 'sells_in'), q(2, 'selling_to'), q(3, 'carries'), q(4, 'carried_by'), q(5, 'host'), q(6, 'hosts')]
    rows, sizes = pick_searches.pick(queries, {5}, lambda x: {'GPE'} if x['event_id'] != 4 else set())
    assert {r['event_id'] for r in rows} == {1, 2, 3} and sizes == {'sell': 2, 'carry': 1}


def test_readers_see_different_orders_and_answers_come_back_to_the_right_sentence(tmp_path, monkeypatch):
    monkeypatch.setattr(judge, 'events', lambda: ['7', '8'])
    for e in ('7', '8'):
        json.dump({'query': f'Search {e}.', 'top': [{'id': f'{e}#{i}', 'cosine': .5, 'text': f'Text {e} {i}.'} for i in range(9)]},
                  open(tmp_path / f'{e}.json', 'w'))
    truth = {(e, f'{e}#{i}'): 'yes' if i % 3 == 0 else 'no' for e in ('7', '8') for i in range(9)}
    wrong = ('8', '8#4')
    for reader in 'ABC':
        with open(tmp_path / f'{reader}_000.ans', 'w') as f:
            for e in ('7', '8'):
                for n, r in enumerate(judge.shuffled(tmp_path, reader, e)[1], 1):
                    said = truth[e, r['id']]
                    if (e, r['id']) == wrong:
                        said = 'unsure' if reader == 'B' else said
                    elif reader == 'C':
                        continue
                    f.write(f'{e}.{n} {said}\n')
    judge.packets(tmp_path, tmp_path, 'A', 0, 2)
    shown = open(tmp_path / 'A_000.txt').read()
    assert 'cosine' not in shown and '0.5' not in shown and shown.count('Text') == 18
    assert judge.shuffled(tmp_path, 'A', '7') != judge.shuffled(tmp_path, 'B', '7')
    judge.labels(tmp_path, tmp_path, tmp_path / 'labels.json')
    assert json.load(open(tmp_path / 'labels.json')) == {f'{e} {s}': v for (e, s), v in truth.items()}
    os.remove(tmp_path / 'A_000.ans')
    with pytest.raises(ValueError):
        judge.answers(tmp_path, tmp_path, 'A')


def test_two_of_three_settle_a_pair():
    assert judge.settle('yes', 'yes', None) == 'yes' and judge.settle('yes', 'no', 'no') == 'no'
    assert judge.settle('yes', 'no', 'unsure') == judge.settle('unsure', 'unsure', 'yes') == 'unsure'
