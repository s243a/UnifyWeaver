# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
import os
import random
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import direction_arms as arms  # noqa: E402
import direction_draw as draw  # noqa: E402
import direction_readers as readers  # noqa: E402
import direction_result as result  # noqa: E402

READ = [['clause', 'clause', 'right', 'right', 'x', 'y']]


def made(n, prolog, seed=1):
    """Sentences where one way round is right. The model can't tell which; Prolog can when prolog is true."""
    rng, out = random.Random(seed), []
    for i in range(n):
        way = rng.choice(['by', 'to'])
        says = way if prolog else rng.choice(['by', 'to'])
        out.append({'pair': f'p{i}', 'sentence': f's{i}', 'relation': f'a{i % 60}', 'by': READ if says == 'by' else [], 'to': READ if says == 'to' else [], 'order': [rng.choice([1, -1]), 0],
                    'model': {w: rng.gauss(1, 1) for w in ('by', 'to')}, 'label': {w: 'yes' if w == way else 'no' for w in ('by', 'to')}, 'sampled': 1.})
    return out


@pytest.mark.parametrize('text, says', [
    ('Rome beat Carthage', [1, 0]), ('Carthage beat Rome', [-1, 0]), ('Rome was beaten by Carthage', [-1, 1]),
    ('Carthage was beaten by Rome', [1, 1]), ('Rome had been badly beaten', [-1, 1]), ('Carthage fell', [0, 0])])
def test_word_order_is_turned_round_by_a_passive(text, says):
    assert draw.order('beat', 'Rome', text) == says


def test_both_statements_of_a_sentence_count_and_an_unsure_one_does_not():
    r = made(1, True)
    assert len(arms.items(r)) == 2
    r[0]['label']['by'] = 'unsure'
    assert [w for _, w in arms.items(r)] == ['to']


def test_a_statement_is_reversed_only_when_the_other_one_is_right():
    r = made(1, True)[0]
    r['label'] = {'by': 'yes', 'to': 'no'}
    assert list(arms.reversed_([(r, 'by'), (r, 'to')])) == [False, True]
    r['label'] = {'by': 'no', 'to': 'no'}
    assert not arms.reversed_([(r, 'by'), (r, 'to')]).any()


def test_the_signs_of_the_reverse_mirror():
    r = made(1, True)[0]
    r.update(by=READ, to=[], order=[1, 0])
    assert arms.signs(r, 'by', 'prolog')[-3:] == [1, 0, 0] and arms.signs(r, 'to', 'prolog')[-3:] == [0, 1, 0]
    assert arms.signs(r, 'by', 'order')[-4:-2] == [1, 0] and arms.signs(r, 'to', 'order')[-4:-2] == [0, 1]


@pytest.mark.parametrize('knows', [True, False])
def test_prolog_gains_only_when_its_readings_are_right(knows):
    some = arms.items(made(1200, knows))
    y = arms.right(some)
    a, b = (result.gates.loss(arms.cross(some, n, 1), y) for n in ('model', 'prolog'))
    low, _ = result.gates.interval(a - b, some)
    assert low > .1 if knows else low < 0


def test_the_cutoff_keeps_the_share_of_right_ones():
    z, y = np.arange(1000.), np.ones(1000, bool)
    assert (z >= arms.cutoff(z, y)).mean() == pytest.approx(arms.KEEP, abs=.002)


def test_a_share_interval_holds_its_difference():
    some = arms.items(made(600, True))
    a, b = np.arange(1200) % 2 == 0, np.arange(1200) % 4 == 0
    low, high = result.share_interval(a, b, some)
    assert low <= .25 <= high and result.share_interval(a, a, some) == (0, 0)


def test_the_trained_numbers_are_from_practice():
    assert result.actions.read(result.TRAINED) == arms.trained()


def test_every_drawn_sentence_has_a_reading_and_a_word_order():
    rows, order = result.actions.read(f'{HERE}/run/readings.json'), result.actions.read(f'{HERE}/run/order.json')
    assert {f"{r['pair']} {r['sentence']}" for r in rows} == set(order) and len(order) == len(rows)
    assert all(r['by'] or r['to'] for r in rows)
    assert len({r['sentence'].split('#')[0] for r in rows}) == len(rows)


@pytest.mark.parametrize('knows, says', [(True, 'it helps'), (False, 'it h')])
def test_the_report(monkeypatch, knows, says):
    monkeypatch.setattr(result, 'rows', lambda: made(600, knows))
    monkeypatch.setattr(result.locks, 'sha', lambda path: '0' * 64)
    said = result.text('c' * 40)
    first = next(x for x in said.splitlines() if x.startswith('FIRST,'))
    assert (says in first) if knows else 'it helps' not in first
    assert 'Of 600 sentences' in said


def test_earlier_actions_come_from_the_two_committed_lists_only():
    practised, only = result.prior()
    drawn = {p['relation'] for p in result.actions.read(f'{HERE}/run/pairs.json')}
    assert drawn <= practised | only and not practised & only
    assert drawn & only and drawn & practised
    assert not os.path.exists(f'{HERE}/pairs.json')  # ../topic_gates/actions.py would take its actions for judged ones


def test_the_report_when_no_action_is_in_the_subgroup(monkeypatch):
    monkeypatch.setattr(result, 'rows', lambda: made(600, True))
    monkeypatch.setattr(result.locks, 'sha', lambda path: '0' * 64)
    assert 'only the topic test had judged: n/a, too few' in result.text('c' * 40)


def test_the_report_with_a_single_action(monkeypatch):
    monkeypatch.setattr(result, 'rows', lambda: [{**r, 'relation': 'a'} for r in made(20, True)])
    monkeypatch.setattr(result.locks, 'sha', lambda path: '0' * 64)
    assert 'n/a, too few' in result.text('c' * 40)


def test_the_report_when_everything_is_unsure(monkeypatch):
    monkeypatch.setattr(result, 'rows', lambda: [{**r, 'label': {'by': 'unsure', 'to': 'unsure'}} for r in made(20, True)])
    assert 'inconclusive, n/a' in result.text('c' * 40)


def test_a_stale_text_of_before_stops_everything(monkeypatch):
    monkeypatch.setattr(draw.harvest, 'texts', lambda work, which: {('p1', 's1'): 'another text'})
    with pytest.raises(SystemExit, match='froze'):
        draw.told('nowhere')


def test_the_readers_use_the_codebook_of_before():
    assert readers.who.__file__.endswith('who_did_what/judge.py')
