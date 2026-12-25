"""python3 -m pytest test_arms.py"""
import numpy as np
import pytest

import arms
import score

W = {'anchor': 'india\\b', 'thing': 'tea',
     'actions': [['export\\w*', ['to'], ['acted'], ['doer']], ['import\\w*', ['doer'], ['acted'], ['from']]]}


def role(**kw):
    return {**dict.fromkeys(arms.SLOTS, ''), 'status': 'fact', **kw}


@pytest.mark.parametrize('text, roles, expected', [
    ('Kenya exports tea to India.', [role(doer='Kenya', acted='tea', to='India')], 'for'),
    ('India imports tea from Kenya.', [role(doer='India', acted='tea', **{'from': 'Kenya'})], 'for'),
    ('India exports tea to Kenya.', [role(doer='India', acted='tea', to='Kenya')], 'against'),
    ('India exports tea.', [role(doer='India', acted='tea')], 'against'),
    ('It exports tea to India.', [role(doer='?', acted='tea', to='India')], 'unknown'),
    ('Tea from India is exported.', [role(acted='Tea')], 'unknown'),
    ('Kenya may export tea to India.',
     [role(doer='Kenya', acted='tea', to='India', status='planned')], 'against'),
    ('Kenya exports tea there, says India.', [role(doer='Kenya', acted='tea', to='?')], 'unknown'),
    ('India exports tea and imports tea from Kenya.',
     [role(doer='India', acted='tea'), role(doer='India', acted='tea', **{'from': 'Kenya'})], 'for'),
])
def test_verdict(text, roles, expected):
    assert arms.has_words(W, text)
    assert arms.verdict(W, text, roles) == expected


def test_annotators_who_differ_give_unknown():
    text = 'Kenya exports tea to India.'
    yes, no = [role(doer='Kenya', acted='tea', to='India')], [role(doer='India', acted='tea', to='Kenya')]
    assert arms.agreed(W, text, [yes, yes]) == 'for'
    assert arms.agreed(W, text, [yes, no]) == 'unknown'


def test_missing_words_are_the_lowest_tier_in_every_arm():
    assert set(arms.tiers(W, 'q', 'Kenya grows tea.', [], [], 1).values()) == {0}


def test_word_order():
    query = 'Countries export tea to India.'
    assert arms.same_side(W, query, 'Kenya exports tea to India.')
    assert not arms.same_side(W, query, 'India exports tea to Kenya.')


def test_bootstrap_weights_queries_not_families():
    estimate, boot, jack, left = score.intervals([0.1] * 9 + [0.0], ['a'] * 9 + ['b'] + [])
    assert np.isclose(estimate, 0.09) and np.isclose(left['b'], 0.1) and np.isclose(left['a'], 0)


@pytest.mark.parametrize('low, high, est, expected', [
    (-.01, .015, .0, 'no useful gain'), (.01, .09, .05, 'structure helps'),
    (.001, .03, .015, 'inconclusive'), (-.01, .09, .04, 'inconclusive')])
def test_decision(low, high, est, expected):
    assert score.decide(low, high, est) == expected
