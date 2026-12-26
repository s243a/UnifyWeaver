"""python3 -m pytest test_arms.py"""
import json
import os

import numpy as np
import pytest

import arms
import audit
import panel
import score

W = {'anchor': 'india\\b', 'thing': 'tea',
     'actions': [['export\\w*', ['to'], ['acted'], ['doer']], ['import\\w*', ['doer'], ['acted'], ['from']]]}


def role(**kw):
    return {**dict.fromkeys(arms.SLOTS, ''), 'status': 'fact', **kw}


@pytest.mark.parametrize('text, roles, expected', [
    ('Kenya exports tea to India.', [role(doer='Kenya', acted='tea', to='India')], 'for'),
    ('India imports tea from Kenya.', [role(doer='India', acted='tea', **{'from': 'Kenya'})], 'for'),
    ('India exports tea to Kenya.', [role(doer='India', acted='tea', to='Kenya')], 'against'),
    # No destination given, so nothing contradicts the query.
    ('India exports tea.', [role(doer='India', acted='tea')], 'unknown'),
    # The destination is wrong, but who exports is not known.
    ('It exports tea to Kenya, not India.', [role(doer='?', acted='tea', to='Kenya')], 'unknown'),
    ('Peru exports tea to Kenya and exports tea near India.',
     [role(doer='Peru', acted='tea', to='Kenya'), role(doer='Peru', acted='tea')], 'unknown'),
    ('Peru exports tea to Kenya, India exports tea to Chile.',
     [role(doer='Peru', acted='tea', to='Kenya'), role(doer='India', acted='tea', to='Chile')],
     'against'),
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


def write_run(folder, order, a, b, person=None):
    key = sorted({(e, s) for e in order for ids in order[e].values() for s in ids[:10]})
    (folder / 'rankings.json').write_text(json.dumps(order))
    (folder / 'judge_key.json').write_text(json.dumps(key))
    (folder / 'cand').mkdir()
    for e in order:
        (folder / 'cand' / f'{e}.json').write_text(
            json.dumps({'top': [{'id': s} for s in order[e]['words']]}))
    for name, rows in (('a', a), ('b', b), ('p', person or {})):
        (folder / name).write_text(''.join(
            json.dumps({'n': n, 'right': r}) + '\n' for n, r in rows.items()))
    return key


def test_audit_takes_every_moved_pair_when_they_fit(tmp_path):
    ids = [f's{i:02}' for i in range(20)]
    order = {'5': {'gold': ids[5:] + ids[:5], 'words': ids}}
    a = {n: 'no' for n in range(15)}
    write_run(tmp_path, order, a, {**a, 7: 'yes'})
    items = audit.pick(tmp_path, tmp_path / 'a', tmp_path / 'b')
    assert {0, 1, 2, 3, 4, 7, 10, 11, 12, 13, 14} <= set(items) and len(set(items)) == len(items)


@pytest.mark.parametrize('rows', [
    '{"n": 0, "right": "yes"}\n{"n": 0, "right": "no"}\n', '{"n": 0, "right": "yes"}\n',
    '{"n": 0, "right": "yes"}\n{"n": 9, "right": "no"}\n',
    '{"n": 0, "right": "yes"}\n{"n": 1, "right": "maybe"}\n'])
def test_bad_label_files_stop_the_run(tmp_path, rows):
    (tmp_path / 'x').write_text(rows)
    with pytest.raises(AssertionError):
        score.read_labels(tmp_path / 'x', 2)


def test_word_files_match_the_eligible_queries():
    here = os.path.dirname(os.path.abspath(__file__))
    assert len(arms.load_words(f'{here}/words_test.json')) == 40
    arms.load_words(f'{here}/words_development.json')


def test_a_run_on_other_queries_or_shortlists_stops(tmp_path):
    ids = [f's{i:02}' for i in range(20)]
    a = {n: 'no' for n in range(10)}
    write_run(tmp_path, {'3': {'gold': ids, 'words': ids}}, a, a)
    with pytest.raises(AssertionError, match='all 40'):
        score.load_run(tmp_path)
    other = tmp_path / 'other'
    other.mkdir()
    write_run(other, {'5': {'gold': ids[:-1] + ['new'], 'words': ids}}, a, a)
    with pytest.raises(AssertionError, match='frozen'):
        score.load_run(other)


def test_the_person_must_answer_the_audit_list_exactly(tmp_path):
    ids = [f's{i:02}' for i in range(20)]
    a = {n: 'no' for n in range(10)}
    write_run(tmp_path, {'5': {'gold': ids, 'words': ids}}, a, a, {0: 'yes', 1: 'no'})
    (tmp_path / 'audit_items.json').write_text('[0]')
    with pytest.raises(AssertionError, match='audit list'):
        audit.combine(tmp_path, tmp_path / 'a', tmp_path / 'b', tmp_path / 'p')
    (tmp_path / 'audit_items.json').write_text('[0, 1]')
    labels = audit.combine(tmp_path, tmp_path / 'a', tmp_path / 'b', tmp_path / 'p')
    assert labels[0] == 'yes' and labels[2] == 'no'
    # Pair 2 can't move the result, so it may be left out.
    (tmp_path / 'audit_items.json').write_text('[0, 1, 2]')
    labels = audit.combine(tmp_path, tmp_path / 'a', tmp_path / 'b', tmp_path / 'p')
    assert labels[2] == 'unsure'


def test_a_pair_that_matters_needs_an_answer(tmp_path):
    ids = [f's{i:02}' for i in range(20)]
    a = {n: 'no' for n in range(15)}
    write_run(tmp_path, {'5': {'gold': ids[5:] + ids[:5], 'words': ids}}, a, a, {5: 'no'})
    (tmp_path / 'audit_items.json').write_text('[0, 5]')
    with pytest.raises(AssertionError, match='matter'):
        audit.combine(tmp_path, tmp_path / 'a', tmp_path / 'b', tmp_path / 'p')


@pytest.mark.parametrize('votes, close, moves, expected', [
    ('yes yes yes yes', False, True, ('yes', False)), ('yes yes yes yes', True, True, ('yes', True)),
    ('yes yes yes yes', True, False, ('yes', False)), ('yes yes yes no', False, True, ('yes', True)),
    ('yes yes yes no', False, False, ('yes', False)), ('yes yes no no', False, False, ('unsure', True)),
    ('unsure unsure unsure no', False, False, ('unsure', True))])
def test_which_pairs_the_person_sees(votes, close, moves, expected):
    assert panel.hard(votes.split(), close, moves) == expected
