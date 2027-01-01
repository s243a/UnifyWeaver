# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
import glob
import json
import os
import random
import re
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import kind_actions as new  # noqa: E402
import kind_harvest as harvest  # noqa: E402
import kind_arms as arms  # noqa: E402
import kind_readers as readers  # noqa: E402
import kind_result as result  # noqa: E402

RIGHT, DOUBT = ['clause', 'clause', 'right', 'right', 'x', 'company'], ['clause', 'clause', 'unknown', 'wrong', 'x', 'person']


def made(n, kind, seed=1):
    """Statements read one way round. When kind is true, only a party of the right kind makes them right."""
    rng, out = random.Random(seed), []
    for i in range(n):
        way, good, fair = rng.choice(['by', 'to']), rng.random() < .5, rng.random() < .1
        says = 'yes' if (good if kind else fair) else 'no'
        out.append({'pair': f'k{i}', 'sentence': f's{i}', 'relation': ('abduct', 'benefit', 'archive')[i % 3] + str(i % 60), 'somewhere': rng.random() < .5, 'sampled': 1.,
                    'by': [RIGHT if good else DOUBT] if way == 'by' else [], 'to': [RIGHT if good else DOUBT] if way == 'to' else [],
                    'model': {w: rng.gauss(0, 1) for w in ('by', 'to')}, 'label': {w: says if w == way else 'no' for w in ('by', 'to')}})
    return out


def test_no_action_was_used_before():
    assert len(new.NEW) > 150 and not set(new.NEW) & set(new.OLD)
    assert all(re.compile(v[0]) and v[1] in ('countries', 'companies', 'organizations') for v in new.NEW.values())
    assert {r['relation'] for r in arms.practice()} <= set(new.OLD)


def test_a_new_word_that_an_old_action_has_is_found():
    assert new.meets([('abduct', 'They kidnapped and attacked him')]) == {}
    assert new.meets([('lay claim', 'They laid claim to it')]) == {'lay claim': ['claim']}


def test_the_best_party_counts_and_only_in_its_direction():
    r = {'by': [DOUBT, RIGHT], 'to': []}
    assert arms.level(r, 'by') == 'right' and arms.level(r, 'to') is None


def test_the_kind_is_a_sign_of_its_own_direction_only():
    r = {**made(1, True)[0], 'by': [RIGHT], 'to': [], 'somewhere': True}
    assert arms.signs(r, 'by', 'kind')[-4:] == [1, 0, 0, 0] and arms.signs(r, 'to', 'kind')[-4:] == [0, 0, 0, 0]
    assert arms.signs(r, 'by', 'anywhere')[-1] == arms.signs(r, 'to', 'anywhere')[-1] == 1
    assert len(arms.signs(r, 'by', 'both')) == len(arms.signs(r, 'by', 'direction')) + 5


@pytest.mark.parametrize('kind', [True, False])
def test_kind_gains_only_when_it_matters(kind):
    some = arms.items(made(1500, kind))
    y = arms.right(some)
    a, b = (arms.gates.loss(arms.cross(some, n, 1), y) for n in ('direction', 'kind'))
    low, _ = arms.gates.interval(a - b, some)
    assert low > .05 if kind else low < 0


def test_the_trained_numbers_are_from_practice():
    assert result.actions.read(result.TRAINED) == json.loads(json.dumps(arms.trained()))


def test_the_drawn_sentences():
    rows, pairs = result.actions.read(f'{HERE}/run/readings.json'), {p['id']: p for p in result.actions.read(f'{HERE}/run/kind_pairs.json')}
    assert all((r['by'] or r['to']) and pairs[r['pair']]['relation'] == r['relation'] and r['relation'] in new.NEW for r in rows)
    assert len({r['sentence'].split('#')[0] for r in rows}) == len(rows)
    assert not glob.glob(f'{HERE}/pairs.json')         # ../topic_gates/actions.py would take its actions for judged ones


@pytest.mark.parametrize('kind', [True, False])
def test_the_report(monkeypatch, kind):
    monkeypatch.setattr(result, 'rows', lambda: made(900, kind))
    monkeypatch.setattr(result.locks, 'sha', lambda path: '0' * 64)
    monkeypatch.setattr(result.new, 'NEW', {**{f'{k}{i}': new.NEW[k] for k in ('abduct', 'benefit', 'archive') for i in range(60)}})
    said = result.text('c' * 40)
    first = next(x for x in said.splitlines() if x.startswith('FIRST,'))
    assert first.endswith(': it helps') == kind
    assert '900 sentences of 60 new actions, 1800 statements' in said


def test_the_report_with_one_action_or_nothing_sure(monkeypatch):
    monkeypatch.setattr(result.locks, 'sha', lambda path: '0' * 64)
    monkeypatch.setattr(result, 'rows', lambda: [{**r, 'relation': 'abduct'} for r in made(20, True)])
    assert 'n/a, too few' in result.text('c' * 40)
    monkeypatch.setattr(result, 'rows', lambda: [{**r, 'label': {'by': 'unsure', 'to': 'unsure'}} for r in made(20, True)])
    assert 'inconclusive, n/a' in result.text('c' * 40)


def test_a_stale_text_of_before_stops_everything(monkeypatch):
    monkeypatch.setattr(harvest.harvest, 'texts', lambda work, which: {('p1', 's1'): 'another text'})
    with pytest.raises(SystemExit, match='froze'):
        harvest.earlier('nowhere', 'nowhere')


def test_a_double_reading_or_score_stops_everything(tmp_path):
    row = {'relation': 'a', 'pair': 'p', 'sentence': 's'}
    result.actions.write(f'{tmp_path}/x_1.json', [row])
    assert harvest.raw(tmp_path, 'x_?.json') == [row]
    result.actions.write(f'{tmp_path}/x_2.json', [row])
    with pytest.raises(SystemExit, match='twice'):
        harvest.raw(tmp_path, 'x_?.json')
    for i in range(2):
        result.actions.write(f'{tmp_path}/model.json.{i}', {'p s': {'by': 0., 'to': 0.}})
    with pytest.raises(SystemExit, match='same sentence'):
        harvest.joined(tmp_path, 2)


def test_the_readers_see_the_new_statements_and_the_codebook_of_before():
    assert readers.who.__file__.endswith('who_did_what/judge.py')
    import relations
    assert relations.statements('abduct', 'France')['by'] == 'France abducted people from at least one of the countries.'
