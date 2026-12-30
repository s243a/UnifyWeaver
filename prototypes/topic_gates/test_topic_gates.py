# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
import json
import os
import random
import subprocess
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import actions  # noqa: E402
import gates  # noqa: E402
import harvest  # noqa: E402
import readers  # noqa: E402
import topic_result as result  # noqa: E402
import topics  # noqa: E402


def made(n, planted, seed=1):
    """Readings by two rules. With planted, the second rule is right in topic 0 and wrong in the others."""
    rng, out = random.Random(seed), []
    for i in range(n):
        t, rule = rng.randrange(5), rng.choice(['clause', 'noun_action'])
        p = .5 if rule == 'clause' or not planted else .9 if t == 0 else .1
        cos = [.6 if j == t else .1 for j in range(5)]
        out.append({'relation': f'a{i % 60}', 'by': [[rule, rule, 'right', 'right', 'x', 'y']], 'to': [], 'topic': cos, 'kind': 'countries',
                    'label': {'by': 'yes' if rng.random() < p else 'no', 'to': 'no'}, 'model': {'by': 0., 'to': 0.}})
    return gates.items(out)


def test_a_share_is_split_between_topics():
    z = topics.shares([.5, .5, .1, .1, .1], .05)
    assert sum(z) == pytest.approx(1) and z[0] == z[1] > .49


def test_only_a_read_direction_with_an_answer_counts():
    some = made(4, False)
    r = some[0][0]
    assert all(w == 'by' for _, w in some)
    r['label']['by'] = 'unsure'
    assert gates.items([r]) == []


def test_with_an_endless_pull_every_topic_has_the_general_gates():
    some = made(400, True)
    a, b = (gates.cross(some, 'general', .05, 1., 1.), gates.cross(some, 'switches', .05, 1e9, 1e9))
    assert abs(a - b).max() < 1e-4


def test_switches_find_a_rule_that_only_fits_one_topic():
    some = made(1500, True)
    lost = {a: gates.cross(some, a, .05, 3., 3.) for a in gates.ARMS}
    assert gates.interval(lost['general'] - lost['switches'], some)[0] > .02
    assert gates.interval(lost['level'] - lost['switches'], some)[0] > .02


def test_where_topics_say_nothing_the_switches_show_no_clear_gain():
    some = made(1500, False)
    gain = gates.cross(some, 'general', .05, 3., 30.) - gates.cross(some, 'switches', .05, 3., 30.)
    assert gates.interval(gain, some)[0] < 0 and abs(gain.mean()) < .02


def test_no_action_is_on_both_sides_of_a_split():
    some = made(300, False)
    f = gates.folds(some, 10, 0)
    assert all(len({int(f[i]) for i, (r, _) in enumerate(some) if r['relation'] == k}) == 1 for k in {r['relation'] for r, _ in some})


def test_the_fit_is_at_its_lowest_point():
    some = made(300, True)
    x, kinds = gates.matrix(some, 'switches', .05)
    y = np.array([float(r['label'][w] == 'yes') for r, w in some])
    b = gates.fit(x, y, kinds, 3., 10.)
    hold = np.array([{'start': .01, 'base': gates.BASE, 'level': 3., 'switch': 10.}[k] for k in kinds])
    p = 1 / (1 + np.exp(-x @ b))
    assert abs(x.T @ (y - p) - hold * b).max() < 1e-6


def test_the_test_actions_were_never_judged_and_are_not_practised_on():
    a, b = actions.of('practice'), actions.of('test')
    assert not set(a) & set(b)


def test_kind_and_topics_together_have_both_blocks():
    x, kinds = gates.matrix(made(5, False), 'both', .05)
    assert kinds.count('level') == 8 and kinds.count('switch') == 8 * len(gates.SIGNS) and x.shape == (5, len(kinds))


def reading(relation, sentence):
    return {'relation': relation, 'sentence': sentence}


def test_one_reading_of_a_paragraph_and_of_a_text_and_none_of_practice():
    text = {'a#1': 'Italy beat Spain.', 'a#2': 'Spain lost.', 'b#1': 'italy  beat Spain', 'c#1': 'Peru won.', 'd#1': 'Old one.', 'e#5': 'New one.'}
    before = {'paragraph': {'e'}, 'text': {harvest.plain('old one')}}
    out, gone = harvest.once([reading(k, i) for i in text for k in ('x', 'y')], text, before)
    assert len({r['sentence'].split('#')[0] for r in out}) == len(out) == len({harvest.plain(text[r['sentence']]) for r in out})
    assert 'c#1' in {r['sentence'] for r in out} and not {'d#1', 'e#5'} & {r['sentence'] for r in out}
    assert sum(gone.values()) + len(out) == 12


def run(folder, *what):
    subprocess.run(['git', '-C', str(folder), '-c', 'user.name=t', '-c', 'user.email=t@example.com', '-c', 'commit.gpgsign=false', *what], check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path):
    run(tmp_path, 'init', '-q')
    (tmp_path / 'frozen.json').write_text('1')
    (tmp_path / 'votes.json').write_text('2')
    return tmp_path


def both(repo):
    return result.committed(str(repo / 'votes.json'), str(repo / 'frozen.json'))


def test_votes_count_only_when_committed_after_the_freeze(repo):
    run(repo, 'add', 'frozen.json')
    run(repo, 'commit', '-qm', 'freeze')
    with pytest.raises(SystemExit, match='commit votes.json'):              # there, but not tracked
        both(repo)
    run(repo, 'add', 'votes.json')
    with pytest.raises(SystemExit, match='commit votes.json'):              # added, but not committed
        both(repo)
    run(repo, 'commit', '-qm', 'votes')
    assert len(both(repo)) == 40
    (repo / 'votes.json').write_text('3')
    with pytest.raises(SystemExit, match='commit votes.json'):              # changed since
        both(repo)
    run(repo, 'commit', '-qam', 'other votes')
    with pytest.raises(SystemExit, match='was changed'):
        both(repo)


def test_votes_from_before_or_with_the_freeze_do_not_count(repo):
    run(repo, 'add', '.')
    run(repo, 'commit', '-qm', 'all at once')
    with pytest.raises(SystemExit, match='after the freeze'):
        both(repo)


def test_a_repeat_that_differs_stops_with_an_error(tmp_path, monkeypatch):
    path = tmp_path / 'result.txt'
    monkeypatch.setattr(result, 'RESULT', str(path))
    monkeypatch.setattr(result, 'check', lambda work: None)
    monkeypatch.setattr(result, 'committed', lambda: 'c')
    monkeypatch.setattr(result, 'text', lambda commit: 'one\n')
    with pytest.raises(SystemExit, match='not scored yet'):
        result.score('', True)
    result.score('')
    result.score('', True)
    with pytest.raises(SystemExit, match='scored before'):
        result.score('')
    monkeypatch.setattr(result, 'text', lambda commit: 'two\n')
    with pytest.raises(SystemExit, match='NOT the same'):
        result.score('', True)


def test_a_stale_or_missing_sentence_is_found(tmp_path):
    (tmp_path / 'run').mkdir()
    (tmp_path / 'test_cand').mkdir()
    one, two = {'id': 'a#1', 'text': 'One.'}, {'id': 'b#1', 'text': 'Two.'}
    actions.write(tmp_path / 'test_pairs.json', [{'id': 't0'}])
    actions.write(tmp_path / 'run' / 'test_readings.json', [{'pair': 't0', 'sentence': 'a#1'}])
    actions.write(tmp_path / 'test_cand' / 't0.json', {'top': [one]})
    actions.write(tmp_path / 'test_cand' / 't9.json', {'top': [{**one, 'text': 'An older text.'}]})      # not a declared pair
    assert harvest.texts(tmp_path, 'test', tmp_path) == {('t0', 'a#1'): 'One.'}
    for rows in ([one, two], [one, one], []):
        actions.write(tmp_path / 'test_cand' / 't0.json', {'top': rows})
        with pytest.raises(SystemExit, match='exactly those'):
            harvest.texts(tmp_path, 'test', tmp_path)


@pytest.mark.parametrize('there', ['FROZEN', 'VOTES', 'RESULT'])
def test_nothing_is_frozen_twice_or_after_votes(tmp_path, monkeypatch, there):
    for name in ('FROZEN', 'VOTES', 'RESULT', 'TRAINED'):
        monkeypatch.setattr(result, name, str(tmp_path / name))
    (tmp_path / there).write_text('x')
    (tmp_path / 'TRAINED').write_text('as it was')
    with pytest.raises(SystemExit, match='there already'):
        result.freeze(str(tmp_path))
    assert (tmp_path / 'TRAINED').read_text() == 'as it was'


def test_nothing_is_frozen_once_somebody_has_read(tmp_path, monkeypatch):
    for name in ('FROZEN', 'VOTES', 'RESULT'):
        monkeypatch.setattr(result, name, str(tmp_path / name))
    (tmp_path / 'test_judge').mkdir()
    (tmp_path / 'test_judge' / 'A_00.ans').write_text('t0.1 none')
    with pytest.raises(SystemExit, match='somebody has read'):
        result.freeze(str(tmp_path))


def test_a_changed_input_stops_every_step(tmp_path, monkeypatch):
    now = {'files': {'a': '1'}, 'texts': {'t s': '2'}, 'folders': {}, 'packages': {}, 'models': {}}
    monkeypatch.setattr(result, 'git', lambda *what: '')
    monkeypatch.setattr(result, 'FROZEN', str(tmp_path / 'frozen.json'))
    monkeypatch.setattr(result, 'inputs', lambda work: json.loads(json.dumps(now)))
    for step in (lambda: result.check(''), lambda: readers.packets('', 'test', 'AB', 9), lambda: readers.third('', 'test'), lambda: readers.votes('', 'test')):
        with pytest.raises(SystemExit, match='freeze first'):
            step()
    actions.write(result.FROZEN, now)
    result.check('')
    with pytest.raises(SystemExit, match='commit frozen.json'):
        readers.packets('', 'test', 'AB', 9)
    now['texts']['t s'] = '3'
    for step in (lambda: result.check(''), lambda: readers.packets('', 'test', 'AB', 9), lambda: readers.third('', 'test'), lambda: readers.votes('', 'test')):
        with pytest.raises(SystemExit, match='texts: t s'):
            step()


def test_the_third_reader_has_exactly_the_open_sentences():
    a, b = {'s': 'by', 't': 'none', 'u': 'unsure'}, {'s': 'by', 't': 'to', 'u': 'unsure'}
    assert readers.who.settled(a, b, {'t': 'to', 'u': 'none'})['t'] == {'by': 'no', 'to': 'yes'}
    for c in ({'t': 'to'}, {'t': 'to', 'u': 'none', 's': 'by'}):
        with pytest.raises(ValueError):
            readers.who.settled(a, b, c)
