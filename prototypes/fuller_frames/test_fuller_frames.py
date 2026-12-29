# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
import json
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
pytest.importorskip('torch')
pytest.importorskip('numpy')
import seek  # noqa: E402  (first of all: it puts older folders in front, and some have files of the same name)

sys.path.insert(0, HERE)
import result  # noqa: E402
from result import meaning, spent, system  # noqa: E402


def frame(full, named=False, side='a', careful='right', exact=False, bare='A took B.'):
    return {'frame': bare, 'full': full, 'named': named, 'side': side, 'careful': careful, 'guess': careful, 'word': 'x', 'grip': 'name', 'exact': exact}


def test_what_is_asked():
    act = {'seize': ('', 'countries', 'seized', '', None)}
    x, y = meaning.closeness.STAND_INS['countries'][0]
    assert meaning.asked(act, 'seize', frame('X took part.'))[:2] == [
        (f'{x} took part.', f'{x} seized at least one of the countries.'), (f'{x} took part.', f'At least one of the countries seized {x}.')]
    assert meaning.asked(act, 'seize', frame('X took Y.', True))[1] == (f'{x} took {y}.', f'{y} seized {x}.')


def test_the_mean_of_both_scores_and_the_way_round():
    one, bare = frame('X took part.'), {'A took B.': [5., -4.]}
    own = {meaning.key(one): [-3., -5.]}
    assert meaning.closest([['A took B.', 'a', 'right', meaning.key(one)]], bare, own) == {'bare': {'by': [5., 'right']}, 'fuller': {'by': [1., 'right']}}
    # the searched name is the one it was done to: the bare score turns round, the own words already say which one is X
    assert meaning.closest([['A took B.', 'b', 'right', meaning.key(one)]], bare, {meaning.key(one): [-5., 2.]}) == {'bare': {'to': [5., 'right']}, 'fuller': {'to': [3.5, 'right']}}
    own[meaning.key(one)] = [-6., -5.]
    assert meaning.closest([['A took B.', 'a', 'right', meaning.key(one)]], bare, own)['fuller'] == {}


def test_the_closest_frame_counts_and_a_better_level_breaks_a_tie():
    some = [['A took B.', 'a', 'doubt', 'k'], ['A took B.', 'a', 'likely', 'k'], ['A met B.', 'a', 'right', 'm']]
    got = meaning.closest(some, {'A took B.': [4., -1.], 'A met B.': [1., -1.]}, {'k': [2., -1.], 'm': [3., -3.]})
    assert got == {'bare': {'by': [4., 'likely']}, 'fuller': {'by': [3., 'likely']}}


def test_a_frame_without_own_words_keeps_the_bare_score():
    assert meaning.closest([['A took B.', 'a', 'right', None]], {'A took B.': [4., -1.]}, {}) == {'bare': {'by': [4., 'right']}, 'fuller': {'by': [4., 'right']}}
    assert meaning.asked({}, 'seize', frame(None)) == [] and meaning.key(frame(None)) is None


def test_no_bare_frame_is_lost():
    pytest.importorskip('spacy')
    import fuller
    old = {k: v for k, v in frame('X took part.').items() if k not in ('full', 'named')}
    more = {**old, 'frame': 'A signed B.', 'side': 'b'}
    got = fuller.mended([frame('X took part.')], [old, more])
    assert [f['full'] for f in got] == ['X took part.', None] and got[1]['frame'] == 'A signed B.'
    with pytest.raises(ValueError, match='does not find'):
        fuller.mended([frame('X took part.')], [more])


def test_only_the_directions_the_searched_word_leaves_open():
    row = {'pair': 'p', 'sentence': 's', 'by': [['clause'] * 6], 'to': [], 'label': {'by': 'yes', 'to': 'no'}}
    assert system.unread([row]) == [(row, 'to', False)]
    assert system.unread([{**row, 'label': {'by': 'yes', 'to': 'unsure'}}]) == []


def test_loss_is_that_of_the_logistic():
    import math
    made = {'kind': 'bare', 'slopes': dict.fromkeys(system.related.LEVELS, .5), 'model': False, 'weights': [-1., 2.]}
    row = {'bare': {'by': [3., 'open']}, 'by': [], 'to': []}
    assert system.odds(made, row, 'by') == pytest.approx(2.) and system.odds(made, row, 'to') == pytest.approx(-1.)
    assert system.loss(made, row, 'by', True) == pytest.approx(math.log(1 + math.exp(-2.))) and system.loss(made, row, 'by', False) == pytest.approx(math.log(1 + math.exp(2.)))


def test_new_actions_share_none_with_the_judged_ones():
    pairs, families = (meaning.read(f'{HERE}/{n}.json') for n in ('pairs', 'families'))
    actions = {p['relation'] for p in pairs}
    assert not actions & seek.others() and actions <= set(seek.NEW) and set(families) == actions
    assert (len(pairs), len(actions), len({(p['relation'], p['x']) for p in pairs})) == (225, 53, 225)
    assert {v[1] for v in families.values() if v[1]} <= seek.others()


def test_practice_and_gates_belong_together():
    spent.check()
    made = meaning.read(f'{HERE}/run/trained.json')
    assert set(made['arms']) == {'model', 'gate', 'bare', 'fuller'} and set(made['foresee']) == {'nothing', 'bare', 'model and bare', 'fuller', 'model and fuller'}


def test_practice_is_made_again_from_its_frames(monkeypatch):
    kept = spent.read
    monkeypatch.setattr(spent, 'read', lambda n: [[p, s, []] for p, s, _ in kept(n)] if n == 'run/practice_frames.json' else kept(n))
    with pytest.raises(SystemExit, match='with their frames'):
        spent.check()


def test_no_words_of_a_sentence_are_kept():
    kept = json.dumps(meaning.read(f'{HERE}/run/practice_own.json'))
    assert 'X ' not in kept and all(len(k) == 16 for t in json.loads(kept).values() for k in t)


def test_controls_come_out_as_recorded():
    sys.path.insert(0, HERE)
    import controls
    out = meaning.read(f'{HERE}/run/controls.json')
    assert [tuple(r[:3]) for r in out] == controls.SENTENCES
    assert [sum(sorted(r[4][k]) == sorted(r[2]) for r in out) for k in ('bare', 'fuller')] == [18, 17]


@pytest.fixture(scope='module')
def nlp():
    spacy = pytest.importorskip('spacy')
    if not all(os.environ.get(k) for k in ('NAMES', 'WNDB')) or not spacy.util.is_package('en_core_web_md'):
        pytest.skip('NAMES, WNDB and en_core_web_md are needed')
    return spacy.load('en_core_web_md')


def test_fuller_frames(nlp):
    import fuller
    some = [('Italy took part in the Six Nations.', {'X took part.', 'X took part in the Six Nations.'}), ('Italy defeated Spain.', {'X defeated Y.'}),
            ('Italian troops marched into Albania.', None)]
    found = fuller.find([(nlp(s), 'ital(y|ian)', 'countries', 'zzz') for s, _ in some])
    for (s, want), got in zip(some, found, strict=True):
        assert got, s
        assert want is None or {f['full'] for f in got} == want, s
        assert not any('Ital' in f['full'] for f in got), s
    assert any("X's troops" in f['full'] for f in found[2])


def small(monkeypatch, **files):
    """result.py with files of our own in place of the frozen ones."""
    base = {'pairs.json': [{'id': 'p', 'relation': 'seize'}], 'run/model.json': {'p s': {'by': 1., 'to': 0.}}, 'run/frames.json': [['p', 's', [['A took B.', 'a', 'right', 'k' * 16]]]],
            'run/readings.json': [{'pair': 'p', 'sentence': 's', 'relation': 'seize', 'by': [], 'to': []}], 'run/bare.json': {'seize': {'A took B.': [4., -1.]}},
            'run/own.json': {'seize': {'k' * 16: [2., -1.]}},
            'run/old_frames.json': [['p', 's', [{'frame': 'A took B.', 'side': 'a', 'careful': 'right', 'guess': 'right', 'word': 'x', 'grip': 'name', 'exact': False}]]]}
    monkeypatch.setattr(result, 'load', lambda n: {**base, **files}[n])
    return result


def test_rows_join_everything(monkeypatch):
    row, = small(monkeypatch).rows({'texts': {'p s': [.5, 'x']}})
    assert row['fuller'] == {'by': [3., 'right']} and row['bare'] == {'by': [4., 'right']} and row['cosine'] == .5


@pytest.mark.parametrize('files, says', [
    ({'run/own.json': {'seize': {}}}, 'closeness is not'), ({'run/bare.json': {'seize': {'A took B.': [4.]}}}, 'no pair of numbers'), ({'run/model.json': {}}, 'not those of the frozen'),
    ({'run/frames.json': [['p', 's', [['A took B.', 'c', 'right', 'k' * 16]]]]}, 'frame that is none'), ({'run/model.json': {'p s': {'by': 1.}}}, 'no finite score'),
    ({'run/old_frames.json': [['p', 's', []]]}, 'not the frames that'), ({'run/old_frames.json': []}, 'older frames are not')])
def test_rows_stop_at_what_does_not_fit(monkeypatch, files, says):
    small(monkeypatch, **files)
    with pytest.raises(SystemExit, match=says):
        result.rows({'texts': {'p s': [.5, 'x']}})


def test_the_earlier_test_comes_out_as_before():
    gains, action = result.earlier_test()
    low, high = result.interval(gains, action)
    assert (len(gains), round(sum(gains.values()) / len(gains), 3), round(low, 3), round(high, 3)) == (81, .026, -.005, .053)


def test_the_earlier_test_cut_to_twenty():
    gains, _ = result.earlier_test(20)
    assert 0 < len(gains) <= 81


def test_every_direction_of_the_earlier_test_is_read_as_there():
    was = result.last.rows(result.last.load('frozen.json'))
    now = {(r['pair'], r['sentence']): r['bare'] for r in meaning.read(f'{HERE}/run/practice.json')}
    assert len(was) == 4500 and all({w: v[:2] for w, v in r['related'].items()} == now[r['pair'], r['sentence']] for r in was)


def test_first_needs_enough_right_ones():
    some = [{'pair': f'p{i}', 'sentence': 's', 'relation': f'a{i}', 'by': [], 'to': [], 'bare': {}, 'fuller': {'by': [6., 'right']}, 'label': {'by': 'yes', 'to': 'no'}} for i in range(40)]
    foresee = result.load('run/trained.json')['foresee']
    say = result.foreseen(result.asked(some), foresee, {f'p{i}': f'a{i}' for i in range(40)}, 'fuller', 'bare')
    assert say[1] == 'fuller frames help' and '40 right of 80' in say[0]
    assert result.foreseen(result.asked(some[:20]), foresee, {f'p{i}': f'a{i}' for i in range(40)}, 'fuller', 'bare')[1] == 'inconclusive: too few'


def test_the_two_filled_in_answer_files():
    import sensitivity
    votes, away = result.load('run/votes.json')['B'], sensitivity.affected()
    assert {n: (ps[0], ps[-1], len(ps)) for n, ps in away.items()} == {'B_69': ('f069', 'f091', 23), 'B_138': ('f138', 'f160', 23)}
    assert [sum(v == 'none' for k, v in votes.items() if k.split(' ')[0] in ps) for ps in away.values()] == [407, 436]
