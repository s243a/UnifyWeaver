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
from result import arms, closer, used  # noqa: E402

meaning = closer.meaning


def test_the_older_frames_alone_give_what_they_gave():
    some = [['A took B.', 'a', 'right', 'k', None], ['A gave money to B.', 'b', 'right', 'm', 'amount']]
    got = closer.closest(some, {'A took B.': [4., -1.], 'A gave money to B.': [5., -4.]}, {'k': [2., -1.], 'm': [-3., 3.]})
    assert got == {'bare': {'by': [4., 'right']}, 'fuller': {'by': [3., 'right']}, 'more': {'by': [3., 'right'], 'to': [4., 'right']}}


def test_better_takes_the_closer_and_then_the_better_known():
    assert closer.better({'by': [2., 'open']}, {'by': [3., 'doubt'], 'to': [1., 'right']}) == {'by': [3., 'doubt'], 'to': [1., 'right']}
    assert closer.better({'by': [2., 'open']}, {'by': [2., 'right']}) == {'by': [2., 'right']} and closer.better({'by': [2., 'right']}, {'by': [2., 'open']}) == {'by': [2., 'right']}


def test_a_frame_with_the_searched_word_counts_and_one_of_the_wrong_kind_does_not():
    f = {'careful': 'right', 'guess': 'right', 'exact': True}
    assert closer.usable([f, {**f, 'careful': 'wrong'}]) == [f]


def test_new_actions_share_none_with_the_judged_ones():
    pairs, families = (meaning.read(f'{HERE}/{n}.json') for n in ('pairs', 'families'))
    actions = {p['relation'] for p in pairs}
    assert not actions & seek.others() and actions <= set(seek.NEW) and set(families) == actions
    assert (len(pairs), len(actions), len({(p['relation'], p['x']) for p in pairs})) == (225, 55, 225)
    assert {v[1] for v in families.values() if v[1]} <= seek.others()


def test_practice_and_gates_belong_together():
    used.check()
    made = meaning.read(f'{HERE}/run/trained.json')
    assert set(made['arms']) == {'model', 'gate', 'fuller', 'more'} and set(made['foresee']) == {'nothing', 'fuller', 'model and fuller', 'more', 'model and more'}


def test_practice_is_made_again_from_its_frames(monkeypatch):
    kept = used.read
    monkeypatch.setattr(used, 'read', lambda n: {**kept(n), 'frames': []} if n == 'run/practice_added.json' else kept(n))
    with pytest.raises(SystemExit, match='not that of the frames'):
        used.check()


def test_nothing_is_trained_on_the_filled_in_answers():
    away = used.filled_in()
    assert (len(away), min(away), max(away)) == (46, 'f069', 'f160')
    rows = meaning.read(f'{HERE}/run/practice.json')
    assert len(rows) == 15774 - 920 and not away & {r['pair'] for r in rows}
    assert result.arms.main.__globals__['KINDS'] == ('fuller', 'more')


def test_a_missing_and_a_needless_score_stop_the_tables(tmp_path, monkeypatch):
    f = {'frame': 'A gave money to B.', 'full': 'X gave money to Y.', 'named': True, 'side': 'a', 'careful': 'right', 'guess': 'right', 'rule': 'amount', 'exact': False}
    put = {n: str(tmp_path / f'{n}.json') for n in ('frames', 'pairs', 'texts', 'part', 'out', 'bare', 'own')}
    meaning.write(put['frames'], [['p', 's', [f]]])
    meaning.write(put['pairs'], [{'id': 'p', 'relation': 'fly'}])
    closer.jobs(put['frames'], put['pairs'], put['texts'])
    some = meaning.read(put['texts'])
    for scores, says in ((some[1:], '1 pairs of texts without'), ([*some, ['a', 'b']], 'and 1 scores that')):
        meaning.write(put['part'], [[*t, 1.] for t in scores])
        with pytest.raises(SystemExit, match=says):
            closer.tables(put['frames'], put['pairs'], put['out'], put['bare'], put['own'], put['part'])
    meaning.write(put['part'], [[*t, 1.] for t in some])
    closer.tables(put['frames'], put['pairs'], put['out'], put['bare'], put['own'], put['part'])
    assert meaning.read(put['out'])[0][2][0][4] == 'amount' and meaning.read(str(tmp_path / 'scored.json'))['pairs of texts'] == len(some)


def test_no_words_of_a_sentence_are_kept():
    kept = meaning.read(f'{HERE}/run/practice_added.json')
    assert all(len(k) == 16 and ' ' not in k for t in kept['own'].values() for k in t)
    assert {f[4] for *_, x in kept['frames'] for f in x} == set(result.RULES)


def test_controls_come_out_as_recorded():
    sys.path.insert(0, HERE)                                             # older folders have a file of the same name
    import controls
    out = meaning.read(f'{HERE}/run/controls.json')
    assert [tuple(r[:3]) for r in out] == controls.SENTENCES + controls.TRAPS
    assert [len(controls.right(out[:24], k)) for k in ('fuller', 'more')] == [7, 20]
    assert [len(controls.right(out[24:], k)) for k in ('fuller', 'more')] == [10, 6]


def test_the_last_test_comes_out_as_before():
    some = result.earlier_test()
    m = result.last.measures(some, result.before())
    got, _ = result.compare(m, 'earlier fuller', 'earlier model', {r['pair']: r['relation'] for r in some})
    assert (len(some), got[3], *(round(x, 3) for x in got[:3])) == (4500, 125, .002, .036, .079)


@pytest.fixture(scope='module')
def nlp():
    spacy = pytest.importorskip('spacy')
    if not all(os.environ.get(k) for k in ('NAMES', 'WNDB')) or not spacy.util.is_package('en_core_web_md'):
        pytest.skip('NAMES, WNDB and en_core_web_md are needed')
    return spacy.load('en_core_web_md')


def test_what_each_rule_reads(nlp):
    import more
    some = [('Italy has given $3 billion to Ukraine.', {('X gave money to Y.', 'amount')}), ('Italy exported $5 million in goods to Kenya.', {('X exported goods to Y.', 'amount')}),
            ('Exports to Italy from Pakistan are rice.', {('This is about exports from Y to X.', 'two_sides')}), ('Two Germans were arrested in Italy.', {('Two Germans were arrested in X.', 'moved')}),
            ('After a defeat to Spain, Italy left the tournament.', {("This is about X's defeat to Y.", 'nobodys')}), ('Italian offices are located in Spain.', set()),
            ('Italian soldiers were not deployed to Somalia.', set()), ('Italian soldiers were attacked by Germans in Somalia.', set())]
    found = more.added([(nlp(s), 'ital(y|ian)', 'countries', 'zzz') for s, _ in some])
    for (s, want), got in zip(some, found, strict=True):
        assert {(f['full'], f['rule']) for f in got} == want, s


def test_the_older_frames_stay_as_they_are(nlp):
    import more
    some = [(nlp(s), 'ital(y|ian)', 'countries', r'export\w*') for s in ('Italy exported cars to Spain.', 'Italy won against Spain after a defeat to France.')]
    found = more.find(some)
    for old, got in zip(more.fuller.find(some), found, strict=True):
        assert [{k: v for k, v in f.items() if k != 'rule'} for f in got[:len(old)]] == old and all((f['rule'] == 'searched word') == f['exact'] for f in got[:len(old)])
    assert any(f['rule'] == 'searched word' for f in found[0])


def small(monkeypatch, **files):
    """result.py with files of our own in place of the frozen ones."""
    base = {'pairs.json': [{'id': 'p', 'relation': 'seize'}], 'run/model.json': {'p s': {'by': 1., 'to': 0.}}, 'run/frames.json': [['p', 's', [['A took B.', 'a', 'right', 'k' * 16, 'moved']]]],
            'run/readings.json': [{'pair': 'p', 'sentence': 's', 'relation': 'seize', 'by': [], 'to': []}], 'run/bare.json': {'seize': {'A took B.': [4., -1.]}},
            'run/own.json': {'seize': {'k' * 16: [2., -1.]}}, 'run/old_frames.json': [['p', 's', []]], 'run/old_bare.json': {}, 'run/old_own.json': {}}
    monkeypatch.setattr(result, 'load', lambda n: {**base, **files}[n])
    return result


def test_rows_join_everything(monkeypatch):
    row, = small(monkeypatch).rows({'texts': {'p s': [.5, 'x']}})
    assert row['fuller'] == {} and row['more'] == {'by': [3., 'right']} == row['rules']['moved'] and row['rules']['amount'] == {} and row['cosine'] == .5


@pytest.mark.parametrize('files, says', [
    ({'run/own.json': {'seize': {}}}, 'closeness is not'), ({'run/bare.json': {'seize': {'A took B.': [4.]}}}, 'no pair of numbers'), ({'run/model.json': {}}, 'not those of the frozen'),
    ({'run/frames.json': [['p', 's', [['A took B.', 'a', 'right', 'k' * 16, 'guess']]]]}, 'frame that is none'),
    ({'run/frames.json': [['p', 's', [['A took B.', 'a', 'right', 'k' * 16, None]]]]}, 'not the frames that'), ({'run/old_frames.json': []}, 'older frames are not'),
    ({'run/model.json': {'p s': {'by': 1.}}}, 'no finite score')])
def test_rows_stop_at_what_does_not_fit(monkeypatch, files, says):
    small(monkeypatch, **files)
    with pytest.raises(SystemExit, match=says):
        result.rows({'texts': {'p s': [.5, 'x']}})


def test_the_older_arm_has_to_score_as_its_own_scripts_do(monkeypatch):
    f = ['A took B.', 'a', 'right', 'k' * 16]
    files = {'run/frames.json': [['p', 's', [[*f, None]]]], 'run/old_frames.json': [['p', 's', [f]]], 'run/old_own.json': {'seize': {'k' * 16: [2., -1.]}}}
    row, = small(monkeypatch, **files, **{'run/old_bare.json': {'seize': {'A took B.': [4.001, -1.]}}}).rows({'texts': {'p s': [.5, 'x']}})
    assert row['fuller'] == {'by': [3., 'right']}
    small(monkeypatch, **files, **{'run/old_bare.json': {'seize': {'A took B.': [4.1, -1.]}}})
    with pytest.raises(SystemExit, match='not the closeness of'):
        result.rows({'texts': {'p s': [.5, 'x']}})


def test_conflicts_are_counted():
    row = {'by': [['clause'] * 6], 'to': [], 'fuller': {}, 'more': {'to': [2., 'right']}, 'label': {'by': 'yes', 'to': 'no'}}
    lines = result.conflicts([row])
    assert '1 directions' in lines[0] and 'by the searched word: 1; right is only the added 0, only the other 1' in lines[1] and 'by a fuller frame: 0' in lines[2]


def test_first_needs_enough_right_ones():
    some = [{'pair': f'p{i}', 'sentence': 's', 'relation': f'a{i}', 'by': [], 'to': [], 'fuller': {}, 'more': {'by': [6., 'right']}, 'label': {'by': 'yes', 'to': 'no'}} for i in range(40)]
    foresee, action = result.load('run/trained.json')['foresee'], {f'p{i}': f'a{i}' for i in range(40)}
    line, says = result.foreseen(result.last.asked(some), foresee, action)
    assert says == 'the added frames help' and '40 right of 80' in line
    assert result.foreseen(result.last.asked(some[:20]), foresee, action)[1] == 'inconclusive: too few'


def test_the_whole_report_on_the_last_test():
    """Spent sentences in place of new ones, only to see that every line can be made."""
    rows = {(r['pair'], r['sentence']): r for r in meaning.read(f'{HERE}/run/practice.json')}
    some = [{'more': r['fuller'], **r, **rows.get((r['pair'], r['sentence']), {}), 'rules': {n: {} for n in result.RULES}} for r in result.earlier_test()]
    kept = meaning.read(f'{HERE}/../fuller_frames/run/votes.json')
    votes = [{tuple(k.split(' ')): a for k, a in kept[n].items()} for n in 'ABC']
    pairs, families = meaning.read(f'{HERE}/../fuller_frames/pairs.json'), meaning.read(f'{HERE}/../fuller_frames/families.json')
    ask = (some, votes, meaning.read(f'{HERE}/run/trained.json'), {p['id']: p['relation'] for p in pairs}, {p['id']: p['x'] for p in pairs}, families)
    with pytest.raises(SystemExit, match='share a pair'):
        result.report(*ask)
    result.repeat_lines, was = (lambda m, action: []), result.repeat_lines
    try:
        text = result.report(*ask)
    finally:
        result.repeat_lines = was
    assert all(x in text for x in ('FIRST: ', 'SECOND: ', 'THIRD: ')) and json.dumps(text)
    assert arms.KINDS == ('fuller', 'more')
