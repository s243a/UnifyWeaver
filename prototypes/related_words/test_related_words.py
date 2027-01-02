# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
import importlib.util
import json
import os
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
pytest.importorskip('torch')
import closeness  # noqa: E402
import related  # noqa: E402

TABLE = {'A lost to B.': [-6., 5.], 'A defeated B.': [5.5, -6.], 'A met B.': [-3., -3.], 'A outplayed B.': [2., -4.]}


def frame(text, side='a', careful='right', guess='right', exact=False):
    return {'frame': text, 'side': side, 'careful': careful, 'guess': guess, 'word': 'x', 'grip': 'name', 'exact': exact}


def row(frames, by=(), to=()):
    return {'by': list(by), 'to': list(to), 'related': related.closest(frames, TABLE), 'cosine': .5, 'model': {'by': 0., 'to': 0.}}


def test_the_other_way_round():
    assert related.closest([frame('A lost to B.')], TABLE) == {'to': [5., 'right', 'A lost to B.']}
    assert related.closest([frame('A lost to B.', side='b')], TABLE) == {'by': [5., 'right', 'A lost to B.']}
    assert related.closest([frame('A defeated B.')], TABLE) == {'by': [5.5, 'right', 'A defeated B.']}


def test_what_gives_nothing():
    for f in (frame('A met B.'), frame('A defeated B.', careful='wrong'), frame('A defeated B.', careful='unresolved'), frame('A defeated B.', careful='same'), frame('A defeated B.', exact=True)):
        assert related.closest([f], TABLE) == {}
    assert related.evidence(dict.fromkeys(related.LEVELS, 1.), row([]), 'by') == 0


def test_the_searched_word_comes_first():
    r = row([frame('A defeated B.')], by=[['clause', 'clause', 'right', 'right', 'x', None]])
    assert related.new_reading(r, 'by') is None and related.evidence(dict.fromkeys(related.LEVELS, 1.), r, 'by') == 0


def test_closeness_is_capped_and_the_best_frame_counts():
    slopes = {'right': .5, 'likely': .4, 'open': .3, 'doubt': .2}
    assert related.evidence(slopes, row([frame('A defeated B.'), frame('A outplayed B.')]), 'by') == pytest.approx(2.75)
    r = row([])
    r['related'] = {'by': [9., 'open', 'x']}
    assert related.evidence(slopes, r, 'by') == pytest.approx(1.8)


def test_prolog_has_the_same_gates(tmp_path):
    import itertools
    import random
    rng, rows, facts = random.Random(1), [], []
    slopes = json.load(open(f'{HERE}/run/trained.json'))['arms']['related']['slopes']
    for s, _ in enumerate(range(60)):
        some = [frame(rng.choice(list(TABLE)), rng.choice('ab'), rng.choice(['right', 'unknown', 'wrong']), rng.choice(['right', 'unknown', 'wrong'])) for _ in range(rng.randrange(4))]
        read = [w for w in related.WAYS if rng.random() < .2]
        rows.append((row(some, *([['clause'] * 6] if w in read else [] for w in related.WAYS)), s))
        facts += [f"frame({s}, '{f['frame']}', {f['side']}, {related.level(f)})." for f in some if related.level(f)] + [f'reading({s}, {w}).' for w in read]
    facts += [f"means('{k}', {a}, {b})." for k, (a, b) in TABLE.items()]
    (tmp_path / 'f.pl').write_text(':- discontiguous frame/4, reading/2.\n' + '\n'.join(facts))
    goal = "forall((between(0, 59, S), member(W, [by, to])), (related:evidence(S, W, E), format('~w ~w ~w~n', [S, W, E])))"
    done = subprocess.run(['swipl', '-q', '-g', goal, '-t', 'halt', f'{HERE}/related.pl', f'{HERE}/related_gates.pl', str(tmp_path / 'f.pl')], capture_output=True, text=True, timeout=30)
    assert not done.stderr
    told = {(int(s), w): float(e) for s, w, e in map(str.split, done.stdout.splitlines())}
    assert len(told) == 120 and any(v > 0 for v in told.values())
    for (r, s), w in itertools.product(rows, related.WAYS):
        assert told[s, w] == pytest.approx(related.evidence(slopes, r, w)), (s, w)


def test_stand_ins():
    assert closeness.fill("A was B's subsidiary.", 'Oslo', 'Rome') == "Oslo was Rome's subsidiary."
    assert closeness.asked({'beat': ('', 'countries', 'beat', '', None)}, 'beat', 'A lost to B.')[:2] == [
        ('Norway lost to Kenya.', 'Norway beat Kenya.'), ('Norway lost to Kenya.', 'Kenya beat Norway.')]


def test_controls_come_out_as_recorded():
    import controls
    out = json.load(open(f'{HERE}/run/controls.json'))
    assert [r[:3] for r in out['frames']] == [[w, a, f] for w, some in controls.CONTROLS.items() for a, f in some]
    assert [r[:3] for r in out['sentences']] == [list(r) for r in controls.SENTENCES]
    assert sum(controls.says(*r[3:]) == r[0] for r in out['frames']) == 43 and sum(controls.lifts(*r[3:]) == r[0] for r in out['frames']) == 40
    assert all(controls.lifts(*r[3:]) == 'neither' for r in out['frames'] if r[0] == 'neither')
    assert [r[0] for r in out['sentences'] if sorted(r[3]) != sorted(r[2])] == [
        'Italy was a colony of Spain.', 'Reports claimed that Italy had bombarded Spain.', 'A chef from Italy defeated a cook from Spain.']


def test_practice_and_gates_belong_together():
    import known
    known.check()
    made = json.load(open(f'{HERE}/run/trained.json'))
    assert set(made['arms']) == {'model', 'gate', 'related'} and [len(made['arms'][n]['weights']) for n in ('model', 'gate', 'related')] == [3, 5, 7]
    told = dict(x[6:-3].split(', ') for x in open(f'{HERE}/related_gates.pl') if x.startswith('slope('))
    assert {k: float(v) for k, v in told.items()} == made['arms']['related']['slopes']


def test_a_doubled_job_is_refused(tmp_path):
    for n in 'ab':
        (tmp_path / n).write_text(json.dumps([['beat', 'A lost to B.', -1., 2.]]))
    with pytest.raises(SystemExit, match='twice'):
        closeness.join(str(tmp_path / 'out'), str(tmp_path / 'a'), str(tmp_path / 'b'))


def test_practice_is_made_again_from_its_frames(monkeypatch):
    import known
    kept = known.read
    monkeypatch.setattr(known, 'read', lambda n: [[p, s, []] for p, s, _ in kept(n)] if n == 'run/practice_frames.json' else kept(n))
    with pytest.raises(SystemExit, match='with their frames'):
        known.check()


@pytest.fixture(scope='module')
def nlp():
    spacy = pytest.importorskip('spacy')
    if not all(os.environ.get(k) for k in ('NAMES', 'WNDB')) or not spacy.util.is_package('en_core_web_md'):
        pytest.skip('NAMES, WNDB and en_core_web_md are needed')
    return spacy.load('en_core_web_md')


def found(nlp, text, name='italy', forms=r'beat\w*', kind='countries'):
    import frames
    return {(f['frame'], f['side'], f['word']) for f in frames.find([(nlp(text), name, kind, forms)])[0]}


@pytest.mark.parametrize('text, want', [
    ('Italy defeated Spain in the final.', ('A defeated B.', 'a', 'Spain')),
    ('Italy was defeated by Spain in the final.', ('A defeated B.', 'b', 'Spain')),
    ('Italy, which had won its group, lost to Spain in the final.', ('A lost to B.', 'a', 'Spain')),
    ('Italy imposed heavy sanctions on Spain.', ('A imposed sanctions on B.', 'a', 'Spain')),
    ('Italy gave Spain a loan.', ('A gave B a loan.', 'a', 'Spain')),
    ("Italy's victory over Spain was a surprise.", ("This is about A's victory over B.", 'a', 'Spain')),
    ('Italy was a colony of Spain.', ('A was a colony of B.', 'a', 'Spain'))])
def test_bare_frames(nlp, text, want):
    assert want in found(nlp, text)


@pytest.mark.parametrize('text', ['Italy did not defeat Spain.', 'Italy never defeated Spain.', 'Italy planned to defeat Spain.', 'Italy would defeat Spain.', 'Italy defeated them.',
                                  'Italy failed to defeat Spain.', 'Italy denied defeating Spain.', 'If Italy defeats Spain, it advances.', 'Neither Italy nor Greece defeated Spain.',
                                  'Italy called on Greece to defeat Spain.', 'Greece prevented Italy from defeating Spain.'])
def test_no_frame(nlp, text):
    assert not [f for f in found(nlp, text) if f[0] == 'A defeated B.']


def test_past_forms(nlp):
    import frames
    assert [frames.past(v) for v in ('lose', 'win', 'beat', 'supply', 'ban', 'give', 'buy', 'take', 'fall', 'back', 'raise', 'see', 'send')] == \
        ['lost', 'won', 'beat', 'supplied', 'banned', 'gave', 'bought', 'took', 'fell', 'backed', 'raised', 'saw', 'sent']


def test_new_searches_are_new():
    pytest.importorskip('spacy')
    if not all(os.environ.get(k) for k in ('NAMES', 'WNDB')):
        pytest.skip('NAMES and WNDB are needed')
    code = ("import json, seek; p = json.load(open('pairs.json')); assert len(p) == 150 and len({(x['relation'], x['x']) for x in p}) == 150; "
            "assert not {x['relation'] for x in p} & seek.others(); assert {x['relation'] for x in p} <= set(seek.NEW)")
    subprocess.run([sys.executable, '-c', code], cwd=HERE, check=True, timeout=60)


# From here on every pinned folder but the models is needed.
@pytest.fixture(scope='module')
def result():
    pytest.importorskip('spacy')
    if not all(os.environ.get(k) for k in ('NAMES', 'WNDB')):
        pytest.skip('NAMES and WNDB are needed')
    spec = importlib.util.spec_from_file_location('related_result', f'{HERE}/result.py')      # its neighbours have a result.py too
    made = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(made)
    return made


def test_closeness_has_to_fit_the_frames(result):
    frames, action = {'p s': [frame('A lost to B.'), frame('A met B.', careful='wrong')]}, {'p': 'beat'}
    result.whole({'beat': {'A lost to B.': [1., 2.]}}, frames, action)
    for table in ({}, {'beat': {'A lost to B.': [1., 2.], 'A met B.': [1., 2.]}}, {'beat': {'A lost to B.': [1.]}}, {'beat': {'A lost to B.': [1., float('nan')]}},
                  {'buy': {'A lost to B.': [1., 2.]}}):
        with pytest.raises(SystemExit):
            result.whole(table, frames, action)


def test_what_is_a_frame(result):
    good = frame("This is about A's victory over B.")
    assert result.good_frame(good)
    for change in ({'side': 'c'}, {'frame': 'A lost to them.'}, {'careful': 'maybe'}, {'guess': None}, {'exact': 1}, {'grip': 'hand'}, {'word': 3}, {'more': 1}):
        assert not result.good_frame({**good, **change})


def invented(n=60, label=None):
    import random
    rng, some, votes = random.Random(3), [], {}
    for i in range(n):
        c = rng.uniform(.1, 8)
        yes = label if label is not None else rng.random() < c / 8
        r = {'pair': f'p{i % 20}', 'relation': f'a{i % 20}', 'sentence': f's{i}', 'cosine': .5, 'model': {'by': rng.uniform(-3, 3), 'to': -3.}, 'by': [], 'to': [],
             'related': {'by': [c, 'right', 'A lost to B.']}}
        some.append(r)
        votes[r['pair'], r['sentence']] = 'by' if yes else 'none'
    return some, [votes, dict(votes), {}]


def told(result, some, votes):
    action = {r['pair']: r['relation'] for r in some}
    with open(f'{HERE}/run/trained.json') as f:
        return result.report(some, votes, json.load(f), action, action, {a: [a, None] for a in action.values()})


def test_the_report(result, monkeypatch):
    monkeypatch.setattr(result.older, 'DRAWS', 200)
    text = told(result, *invented())
    for want in ('PRIMARY: related over gate', 'THIRD: related over model', 'SECOND: model and related over model', 'newly right', 'above 4:', 'drawn by family', 'families with no earlier relative (20 pairs',
                 'reader A alone', 'unsure counted as right'):
        assert want in text
    assert 'nan' not in text


def test_the_report_without_a_reading_or_a_right_one(result, monkeypatch):
    monkeypatch.setattr(result.older, 'DRAWS', 200)
    text = told(result, *invented(label=False))
    assert 'PRIMARY: inconclusive' in text and '0 newly right' in text
    some, votes = invented()
    assert 'SECOND: inconclusive: no reading' in told(result, [{**r, 'related': {}} for r in some], votes)
    for v in votes:
        v['p0', 's0'] = 'unsure'
    text = told(result, some, votes)
    assert ' 1 unsure and left out' in text and 'of 59' in text and 'of 60' in text


def test_new_families(result):
    families = result.load('families.json')
    new = result.new_families(families)
    assert families['devastate'][1] is None and families['instruct'][1] is None and not {'devastate', 'instruct'} & new
    assert len(new) == 11 and {'trust', 'fear', 'reform', 'restructure'} <= new


def test_the_test_has_to_be_new(result, monkeypatch):
    with open(f'{HERE}/pairs.json') as f:
        pairs = json.load(f)
    texts = {f"{p['id']} new{i}-{p['id']}#0": 0 for p in pairs for i in range(30)}
    assert result.independent(texts).startswith('46 actions, 4500 sentences')
    with pytest.raises(SystemExit, match='another id'):
        result.independent(texts, ['p s'])
    old, key = result.load('run/practice.json')[0]['sentence'], next(iter(texts))
    fewer = {k: 0 for k in texts if k != key}
    with pytest.raises(SystemExit, match='a sentence was judged'):
        result.independent({**fewer, f"{key.split(' ')[0]} {old}": 0})
    with pytest.raises(SystemExit, match='30 sentences'):
        result.independent(fewer)
    load = result.load
    monkeypatch.setattr(result, 'load', lambda n: [{**p, 'relation': 'beat'} if p['id'] == 'r000' else p for p in load(n)] if n == 'pairs.json' else load(n))
    with pytest.raises(SystemExit, match='an action was judged'):
        result.independent(texts)
