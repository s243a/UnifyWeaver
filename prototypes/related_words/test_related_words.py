# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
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
    rows = json.load(open(f'{HERE}/run/controls.json'))
    assert [r[:3] for r in rows] == [[w, a, f] for w, some in controls.CONTROLS.items() for a, f in some]
    assert all(controls.says(*r[3:5]) == r[5] for r in rows)
    assert all(r[5] == 'neither' for r in rows if r[0] == 'neither') and sum(r[0] == r[5] for r in rows) == 43


def test_practice_and_gates_belong_together():
    import known
    known.check()
    made = json.load(open(f'{HERE}/run/trained.json'))
    assert set(made['arms']) == {'model', 'gate', 'related'} and [len(made['arms'][n]['weights']) for n in ('model', 'gate', 'related')] == [3, 5, 7]
    told = dict(x[6:-3].split(', ') for x in open(f'{HERE}/related_gates.pl') if x.startswith('slope('))
    assert {k: float(v) for k, v in told.items()} == made['arms']['related']['slopes']


# From here on spaCy, WordNet and the names of ../other_party are needed.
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


@pytest.mark.parametrize('text', ['Italy did not defeat Spain.', 'Italy never defeated Spain.', 'Italy planned to defeat Spain.', 'Italy would defeat Spain.', 'Italy defeated them.'])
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
