# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""Run with pytest. The Prolog test needs swipl, and those of result.py need torch only."""
import json
import math
import os
import random
import shutil
import subprocess
import sys

import pytest

pytest.importorskip('torch')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import result  # noqa: E402  (before anything that puts another result.py in the way)
import gate  # noqa: E402
import searches  # noqa: E402

prolog = pytest.mark.skipif(not shutil.which('swipl'), reason='needs swipl')
R, U, W = ('right', 'right'), ('unknown', 'unknown'), ('wrong', 'wrong')


def row(n, by=(), to=(), label=('no', 'no'), model=(0., 0.), action='a', pair='g000'):
    return {'pair': pair, 'relation': action, 'sentence': f's{n}', 'cosine': .5, 'model': dict(zip(gate.WAYS, model)), 'by': [list(x) for x in by], 'to': [list(x) for x in to],
            'old': [0, 0], 'label': dict(zip(gate.WAYS, label))}


def reading(a, b, kind):
    return [a, b, *kind, 'w', None]


def test_the_level_of_the_other_party():
    pairs = {('right', 'wrong'): 'right', ('unknown', 'right'): 'likely', U: 'open', ('unknown', 'wrong'): 'doubt', ('unknown', 'same'): 'doubt', W: 'wrong',
             ('same', 'same'): 'wrong', ('unresolved', 'unresolved'): 'wrong'}
    assert {k: gate.level(reading('clause', 'clause', k)) for k in pairs} == pairs


def test_only_rules_of_the_best_level_speak_and_no_reading_is_no_evidence():
    r = row(1, [reading('clause', 'name_inside', W), reading('noun_action', 'carried_out', R)], [reading('clause', 'clause', U)])
    assert gate.signs(r, 'by') == {'right': 1, 'noun_action': 1, 'carried_out': 1, 'many': math.log(2), 'other': 1}
    assert gate.signs(row(2), 'by') == {} and gate.evidence(json.load(open(f'{HERE}/run/trained.json'))['arms']['gate']['gates'], row(2), 'by') == 0


@prolog
def test_prolog_gives_the_same_evidence(tmp_path):
    rng, gates = random.Random(3), json.load(open(f'{HERE}/run/trained.json'))['arms']['gate']['gates']
    kinds = [R, U, W, ('unknown', 'right'), ('unknown', 'wrong'), ('same', 'same')]
    rows = [row(i, *([reading(rng.choice(gate.RULES), rng.choice(gate.RULES), rng.choice(kinds)) for _ in range(rng.randint(0, 4))] for _ in 'bt')) for i in range(200)]
    facts = [f'reading({i}, {w}, {x[0]}, {x[1]}, {gate.level(x)}).' for i, r in enumerate(rows) for w in gate.WAYS for x in r[w]]
    (tmp_path / 'f.pl').write_text('\n'.join(facts) + '\n')
    goal = 'forall((between(0, 199, S), member(W, [by, to])), (evidence:evidence(S, W, E), X is float(E), print(X), nl))'
    out = subprocess.run(['swipl', '-q', '-g', goal, '-t', 'halt', f'{HERE}/evidence.pl', f'{HERE}/gates.pl', str(tmp_path / 'f.pl')], capture_output=True, text=True,
                         stdin=subprocess.DEVNULL, timeout=60)
    assert not out.stderr and [float(x) for x in out.stdout.split()] == pytest.approx([gate.evidence(gates, r, w) for r in rows for w in gate.WAYS], abs=1e-9)


def practice():
    """clause is judged often and right half the time; received is judged rarely and always right."""
    rng, out = random.Random(1), []
    for i in range(400):
        y, some = i % 2 == 0, i % 40 == 0
        out.append(row(i, [reading(*('received', 'received') if some else ('clause', 'clause'), U)] if i % 4 < 3 else [], [], ('yes' if y else 'no', 'no'), (rng.gauss(y, 1), 0.),
                       f'a{i % 10}', f'g{i // 20:03}'))
    return out


def test_sure_gates_stay_at_their_start_and_the_others_move():
    g = gate.learn(practice())
    assert g['clause']['fixed'] and g['open']['fixed'] and g['clause']['change'] == g['open']['change'] == 0
    assert not g['received']['fixed'] and g['received']['change'] != 0 and g['received']['start'] > g['clause']['start']
    assert abs(gate.learn(practice(), pull=1e9)['received']['change']) < 1e-3


def test_unsure_labels_say_nothing():
    rows = practice()
    assert gate.learn(rows + [row(999, [reading('received', 'received', W)], [], ('unsure', 'unsure'))]) == gate.learn(rows)


def test_the_model_alone_has_no_evidence_and_the_same_training():
    arms = gate.train(practice())
    assert arms['model'][0] is None and len(arms['model'][1]) == 3 and len(arms['gate'][1]) == 5 and all(g['change'] == 0 for g in arms['starts'][0].values())
    a, b = row(1, [reading('clause', 'clause', R)]), row(1)
    assert gate.score(arms['model'], a, 'by') == gate.score(arms['model'], b, 'by') != gate.score(arms['gate'], a, 'by')


def test_trained_is_what_the_practice_sentences_give():
    made = gate.trained(json.load(open(f'{HERE}/run/practice.json')))
    assert json.loads(json.dumps(made)) == json.load(open(f'{HERE}/run/trained.json'))


@pytest.mark.parametrize('got, says', [((.01, .03, .05, 90, 40), 'gain'), ((.001, .015, .03, 90, 40), 'inconclusive'), ((-.02, .02, .06, 90, 40), 'inconclusive'),
                                       ((-.05, -.02, .01, 90, 40), 'no useful gain'), ((.01, .03, .05, 39, 40), 'inconclusive: too few searches or actions'),
                                       ((.01, .03, .05, 90, 14), 'inconclusive: too few searches or actions'), (None, 'inconclusive: too few searches or actions')])
def test_verdict(got, says):
    assert result.verdict(got) == says


def report(label):
    trained = json.load(open(f'{HERE}/run/trained.json'))
    rng, some, votes = random.Random(2), [], ({}, {}, {})
    for p in range(50):
        for i in range(6):
            r = row(f'{p}-{i}', [reading('clause', 'clause', rng.choice([R, U, W]))] if i < 3 else [], [], ('no', 'no'), (rng.gauss(0, 1), rng.gauss(0, 1)), f'a{p % 20}', f'g{p:03}')
            del r['label']
            some.append(r)
            v = label(i)
            votes[0][r['pair'], r['sentence']] = votes[1][r['pair'], r['sentence']] = v
            if v == 'unsure':
                votes[2][r['pair'], r['sentence']] = v
    return result.report(some, votes, trained, {r['pair']: r['relation'] for r in some}, {r['pair']: 'x' + r['pair'][-1] for r in some})


@pytest.mark.parametrize('label', [lambda i: 'by' if i == 0 else 'none', lambda i: 'none', lambda i: 'both', lambda i: 'unsure', lambda i: 'to' if i % 2 else 'by'])
def test_the_report_comes_out_whatever_the_labels(label):
    out = report(label)
    assert 'PRIMARY' in out and 'SECOND' in out and 'nan' not in out


def test_a_search_without_a_right_sentence_is_left_out():
    assert report(lambda i: 'by' if i == 0 else 'none').startswith('100 searches, 50 with a right sentence, 0 of them with a reversed one too; 20 actions, 10 names')


def test_doubled_keys_and_odd_numbers_stop(tmp_path, monkeypatch):
    monkeypatch.setattr(result, 'HERE', str(tmp_path))
    for text in ('{"a": 1, "a": 2}', '{"a": NaN}'):
        (tmp_path / 'x.json').write_text(text)
        with pytest.raises(SystemExit):
            result.load('x.json')


def test_log_loss_stays_finite_however_sure():
    sure = {'gates': None, 'model': 'both', 'weights': [0., 1000., 0.]}
    r = row(1, [reading('clause', 'clause', R)], model=(5., 0.))
    assert gate.loss(sure, r, 'by', True) == 0 and gate.loss(sure, r, 'by', False) == 5000 and gate.chance(sure, r, 'by') == 1
    r['model']['by'] = -5.
    assert gate.loss(sure, r, 'by', True) == 5000 and gate.chance(sure, r, 'by') == 0
    half = {'gates': None, 'model': 'none', 'weights': [.3]}
    assert gate.loss(half, r, 'by', True) == pytest.approx(-math.log(gate.chance(half, r, 'by'))) and gate.loss(half, r, 'by', False) == pytest.approx(-math.log(1 - gate.chance(half, r, 'by')))
    with pytest.raises(ValueError):
        gate.loss({**sure, 'weights': [0., 1.]}, r, 'by', True)


@pytest.mark.parametrize('label', ['yes', 'no'])
def test_gates_need_a_right_and_a_wrong_reading_to_start(label):
    with pytest.raises(ValueError):
        gate.starts(gate.items([row(i, [reading('clause', 'clause', R)], [], (label, 'no')) for i in range(9)]))


def folder(tmp_path, monkeypatch, texts=2):
    monkeypatch.setattr(result, 'HERE', str(tmp_path))
    (tmp_path / 'run').mkdir()
    keys = [f'g000 s#{i}' for i in range(texts)]
    data = {'pairs.json': [{'id': 'g000', 'relation': 'beat', 'x': 'Iran'}], 'run/model.json': {k: {'by': 1., 'to': 0.} for k in keys},
            'run/readings.json': [{'pair': 'g000', 'relation': 'beat', 'sentence': k.split()[1], 'by': [reading('clause', 'clause', R)], 'to': []} for k in keys]}

    def save(**change):
        for n, d in {**data, **change}.items():
            (tmp_path / n).write_text(json.dumps(d))
    save()
    return data, save, {'texts': {k: [.5, 'x'] for k in keys}}


def test_rows_are_taken_only_when_whole(tmp_path, monkeypatch):
    data, save, was = folder(tmp_path, monkeypatch)
    assert len(result.rows(was)) == 2
    good = data['run/readings.json']
    bad = [good[:1], good + good[:1], [good[0], {**good[1], 'relation': 'help'}], [good[0], {**good[1], 'by': [['clause', 'no such rule', 'right', 'right', 'w', None]]}],
           [good[0], {**good[1], 'by': [['clause', 'clause', 'maybe', 'right', 'w', None]]}], [good[0], {**good[1], 'to': [['clause', 'clause', 'right']]}]]
    for b in bad:
        save(**{'run/readings.json': b})
        with pytest.raises(SystemExit):
            result.rows(was)
    for v in ({'by': 1.}, {'by': 1., 'to': None}, {'by': 1., 'to': True}, {'by': 1., 'to': '1'}):
        save(**{'run/model.json': {**data['run/model.json'], 'g000 s#1': v}})
        with pytest.raises(SystemExit):
            result.rows(was)


def test_votes_have_to_be_words_of_the_codebook():
    result.unpack({'A': {'g s': 'by'}, 'B': {'g s': 'none'}, 'C': {'g s': 'by'}})
    for v in ({'A': {}, 'B': {}}, {'A': {'g s': 'maybe'}, 'B': {'g s': 'by'}, 'C': {}}, {'A': {}, 'B': {}, 'C': {}, 'D': {}}):
        with pytest.raises(SystemExit):
            result.unpack(v)


def test_locks_and_results_are_never_overwritten(tmp_path, monkeypatch):
    result.once(tmp_path / 'x', 'a')
    with pytest.raises(SystemExit):
        result.once(tmp_path / 'x', 'b')
    assert (tmp_path / 'x').read_text() == 'a'
    folder(tmp_path, monkeypatch)
    monkeypatch.setattr(result, 'frozen', lambda cand: {})
    (tmp_path / 'run/votes.json').write_text('{}')
    with pytest.raises(SystemExit, match='locked already'):
        result.reading('labels')('cand', 'answers')


def test_changed_votes_are_not_scored(tmp_path, monkeypatch):
    _, _, was = folder(tmp_path, monkeypatch)
    monkeypatch.setattr(result, 'frozen', lambda cand: was)
    votes = {n: {k: 'by' for k in was['texts']} if n != 'C' else {} for n in 'ABC'}
    (tmp_path / 'run/votes.json').write_text(json.dumps(votes))
    (tmp_path / 'run/votes.sha256').write_text(result.sha(tmp_path / 'run/votes.json'))
    (tmp_path / 'run/trained.json').write_text(open(f'{HERE}/run/trained.json').read())
    (tmp_path / 'frozen.json').write_text('{}')
    result.score('cand')
    result.again('cand')
    with pytest.raises(SystemExit, match='not overwritten'):
        result.score('cand')
    votes['A']['g000 s#1'] = votes['B']['g000 s#1'] = 'to'
    (tmp_path / 'run/votes.json').write_text(json.dumps(votes))
    for f in (result.score, result.again):
        with pytest.raises(SystemExit):
            f('cand')


def test_the_stress_set_is_the_lifts_only_and_needs_no_cosine(tmp_path, monkeypatch):
    _, save, _ = folder(tmp_path, monkeypatch)
    monkeypatch.setattr(result, 'OLD', '.')
    one, two = [reading('clause', 'clause', R)], [reading('clause', 'clause', U)]
    rows = [{'pair': f'c{i}', 'relation': f'a{i}', 'sentence': f's{i}', 'by': one, 'to': two if i > 2 else [], 'old': [1, int(i > 2)]} for i in range(5)]
    keys = [f'c{i} s{i}' for i in range(5)]
    save(**{'run/read.json': rows, 'run/model.json': {k: {'by': 1., 'to': 0.} for k in keys}, 'selection.json': {'lifts': {k: 'by' for k in keys[:3]}},
            'run/votes.json': {'A': dict.fromkeys(keys, 'by'), 'B': dict.fromkeys(keys, 'by'), 'C': {}}, 'run/trained.json': json.load(open(f'{HERE}/run/trained.json'))})
    out = result.stressed()
    assert out.splitlines()[1].startswith('3 directions read: 3 right, 0 wrong') and 'model and gate' in out and 'model, cosine' not in out
    save(**{'run/read.json': rows[1:], 'run/model.json': {k: {'by': 1., 'to': 0.} for k in keys}, 'selection.json': {'lifts': {k: 'by' for k in keys[:3]}}})
    with pytest.raises(SystemExit):
        result.stressed()


@pytest.mark.parametrize('v, ok', [(.5, True), (1, True), (True, False), (None, False), ('0.5', False), (math.nan, False), (math.inf, False)])
def test_only_finite_numbers_are_numbers(v, ok):
    assert result.number(v) == ok


def test_what_was_judged_before_stops_the_freeze(monkeypatch):
    pairs = [{'id': f'g{i:03}', 'relation': f'new {i % 48}', 'x': f'X{i}'} for i in range(120)]
    texts, load = [f"{p['id']} {p['id']}#{i}" for p in pairs for i in range(30)], result.load
    monkeypatch.setattr(result, 'load', lambda n: pairs if n == 'pairs.json' else load(n))
    monkeypatch.setattr(searches, 'others', lambda: {'invade'})
    assert result.independent(texts) == '3600 sentences, 0 under more than one action, 120 paragraphs, 0 under more than one action'
    old = load('run/practice.json')[0]
    with pytest.raises(SystemExit, match='a sentence was judged before'):
        result.independent(texts[:-1] + [f"g119 {old['sentence']}"])
    with pytest.raises(SystemExit, match='not 120'):
        result.independent(texts[:-1])
    pairs[5]['relation'] = old['relation']
    with pytest.raises(SystemExit, match='an action was judged before'):
        result.independent(texts)


def test_the_practice_sentences_are_those_of_the_earlier_tests():
    import practice as made
    made.check()


def test_a_packet_shows_no_score_and_no_reading(tmp_path):
    import judge
    (tmp_path / 'g000.json').write_text(json.dumps({'pair': 'g000', 'top': [{'id': f'p#{i}', 'cosine': .123456, 'text': f'Text number {i}.'} for i in range(3)]}))
    (tmp_path / 'pairs').write_text(json.dumps([{'id': 'g000', 'relation': 'beat', 'x': 'Iran'}]))
    judge.packets(tmp_path / 'pairs', tmp_path, tmp_path, 1)
    text = (tmp_path / 'A_00.txt').read_text()
    assert 'Text number 2.' in text and '0.12' not in text and 'p#' not in text


def test_the_new_actions_are_not_taken_for_old_ones():
    pytest.importorskip('spacy')
    pytest.importorskip('onnxruntime')
    for need in ('NAMES', 'WNDB'):
        if need not in os.environ:
            pytest.skip('needs ' + need)
    old = searches.others()
    assert {'invade', 'embargo', 'betray'} <= old and not old & set(searches.NEW) and result.relations.TEST is searches.NEW


def test_the_actions_are_new():
    src = ''.join(open(f'{HERE}/../{p}').read() for p in ('who_did_what/relations.py', 'noun_rules/pairs.py', 'other_party/fresh.py'))
    assert not [k for k in searches.NEW if f"'{k}':" in src]
