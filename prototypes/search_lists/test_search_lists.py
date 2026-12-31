# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
import collections
import hashlib
import json
import os
import random
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import seek  # noqa: E402
import list_arms as arms  # noqa: E402
import list_readers as readers  # noqa: E402
import list_result as result  # noqa: E402

RIGHT = ['clause', 'clause', 'right', 'right', 'x', 'company']


def row(pair, i, label=('no', 'no'), model=(0., 0.), by=(), to=(), more=None, somewhere=False, cosine=.5, relation='a'):
    return {'pair': pair, 'relation': relation, 'sentence': f's{i:03}', 'cosine': cosine, 'model': dict(zip(arms.WAYS, map(float, model))), 'label': dict(zip(arms.WAYS, label)),
            'by': list(by), 'to': list(to), 'more': more or {}, 'somewhere': somewhere}


def made(pairs, useful, seed=1):
    """Lists of ten where the right sentence is the one that Prolog reads, or one that nothing points at."""
    rng, out = random.Random(seed), []
    for p in range(pairs):
        right, read = rng.randrange(10), rng.randrange(10)
        for i in range(10):
            sees = (right if useful else read) == i
            out.append(row(f's{p:03}', p * 10 + i, ('yes' if i == right else 'no', 'no'), (rng.gauss(i == right, 1.), rng.gauss(0, 1.)), by=[RIGHT] if sees else (), somewhere=sees,
                           cosine=rng.random(), relation=f'a{p % 60}'))
    return out


def weights(rows):
    out = {}
    for a in arms.ARMS:
        some = arms.statements(rows)
        x, y = arms.table(some, a)
        b = arms.fit(x, y)
        out[a] = {'order': arms.weigh(list(arms.lists(rows, a).values())), 'foresee': b.tolist(), 'cutoff': arms.cutoff(x @ b, y)}
    return out


def test_no_action_was_in_a_list_before():
    assert len(seek.NEW) == 331 and not set(seek.NEW) & set(seek.OLD)
    assert not any(k.split('/')[0] in seek.OLD for k in seek.NEW)
    assert set(seek.actions()) >= set(seek.OLD) | set(seek.NEW)
    assert {p['relation'] for f in ('rule_gates', 'related_words', 'fuller_frames', 'more_frames') for p in seek.read(f'{HERE}/../{f}/pairs.json')} <= set(seek.OLD)


def test_the_draw_is_the_same_each_time_and_keeps_its_limits():
    wide, counts = seek.read(f'{HERE}/wide.json'), {(k, n): (a, b, m) for k, n, a, b, m in seek.read(f'{HERE}/counts.json')}
    assert wide == seek.roster(seek.read(f'{HERE}/counts.json'))
    assert max(collections.Counter(p['x'] for p in wide).values()) <= seek.OFTEN
    assert all(min(counts[p['relation'], p['x']][:2]) >= seek.LEAST and counts[p['relation'], p['x']][2] <= seek.BIGGEST for p in wide)


def test_kept_are_the_pairs_that_the_model_likes_best(tmp_path, monkeypatch):
    monkeypatch.setattr(seek, 'KEPT', 2)
    monkeypatch.setattr(seek, 'DEPTH', 1)
    every = [{'id': f's{i}'} for i in range(4)]
    for p in every:
        with open(f"{tmp_path}/{p['id']}.json", 'w') as f:
            json.dump({'top': [{'id': 'x', 'text': 'One.', 'cosine': .5}]}, f)
    part = f'{tmp_path}/part'
    with open(part, 'w') as f:
        json.dump([[p['id'], 'x', w, v + (w == 'to')] for p, v in zip(every, (3., 1., 4., 2.)) for w in arms.WAYS], f)
    mine, said, best = seek.kept(every, tmp_path, [part])
    assert [p['id'] for p in mine] == ['s0', 's2'] and set(said) == {'s0 x', 's2 x'} and best == [['s0', 4.], ['s1', 2.], ['s2', 5.], ['s3', 3.]]
    with pytest.raises(SystemExit, match='twice'):
        seek.kept(every, tmp_path, [part, part])


def test_the_signs_of_an_arm():
    r = row('p', 1, model=(2., -1.), by=[RIGHT], more={'by': [3., 'right'], 'to': [1.5, 'open']}, somewhere=True)
    assert arms.signs(r, 'by', 'model') == [2., -1., .5] and arms.signs(r, 'to', 'model') == [-1., 2., .5]
    assert arms.signs(r, 'by', 'checks')[3:7] == [1., 0., 0., 1.] and arms.signs(r, 'to', 'checks')[3:7] == [0., 1., 0., 1.]
    assert arms.signs(r, 'by', 'checks')[7:] == [1., 0., 0., 0.]
    assert arms.signs(r, 'by', 'whole')[-2:] == [0., 1.5]              # the searched word is read this way, so a frame doesn't count
    assert arms.signs(r, 'to', 'whole')[-2:] == [1.5, 0.]


def test_no_sign_knows_a_label():
    r = row('p', 1, by=[RIGHT])
    assert all(arms.signs(r, w, a) == arms.signs({**r, 'label': {'by': 'yes', 'to': 'yes'}}, w, a) for w in arms.WAYS for a in arms.ARMS)


def test_precision_and_its_ties():
    x, y = arms.torch.tensor([[1.], [1.], [0.]]), arms.torch.tensor([False, True, True])
    some = [row('p', 0, cosine=.1), row('p', 1, cosine=.9), row('p', 2)]
    assert arms.precision([1.], x, y, some) == pytest.approx((1 + 2 / 3) / 2) and result.first_is_right([1.], x, y, some)          # the closer one first
    assert arms.precision([-1.], x, y, some) == 1.


def test_a_useful_sign_is_a_gain_and_a_useless_one_is_not():
    good, bad = (result.text_of(made(300, u, 2), weights(made(300, u, 1)), 'c' * 40, {f's{i:03}': f'n{i % 90}' for i in range(300)}) for u in (True, False))
    assert next(x for x in good.splitlines() if x.startswith('FIRST')).endswith(': a gain')
    assert not next(x for x in bad.splitlines() if x.startswith('FIRST')).endswith(': a gain')
    assert good == result.text_of(made(300, True, 2), weights(made(300, True, 1)), 'c' * 40, {f's{i:03}': f'n{i % 90}' for i in range(300)})


def test_the_words_of_the_verdict():
    assert result.verdict(.03, .01, .05, False) == 'a gain' and result.verdict(.03, .01, .05, True).startswith('inconclusive')
    assert result.verdict(.01, .005, .015, False) == 'no useful gain' and result.verdict(.03, -.01, .05, False) == 'inconclusive' and result.verdict(.015, .001, .03, False) == 'inconclusive'


def test_nothing_right_and_few_searches():
    some = [r for r in made(5, True)]
    assert 'inconclusive (too few)' in result.text_of(some, weights(made(300, True)), 'c' * 40, {f's{i:03}': 'n' for i in range(5)})
    for r in some:
        r['label'] = {'by': 'no', 'to': 'no'}
    assert 'inconclusive' in result.text_of(some, weights(made(300, True)), 'c' * 40, {f's{i:03}': 'n' for i in range(5)})


def test_unsure_is_not_right_in_the_order_and_left_out_of_the_statements():
    some = made(3, True)
    some[0]['label'] = {'by': 'unsure', 'to': 'no'}
    assert len(arms.statements(some)) == 2 * len(some) - 1


def test_the_agreement():
    a = {i: 'none' if i % 2 else 'by' for i in range(10)}
    assert readers.agreement(a, a) == 'A and B agree on 100.0%, kappa 1.00;'


def test_the_trained_numbers_fit_the_arms():
    done = seek.read(f'{HERE}/run/trained.json')
    r = row('p', 1)
    assert set(done) == set(arms.ARMS)
    for a in arms.ARMS:
        assert len(done[a]['order']) == len(arms.signs(r, 'by', a)) == len(done[a]['foresee']) - 1


def test_a_pair_left_out_needs_its_scores_too(tmp_path, monkeypatch):
    monkeypatch.setattr(seek, 'KEPT', 1)
    monkeypatch.setattr(seek, 'DEPTH', 2)
    every = [{'id': 's0'}, {'id': 's1'}]

    def put(name, what):
        with open(f'{tmp_path}/{name}', 'w') as f:
            json.dump(what, f)
    good = {'top': [{'id': 'x', 'text': 'One.', 'cosine': .9}, {'id': 'y', 'text': 'Two.', 'cosine': .8}]}
    for p in every:
        put(f"{p['id']}.json", good)
    scores = [[p, s, w, v] for p, v in (('s0', 2.), ('s1', 1.)) for s in 'xy' for w in arms.WAYS]
    put('part', scores)
    assert [p['id'] for p in seek.kept(every, tmp_path, [f'{tmp_path}/part'])[0]] == ['s0']
    for wrong in (scores[:-1], scores[:-1] + [['s1', 'y', 'to', float('nan')]], scores[:-1] + [['s1', 'y', 'at', 1.]]):
        put('part', wrong)
        with pytest.raises(SystemExit, match='left out'):
            seek.kept(every, tmp_path, [f'{tmp_path}/part'])
    put('part', scores)
    with pytest.raises(SystemExit, match='twice'):
        seek.kept(every + every[:1], tmp_path, [f'{tmp_path}/part'])
    for top in (good['top'][:1], [good['top'][0], {**good['top'][1], 'text': ' One. '}], [{**r, 'cosine': None} for r in good['top']], good['top'][::-1]):
        put('s1.json', {'top': top})
        with pytest.raises(SystemExit, match='s1'):
            seek.kept(every, tmp_path, [f'{tmp_path}/part'])


def test_the_earlier_tests_are_read_in_all_their_shapes():
    import list_earlier
    sizes = {w: len(list_earlier.written(*w)) for w in list_earlier.EARLIER.values() if w}
    assert len(sizes) == 12 and sizes['other_wordings', 'shortlist'] == 3000 and sizes['noun_rules', 'texts'] == 774 and sizes['kind_check', 'texts'] == 2132
    good = {('p', 's'): hashlib.sha256(b'A sentence.').hexdigest()[:16]}
    assert not list_earlier.same({('p', 's'): 'A sentence.'}, good) and list_earlier.same({('p', 's'): 'Another.'}, good) and list_earlier.same({}, good) and list_earlier.same({('p', 's'): 'A sentence.'}, {('p', 's'): ''})


def test_an_interval_for_two_kinds_of_sharing():
    rng = random.Random(1)
    gains = {(f'p{i}', 'by'): rng.gauss(.1, 1) for i in range(400)}
    alone = {k[0]: k[0] for k in gains}
    mean, low, high = result.both_ways(gains, alone, alone)
    assert high - low == pytest.approx(2 * 1.96 / 20, rel=.1) and low < mean < high
    some = {(f'p{i}', 'by'): rng.gauss(0, .1) + i % 7 for i in range(400)}
    assert result.both_ways(some, alone, {p: int(p[1:]) % 7 for p in alone})[2] > result.both_ways(some, alone, alone)[2]


def test_the_right_kind_anywhere_is_asked_of_every_sentence():
    pairs, new, used = (seek.read(f'{HERE}/{f}.json') for f in ('pairs', 'run/somewhere', 'run/practice_somewhere'))
    assert len(new) == len({x[2:] for x in new}) == len(pairs) * seek.DEPTH and {x.split(' ')[1] for x in new} == {p['id'] for p in pairs}
    shares = [sum(x[0] == '1' for x in some) / len(some) for some in (new, used)]
    assert abs(shares[0] - shares[1]) < .1
    there = {x[2:]: x[0] == '1' for x in new}
    assert all(there[f"{r['pair']} {r['sentence']}"] for r in seek.read(f'{HERE}/run/readings.json') if r['kind_somewhere'])


def test_every_sign_has_a_name():
    r = row('p', 1, model=(2., -1.), by=[RIGHT], somewhere=True)
    said = arms.means([r])
    assert len(arms.names()) == len(arms.signs(r, 'by', 'whole')) and said['right kind anywhere'] == [1., 1.] and said['read this way'] == [.5, .5]


def test_a_packet_shows_the_statements_that_the_model_scored(tmp_path, monkeypatch):
    os.makedirs(tmp_path / 'cand')
    pairs = seek.read(f'{HERE}/pairs.json')[:2]
    for p in pairs:
        with open(tmp_path / 'cand' / f"{p['id']}.json", 'w') as f:
            json.dump({'top': [{'id': f'x#{i}', 'text': f'Sentence {i}.', 'cosine': .5} for i in range(3)]}, f)
    monkeypatch.setattr(result, 'check', lambda w: None)
    monkeypatch.setattr(result, 'sealed', lambda: None)
    monkeypatch.setattr(readers, 'read', lambda path: pairs)
    os.makedirs(tmp_path / 'judge')
    for name, source in (('HOW.md', 'HOW.md'), ('codebook.md', '../who_did_what/codebook.md')):
        with open(f'{HERE}/{source}') as f, open(tmp_path / 'judge' / name, 'w') as g:
            g.write(f.read())
    readers.packets(tmp_path, 3)
    with open(tmp_path / 'judge' / 'A_00.txt') as f:
        said = f.read()
    from relations import statements
    both = statements(pairs[0]['relation'], pairs[0]['x'])
    assert f"PAIR {pairs[0]['id']}: X = {pairs[0]['x']}" in said and f"by: {both['by']}" in said and f"to: {both['to']}" in said
    assert said.count('Sentence') == 3 and os.path.exists(tmp_path / 'judge' / 'B_01.txt') and not os.path.exists(tmp_path / 'judge' / 'A_02.txt')


def test_right_above_wrong():
    z, y = result.np.array([3., 2., 1., 1.]), result.np.array([True, False, True, False])
    assert result.above(z, y) == pytest.approx((2 + .5) / 4) and result.above(2 * z + 5, y) == result.above(z, y)
