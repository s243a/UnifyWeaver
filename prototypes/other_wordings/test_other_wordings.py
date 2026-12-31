# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
import json
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import direction  # noqa: E402
import freeze  # noqa: E402
import judge  # noqa: E402
import orders  # noqa: E402
import pick_searches  # noqa: E402
import result  # noqa: E402
import wording  # noqa: E402
import arms  # noqa: E402

FIRST = f'{HERE}/../sentence_structure_test'


def row(s, cosine, words, answer, model):
    return {'query': 'q', 'sentence': s, 'cosine': cosine, 'words': words, 'answer': answer, 'model': model}


ROWS = [row('a', .9, 0, 'no words', -3.), row('b', .8, 1, 'mismatch', 2.), row('c', .7, 1, 'match', 1.),
        row('d', .6, 0, 'no words', 4.), row('e', .6, 1, 'unknown', 2.)]


def test_each_arm_orders_the_same_candidates():
    made = orders.orders(ROWS)
    assert made == {'encoder': list('abcde'), 'words': list('bcead'), 'words + Prolog': list('cbead'),
                    'model': list('dbeca'), 'model + Prolog': list('dcbea')}


def test_prolog_only_lifts():
    for answer in ('mismatch', 'unknown', 'partial', 'no words'):
        same = [{**r, 'answer': answer} for r in ROWS]
        made = orders.orders(same)
        assert made['model + Prolog'] == made['model'] and made['words + Prolog'] == made['words']


def test_measures_by_hand(monkeypatch):
    monkeypatch.setattr(result, 'TOP', 2)
    labels = {'q a': 'no', 'q b': 'no', 'q c': 'yes', 'q d': 'yes', 'q e': 'unsure'}
    m = result.measure(ROWS, labels)
    assert m['model + Prolog'] == {'precision': {'q': 1.}, 'recall': {'q': 1.}, 'wins': {'q': 1.}, 'wrong brought in': {'q': 0}}
    assert m['model']['wins']['q'] == 4 / 6 and m['model']['precision']['q'] == .5
    assert m['encoder']['wrong brought in']['q'] == 1
    assert result.measure(ROWS, labels, 'yes')['model']['recall']['q'] == 1 / 3


def test_decisions():
    assert result.decision(.01, .06, .11, .05) == 'gain'
    assert result.decision(.01, .04, .11, .05) == 'inconclusive'
    assert result.decision(-.01, .06, .11, .05) == 'inconclusive'
    assert result.decision(-.05, .0, .04, .05) == 'no useful gain'


def test_the_interval_covers_the_mean():
    low, high = result.interval([0, .1] * 50)
    assert low < .05 < high and result.interval([.1] * 9) == pytest.approx((.1, .1))


def test_statements():
    ask = 'Which automakers sell vehicles in Australia?'
    assert wording.statement(ask, 'one') == 'At least one of the automakers sell vehicles in Australia.'
    assert wording.statement(ask, 'plain') == 'Automakers sell vehicles in Australia.'
    with pytest.raises(ValueError):
        wording.statement('Who sells cars?')


def test_the_searches_are_new_and_each_has_words_that_fit_its_own_text():
    rows = json.load(open(f'{HERE}/searches.json'))
    ids = [r['event_id'] for r in rows]
    used = {r['event_id'] for r in json.load(open(f'{FIRST}/eligible_queries.json'))} | set(json.load(open(f'{HERE}/opened.json')))
    assert len(ids) == len({r['family'] for r in rows}) == 100 and not used & set(ids)
    words, asks = json.load(open(f'{HERE}/words.json')), json.load(open(f'{HERE}/questions.json'))
    assert list(words) == list(asks) == [str(i) for i in ids]
    for e, w in words.items():
        assert arms.has_words(w, asks[e]), e
        for _, side, thing, other in w['actions']:
            assert side and other and bool(thing) == bool(w['thing']) and {*side, *thing, *other} <= set(arms.SLOTS), e


def test_the_picking_rule():
    def q(i, relation):
        return {'event_id': i, 'relation': relation}
    queries = [q(1, 'sells_in'), q(2, 'selling_to'), q(3, 'carries'), q(4, 'carried_by'), q(5, 'host'), q(6, 'hosts')]
    rows, sizes = pick_searches.pick(queries, {5}, lambda x: {'GPE'} if x['event_id'] != 4 else set())
    assert {r['event_id'] for r in rows} == {1, 2, 3} and sizes == {'sell': 2, 'carry': 1}


def test_readers_see_different_orders_and_answers_come_back_to_the_right_sentence(tmp_path, monkeypatch):
    monkeypatch.setattr(judge, 'events', lambda: ['7', '8'])
    for e in ('7', '8'):
        json.dump({'query': f'Search {e}.', 'top': [{'id': f'{e}#{i}', 'cosine': .5, 'text': f'Text {e} {i}.'} for i in range(9)]},
                  open(tmp_path / f'{e}.json', 'w'))
    truth = {(e, f'{e}#{i}'): 'yes' if i % 3 == 0 else 'no' for e in ('7', '8') for i in range(9)}
    wrong = ('8', '8#4')
    for reader in 'ABC':
        with open(tmp_path / f'{reader}_000.ans', 'w') as f:
            for e in ('7', '8'):
                for n, r in enumerate(judge.shuffled(tmp_path, reader, e)[1], 1):
                    said = truth[e, r['id']]
                    if (e, r['id']) == wrong:
                        said = 'unsure' if reader == 'B' else said
                    elif reader == 'C':
                        continue
                    f.write(f'{e}.{n} {said}\n')
    judge.packets(tmp_path, tmp_path, 'A', 0, 2)
    shown = open(tmp_path / 'A_000.txt').read()
    assert 'cosine' not in shown and '0.5' not in shown and shown.count('Text') == 18
    assert judge.shuffled(tmp_path, 'A', '7') != judge.shuffled(tmp_path, 'B', '7')
    judge.labels(tmp_path, tmp_path, tmp_path / 'labels.json')
    votes = json.load(open(tmp_path / 'labels.json'))
    assert votes['B']['8 8#4'] == 'unsure' and len(votes['C']) == 1
    assert votes['settled'] == {f'{e} {s}': v for (e, s), v in truth.items()}
    os.remove(tmp_path / 'A_000.ans')
    with pytest.raises(ValueError):
        judge.answers(tmp_path, tmp_path, 'A')


def test_two_of_three_settle_a_pair():
    assert judge.settle('yes', 'yes', None) == 'yes' and judge.settle('yes', 'no', 'no') == 'no'
    assert judge.settle('yes', 'no', 'unsure') == judge.settle('unsure', 'unsure', 'yes') == 'unsure'


def shorts():
    return {'q': [[r['sentence'], r['cosine'], 'x'] for r in ROWS]}


def test_a_run_needs_exactly_the_frozen_pairs():
    votes = {'settled': {f"q {r['sentence']}": 'yes' for r in ROWS}}
    freeze.complete(ROWS, votes, shorts())
    bad = [ROWS[:-1], ROWS + ROWS[:1], ROWS[:-1] + [{**ROWS[0], 'sentence': 'z'}], ROWS[:-1] + [{**ROWS[-1], 'model': float('nan')}],
           ROWS[:-1] + [{**ROWS[-1], 'cosine': .1}], ROWS[:-1] + [{**ROWS[-1], 'answer': 'maybe'}]]
    for rows in bad:
        with pytest.raises(ValueError):
            freeze.complete(rows, votes, shorts())
    for v in ({k: x for k, x in votes['settled'].items() if k != 'q a'}, {**votes['settled'], 'q z': 'no'}, {**votes['settled'], 'q a': '?'}):
        with pytest.raises(ValueError):
            freeze.complete(ROWS, {'settled': v}, shorts())


def test_a_short_or_missing_shortlist_stops(tmp_path):
    with pytest.raises(FileNotFoundError):
        freeze.shortlist(tmp_path)
    for r in json.load(open(f'{HERE}/searches.json')):
        json.dump({'top': [{'id': str(i), 'cosine': .5, 'text': 't'} for i in range(30)]}, open(tmp_path / f"{r['event_id']}.json", 'w'))
    assert len(freeze.shortlist(tmp_path)) == 100
    json.dump({'top': [{'id': str(i % 29), 'cosine': .5, 'text': 't'} for i in range(30)]}, open(tmp_path / '14.json', 'w'))
    with pytest.raises(ValueError):
        freeze.shortlist(tmp_path)


def test_the_audit_takes_one_pair_a_search(tmp_path, monkeypatch):
    monkeypatch.setattr(judge, 'events', lambda: list('1234'))
    for e in '1234':
        json.dump({'query': f'Search {e}.', 'top': [{'id': f'{e}#{i}', 'cosine': .5, 'text': f'Text {i}.'} for i in range(4)]},
                  open(tmp_path / f'{e}.json', 'w'))
    votes = {f'{e} {e}#{i}': 'yes' if i else 'no' for e in '1234' for i in range(4)}
    json.dump({'settled': votes}, open(tmp_path / 'votes.json', 'w'))
    judge.audit(tmp_path, tmp_path / 'votes.json', tmp_path / 'audit.txt', 2)
    shown = open(tmp_path / 'audit.txt').read()
    assert shown.count('SEARCH') == shown.count('Text') == 4 and 'yes' not in shown and shown.count('Text 0') == 2


def test_direction_reads_both_voices_and_skips_what_is_no_name():
    assert direction.find('In 1996 InSoft was bought by Netscape in full.') == ('bought', 'Netscape', 'InSoft', True)
    assert direction.find('Jean-Pierre Moueix sued Oracle, again.') == ('sued', 'Jean-Pierre Moueix', 'Oracle', False)
    assert direction.find('He sued Oracle in 2010.') is None and direction.find('Vestfrost was bought by the Turkish firm.') is None
    s = direction.statements('sued', 'the RIAA', 'Jordan')
    assert s == {'names': ['The RIAA sued Jordan.', 'Jordan sued the RIAA.'],
                 'open side': ['At least one of the parties sued Jordan.', 'Jordan sued at least one of the parties.']}


def test_direction_votes_need_every_statement_once(tmp_path):
    n = len(direction.asks())
    assert n == 4 * len(json.load(open(f'{HERE}/direction.json')))
    said = [f'{i} yes' for i in range(1, n + 1)]
    (tmp_path / 'direction_A.ans').write_text('\n'.join(said))
    assert len(direction.votes(tmp_path, 'A')) == n
    for bad in (said[1:], said + ['1 no'], said[1:] + ['2 no']):
        (tmp_path / 'direction_A.ans').write_text('\n'.join(bad))
        with pytest.raises(ValueError):
            direction.votes(tmp_path, 'A')


@pytest.mark.skipif('BERT_DIR' not in os.environ, reason='from_spacy.py also asks BERT for suggestions')
def test_prolog_tells_the_right_way_from_the_wrong_way():
    rows = [{'text': 'Netscape bought InSoft in 1996.', 'verb': 'bought', 'doer': 'Netscape', 'other': 'InSoft', 'passive': False},
            {'text': 'InSoft was bought by Netscape in 1996.', 'verb': 'bought', 'doer': 'Netscape', 'other': 'InSoft', 'passive': True}]
    told = direction.prolog(rows)
    assert told[0, 0] == told[1, 0] == 'match' and told[0, 1] != 'match' and told[1, 1] != 'match', told
