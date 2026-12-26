"""The answers on small sentences with facts written by hand, the grammar demo, and the shares."""
import math
import os
import subprocess

import pytest

import shares

HERE = os.path.dirname(os.path.abspath(__file__))
SEARCH = """kind(q, [athlete]).
wants(q, 0, side, [agent, source, destination]). wants(q, 0, thing, []). wants(q, 0, other, [theme, agent]).
asks(0, q).
"""


def parse(*words):
    """word/lemma/POS/link/head for each word."""
    out = []
    for i, w in enumerate(words):
        text, lemma, pos, link, head = w.split('/')
        out.append(f"word(0, {i}, '{text}', '{lemma}', '{pos}').")
        if int(head) != i:
            out.append(f"link(0, {i}, {link}, {head}).")
    return '\n'.join(out) + '\n'


def answer(tmp_path, facts):
    f = tmp_path / 'facts.pl'
    f.write_text(':- discontiguous word/5, link/4, hit/3, action/3, wants/4.\n' + SEARCH + facts)
    done = subprocess.run(['swipl', '-q', '-g', "fallback_rules:answer(0, A, W), format('~w ~w', [A, W])",
                           '-t', 'halt', f'{HERE}/rules.pl', str(f)], capture_output=True, text=True)
    assert not done.stderr, done.stderr
    return done.stdout


def test_clause(tmp_path):
    p = parse('nike/nike/PROPN/nsubj/1', 'sponsors/sponsor/VERB/x/1', 'athletes/athlete/NOUN/dobj/1')
    assert answer(tmp_path, p + 'action(0, 1, 0). hit(0, side, 0).') == 'match [clause]'


def test_other_kind(tmp_path):
    p = parse('nike/nike/PROPN/nsubj/1', 'sponsors/sponsor/VERB/x/1', 'teams/team/NOUN/dobj/1')
    assert answer(tmp_path, p + 'action(0, 1, 0). hit(0, side, 0).') == 'partial other_kind(teams)'


def test_pronoun(tmp_path):
    p = parse('nike/nike/PROPN/nsubj/1', 'sponsors/sponsor/VERB/x/1', 'him/he/PRON/dobj/1')
    assert answer(tmp_path, p + 'action(0, 1, 0). hit(0, side, 0).') == 'partial who_is(him)'


def test_falls_back_to_a_helper_verb(tmp_path):
    p = parse('nike/nike/PROPN/nsubj/1', 'has/have/VERB/x/1', 'sponsorship/sponsorship/NOUN/compound/3',
              'deals/deal/NOUN/dobj/1', 'with/with/ADP/prep/3', 'athletes/athlete/NOUN/pobj/4')
    assert answer(tmp_path, p + 'action(0, 2, 0). hit(0, side, 0).') == 'match [helper_verb]'


def test_denied(tmp_path):
    p = parse('nike/nike/PROPN/nsubj/3', 'did/do/AUX/aux/3', 'not/not/PART/neg/3', 'sponsor/sponsor/VERB/x/3',
              'athletes/athlete/NOUN/dobj/3')
    assert answer(tmp_path, p + 'action(0, 3, 0). hit(0, side, 0).') == 'mismatch denied'


def test_a_name_is_marked_as_unchecked(tmp_path):
    p = parse('nike/nike/PROPN/nsubj/1', 'sponsors/sponsor/VERB/x/1', 'barcelona/barcelona/PROPN/dobj/1')
    assert answer(tmp_path, p + 'action(0, 1, 0). hit(0, side, 0).') == 'match [clause,name_on_trust]'


def test_one_kind_of_label_is_refused():
    with pytest.raises(ValueError):
        shares.strengths([{'label': 'yes', 'answer': 'match'}], 'answer')


def test_planned(tmp_path):
    p = parse('nike/nike/PROPN/nsubj/2', 'will/will/AUX/aux/2', 'sponsor/sponsor/VERB/x/2',
              'athletes/athlete/NOUN/dobj/2')
    assert answer(tmp_path, p + 'action(0, 2, 0). hit(0, side, 0).') == 'partial only_planned'


def test_the_bounded_grammar_gives_the_same_kind_of_facts():
    done = subprocess.run(['swipl', '-q', '-g', 'demo', '-t', 'halt', 'grammar_demo.pl'],
                          cwd=HERE, capture_output=True, text=True)
    assert not done.stderr, done.stderr
    assert [line.split('  ')[-2].split()[-1] for line in done.stdout.splitlines()] == [
        'match', 'match', 'mismatch', 'partial', 'unknown', 'not_read']


def test_shares_depend_on_the_alternatives():
    rows = [{'query': q} for q in 'aabbb']
    got = shares.shares(rows, lambda r: 0.0)
    assert all(math.isclose(g, w) for g, w in zip(got, [1 / 2, 1 / 2, 1 / 3, 1 / 3, 1 / 3]))
