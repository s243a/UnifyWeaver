"""The answers on small sentences with facts written by hand, the grammar demo, and the shares."""
import json
import math
import os
import subprocess

import numpy as np
import pytest

import context_types
import name_types
import pronoun_look
import shares
import type_gate
import word_types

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


def answer(tmp_path, facts, search=SEARCH):
    f = tmp_path / 'facts.pl'
    f.write_text(':- discontiguous word/5, link/4, hit/3, action/3, wants/4.\n' + search + facts)
    done = subprocess.run(['swipl', '-q', '-g', "fallback_rules:answer(0, A, W), format('~w ~w', [A, W])",
                           '-t', 'halt', f'{HERE}/rules.pl', str(f)], capture_output=True, text=True)
    assert not done.stderr, done.stderr
    return done.stdout


def test_clause(tmp_path):
    p = parse('nike/nike/PROPN/nsubj/1', 'sponsors/sponsor/VERB/x/1', 'athletes/athlete/NOUN/dobj/1')
    assert answer(tmp_path, p + 'action(0, 1, 0). hit(0, side, 0).') == 'match [clause]'


def test_a_name_inside_a_name_is_not_the_doer(tmp_path):
    lead = parse('israel/israel/PROPN/nsubj/1', 'sponsors/sponsor/VERB/x/1', 'gaza/gaza/PROPN/compound/3')
    hit = 'action(0, 1, 0). hit(0, side, 2). hit(0, side, 3).'
    name = lead + "word(0, 3, strip, strip, 'PROPN'). link(0, 3, dobj, 1).\n" + hit
    noun = lead + "word(0, 3, athletes, athlete, 'NOUN'). link(0, 3, dobj, 1).\n" + 'action(0, 1, 0). hit(0, side, 2).'
    agent_only = SEARCH.replace('[agent, source, destination]', '[agent]')
    for facts, start in ((name, 'mismatch'), (noun, 'match')):
        assert answer(tmp_path, facts, agent_only).startswith(start), facts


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



# The rules for actions that are nouns, each with a sentence that must not match.
WHO = {'to': '[theme, destination, place]', 'by': '[agent, source]'}


def direction(tmp_path, facts, way):
    """The answer to "who did it to X" (to) or "to whom did X do it" (by)."""
    other = {'to': 'by', 'by': 'to'}[way]
    search = f'kind(q, [country, company]). wants(q, 0, side, {WHO[way]}). wants(q, 0, thing, []). wants(q, 0, other, {WHO[other]}). asks(0, q).\n'
    return answer(tmp_path, ':- discontiguous type/3, nation/2.\n' + facts, search).split(' ')[0]


IMPOSED = ('us/us/PROPN/nsubj/1', '{0}/{0}/VERB/x/1', 'sanctions/sanction/NOUN/dobj/1', '{1}/{1}/ADP/prep/2', 'iran/iran/PROPN/pobj/3')
IRAQI = ('the/the/DET/det/2', '{0}/{0}/ADJ/amod/2', 'invasion/invasion/NOUN/nsubj/5', 'of/of/ADP/prep/2', 'kuwait/kuwait/PROPN/pobj/3',
         'began/begin/VERB/x/5')
FUNDS = ('kenya/kenya/PROPN/nsubj/1', '{0}/{0}/VERB/x/1', 'loans/loan/NOUN/dobj/1', 'from/from/ADP/prep/2', 'japan/japan/PROPN/pobj/3')
OWNED = ('mint/mint/PROPN/nsubj/1', 'is/be/AUX/x/1', 'owned/own/VERB/amod/3', '{0}/{0}/NOUN/attr/1', 'of/of/ADP/prep/3', 'acme/acme/PROPN/pobj/4')
ITS = ('oman/oman/PROPN/nsubj/1', 'ended/end/VERB/x/1', '{0}/{0}/PRON/poss/3', 'blockade/blockade/NOUN/dobj/1', 'of/of/ADP/prep/3', 'qatar/qatar/PROPN/pobj/4')
BY = ('sanctions/sanction/NOUN/nsubj/5', '{0}/{1}/VERB/acl/0', 'by/by/ADP/agent/1', 'france/france/PROPN/pobj/2', 'on/on/ADP/prep/1', 'hurt/hurt/VERB/x/5',
      'iran/iran/PROPN/pobj/4')
NOUNS = [  # words, the action, X, what else is known, the way asked, the answer
    (IMPOSED, ('impose', 'on'), 2, 4, '', 'to', 'match'), (IMPOSED, ('impose', 'against'), 2, 4, '', 'to', 'match'),
    (IMPOSED, ('impose', 'on'), 2, 4, '', 'by', 'mismatch'), (IMPOSED, ('impose', 'on'), 2, 0, '', 'by', 'match'),
    (IMPOSED, ('condemn', 'on'), 2, 4, '', 'to', 'partial'),                       # who imposed them is open
    (IRAQI, ('iraqi',), 2, 4, 'nation(0, 1).', 'to', 'match'), (IRAQI, ('iraqi',), 2, 4, 'nation(0, 1).', 'by', 'mismatch'),
    (IRAQI, ('brutal',), 2, 4, '', 'to', 'partial'),                                # an adjective that is no nation
    (FUNDS, ('receive',), 2, 0, '', 'to', 'match'), (FUNDS, ('receive',), 2, 0, '', 'by', 'mismatch'),
    (FUNDS, ('receive',), 2, 4, '', 'by', 'match'), (FUNDS, ('describe',), 2, 0, '', 'to', 'unknown'),
    (OWNED, ('subsidiary',), 2, 5, '', 'by', 'match'), (OWNED, ('subsidiary',), 2, 5, '', 'to', 'mismatch'),
    (OWNED, ('friend',), 2, 5, '', 'by', 'unknown'),
    (ITS, ('its',), 3, 5, '', 'to', 'match'), (ITS, ('my',), 3, 5, '', 'by', 'mismatch'),
    (BY, ('imposed', 'impose'), 0, 6, '', 'to', 'match'), (BY, ('criticized', 'criticize'), 0, 6, '', 'to', 'unknown')]


@pytest.mark.parametrize('words, fill, action, name, more, way, want', NOUNS)
def test_the_action_is_a_noun(tmp_path, words, fill, action, name, more, way, want):
    facts = parse(*(w.format(*fill) for w in words)) + f'action(0, {action}, 0). hit(0, side, {name}). {more}'
    assert direction(tmp_path, facts, way) == want


@pytest.mark.parametrize('extra, want', [
    ('', 'match'), ("word(0, 5, not, not, 'PART'). link(0, 5, neg, 1).", 'mismatch'),
    ("word(0, 5, may, may, 'AUX'). link(0, 5, aux, 1).", 'partial'), ("word(0, 5, neither, neither, 'CCONJ'). link(0, 5, preconj, 0).", 'mismatch')])
def test_a_noun_action_that_was_not_carried_out(tmp_path, extra, want):
    facts = parse(*(w.format('impose', 'on') for w in IMPOSED)) + 'action(0, 2, 0). hit(0, side, 4).\n' + extra
    assert direction(tmp_path, facts, 'to') == want


def test_a_name_before_the_noun_acts_only_when_the_target_stands_elsewhere(tmp_path):
    tail = 'action(0, 1, 0). hit(0, side, 0). type(0, 0, place). type(0, 3, place).'
    bare = parse('iran/iran/PROPN/compound/1', 'sanctions/sanction/NOUN/nsubj/2', 'hurt/hurt/VERB/x/2', 'oman/oman/PROPN/dobj/2')
    aimed = parse('iran/iran/PROPN/compound/1', 'sanctions/sanction/NOUN/x/1', 'on/on/ADP/prep/1', 'oman/oman/PROPN/pobj/2')
    assert direction(tmp_path, bare + tail, 'by') == 'mismatch' and direction(tmp_path, aimed + tail, 'by') == 'match'


CARS = SEARCH.replace('athlete', 'automaker') + 'usually(sell, car, automaker). unless(sell, car, used).\n'


def sold(tmp_path, *words):
    f = tmp_path / 'facts.pl'
    facts = parse(*words) + 'action(0, 2, 0). hit(0, side, 4).'
    f.write_text(':- discontiguous word/5, link/4, hit/3, action/3, wants/4.\n'
                 + CARS.replace('[agent, source, destination]', '[place]').replace('[theme, agent]', '[agent]') + facts)
    done = subprocess.run(['swipl', '-q', '-g', "fallback_rules:answer(0, A, W), format('~w ~w', [A, W])",
                           '-t', 'halt', f'{HERE}/rules.pl', str(f)], capture_output=True, text=True)
    assert not done.stderr, done.stderr
    return done.stdout


def test_a_default_stays_an_assumption(tmp_path):
    assert sold(tmp_path, 'cars/car/NOUN/nsubjpass/2', 'are/be/AUX/auxpass/2', 'sold/sell/VERB/x/2',
                'in/in/ADP/prep/2', 'brazil/brazil/PROPN/pobj/3') == 'partial assumed(automaker)'


def test_used_cars_lose_the_default(tmp_path):
    words = ('used/used/ADJ/amod/1', 'cars/car/NOUN/nsubjpass/2', 'sold/sell/VERB/x/2',
             'in/in/ADP/prep/2', 'brazil/brazil/PROPN/pobj/3')
    assert sold(tmp_path, *words) == 'partial other_side_not_stated'


def test_a_named_seller_beats_the_default(tmp_path):
    words = ('cars/car/NOUN/nsubjpass/2', 'are/be/AUX/auxpass/2', 'sold/sell/VERB/x/2', 'in/in/ADP/prep/2',
             'brazil/brazil/PROPN/pobj/3', 'by/by/ADP/agent/2', 'dealers/dealer/NOUN/pobj/5')
    assert sold(tmp_path, *words) == 'partial other_kind(dealers)'


def test_the_type_on_the_right_settles_the_role(tmp_path):
    words = ('holden/holden/PROPN/nsubj/1', 'sold/sell/VERB/x/1', 'in/in/ADP/prep/1', '2010/2010/NUM/pobj/2',
             'across/across/ADP/prep/1', 'australia/australia/PROPN/pobj/4')
    f = tmp_path / 'facts.pl'
    f.write_text(':- discontiguous word/5, link/4.\n' + parse(*words) + 'type(0, 3, time). type(0, 5, place).')
    done = subprocess.run(['swipl', '-q', '-g', 'forall(role(0, 1, place, X, R), writeln(X-R))', '-t', 'halt',
                           f'{HERE}/rules.pl', str(f)], capture_output=True, text=True)
    assert (done.stdout, done.stderr) == ('5-clause\n', '')


def test_a_phrase_that_does_not_fit_is_passed_over(tmp_path):
    # The search is about Peru, and "in India" comes first.
    words = ('nike/nike/PROPN/nsubj/1', 'sponsors/sponsor/VERB/x/1', 'athletes/athlete/NOUN/dobj/1',
             'in/in/ADP/prep/1', 'india/india/PROPN/pobj/3', 'across/across/ADP/prep/1', 'peru/peru/PROPN/pobj/5')
    facts = (SEARCH.replace('[agent, source, destination]', '[place]').replace('[theme, agent]', '[agent]')
             + 'type(0, 4, place). type(0, 6, place). action(0, 1, 0). hit(0, side, 6).')
    f = tmp_path / 'facts.pl'
    f.write_text(':- discontiguous word/5, link/4, wants/4.\n' + facts.replace('asks(0, q).', 'asks(0, q).\n' + parse(*words)))
    done = subprocess.run(['swipl', '-q', '-g', "fallback_rules:answer(0, A, W), format('~w ~w', [A, W])",
                           '-t', 'halt', f'{HERE}/rules.pl', str(f)], capture_output=True, text=True)
    assert (done.stdout, done.stderr) == ('match [clause,name_on_trust]', '')


def test_a_suggestion_is_checked(tmp_path):
    words = ('nike/nike/PROPN/nsubj/1', 'promotes/promote/VERB/x/1', 'sponsorship/sponsorship/NOUN/dobj/1',
             'athletes/athlete/NOUN/dobj/1')
    facts = SEARCH + parse(*words) + 'action(0, 2, 0). hit(0, side, 0). suggests(0, attention, 2, 0).\n'
    for extra, want in (('', 'plain'), ('suggests(0, attention, 2, 3).', 'checked')):
        f = tmp_path / 'facts.pl'
        f.write_text(':- discontiguous word/5, link/4, hit/3, action/3, wants/4, suggests/4.\n' + facts + extra)
        done = subprocess.run(['swipl', '-q', '-g', "suggestion(0, attention, K), write(K)", '-t', 'halt',
                               f'{HERE}/rules.pl', str(f)], capture_output=True, text=True)
        assert (done.stdout, done.stderr) == (want, '')


def test_a_pronoun_falls_back_to_the_sentence_before():
    # Nadal won. He played. His sponsor paid.  "he" (2) is looked up through "Nadal" (0), "his" (4) through "he".
    lines = ['subject(0, 0, 0).', 'subject(0, 1, 2).', 'subject(0, 2, 5).', 'at(0, 0, 0).', 'at(0, 2, 1).', 'at(0, 4, 2).',
             'at(0, 5, 2).', 'pronoun(0, 2, he).', 'pronoun(0, 4, he).', 'type(0, 0, person).', 'number(0, 0, one).']
    got = pronoun_look.ask(lines, [(0, 2), (0, 4)][1:])
    assert got[0, 'fallback'] == 0 and (0, 'typed') not in got
    assert pronoun_look.ask(lines, [(0, 2)]) == {(0, w): 0 for w in pronoun_look.WAYS}
    assert pronoun_look.ask([x.replace('person', 'other') for x in lines], [(0, 2)]) == {(0, 'plain'): 0}


def test_the_object_comes_after_the_subject():
    # I (0) have a blue table (4). It (6) is my favorite.
    lines = ['subject(0, 0, 0).', 'object(0, 0, 4).', 'subject(0, 1, 6).', 'at(0, 0, 0).', 'at(0, 4, 0).', 'at(0, 6, 1).',
             'pronoun(0, 6, it).', 'type(0, 0, person).', 'type(0, 4, unknown).', 'number(0, 0, one).', 'number(0, 4, one).']
    assert pronoun_look.ask(lines, [(0, 6)]) == {(0, 'plain'): 0, (0, 'fallback'): 4, (0, 'by_type'): 4}


def test_the_sentence_picks_among_the_words_own_kinds(tmp_path, monkeypatch):
    (tmp_path / 'index.sense').write_text('star%1:17:00:: 1 1 20\nstar%1:18:00:: 2 2 3\nmoon%1:17:00:: 3 1 5\nactor%1:18:00:: 4 1 5\n')
    monkeypatch.setenv('WNDB', str(tmp_path))
    word_types.table.cache_clear()
    assert word_types.kind('actor') == 'person' and word_types.kind('star') == 'thing' and word_types.kind('zzz') is None
    assert context_types.vote([('he', .5), ('actors', .2), ('moon', .3)]) == {'person': .7, 'thing': .3}
    word_types.table.cache_clear()


def test_the_type_chooses_before_the_position():
    # The plan (0) helped Rabi (3). He (5) left.
    lines = ['noun(0, 0, 0).', 'noun(0, 0, 3).', 'subject(0, 0, 0).', 'subject(0, 1, 5).', 'at(0, 0, 0).', 'at(0, 3, 0).',
             'at(0, 5, 1).', 'pronoun(0, 5, he).', 'type(0, 0, thing).', 'type(0, 3, person).', 'number(0, 0, one).', 'number(0, 3, one).']
    assert pronoun_look.ask(lines, [(0, 5)])[0, 'by_type'] == 3


def test_a_strong_pronoun_link_corrects_a_name():
    rows = [([('he', 9, 'winsor', .45)], {'winsor': 'place'}),          # strong: a person after all
            ([('he', 1, 'october', .004)], {'october': 'time'}),        # the only noun around, but a weak link
            ([('it', 5, 'gavi', .3)], {'gavi': 'person'}), ([('he', 5, 'smith', .3)], {'smith': 'person'})]
    got = name_types.ask(rows)
    assert [x[:4] for x in got] == [(0, 'winsor', 'place', 'person'), (2, 'gavi', 'person', 'not_person')]
    assert all(x[4] > .9 for x in got)


def test_the_gate_is_the_one_that_was_learned():
    with open(f'{HERE}/run/type_conflicts.jsonl', encoding='utf-8') as f:
        rows = [r for r in map(json.loads, f) if r['set'] == 'fit']
    w = type_gate.fit(type_gate.logit(np.array([r['attention'] for r in rows])), np.array([r['link right'] for r in rows], float))
    with open(f'{HERE}/name_types.pl', encoding='utf-8') as f:
        assert f'gate({w[0]:.2f}, {w[1]:.2f}).' in f.read()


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
