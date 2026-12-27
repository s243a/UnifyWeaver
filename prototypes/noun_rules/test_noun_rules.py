# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
import hashlib
import json
import os
import re
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))


def parse(*words):
    """word/lemma/POS/link/head for each word."""
    out = []
    for i, w in enumerate(words):
        text, lemma, pos, link, head = w.split('/')
        out.append(f"word(0, {i}, '{text}', '{lemma}', '{pos}').")
        if int(head) != i:
            out.append(f"link(0, {i}, {link}, {head}).")
    return '\n'.join(out) + '\n'


def answer(tmp_path, facts, search):
    f = tmp_path / 'facts.pl'
    f.write_text(':- discontiguous word/5, link/4, hit/3, action/3, wants/4.\n' + search + facts)
    done = subprocess.run(['swipl', '-q', '-g', "fallback_rules:answer(0, A, W), format('~w ~w', [A, W])",
                           '-t', 'halt', f'{HERE}/rules.pl', str(f)], capture_output=True, text=True)
    assert not done.stderr, done.stderr
    return done.stdout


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


def test_the_actions_are_new():
    code = "import pairs, json; print(json.dumps(sorted(pairs.NEW)))"      # pairs.py changes relations.py's tables, so not in this process
    new = set(json.loads(subprocess.run([sys.executable, '-c', code], cwd=HERE, capture_output=True, text=True, check=True).stdout))
    old = {r['relation'] for n in ('test', 'practice') for r in json.load(open(f'{HERE}/../who_did_what/{n}.json'))}
    rows = json.load(open(f'{HERE}/pairs.json'))
    assert len(new) == 30 and not new & old and {r['relation'] for r in rows} <= new
    assert all(re.match(r['anchor'], r['x'], re.I) for r in rows)


def test_the_result_follows_from_the_answers():
    rows = json.load(open(f'{HERE}/run/answers.json'))
    noun = [r for r in rows if r['noun']]
    one, rest = [r for r in noun if r['label'] == 'one'], [r for r in noun if r['label'] == 'neither']
    assert [(sum(r[n] == r['way'] for r in one), sum(r[n] == -r['way'] for r in one), sum(r[n] != 0 for r in rest)) for n in ('old', 'new')] == [(4, 0, 8), (12, 0, 27)]
    frozen = json.load(open(f'{HERE}/frozen.json'))['texts']
    assert {(r['pair'], r['sentence']) for r in rows} == {(p, s) for p, some in frozen.items() for s in some}


def test_the_rules_are_the_measured_ones_and_the_default_is_unchanged():
    frozen = json.load(open(f'{HERE}/frozen.json'))['files']
    for name, path in (('new rules.pl', f'{HERE}/rules.pl'), ('old rules.pl', f'{HERE}/../fallback_rules/rules.pl')):
        assert hashlib.sha256(open(path, 'rb').read()).hexdigest() == frozen[name], name


def test_the_recorded_run_is_the_one_in_the_receipt():
    for name, want in json.load(open(f'{HERE}/receipt.json')).items():
        assert hashlib.sha256(open(f'{HERE}/{name}', 'rb').read()).hexdigest() == want, name


def test_other_votes_with_the_same_sentences_are_refused(tmp_path):
    votes = json.load(open(f'{HERE}/run/votes.json'))
    first = next(iter(votes['A']))
    votes['A'][first] = 'by' if votes['A'][first] != 'by' else 'to'
    (tmp_path / 'votes.json').write_text(json.dumps(votes, indent=0))
    done = subprocess.run([sys.executable, f'{HERE}/check.py', 'score', str(tmp_path), str(tmp_path / 'votes.json'), str(tmp_path / 'out.json')],
                          capture_output=True, text=True)
    assert done.returncode and 'not the recorded votes.json' in done.stderr and not (tmp_path / 'out.json').exists()
