# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
import os
import shutil
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
pytestmark = pytest.mark.skipif(not shutil.which('swipl'), reason='needs swipl')


def own(name):
    """cases and read are names that other prototypes use too."""
    import importlib.util
    for other in ('read', 'cases'):
        sys.modules.pop(other, None)
    sys.path.insert(0, HERE)
    spec = importlib.util.spec_from_file_location(name, f'{HERE}/{name}.py')
    out = sys.modules[name] = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(out)
    return out


def prolog(goal):
    p = subprocess.run(['swipl', '-q', '-f', 'none', '-g', goal, '-t', 'halt', 'occurrences.pl'], cwd=HERE, capture_output=True, text=True, timeout=60, stdin=subprocess.DEVNULL)
    assert p.returncode == 0 and not p.stderr, p.stderr
    return p.stdout.split()


def test_right_rules_pass_and_wrong_ones_fail():
    cases = own('cases')
    rows = cases.cases()
    for v in cases.VERSIONS:
        bad = [r for r, got in zip(rows, cases.answers(v)) if got[0] != r[5]]
        assert (bad == []) == (v == 'right'), (v, bad)


def test_the_written_output_is_this_one(capsys):
    own('cases').main()
    assert capsys.readouterr().out == open(f'{HERE}/cases.txt').read()


def test_the_cases_are_as_spacy_reads_them():
    spacy = pytest.importorskip('spacy')
    if not spacy.util.is_package('en_core_web_md') or spacy.util.get_package_version('en_core_web_md') != '3.8.0':
        pytest.skip('needs en_core_web_md 3.8.0')
    assert ''.join(own('cases').parse()) == open(f'{HERE}/cases.pl').read()


def test_a_mark_does_what_the_question_says():
    """Two made-up policies for the same mark. None comes with the rules."""
    declare = "assertz(mark_policy(when, reported, use)), assertz(mark_policy(who_did, reported, hold)), assertz(mark_policy(when, denied, turn))"

    def after(question, mark, state):
        return prolog(f'{declare}, marked_answer({question}, {mark}, {state}, x, S, W), writeq(S), nl, writeq(W)')
    assert after('when', 'reported', 'for') == ['for', 'x']
    assert after('who_did', 'reported', 'for') == ['silent', 'held(reported)']
    assert after('when', 'denied', 'for')[0] == 'against'             # "did not open in 2015", asked about 2015
    assert after('when', 'denied', 'against')[0] == 'silent'          # and about 2018
    assert after('who_did', 'denied', 'for') == ['silent', 'no_policy(denied)']
    assert after('who_did', 'claimed', 'against') == ['against', 'x']


def test_no_policy_and_no_identity_come_with_the_rules():
    assert prolog('( ( mark_policy(_, _, _) ; same_event(_, _, _) ) -> writeln(some) ; writeln(none) )') == ['none']


def test_nothing_is_not_a_no():
    assert prolog('( all_are(no, [], _) -> writeln(no) ; writeln(nothing) ), verdict(any, [], S, _), writeln(S), verdict(this, [], T, _), writeln(T)') == ['nothing', 'silent', 'silent']
