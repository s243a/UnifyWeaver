# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
import os
import shutil
import subprocess

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
pytestmark = pytest.mark.skipif(not shutil.which('swipl'), reason='needs swipl')


def prolog(goal, *files):
    p = subprocess.run(['swipl', '-q', '-f', 'none', '-g', goal, '-t', 'halt', *files], cwd=HERE, capture_output=True, text=True, timeout=300, stdin=subprocess.DEVNULL)
    return p.returncode, p.stdout, p.stderr


def says(goal, pattern, before='true'):
    code, out, err = prolog(f'{before}, forall({goal}, (print({pattern}), nl))', 'tolerance.pl')
    assert code == 0 and not err, err
    return out.splitlines()


def test_right_versions_pass_and_wrong_ones_fail():
    code, out, err = prolog('main', 'controls.pl')
    assert code == 0 and not err and out == open(f'{HERE}/controls.txt').read()
    rows = [x.split('\t') for x in out.splitlines()[:-1]]
    assert len(rows) == 20 and all((r[2] == 'right') == r[3].startswith('0 of ') for r in rows)


@pytest.mark.parametrize('v, way, n, want', [
    (400, 'more', 300, 'for-below(1r4)'),           # dot's case: strictly below 25%
    (310, 'more', 300, 'for-below(1r31)'),          # about 3.2%: "about 310" needs a tight reading
    (250, 'more', 300, 'against-upto(1r5)'),        # at exactly 20% the upper end is 300, and that isn't more than 300
    (300, 'more', 300, 'against-upto(0)'),
    (250, 'less', 300, 'for-below(1r5)'),
    (300, 'least', 300, 'for-upto(0)'),
])
def test_what_an_answer_withstands(v, way, n, want):
    assert says(f'withstands(both, {v}, {way}, {n}, G, L)', 'G-L') == [want]


def test_nearly():
    assert says('withstands(under, 300, more, 300, G, L)', 'G-L') == ['against-any']
    assert says('withstands(under, 400, more, 300, G, L)', 'G-L') == ['for-below(1r4)']


def test_no_tolerance_comes_with_the_file():
    assert says('(default_tolerance(A, B, C) ; assume(A, tolerance(B, C)))', 'A-B-C') == []
    assert says('answer(said(about, 400, length), more, 300, q, A)', 'A') == ['answer(insufficient,no_tolerance_declared,for-below(1r4))']
    assert says('answer(said(exactly, 400, length), more, 300, q, A)', 'A') == ['answer(for,hard,for-below(1r4))']


def test_the_word_has_to_be_known():
    assert says('answer(said(hardly, 400, length), more, 300, q, A)', 'A') == ['answer(insufficient,no_reading_for(hardly),none)']


def test_an_answer_that_needs_no_tolerance_still_says_what_it_rests_on():
    nearly = 'answer(said(nearly, 300, length), more, 300, q, answer(S, H, _))'
    assert says(nearly, 'S-H') == ['against-assumed(read_as(nearly,under),any_tolerance)']
    two = 'assertz(default_tolerance(nearly, length, relative(1 rdiv 10))), assertz(default_tolerance(nearly, length, relative(1 rdiv 20)))'
    assert says(nearly, 'S-H', two)[0].startswith('insufficient-differ(')
    for bad in ('relative(0)', 'relative(-1)', 'relative(0.1)'):
        code, _, err = prolog(f'assertz(default_tolerance(nearly, length, {bad})), {nearly}', 'tolerance.pl')
        assert code != 0 and 'rror' in err


def test_the_end_itself_is_unknown():
    for share, want in (('249 rdiv 1000', 'for'), ('1 rdiv 4', 'insufficient'), ('251 rdiv 1000', 'insufficient')):
        out, = says('answer(said(about, 400, length), more, 300, q, answer(S, _, _))', 'S', f'assertz(default_tolerance(about, length, relative({share})))')
        assert out == want


def test_a_float_or_a_size_of_nothing_is_an_error():
    for goal in ('withstands(both, 400.0, more, 300, _, _)', 'withstands(both, 0, more, 300, _, _)',
                 'assertz(default_tolerance(about, length, relative(0.1))), answer(said(about, 400, length), more, 300, q, _)',
                 'assertz(default_tolerance(about, length, relative(-1))), answer(said(about, 400, length), more, 300, q, _)'):
        code, out, err = prolog(goal, 'tolerance.pl')
        assert code != 0 and 'rror' in err


def test_todays_lengths_can_be_declared():
    """The margins inside ../how_long/lengths.pl, about/5, written as two rules. They are an example and no advice."""
    goal = ("assertz(word(0, 0, for, adp, prep, 0)), assertz(word(0, 1, about, adv, advmod, 0)), forall(( between(1, 40, K), E is K rdiv 2, "
            "member(P-T, [0-max(relative(1 rdiv 5), min(relative(1 rdiv 2), absolute(1))), 1-max(relative(1 rdiv 10), min(relative(1 rdiv 2), absolute(1 rdiv 2)))]) ), "
            "( F = 2, about(0, P, F, E, b(Lo, shut, Hi, shut)), share(T, E, X), abs(Lo - E*(1-X)) < 1.0e-9, abs(Hi - E*(1+X)) < 1.0e-9 )), writeln(same)")
    code, out, err = prolog(goal, '../how_long/lengths.pl', 'tolerance.pl')
    assert (code, out) == (0, 'same\n'), err
