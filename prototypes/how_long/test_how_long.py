# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
import math
import os
import random
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import arms  # noqa: E402
import lengths  # noqa: E402
import practice  # noqa: E402
import statements  # noqa: E402

ANN = 'Ann taught in Paris from 1982 to 1992 and was mayor from 1995 to 1999.'


@pytest.fixture(scope='module')
def nlp():
    return pytest.importorskip('spacy').load('en_core_web_md')


def found(nlp, text):
    return lengths.lengths([nlp(text)])[0]


def asked(nlp, text, verb, way, n):
    d = nlp(text)
    return lengths.answers([d], [(0, next(t.i for t in d if t.text == verb), way, n)])[0][0]


@pytest.mark.parametrize('text, verb, way, n, answer', [
    (ANN, 'taught', 'more', 7, 'yes'), (ANN, 'was', 'more', 7, 'no'),
    ('He was mayor for more than twenty-five years.', 'was', 'more', 20, 'yes'),
    ('He was mayor for more than twenty-five years.', 'was', 'more', 25, 'yes'),
    ('He was mayor for more than twenty-five years.', 'was', 'more', 40, 'unknown'),
    ('He was mayor for more than twenty-five years.', 'was', 'less', 25, 'no'),
    ('He was mayor for at least ten years.', 'was', 'more', 10, 'unknown'),
    ('He was mayor for at least ten years.', 'was', 'less', 10, 'no'),
    ('He was mayor for less than ten years.', 'was', 'less', 10, 'yes'),
    ('He was mayor for no more than ten years.', 'was', 'more', 10, 'no'),
    ('He was mayor for not more than ten years.', 'was', 'less', 10, 'unknown'),
    ('He was mayor for at most ten years.', 'was', 'less', 12, 'yes'),
    ('He was mayor for no less than ten years.', 'was', 'more', 8, 'yes'),
    ('He was mayor for not less than ten years.', 'was', 'less', 10, 'no'),
    ('He was mayor for less than ten years.', 'was', 'more', 5, 'unknown'),
    ('The mill was built in 1950 and sold in 1960.', 'sold', 'more', 5, 'unknown'),
    ('The Viking was a truck produced by Volvo from 1953 to 1973.', 'was', 'more', 9, 'yes'),
    ('He led the party (1950–1957) in the south.', 'led', 'more', 12, 'no')])
def test_whose_length(nlp, text, verb, way, n, answer):
    assert asked(nlp, text, verb, way, n) == answer


def test_no_length_gets_lost(nlp):
    x = found(nlp, 'He led it (1950–1957, 1960–1971) and for ten years after.')
    assert [(round(a), round(b)) for _, (a, _, b, _), _ in x] == [(6, 8), (10, 12), (9, 11)]


def test_what_is_no_length(nlp):
    for text in ('Lee (1878–1913) was a physicist.', 'He scored twice in the 2011–12 season.', 'The mill was built in 1950 and sold in 1960.'):
        assert found(nlp, text) == []
    assert len(found(nlp, 'The company (1878–1913) was a maker of boots.')) == 1          # a bracket that isn't clearly a life stays


def test_lengths_are_those_of_the_calendar(nlp):
    import datetime
    (_, (lo, lo_out, hi, hi_out), _), = found(nlp, 'He ruled from 3 March 1950 to 28 February 1961.')
    days = (datetime.date(1961, 2, 28) - datetime.date(1950, 3, 3)).days
    assert lo * 365.2425 == pytest.approx(days - 1) and hi * 365.2425 == pytest.approx(days + 1) and not lo_out and not hi_out


def test_both_languages_agree_on_what_fits(nlp):
    for text in ('He led it from 1950 to 1960.', 'He led it for over ten years.', 'He led it for under ten years.', 'He led it for at least ten years.', 'He led it for almost ten years.', 'He led it for ten years.', 'He led it for at most ten years.', 'He led it for up to ten years.',
                 'He led it for no more than ten years.', 'He led it for not more than ten years.', 'He led it for no less than ten years.', 'He led it for not less than ten years.'):
        d = nlp(text)
        (_, x, _), = lengths.lengths([d])[0]
        every = [(way, n) for way in ('more', 'less') for n in range(2, 16)]
        assert [a for a, _ in lengths.answers([d], [(0, 1, *e) for e in every])] == [statements.fits(*e, x) for e in every]


def test_exactly_as_long_is_neither():
    ten = (10., False, 10., False)
    assert [statements.fits(w, 10, ten) for w in ('more', 'less')] == ['no', 'no']
    assert statements.fits('more', 10, (10., True, math.inf, True)) == 'yes' and statements.fits('more', 10, (10., False, math.inf, True)) == 'unknown'
    assert statements.fits('less', 10, (0., True, 10., True)) == 'yes' and statements.fits('less', 10, (0., True, 10., False)) == 'unknown'


def test_the_number_is_clear_of_every_length():
    some = [(3, (9., False, 11., False), 'from_to'), (9, (3., False, 5., False), 'from_to'), (20, (20., True, math.inf, True), 'for')]
    drawn = {statements.limit(some, random.Random(k)) for k in range(2000)} - {None}
    assert drawn and all(not (2.5 < n < 5.5 or 8.5 < n < 11.5 or n == 20) for _, n in drawn)


def test_two_lengths_at_one_word_both_count():
    said, far = statements.nearest([(3, 'yes'), (3, 'no')], lambda p: p)
    assert (said, far) == (0, 3)


def test_practice_is_what_is_written_down(capsys):
    practice.main()
    with open(f'{practice.HERE}/run/practice.txt') as f:
        assert capsys.readouterr().out == f.read()


def test_no_arm_sees_the_readers():
    x = practice.rows()[0]
    assert all(arms.features(x, a) == arms.features({**x, 'A': 'broken', 'B': 'no', 'right': not x['right']}, a) for a in arms.ARMS)
