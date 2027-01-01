# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
import os
import random
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import arms  # noqa: E402
import lengths  # noqa: E402
import practice  # noqa: E402
import statements  # noqa: E402


@pytest.fixture(scope='module')
def nlp():
    return pytest.importorskip('spacy').load('en_core_web_md')


def asked(nlp, text, verb, way, n):
    d = nlp(text)
    return lengths.answers([d], [(0, next(t.i for t in d if t.text == verb), way, n)])[0][0]


@pytest.mark.parametrize('text, verb, way, n, answer', [
    ('Ann taught in Paris from 1982 to 1992 and was mayor from 1995 to 1999.', 'taught', 'more', 7, 'yes'),
    ('Ann taught in Paris from 1982 to 1992 and was mayor from 1995 to 1999.', 'was', 'more', 7, 'no'),
    ('He was mayor for more than twenty-five years.', 'was', 'more', 20, 'yes'),
    ('He was mayor for more than twenty-five years.', 'was', 'more', 40, 'unknown'),
    ('He was mayor for more than twenty-five years.', 'was', 'less', 10, 'no'),
    ('The mill was built in 1950 and sold in 1960.', 'sold', 'more', 5, 'unknown'),
    ('The Viking was a truck produced by Volvo from 1953 to 1973.', 'was', 'more', 9, 'yes'),
    ('He led the party (1950–1957) in the south.', 'led', 'more', 12, 'no')])
def test_whose_length(nlp, text, verb, way, n, answer):
    assert asked(nlp, text, verb, way, n) == answer


def test_what_is_no_length(nlp):
    for text in ('Lee (1878–1913) was a physicist.', 'He scored twice in the 2011–12 season.', 'The mill was built in 1950 and sold in 1960.'):
        assert lengths.lengths([nlp(text)]) == [[]]


def test_the_limit_is_never_near_the_length():
    for k in range(500):
        way, n = statements.limit(9.0, 11.0, random.Random(k)) or ('more', 2)
        assert way in ('more', 'less') and (n <= 8 or n >= 12)
        said = statements.limit(20., 1e6, random.Random(k))
        assert said[1] < 20


def test_practice_is_what_is_written_down(capsys):
    practice.main()
    with open(f'{practice.HERE}/run/practice.txt') as f:
        assert capsys.readouterr().out == f.read()


def test_no_arm_sees_the_readers():
    x = practice.rows()[0]
    assert all(arms.features(x, a) == arms.features({**x, 'A': 'broken', 'B': 'no', 'right': not x['right']}, a) for a in arms.ARMS)
