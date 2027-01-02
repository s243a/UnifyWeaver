# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Prolog's table and readings on made-up words. Needs swipl only."""
import json
import os
import shutil
import subprocess

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
pytestmark = pytest.mark.skipif(not shutil.which('swipl'), reason='needs swipl')
TANKS = [['the', [['det', 1]]], ['fuel', [['noun', 1]]], ['tanks', [['noun', .9], ['verb(pres)', .1]]], ['leaked', [['verb(past)', .8], ['verb(part)', .2]]]]
BUILT = [['it', [['pron', 1]]], ['was', [['be(past)', 1]]], ['built', [['verb(past)', .7], ['verb(part)', .3]]]]


def ask(sentence, *args):
    r = subprocess.run(['swipl', '-q', '-g', 'main', '-t', 'halt', f'{HERE}/table.pl', '--', *args], input=json.dumps(sentence) + '\n', capture_output=True, text=True, timeout=60)
    assert not r.returncode and not r.stderr, r.stderr
    return json.loads(r.stdout)


def test_the_strongest_reading_and_the_nouns():
    acts, nouns = ask(TANKS)
    assert [a[1:4] for a in acts] == [[4, 3, 'none']]
    assert [n[0] for n in nouns] == [3]


def test_readings_say_what_they_rest_on():
    alone = [*TANKS[:3], ['.', [['stop', 1]]]]
    assert not ask(TANKS[:2])[0] and [r[1] for r in ask(alone, 'readings')] == [3]     # "the fuel tanks." with a verb
    for r in ask(TANKS, 'readings') + ask(alone, 'readings'):
        assert r[4] <= min(s for _, _, s in r[5]) + 1e-9
        assert r[1] in [i for i, _, _ in r[5]]


CAT = [['the', [['det', 1]]], ['cat', [['noun', 1]]], ['that', [['rel', 1]]], ['chased', [['verb(past)', .6], ['noun', .4]]], ['the', [['det', 1]]], ['dog', [['noun', 1]]],
       ['was', [['be(past)', 1]]], ['old', [['adj', 1]]]]


def test_a_skipped_clause_leaves_its_cap():
    some = [r for r in ask(CAT, 'readings') if r[1:4] == [7, 2, 8]]
    assert some and all(r[4] == pytest.approx(min(s for _, _, s in r[5])) for r in some)
    assert any([0, 'skipped', pytest.approx(.6)] in r[5] for r in some)


def test_after_a_helper_the_past_form_counts_too():
    r, = [r for r in ask(BUILT, 'readings') if r[0] == 'passive']
    assert [s for i, c, s in r[5] if c == 'verb(part)'] == [pytest.approx(1.0)]
