# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import arms  # noqa: E402
import lasted  # noqa: E402

# "He won in 1974 and 1977": spaCy hangs the second year on the first.
FACTS = """word(0, 0, 'he', pron, 'nsubj', 1).
word(0, 1, 'won', verb, 'root', 1).
word(0, 2, 'in', adp, 'prep', 1).
word(0, 3, '1974', num, 'pobj', 2).
word(0, 4, 'and', cconj, 'cc', 3).
word(0, 5, '{}', num, 'conj', 3).
ask(0, 0, 1, {}, {}).
"""


def prolog(tmp_path, last, a, b):
    (tmp_path / 'f.pl').write_text(FACTS.format(last, a * 372 + 1, b * 372 + 372))
    return subprocess.run(['swipl', '-q', '-g', 'run', '-t', 'halt', f'{HERE}/events.pl', '--', str(tmp_path / 'f.pl')], capture_output=True, text=True, timeout=60).stdout.split('\t')[1]


def test_a_list_of_dates(tmp_path):
    assert prolog(tmp_path, 1977, 1977, 1977) == 'yes'
    assert prolog(tmp_path, 1977, 1974, 1974) == 'yes'
    assert prolog(tmp_path, 1977, 1980, 1985) == 'no'


def test_no_arm_sees_the_readers_but_assisted():
    row = {'asked': 1., 'model': [1., 2.], 'cosine': .5, 'years': 'yes', 'found': 'yes', 'near': 1, 'event': 'no', 'truth': 'yes'}
    for a in arms.ARMS:
        assert (arms.signs(row, a) != arms.signs({**row, 'truth': 'no'}, a)) == (a == 'assisted')


def test_how_long():
    said = list(lasted.statements([{'sentence': 'He led it from 1950 to 1960.', 'clause': 'He led it'}, {'sentence': 'He led it from 1950 to 1952.', 'clause': 'He led it'}]))
    assert [(s[1], s[2]) for s in said] == [('He led it for more than 5 years.', True), ('He led it for more than 20 years.', False),
                                           ('He led it for less than 20 years.', True), ('He led it for less than 5 years.', False)]
