# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
import os
import shutil
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))


@pytest.mark.skipif(not shutil.which('swipl'), reason='needs swipl')
def test_right_versions_pass_and_wrong_ones_fail():
    p = subprocess.run(['swipl', '-q', '-g', 'main', '-t', 'halt', f'{HERE}/controls.pl'], capture_output=True, text=True, timeout=120, stdin=subprocess.DEVNULL)
    assert p.returncode == 0 and not p.stderr and p.stdout == open(f'{HERE}/controls.txt').read()
    rows = [x.split('\t') for x in p.stdout.splitlines()[:-1]]
    assert len(rows) == 28 and all((r[2] == 'right') == r[3].startswith('0 of ') for r in rows)


@pytest.mark.skipif(not shutil.which('swipl'), reason='needs swipl')
def test_marks_and_witnesses():
    spacy = pytest.importorskip('spacy')
    if not spacy.util.is_package('en_core_web_md'):
        pytest.skip('needs en_core_web_md')
    sys.path.insert(0, f'{HERE}/beside')
    import marks
    import others
    nlp = spacy.load('en_core_web_md')
    docs = [nlp(t) for t in ('The river may be 400 km long.', 'Dell refused to buy Apple.', 'Dell bought Apple.', 'Dell wanted to buy Apple.')]
    assert [m[1:] for m in marks.marks(docs, [(0, 3), (1, 3), (2, 1), (3, 3)])] == [('none', 'supposed'), ('neg', 'denied'), ('pos', 'claimed'), ('none', 'aimed')]
    # Two events under one verb: both signs are found, where today's rules show one answer.
    doc = nlp('The choirs sang in Oslo in 1999 and again in 2012.')
    (answer, found), = others.witnesses('dates', [doc], [(0, f'2, {1999 * 372 + 1}, {1999 * 372 + 372}')])
    assert answer == 'yes' and {x for _, x in found} == {'yes', 'no'}
