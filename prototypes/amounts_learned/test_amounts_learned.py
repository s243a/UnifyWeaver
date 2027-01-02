# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""python -m pytest test_amounts_learned.py      # made-up sentences. Needs spaCy's en_core_web_md and swipl."""
import os
import shutil
import sys

import pytest

spacy = pytest.importorskip('spacy')
pytest.importorskip('en_core_web_md')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, f'{HERE}/../amounts')
import read  # noqa: E402

pytestmark = pytest.mark.skipif(not shutil.which('swipl'), reason='needs swipl')
OWNERS = {
    'The team recovered sediments to a depth of 12 m.': set(),             # not the size of the team
    'The lake has a sediment depth of 8 m.': {('lake', 'depth', 'subject')},
    'A layer of sand (1 mm thick) covers the floor.': {('layer', 'width', 'bracket'), ('layer', 'width', 'above')},
    'The tower is ∼20 m tall.': {('tower', 'height', 'subject')},
    'The tube has a diameter of 5 cm.': {('tube', 'diameter', 'subject')},
}


def test_whose_size_it_is(monkeypatch):
    monkeypatch.setattr(read, 'HERE', HERE)
    docs = list(spacy.load('en_core_web_md').pipe(OWNERS))
    got = [set() for _ in docs]
    for k, _, who, prop, _, _, rule in read.run('owners', docs):
        got[int(k)].add((who, prop, rule))
    assert dict(zip(OWNERS, got)) == OWNERS
