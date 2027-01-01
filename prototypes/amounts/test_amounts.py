# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""pytest test_amounts.py      made-up sentences only; needs swipl, and spaCy's en_core_web_md"""
import shutil

import pytest

import read

spacy = pytest.importorskip('spacy')
if not shutil.which('swipl') or not spacy.util.is_package('en_core_web_md'):
    pytest.skip('needs swipl and en_core_web_md', allow_module_level=True)
NLP = spacy.load('en_core_web_md')
MILE, FOOT, ACRE = 1609.344, .3048, 4046.8564
CASES = [('The river is 250 miles long.', 'river', 'length', 'more', 300e3, 'yes'),
         ('The river is 250 miles long.', 'river', 'length', 'less', 300e3, 'no'),
         ('The river, which is 250 miles long, flows past a 40-foot statue.', 'statue', 'length', 'more', 300e3, 'unknown'),
         ('The chimney used by the units was 208 metres tall.', 'chimney', 'height', 'more', 600 * FOOT, 'yes'),
         ('The chimney used by the units was 208 metres tall.', 'units', 'height', 'more', 600 * FOOT, 'unknown'),
         ('The chimney used by the units was 208 metres tall.', 'chimney', 'width', 'more', 600 * FOOT, 'unknown'),
         ('The dam had a maximum height of 65 metres (212 ft), with a crest length of 1.76 kilometres.', 'dam', 'height', 'less', 300 * FOOT, 'yes'),
         ('The dam had a maximum height of 65 metres (212 ft), with a crest length of 1.76 kilometres.', 'dam', 'length', 'more', MILE, 'yes'),
         ('The district covers approximately 131 square miles (340 km2).', 'district', 'area', 'more', 500e6, 'no'),
         ('The bridge is over 2 miles long.', 'bridge', 'length', 'less', 5000, 'unknown'),
         ('The company owned 1,500 acres.', 'company', 'area', 'more', 1000 * ACRE, 'unknown'),
         ('The building rises 12 floors and 157 feet (48 m) in height.', 'building', 'height', 'more', 57, 'no'),
         ('They sent 20 tons of aid.', 'aid', 'weight', 'less', 27000, 'yes')]


def test_answers():
    docs = [NLP(c[0]) for c in CASES]
    asked = [(k, next(t.i for t in d if t.lower_ == c[1]), *c[2:5]) for k, (d, c) in enumerate(zip(docs, CASES))]
    got = [r[1] for r in read.run('answers', docs, asked)]
    assert got == [c[5] for c in CASES]


def test_both_units_say_the_same():
    """Where a sentence gives an amount in two units, the second checks the conversion of the first."""
    for text in ['It is 53 km (33 mi) long.', 'It covers 1,500 acres (610 ha).', 'It weighs 2,032 kilograms (4,480 lb).', 'It is 200 feet (61 m) wide.']:
        a, b = [(float(r[4]) + float(r[5])) / 2 for r in read.run('amounts', [NLP(text)])]
        assert abs(a / b - 1) < .01, text


def test_converted_takes_the_nearest_amount():
    """It must not know which amount the number was drawn from."""
    import statements
    doc = NLP('The river is 250 miles long and passes a statue of 12 metres.')
    amounts = [(int(r[1]), int(r[2]), r[3], float(r[4]), float(r[5])) for r in read.run('amounts', [doc])]
    x = {'statement': 'The river is more than 980,000 feet long.', 'words': ['The river', 'feet'], 'n': 298704, 'dim': 'length'}
    assert statements.converted({**x, 'thing': 1}, doc, amounts) == 'The river is more than 190 miles long.'
    assert statements.converted({**x, 'thing': 9}, doc, amounts) == 'The river is more than 300,000 metres long.'
    assert statements.opposite('The river is more than 190 miles long.') == 'The river is less than 190 miles long.'
