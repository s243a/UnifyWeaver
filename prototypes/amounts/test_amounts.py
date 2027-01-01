# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""pytest test_amounts.py      made-up sentences only; needs swipl, and spaCy's en_core_web_md"""
import shutil

import pytest

import read
import statements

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
    assert [a for a, _ in read.answers(docs, asked)] == [c[5] for c in CASES]


def test_both_units_say_the_same():
    """Where a sentence gives an amount in two units, the second checks the conversion of the first."""
    for text in ['It is 53 km (33 mi) long.', 'It covers 1,500 acres (610 ha).', 'It weighs 2,032 kilograms (4,480 lb).', 'It is 200 feet (61 m) wide.']:
        a, b = [(x[3] + x[4]) / 2 for x in read.amounts([NLP(text)])[0]]
        assert abs(a / b - 1) < .01, text


@pytest.mark.parametrize('text, least, most', [
    ('It weighs 10 tonnes.', 9700, 10300), ('It weighs 10 metric tons.', 9700, 10300), ('It weighs 10 short tons.', 9071.8474 * .97, 9071.8474 * 1.03),
    ('It weighs 10 long tons.', 10160.469088 * .97, 10160.469088 * 1.03), ('It weighs 10 tons.', 9071.8474 * .97, 10160.469088 * 1.03),
    ('It weighs over 10 kg.', 10, float('inf')), ('It weighs at least 10 kg.', 10, float('inf')), ('It weighs no less than 10 kg.', 10, float('inf')),
    ('It weighs up to 10 kg.', 0, 10), ('It weighs no more than 10 kg.', 0, 10), ('It weighs less than 10 kg.', 0, 10), ('It weighs nearly 10 kg.', 9, 10), ('It weighs about 10 kg.', 9, 11),
    ('It weighs 10 to 20 kg.', 9.7, 20.6), ('It weighs between 10 and 20 kg.', 9.7, 20.6), ('It is 2 miles long.', 2 * MILE * .97, 2 * MILE * 1.03), ('It covers 3 square miles.', 3 * MILE ** 2 * .97, 3 * MILE ** 2 * 1.03)])
def test_bounds(text, least, most):
    (_, _, _, lo, hi, *_), = read.amounts([NLP(text)])[0]
    assert (lo, hi) == (pytest.approx(least), pytest.approx(most))


@pytest.mark.parametrize('text', ['It sailed 20 nautical miles.', 'It carried 12 million tonne-kilometres.', 'It holds 30 cubic metres.', 'It pushes with 500 pounds-force.'])
def test_no_amounts(text):
    assert read.amounts([NLP(text)]) == [[]]


def made(text, thing, prop, way, n, unit, dim):
    """(a statement as draw() makes it, doc, amounts)"""
    doc = NLP(text)
    t = next(t for t in doc if t.lower_ == thing)
    size = f'{statements.show(n)} {unit}'
    return {'thing': t.i, 'n': n * statements.UNITS[dim][unit], 'size': size, 'dim': dim,
            'statement': f"The {thing} {statements.SAY[prop].format(w=way, n=size)}."}, doc, read.amounts([doc])[0]


def test_converted_takes_the_nearest_amount():
    """It must not know which amount the number was drawn from."""
    text = 'The river is 250 miles long and passes a statue of 12 metres.'
    x, doc, amounts = made(text, 'river', 'length', 'more', 980000, 'feet', 'length')
    assert statements.converted(x, doc, amounts) == 'The river is more than 186 miles long.'
    x, doc, amounts = made(text, 'statue', 'length', 'more', 980000, 'feet', 'length')
    assert statements.converted(x, doc, amounts) == 'The statue is more than 299,000 metres long.'
    assert statements.converted({**x, 'drawn from': 1, 'owner': 3}, doc, amounts) == statements.converted(x, doc, amounts)


def test_plain_tons():
    """The converted statement says tons, counts one as 1,000 kg, and stays on its side whichever ton is meant."""
    for n in (18000, 30000):
        x, doc, amounts = made('The ship carried 12 tons of rice.', 'rice', 'weight', 'less', n, 'pounds', 'mass')
        assert statements.converted(x, doc, amounts) == f'The rice weighs less than {n * .45359237 / 1000:.3g} tons.'
    for way, text in (('metric', 'tonnes'), ('short', 'pounds')):
        x, doc, amounts = made(f'The ship carried 12 {way} tons of rice.', 'rice', 'weight', 'less', 9000, 'kilograms', 'mass')
        assert statements.converted(x, doc, amounts).endswith(f'{text}.')


def test_another_side_stops():
    x, doc, amounts = made('The river is 251 miles long.', 'river', 'length', 'more', 300, 'kilometres', 'length')
    x['n'] = amounts[0][3] * 1.0001
    with pytest.raises(ValueError):
        statements.converted(x, doc, amounts)


def test_swapped_changes_one_word():
    assert statements.swapped('Less Road, more or less, is more than 1,190 miles long.') == 'Less Road, more or less, is less than 1,190 miles long.'
    with pytest.raises(ValueError):
        statements.swapped('The river is long.')


def test_draw():
    """Another unit than the sentence uses, never plain tons, and a tenth clear of every bound."""
    texts = ['The chimney near the old mill was 208 metres (682 ft) tall.', 'The ship carried 12 tons of rice to the port.', 'The park covers over 30 hectares near the lake.', 'The wolves of the valley weigh 30 to 50 kg.']
    docs, seen = [NLP(t) for t in texts], set()
    for doc, amounts in zip(docs, read.amounts(docs)):
        for k in range(60):
            x = statements.draw(doc, amounts, statements.rng(k, doc.text))
            if x:
                unit = x['size'].split(' ', 1)[1]
                assert unit not in statements.said(doc) and unit != 'tons'
                assert all(abs(x['n'] - b) >= .1 * b for b in statements.bounds(amounts, x['dim']))
                assert x['statement'].count(x['size']) == 1
                statements.converted(x, doc, amounts), statements.swapped(x['statement'])
                seen.add((doc.text, x['way']))
    assert len(seen) == 8
