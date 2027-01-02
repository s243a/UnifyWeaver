#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""One statement about a size, for each sentence that gives an amount with a unit.

The thing is drawn among the sentence's noun phrases and the number near any amount of the right kind, in another unit than the
sentence uses. So neither depends on whose amount amounts.pl thinks it is.

  "The chimney used by the units was 208 metres tall."  ->  "The chimney is more than 500 feet tall."
"""
import decimal
import hashlib
import math
import random
import re

LENGTH = {'metres': 1, 'kilometres': 1000, 'centimetres': .01, 'millimetres': .001, 'miles': 1609.344, 'feet': .3048, 'inches': .0254}
AREA = {'square kilometres': 1e6, 'square miles': 1609.344 ** 2, 'hectares': 1e4, 'acres': 4046.8564224, 'square metres': 1, 'square feet': .3048 ** 2}
MASS = {'kilograms': 1, 'pounds': .45359237, 'tonnes': 1000}
UNITS = {'length': LENGTH, 'area': AREA, 'mass': MASS}
TONS = {'tons': 1000}          # only for the converted statement, and never to ask in
TON = 907.18474, 1000, 1016.0469088
# units that amounts.pl finds too, but that no statement is asked in
ALSO = {'length': {'yards': .9144}, 'mass': {'short tons': TON[0], 'long tons': TON[2]},
        'area': {'square yards': .9144 ** 2, 'square inches': .0254 ** 2, 'square centimetres': 1e-4, 'square millimetres': 1e-6}}
CUES = {'height': r'\b(tall|high|height)\b', 'length': r'\b(long|length)\b', 'width': r'\b(wide|width)\b', 'depth': r'\b(deep|depth)\b', 'elevation': r'\b(elevation|altitude|sea level)\b'}
SAY = {'height': 'is {w} than {n} tall', 'length': 'is {w} than {n} long', 'width': 'is {w} than {n} wide', 'depth': 'is {w} than {n} deep', 'elevation': 'is {w} than {n} above sea level',
       'area': 'has an area of {w} than {n}', 'weight': 'weighs {w} than {n}'}
MANY = {'is ': 'are ', 'has ': 'have ', 'weighs ': 'weigh '}
MEASURES = re.compile(r'^(height|length|width|depth|elevation|altitude|area|weight|size|level|distance|total|footage|speed|capacity)s?$')
MARGIN, TIMES = .1, (.4, .6, .75, .85, 1.2, 1.35, 1.7, 2.5)
# how a sentence may write a unit, by how it is said here
WORDS = {w: u for u, ws in {'metres': 'm metre meter meters', 'kilometres': 'km kilometer kilometers kilometre', 'centimetres': 'cm centimeter centimeters centimetre', 'millimetres': 'mm millimeter millimeters millimetre',
                            'miles': 'mi mile', 'feet': 'ft foot', 'inches': 'inch', 'kilograms': 'kg kilogram kilogramme kilogrammes kilo kilos', 'pounds': 'lb lbs pound', 'tonnes': 'tonne', 'tons': 'ton', 'hectares': 'ha hectare',
                            'acres': 'acre', 'square kilometres': 'km2 km²', 'square metres': 'm2 m²'}.items() for w in ws.split()}


def digest(text):
    """The same for texts that differ only in white space, and the same as in ../date_filter/statements.py."""
    return hashlib.sha256(' '.join(text.split()).encode()).hexdigest()[:16]


def rounded(x, figures):
    return float(f'{x:.{figures}g}')


def show(x):
    """Never with an exponent."""
    return f'{x:,.0f}' if x == int(x) else f'{decimal.Decimal(repr(x)):f}'


def bounds(amounts, dim):
    """Every finite bound of every amount of this kind."""
    return [b for _, _, d, lo, hi, *_ in amounts if d == dim for b in (lo, hi) if 0 < b < math.inf]


def things(doc, skip):
    out = []
    for c in doc.noun_chunks:
        h = c.root
        if h.i in skip or h.pos_ not in ('NOUN', 'PROPN') or h.ent_type_ in ('DATE', 'QUANTITY', 'CARDINAL', 'PERCENT', 'MONEY', 'TIME') or len(c) > 7 or any(t.like_num for t in c) or MEASURES.match(h.lower_):
            continue
        text = re.sub(r'^(an?|its|his|her|their) ', 'the ', c.text, flags=re.I)
        if len(re.findall(r'[^\W\d_]', text)) > 1:
            out.append((h, text[0].upper() + text[1:]))
    return out


def said(doc):
    """The units that the sentence uses, as they are said here. A plain ton rules out tonnes too."""
    low = [t.lower_ for t in doc]
    out = {WORDS.get(w, w) for w in low}
    out |= {'square ' + WORDS.get(b, b) for a, b in [*zip(low, low[1:]), *zip(low, low[2:])] if a in ('square', 'sq', 'sq.')}
    return out | ({'tonnes'} if 'tons' in out else set())


def draw(doc, amounts, r):
    """amounts: from read.py, which only says what is an amount. None if the sentence gives no statement."""
    some = [a for a in amounts if a[2] in UNITS and bounds([a], a[2])]
    ts = things(doc, {i for f, e, *_ in amounts for i in range(f, e + 1)})
    if not some or not ts:
        return None
    f, e, dim, *_ = one = r.choice(some)
    props = {'area': ['area'], 'mass': ['weight']}.get(dim) or [p for p, c in CUES.items() if re.search(c, doc.text, re.I)]
    if not props:
        return None
    prop, (h, name), way, near = r.choice(props), r.choice(ts), r.choice(['more', 'less']), r.choice(bounds([one], dim)) * r.choice(TIMES)
    used = said(doc)
    units = [u for u, k in UNITS[dim].items() if u not in used and 2 <= near / k < 20000]
    if not units:
        return None
    u = r.choice(units)
    shown = rounded(near / UNITS[dim][u], 2)
    n = shown * UNITS[dim][u]
    if any(abs(n - b) < MARGIN * b for b in bounds(amounts, dim)):
        return None
    say = SAY[prop].format(w=way, n=f'{show(shown)} {u}')
    if h.tag_ in ('NNS', 'NNPS') and h.ent_type_ not in ('GPE', 'ORG', 'FAC', 'LOC'):
        say = re.sub('^(is |has |weighs )', lambda m: MANY[m[1]], say)
    return {'sentence': doc.text, 'thing': h.i, 'prop': prop, 'way': way, 'n': n, 'statement': f'{name} {say}.', 'size': f'{show(shown)} {u}', 'dim': dim}


def name_of(dim, k1, k2):
    """What the converter calls the unit that amounts.pl found, by its size. Every unit that amounts.pl can find has a name here, and anything else stops."""
    if k1 != k2:
        if (k1, k2) != (TON[0], TON[2]):
            raise ValueError('two sizes for one unit')
        return 'tons', TONS['tons']
    for u, k in {**UNITS[dim], **ALSO[dim]}.items():
        if math.isclose(k, k1, rel_tol=1e-9):
            return u, k
    raise ValueError(f'no name for a unit of {k1}')


def converted(x, amounts):
    """The statement in the unit of the amount of its kind nearest to the thing, the earlier of two equally near ones. It may not know which amount was drawn.
    None if the number, with its three figures, is then on another side of a bound for any ton that could be meant."""
    *_, k1, k2 = min((abs(f - x['thing']), f, e, k1, k2) for f, e, d, _, _, k1, k2 in amounts if d == x['dim'])
    u, k = name_of(x['dim'], k1, k2)
    n = rounded(x['n'] / k, 3)
    return x['statement'].replace(f"than {x['size']}", f'than {show(n)} {u}') if same_side(x, n, u, k, amounts) else None


def side(a, b):
    return (a > b) - (a < b)


def same_side(x, n, u, k, amounts):
    """Is the converted number strictly above or strictly below every bound, as the number itself is, whichever ton is meant? One meaning holds for the whole sentence."""
    for ton in TON:
        now = n * (ton if u == 'tons' else k)
        for _, _, d, lo, hi, k1, k2 in amounts:
            if d == x['dim']:
                for b, unit in ((lo, k1), (hi, k2)):
                    if 0 < b < math.inf and (side(x['n'], b) == 0 or side(now, b / unit * ton if k1 != k2 else b) != side(x['n'], b)):
                        return False
    return True


def swapped(statement):
    """ "More" for "less" before the number, and nothing else."""
    out, n = re.subn(r'\b(more|less)(?= than [\d.,]+ [a-z ]+\.$)', lambda m: {'more': 'less', 'less': 'more'}[m[1]], statement)
    if n != 1:
        raise ValueError(statement)
    return out


def rng(seed, text):
    return random.Random(f'{seed} {digest(text)}')
