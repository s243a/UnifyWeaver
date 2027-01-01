#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""One statement about a size, for each sentence that gives an amount with a unit.

The thing is drawn among the sentence's noun phrases and the number near any amount of the right dimension, in another unit
than the sentence uses. So neither depends on whose amount amounts.pl thinks it is.

  "The chimney used by the units was 208 metres tall."  ->  "The chimney is more than 500 feet tall."
"""
import re

LENGTH = {'metres': 1, 'kilometres': 1000, 'centimetres': .01, 'millimetres': .001, 'miles': 1609.344, 'feet': .3048, 'inches': .0254}
AREA = {'square kilometres': 1e6, 'square miles': 2589988.1, 'hectares': 1e4, 'acres': 4046.8564, 'square metres': 1, 'square feet': .09290304}
MASS = {'kilograms': 1, 'pounds': .45359237, 'tonnes': 1000}
UNITS = {'length': LENGTH, 'area': AREA, 'mass': MASS}
CUES = {'height': r'\b(tall|high|height)\b', 'length': r'\b(long|length)\b', 'width': r'\b(wide|width)\b', 'depth': r'\b(deep|depth)\b', 'elevation': r'\b(elevation|altitude|sea level)\b'}
MANY = {'is ': 'are ', 'covers ': 'cover ', 'weighs ': 'weigh '}
SAY = {'height': 'is {w} than {n} tall', 'length': 'is {w} than {n} long', 'width': 'is {w} than {n} wide', 'depth': 'is {w} than {n} deep', 'elevation': 'is {w} than {n} above sea level',
       'area': 'covers {w} than {n}', 'weight': 'weighs {w} than {n}'}


def rounded(x):
    """Two figures, as people say it."""
    return float(f'{x:.2g}')


def show(x):
    return f'{x:,.0f}' if x >= 10 or x == int(x) else f'{x:g}'


def things(doc, skip):
    out = []
    for c in doc.noun_chunks:
        h = c.root
        if h.i in skip or h.pos_ not in ('NOUN', 'PROPN') or h.ent_type_ in ('DATE', 'QUANTITY', 'CARDINAL', 'PERCENT', 'MONEY', 'TIME') or len(c) > 7 or any(t.like_num for t in c):
            continue
        if re.search(r'^(height|length|width|depth|elevation|altitude|area|weight|size|level|distance|total|speed|capacity)s?$', h.lower_):
            continue
        text = re.sub(r'^(an?|its|his|her|their) ', 'the ', c.text, flags=re.I)
        out.append((h, text[0].upper() + text[1:]))
    return out


def draw(doc, amounts, r):
    """amounts: [(first word, last word, dimension, low, high)] from amounts.pl, which only says what is an amount."""
    amounts = [a for a in amounts if a[2] in UNITS and a[4] != float('inf') and a[3] > 0]
    skip = {i for f, e, *_ in amounts for i in range(f, e + 1)}
    ts = things(doc, skip)
    if not amounts or not ts:
        return None
    f, e, dim, lo, hi = r.choice(amounts)
    props = {'area': ['area'], 'mass': ['weight']}.get(dim) or [p for p, c in CUES.items() if re.search(c, doc.text, re.I)]
    if not props:
        return None
    prop, (h, name), way = r.choice(props), r.choice(ts), r.choice(['more', 'less'])
    mid = (lo + hi) / 2 * r.choice([.4, .6, .75, .85, 1.2, 1.35, 1.7, 2.5])
    fits = [(u, k) for u, k in UNITS[dim].items() if 2 <= mid / k < 20000 and not re.search(rf'\b{u[:-1]}' if u != 'feet' else r'\b(feet|foot|ft)\b', doc.text)]
    if not fits:
        return None
    u, k = r.choice(fits)
    n = rounded(mid / k)
    # a thing without a name, and a number too close to any amount of the sentence to judge
    if len(re.findall(r'[^\W\d_]', name)) < 2 or any(d == dim and .9 * a <= n * k <= 1.1 * b for _, _, d, a, b in amounts):
        return None
    say = SAY[prop].format(w=way, n=show(n) + ' ' + u)
    if h.tag_ in ('NNS', 'NNPS') and h.ent_type_ not in ('GPE', 'ORG', 'FAC', 'LOC'):
        say = re.sub('^(is |covers |weighs )', lambda m: MANY[m[1]], say)
    own = next((t.text for t in reversed(list(doc[f:e + 1])) if t.is_alpha or '²' in t.text), '')
    return {'sentence': doc.text, 'thing': h.i, 'prop': prop, 'way': way, 'n': n * k, 'statement': f'{name} {say}.', 'words': [name, u],
            'dim': dim, 'amount': [f, e], 'own_unit': own}


WORDS = {'m': 'metres', 'metre': 'metres', 'meter': 'metres', 'meters': 'metres', 'km': 'kilometres', 'kilometer': 'kilometres', 'kilometers': 'kilometres', 'kilometre': 'kilometres',
         'cm': 'centimetres', 'centimeters': 'centimetres', 'centimeter': 'centimetres', 'centimetre': 'centimetres', 'mm': 'millimetres', 'millimeters': 'millimetres', 'mi': 'miles', 'mile': 'miles',
         'ft': 'feet', 'foot': 'feet', 'inch': 'inches', 'kg': 'kilograms', 'kilogram': 'kilograms', 'lb': 'pounds', 'lbs': 'pounds', 'pound': 'pounds', 'tons': 'tonnes', 'ton': 'tonnes', 'tonne': 'tonnes',
         'ha': 'hectares', 'hectare': 'hectares', 'acre': 'acres', 'km2': 'square kilometres', 'km²': 'square kilometres', 'm2': 'square metres', 'm²': 'square metres'}


def converted(x, doc, amounts):
    """The statement in the unit of the amount nearest to the thing, and "more" and "less" swapped. It may not know which amount was drawn. None without a unit that we can say."""
    near = sorted((abs(f - x['thing']), f, e) for f, e, d, *_ in amounts if d == x['dim'])
    for _, f, e in near:
        for t in reversed(list(doc[f:e + 1])):
            u = WORDS.get(t.lower_, t.lower_)
            if x['dim'] == 'area' and u in LENGTH:
                u = 'square ' + u
            if u in UNITS[x['dim']]:
                old = re.search(r'than (\S+ ' + x['words'][1] + ')', x['statement'])[1]
                return x['statement'].replace(f'than {old}', f"than {show(rounded(x['n'] / UNITS[x['dim']][u]))} {u}")
    return None


def opposite(statement):
    return re.sub(r'\b(more|less)(?= than [\d.,]+ \w+( \w+)*\.$)', lambda m: {'more': 'less', 'less': 'more'}[m[1]], statement)
