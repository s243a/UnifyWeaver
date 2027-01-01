#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""One statement about how long something lasted, for each sentence that gives a length.

The verb is drawn among all clauses with a subject and a past form, and the number of years near any length of the sentence, whoever's it is.
So neither depends on what lengths.pl ties together.

  "Ann taught in Paris from 1982 to 1992 and was mayor from 1995 to 1999."  ->  "Ann was mayor for more than 7 years."
"""
import math
import re

import lengths

before = lengths.load('statements_of_dates', 'date_filter/statements')
digest, rng, together, nearest, steps, SIGN = before.digest, before.rng, before.together, before.nearest, before.steps, before.SIGN

CUT_SHORT = re.compile(r'\b(one|first|second|last|only|a|the|of)$', re.I)          # "She was one", from "one of the first women"


def limit(lo, hi, r):
    """(more or less, years): clearly on one side of this length, never near its ends. None if there is no whole number of years there."""
    way, above = r.choice(['more', 'less']), r.random() < .5
    if hi > 1e5 and above:                                                 # "for over ten years" has no upper end
        above = False
    n = math.ceil(max(hi * r.choice([1.3, 1.6, 2, 3]), hi + 1)) if above else math.floor(min(lo * r.choice([.75, .6, .5, .3]), lo - 1))
    return (way, n) if n >= 2 else None


def draw(doc, found, r):
    vs = [(v, c) for v in doc if v.pos_ in ('VERB', 'AUX') and not v.dep_.startswith('aux') for c in [before.clause(v)] if c and not CUT_SHORT.search(c)]
    if not vs or not found:
        return None
    v, c = r.choice(vs)
    some = limit(*r.choice(found)[1:3], r)
    if not some:
        return None
    way, n = some
    low = c if v.doc[before.subject(v).left_edge.i].ent_type_ or c.startswith('I ') else c[0].lower() + c[1:]
    when = f'for {way} than {n} years'
    return {'sentence': doc.text, 'verb': v.i, 'clause': c, 'when': when, 'statement': f'{c} {when}.', 'way': way, 'years': n, 'opposite': f'It was not {when} that {low}.'}


def fits(way, n, lo, hi):
    if way == 'more':
        return 'yes' if lo >= n else 'no' if hi <= n else 'unknown'
    return 'yes' if hi <= n else 'no' if lo >= n else 'unknown'


def rivals(doc, verb, found, way, n):
    """What can be told without rules about whose length it is.

    apart               the largest year of the sentence less the smallest
    all, near, walled   the lengths as lengths.pl reads them: do they agree; the nearest; the nearest when a comma, "and" and the like count as five words
    tree                the nearest along spaCy's links"""
    ys = [y for _, y in before.years(doc)]
    said = {p: fits(way, n, lo, hi) for p, lo, hi, *_ in found}

    def walls(i):
        a, b = sorted((i, verb))
        return b - a + 5 * sum(t.lower_ in before.WALLS for t in doc[a + 1:b])
    def faded(far):
        # the nearest length counts for less the farther it is
        return nearest(said, far) / (1 + min(map(far, said)) / 5)
    d = max(ys) - min(ys) if len(set(ys)) > 1 else None
    return {'apart': 0 if d is None else SIGN[fits(way, n, d, d)], 'all': together(said.values()), 'differ': len(set(said.values()) - {'unknown'}) == 2, 'near': nearest(said, lambda i: abs(i - verb)),
            'walled': nearest(said, walls), 'near_far': faded(lambda i: abs(i - verb)), 'walled_far': faded(walls),
            'tree': nearest(said, lambda i: steps(doc[i], doc[verb])), 'tree_far': faded(lambda i: 3 * steps(doc[i], doc[verb])), 'lengths': len(said)}
