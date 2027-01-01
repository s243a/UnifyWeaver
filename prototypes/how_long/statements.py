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
digest, rng, together, steps, SIGN, WALLS = before.digest, before.rng, before.together, before.steps, before.SIGN, before.WALLS
CUT_SHORT = re.compile(r'\b(one|first|second|last|only|a|the|of)$', re.I)          # "She was one", from "one of the first women"
TRIES, CLEAR = 40, .5


def clauses(doc):
    return [(v, c) for v in doc if v.pos_ in ('VERB', 'AUX') and not v.dep_.startswith('aux') for c in [before.clause(v)] if c and not CUT_SHORT.search(c)]


def near_an_end(n, length):
    """Is the number of years within half a year of what this length may be? Every length of the sentence must be clear of it, not only the one drawn."""
    lo, out, hi, _ = length
    if hi == math.inf:
        return abs(n - lo) < CLEAR
    return abs(n - hi) < CLEAR if out and lo == 0 else lo - CLEAR < n < hi + CLEAR          # "under ten years" may be any length below


def limit(found, r):
    """(more or less, years), a quarter or more and a year or more away from one length of the sentence. None if no such number is clear of them all."""
    for _ in range(TRIES):
        (lo, _, hi, _), way, above = r.choice(found)[1], r.choice(['more', 'less']), r.random() < .5
        if above and hi == math.inf or not above and lo == 0:
            continue
        n = math.ceil(max(hi * r.choice([1.3, 1.6, 2, 3]), hi + 1)) if above else math.floor(min(lo * r.choice([.75, .6, .5, .3]), lo - 1))
        if n >= 2 and not any(near_an_end(n, x[1]) for x in found):
            return way, n
    return None


def draw(doc, found, r):
    vs = clauses(doc)
    some = limit(found, r) if vs and found else None
    if not some:
        return None
    (v, c), (way, n) = r.choice(vs), some
    low = c if v.doc[before.subject(v).left_edge.i].ent_type_ or c.startswith('I ') else c[0].lower() + c[1:]
    when = f'for {way} than {n} years'
    return {'sentence': doc.text, 'verb': v.i, 'clause': c, 'when': when, 'statement': f'{c} {when}.', 'way': way, 'years': n, 'opposite': f'It was not {when} that {low}.'}


def fits(way, n, length):
    """As in lengths.pl. Both words are strict."""
    lo, lo_out, hi, hi_out = length
    if way == 'more':
        return 'yes' if lo > n or lo == n and lo_out else 'no' if hi <= n else 'unknown'
    return 'yes' if hi < n or hi == n and hi_out and hi < math.inf else 'no' if lo >= n else 'unknown'


def nearest(said, far):
    """(the answer of the nearest length, how far it is). Two that are equally near and differ give 0."""
    if not said:
        return 0, 0
    least = min(far(p) for p, _ in said)
    return together([a for p, a in said if far(p) == least]), least


def rivals(doc, verb, found, way, n):
    """What can be told without rules about whose length it is.

    apart               the largest year of the sentence less the smallest
    all, near, walled   the lengths as lengths.pl reads them: do they agree; the nearest; the nearest when a comma, "and" and the like count as five words.
                        near_far and walled_far count for less the farther it is
    inside, none_inside, inside_far   the nearest length between the same commas, "and" and the like as the verb; whether there is none; how far it is
    lengths, clauses    how many lengths the sentence gives, and how many clauses a statement could have been about
    tree, tree_far      the nearest along spaCy's links"""
    ys = [y for _, y in before.years(doc)]
    said = [(p, fits(way, n, x)) for p, x, _ in found]

    def words(i):
        return abs(i - verb)

    def walls(i):
        a, b = sorted((i, verb))
        return b - a + 5 * sum(t.lower_ in WALLS for t in doc[a + 1:b])
    mine = [(p, a) for p, a in said if walls(p) == words(p) and doc[p].lower_ not in WALLS]
    d = float(max(ys) - min(ys)) if len(set(ys)) > 1 else None
    (near, far), (walled, wall_far), (tree, tree_far), (inside, inside_far) = (nearest(*a) for a in ((said, words), (said, walls), (said, lambda i: steps(doc[i], doc[verb])), (mine, words)))
    return {'apart': 0 if d is None else SIGN[fits(way, n, (d, False, d, False))], 'all': together([a for _, a in said]), 'differ': len({a for _, a in said} - {'unknown'}) == 2, 'near': near, 'walled': walled,
            'near_far': near / (1 + far / 5), 'walled_far': walled / (1 + wall_far / 5), 'inside': inside, 'none_inside': int(not mine), 'inside_far': inside_far / 10, 'lengths': len(said), 'clauses': len(clauses(doc)),
            'tree': tree, 'tree_far': tree / (1 + .6 * tree_far)}
