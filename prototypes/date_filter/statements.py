#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""One statement about when something happened, for each sentence that holds a year.

The verb is drawn at random among the clauses with a subject and a past form, whether or not a date belongs to it, and the
period is drawn near any year of the sentence. So neither depends on what times.pl can read.

  "Lee studied law in Rome and was mayor from 1969 to 1974."  ->  "Lee was mayor before 1966."
"""
import random
import re

import read

YEAR = re.compile(r'^(1[0-9]{3}|20[0-2][0-9])s?$')
CUT = {'conj', 'cc', 'advcl', 'relcl', 'parataxis', 'punct', 'mark', 'ccomp', 'appos', 'meta'}
SUBJ = {'nsubj', 'nsubjpass'}
DATED = re.compile(r'\d{3}|january|february|march|april|\bmay\b|june|july|august|september|october|november|december|centur|year|'
                   r'month|decade|week|\bday\b|later|earlier|today|now\b', re.I)


def years(doc):
    return [(t.i, int(t.text[:4])) for t in doc if YEAR.match(t.text)]


def subject(v):
    own = [c for c in v.children if c.dep_ in SUBJ]
    if own or v.dep_ != 'conj' or v.head.pos_ not in ('VERB', 'AUX'):
        return own[0] if own else None
    return subject(v.head)


def kept(t):
    """The words under t, without joined clauses and without anything that tells a time."""
    out = [t]
    for c in t.children:
        span = c.doc[c.left_edge.i:c.right_edge.i + 1].text
        if c.dep_ in CUT and not (c.dep_ == 'punct' and c.text in '-/%$'):
            continue
        if c.dep_ in ('prep', 'npadvmod', 'advmod', 'pcomp', 'nummod') and DATED.search(span):
            continue
        out += kept(c)
    return out


def joined(words):
    return ''.join(t.text + (t.whitespace_ if n and n.i == t.i + 1 else ' ') for t, n in zip(words, [*words[1:], None])).strip()


def clause(v):
    s = subject(v)
    if s is None or s.pos_ == 'PRON' and s.lower_ not in ('he', 'she', 'they', 'it'):
        return None
    if not any(t.tag_ in ('VBD', 'VBN') for t in [v, *[c for c in v.children if c.dep_.startswith('aux')]]):
        return None
    if v.tag_ != 'VBD' and not any(c.dep_.startswith('aux') and c.tag_ == 'VBD' for c in v.children):
        return None
    if any(c.dep_ == 'neg' or c.lower_ in ('would', 'could', 'should', 'might') for c in v.children):
        return None
    first = kept(s)
    words = sorted(first, key=lambda t: t.i), sorted((t for t in kept(v) if t not in first and t.i > s.i), key=lambda t: t.i)
    if len(words[1]) < 2 or any(DATED.search(t.text) for t in [*words[0], *words[1]]):
        return None
    text = re.sub(r'[\s-]+$', '', re.sub(r'\s+', ' ', ' '.join(joined(w) for w in words)))
    return text[0].upper() + text[1:] if 3 <= len(text.split()) <= 25 else None


def period(y, r):
    """(words, the opposite in words or None, first day, last day)"""
    d, (lo, hi) = r.choice([1, 2, 3, 5, 8, 12]), read.ENDS
    kind = r.choice(['before', 'after', 'in', 'decade', 'between'])
    if kind == 'before':
        z = y + r.choice([-d, d])
        return f'before {z}', lo, read.day(z) - 1
    if kind == 'after':
        z = y + r.choice([-d, d])
        return f'after {z}', read.day(z, 12, 31) + 1, hi
    if kind == 'in':
        z = y + r.choice([0, 0, -d, d])
        return f'in {z}', read.day(z), read.day(z, 12, 31)
    if kind == 'decade':
        z = (y // 10 + r.choice([0, 0, -1, 1])) * 10
        return f'in the {z}s', read.day(z), read.day(z + 9, 12, 31)
    a = y + r.choice([-d, d, -d - 6, 0])
    return f'between {a} and {a + 6}', read.day(a), read.day(a + 6, 12, 31)


def draw(doc, r):
    ys = years(doc)
    vs = [(v, c) for v in doc if v.pos_ in ('VERB', 'AUX') and not v.dep_.startswith('aux') for c in [clause(v)] if c]
    if not ys or not vs:
        return None
    v, c = r.choice(vs)
    w, a, b = period(r.choice(ys)[1], r)
    low = c if v.doc[subject(v).left_edge.i].ent_type_ or c.startswith('I ') else c[0].lower() + c[1:]
    return {'sentence': doc.text, 'verb': v.i, 'clause': c, 'when': w, 'statement': f'{c} {w}.', 'from': a, 'to': b,
            'opposite': f'It was not {w} that {low}.'}


def cheap(doc, verb, a, b):
    """No grammar: do all years fit, some or none (1, 0, -1), and does the year nearest to the verb fit?"""
    fit = [(abs(i - verb), 1 if a <= read.day(y, 7) <= b else -1) for i, y in years(doc)]
    s = {f for _, f in fit}
    return (s.pop() if len(s) == 1 else 0), min(fit)[1]


def rng(seed, text):
    return random.Random(f'{seed}|{text}')
