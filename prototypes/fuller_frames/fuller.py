#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""Bare frames that keep the words around each party, so that nothing gets lost of what the action was done to.

    "Italy took part in the Six Nations"         before: X took Y            now: X took part
    "Danone sells its Vega brand to a rival"     before: X sold Y            now: X sold X's Vega brand
    "The company is a business unit of Siemens"  before: Y was a unit of X   now: The company was a business unit of X

../related_words/frames.pl still finds the frames, unchanged. Here X stands for the searched name, and Y for the other party when
it is a plain name of the right kind. Any other party keeps its own words, and so does a phrase that only contains the searched name.
"""
import os
import re
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, f'{HERE}/../related_words')
import frames as bare  # noqa: E402
from from_spacy import q  # noqa: E402,F401

GOAL = ("forall((asks(S, _), frames:frame(S, E, F, Side, Y, Grip), once((frames:joined(S, E, F, A, B), (Side == a -> X = A, Y == B ; X = B, Y == A)))), "
        "((user:party(S, Y, C, G) -> true ; C = unknown, G = unknown), format('~w\\t~w\\t~w\\t~w\\t~w\\t~w\\t~w\\t~w\\t~q~n', [S, E, Side, X, Y, C, G, Grip, F])))")
AWAY = {'relcl', 'acl', 'advcl', 'appos', 'conj', 'cc', 'punct', 'parataxis', 'dep', 'preconj'}
MOST = 12


def inside(head, keep=()):
    """The words of a phrase: its head and what hangs on it, without clauses, lists and brackets. keep: tokens that have to stay."""
    out, todo = [head], [head]
    while todo:
        for c in todo.pop().children:
            if c.dep_ not in AWAY or (c.dep_ == 'punct' and c.text == '-') or any(k == c or c.is_ancestor(k) for k in keep):
                out.append(c)
                todo.append(c)
    if len(out) > MOST:
        near = {head, *(c for c in head.lefts if c.dep_ in ('det', 'amod', 'compound', 'poss', 'nummod', 'neg')), *(c for c in head.rights if c.dep_ == 'prep')}
        near |= {k for t in keep for k in (t, *t.ancestors) if k == head or head.is_ancestor(k)}
        near |= {c for t in list(near) for c in t.children if c in out and c.dep_ in ('case', 'pobj', 'det')}
        out = [t for t in out if t in near]
    return sorted(set(out), key=lambda t: t.i)


def words(tokens, hits, letter='X'):
    """The phrase in words, with the letter for the searched name: "Italian troops" becomes "X's troops"."""
    out, run = [], False
    for k, t in enumerate(tokens):
        if t.i in hits:
            if not run:
                bound = t.pos_ == 'ADJ' or t.ent_type_ == 'NORP'
                out.append(letter + ("'s" if bound and k + 1 < len(tokens) and tokens[k + 1].tag_ != 'POS' else ''))
            run = True
            continue
        run = False
        if t.tag_ == 'POS' or t.text == '-' or (out and out[-1].endswith('-')):
            out[-1:] = [(out[-1] if out else '') + ("'s" if t.tag_ == 'POS' else t.text)]
        else:
            out.append(t.lower_ if t.is_sent_start and t.pos_ != 'PROPN' and not t.ent_type_ else t.text)
    return ' '.join(out)


def one_name(token, hits):
    """The searched name itself and nothing besides: "Italy", "the United States", "Toyota Motor Corporation"."""
    return token.pos_ == 'PROPN' and token.i in hits


def say(doc, f, x, y, side, hits, plain):
    """The frame in words. plain: the other party is a name of the right kind."""
    parts = {i for i in f[1:]}
    mine = 'X' if one_name(doc[x], hits) else words([t for t in inside(doc[x], [doc[i] for i in hits if doc[i] == doc[x] or doc[x].is_ancestor(doc[i])]) if t.i not in parts], hits)
    theirs = 'Y' if plain else words([t for t in inside(doc[y]) if t.i not in parts and t.i not in hits], hits)
    if not mine or not theirs:
        return None
    if mine.endswith("X's") and doc[x].i in hits:
        mine = 'X'                                               # "the Italian victory over": X's
    a, b = (mine, theirs) if side == 'a' else (theirs, mine)
    out = ' '.join({'A': a, 'B': b, 'B.': b + '.', "A's": a + "'s", "B's": b + "'s"}.get(w, w) for w in bare.say(doc, f).split(' '))
    out = re.sub(r"'s's\b", "'s", re.sub(r'\s+', ' ', out))
    return out[0].upper() + out[1:]


def find(some):
    """For each (doc, how the name is written, kind asked for, all forms of the searched word): the frames of frames.find, each with full.

    Every bare frame stays. One whose own words can't be put together has None there, and then the bare frame's score stands for both.
    """
    lines = [x for s, (doc, anchor, kind, _) in enumerate(some) for x in bare.facts(s, doc, anchor, kind)]
    with tempfile.TemporaryDirectory() as d:
        with open(f'{d}/facts.pl', 'w') as f:
            f.write(':- encoding(utf8).\n:- discontiguous word/5, link/4, type/3, hit/3, asks/2, nation/2, party/4.\n' + '\n'.join(sorted(set(lines))))
        done = subprocess.run(['swipl', '-q', '-g', GOAL, '-t', 'halt', f'{HERE}/../noun_rules/rules.pl', f'{HERE}/../fallback_rules/defaults.pl',
                               f'{HERE}/../related_words/frames.pl', f'{d}/facts.pl'], capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=300)
    if done.returncode or done.stderr:
        sys.exit(f'swipl: {done.returncode} {done.stderr[:2000]}')
    hits = [{t.i for m in re.finditer(rf'\b(?:{anchor})', doc.text, re.I) for t in doc.char_span(m.start(), m.end(), alignment_mode='expand')} for doc, anchor, *_ in some]
    out = [[] for _ in some]
    for line in done.stdout.splitlines():
        s, _, side, x, y, careful, guess, grip, f = line.split('\t')
        s, x, y = int(s), int(x), int(y)
        doc, _, _, forms = some[s]
        name, rest = re.fullmatch(r'(\w+)\((.*)\)', f).groups()
        f = (name, *(int(i) for i in rest.split(',')))
        plain = doc[y].pos_ == 'PROPN' and 'right' in (careful, guess) and careful in ('right', 'unknown') and doc[y].ent_type_ != 'NORP'
        full = say(doc, f, x, y, side, hits[s], plain)
        old = bare.say(doc, f)
        one = {'frame': old, 'full': full, 'named': plain, 'side': side, 'careful': careful, 'guess': guess, 'word': doc[y].text, 'grip': grip,
               'exact': any(re.match(rf'(?:{forms})', doc[i].lower_) for i in f[1:]) or bool(re.search(rf'\b(?:{forms})', old, re.I))}
        if full and one not in out[s]:
            out[s].append(one)
    return [mended(mine, old) for mine, old in zip(out, bare.find(some), strict=True)]


def mended(mine, old):
    """The own-words frames of the bare frames in old, and None for a bare frame that has none."""
    def plain(f):
        return {k: v for k, v in f.items() if k not in ('full', 'named')}
    if any(plain(f) not in old for f in mine):
        raise ValueError('a frame that ../related_words does not find')
    return mine + [{**f, 'full': None, 'named': False} for f in old if f not in list(map(plain, mine))]
