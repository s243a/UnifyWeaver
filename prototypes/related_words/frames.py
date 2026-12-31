#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""The bare frames of sentences (frames.pl), as short sentences about A and B: "A lost to B", "A imposed sanctions on B".

find() gives, for each sentence, {frame, side, careful, guess, word, kind, grip, exact} of every frame that the searched name
is in. Nothing here knows the search's action, but for exact, which says that the frame holds the searched word itself.
"""
import functools
import json
import os
import re
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [f'{HERE}/../other_party', f'{HERE}/../fallback_rules']
import kinds  # noqa: E402
from from_spacy import TYPE, q  # noqa: E402

GOAL = ("forall((asks(S, _), frames:frame(S, E, F, Side, Y, Grip)), "
        "((user:party(S, Y, C, G) -> true ; C = unknown, G = unknown), format('~w\\t~w\\t~w\\t~w\\t~w\\t~w\\t~w\\t~q~n', [S, E, Side, Y, C, G, Grip, F])))")


@functools.lru_cache(1)
def irregular():
    out = {}
    for line in open(f"{os.environ['WNDB']}/verb.exc", encoding='utf-8'):
        form, *lemmas = line.split()
        for x in lemmas:
            if not form.endswith('ing') and '_' not in form:
                out.setdefault(x, set()).add(form)
    return out


def past(verb):
    """The past form: "lost", "won", "supplied"."""
    if verb in ('be', 'have', 'do'):
        return {'be': 'was', 'have': 'had', 'do': 'did'}[verb]
    some = irregular().get(verb, set()) | ({verb} if verb in ('cut', 'put', 'set', 'hit', 'let', 'cost', 'beat', 'split', 'bid', 'shut', 'cast') else set())
    plain = sorted(f for f in some if not f.endswith(('en', 'wn', 'ne')) and not (len(some) > 1 and re.search(r'u[^aeiou]+$', f)))
    if some:
        return (plain or sorted(some))[0]
    return verb + 'd' if verb.endswith('e') else verb[:-1] + 'ied' if re.search(r'[^aeiou]y$', verb) else verb + 'ed'


def noun(doc, i):
    """The noun with an article if the sentence gives it one, so that "a loan" and "loans" stay apart."""
    t = doc[i]
    one = t.tag_ == 'NN' and any(c.dep_ in ('det', 'poss', 'nummod') for c in t.children)
    return ('an ' if t.lower_[0] in 'aeiou' else 'a ') + t.lower_ if one else t.lower_


def say(doc, f):
    """The frame in words, with A and B for the parties."""
    kind, *parts = f
    lemma, low = (lambda i: doc[i].lemma_.lower()), (lambda i: doc[i].lower_)
    if kind == 'v':
        v, rest = past(lemma(parts[0])), parts[1:]
        particle = ''.join(' ' + c.lower_ for c in doc[parts[0]].children if c.dep_ == 'prt')
        if not rest:
            return f'A {v}{particle} B.'
        if len(rest) == 1:
            return f'A {v}{particle} {low(rest[0])} B.'
        return f'A {v}{particle} {noun(doc, rest[0])} {low(rest[1])} B.'
    if kind == 'gave':
        return f'A {past(lemma(parts[0]))} B {noun(doc, parts[1])}.'
    if kind == 'n':
        return f"This is about A's {low(parts[0])} {low(parts[1])} B."
    if len(parts) == 2:
        return f'A was {noun(doc, parts[0])} {low(parts[1])} B.'
    return f"A was B's {low(parts[0])}."


def facts(s, doc, anchor, kind):
    out = [f'asks({s}, x).']
    for t in doc:
        out.append(f'word({s}, {t.i}, {q(t.lower_)}, {q(t.lemma_.lower())}, {q(t.pos_)}).')
        if t.head.i != t.i:
            out.append(f'link({s}, {t.i}, {q(t.dep_)}, {t.head.i}).')
        if t.ent_type_ in TYPE:
            out.append(f'type({s}, {t.i}, {TYPE[t.ent_type_]}).')
        if t.ent_type_ == 'NORP':
            out.append(f'nation({s}, {t.i}).')
        if t.pos_ in ('NOUN', 'PROPN', 'ADJ', 'NUM', 'SYM'):
            careful, guess, _ = kinds.fits(t, kind, anchor)
            out.append(f'party({s}, {t.i}, {careful}, {guess}).')
    out += [f'hit({s}, side, {t.i}).' for m in re.finditer(rf'\b(?:{anchor})', doc.text, re.I) for t in doc.char_span(m.start(), m.end(), alignment_mode='expand')]
    return out


def find(some):
    """[[frame, ...], ...] for each (doc, how the name is written, kind asked for, all forms of the searched word)."""
    lines = [x for s, (doc, anchor, kind, _) in enumerate(some) for x in facts(s, doc, anchor, kind)]
    with tempfile.TemporaryDirectory() as d:
        with open(f'{d}/facts.pl', 'w') as f:
            f.write(':- encoding(utf8).\n:- discontiguous word/5, link/4, type/3, hit/3, asks/2, nation/2, party/4.\n' + '\n'.join(sorted(set(lines))))
        done = subprocess.run(['swipl', '-q', '-g', GOAL, '-t', 'halt', f'{HERE}/../noun_rules/rules.pl', f'{HERE}/../fallback_rules/defaults.pl', f'{HERE}/frames.pl',
                               f'{d}/facts.pl'], capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=300)
    if done.returncode or done.stderr:
        sys.exit(f'swipl: {done.returncode} {done.stderr[:2000]}')
    out = [[] for _ in some]
    for line in done.stdout.splitlines():
        s, e, side, y, careful, guess, grip, f = line.split('\t')
        doc, _, _, forms = some[int(s)]
        name, rest = re.fullmatch(r'(\w+)\((.*)\)', f).groups()
        parts = [int(x) for x in rest.split(',')]
        one = {'frame': say(doc, (name, *parts)), 'side': side, 'careful': careful, 'guess': guess, 'word': doc[int(y)].text, 'grip': grip,
               'exact': any(re.match(rf'(?:{forms})', doc[i].lower_) for i in parts) or bool(re.search(rf'\b(?:{forms})', say(doc, (name, *parts)), re.I))}
        if one not in out[int(s)]:
            out[int(s)].append(one)
    return out
