#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""The frames of more.pl in words, beside those of ../fuller_frames, which stay as they are.

    "the U.S. has given more than $13.5 billion to Ukraine"   Y gave money to X
    "exports to Kenya from Pakistan"                           This is about exports from Y to X
    "British soldiers were deployed to Rwanda"                 British soldiers were deployed to X

added() gives each new frame as ../fuller_frames/fuller.py gives the older ones, with the rule that found it. find() gives both.
"""
import os
import re
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, f'{HERE}/../fuller_frames')
import fuller  # noqa: E402

bare = fuller.bare
GOAL = ("forall((asks(S, _), more:more(S, R, F, Side, X, Y, Grip)), "
        "((user:party(S, Y, C, G) -> true ; C = unknown, G = unknown), format('~w\\t~w\\t~w\\t~w\\t~w\\t~w\\t~w\\t~w\\t~q~n', [S, R, Side, X, Y, C, G, Grip, F])))")


def say(doc, f):
    """The bare frame, with A and B for the parties."""
    name, *parts = f
    word, verb = (lambda i: doc[i].lower_), (lambda i: bare.past(doc[i].lemma_.lower()))
    if name == 'thing':
        return f'A {verb(parts[0])} {word(parts[1])} {parts[2]} B.'
    if name == 'money':
        return f'A {verb(parts[0])} money {parts[1]} B.'
    if name == 'owed':
        return f'A {verb(parts[0])} B money.'
    if name == 'two':
        return f'This is about {word(parts[0])} from A {parts[1]} B.'
    if name == 'n':
        return f"This is about A's {word(parts[0])} {parts[1]} B."
    if len(parts) == 2:
        return f"A's people were {word(parts[0])} {parts[1]} B."
    return f"A's {word(parts[1])} {be(doc[parts[1]])} {word(parts[0])} {parts[2]} B."


def be(noun):
    return 'were' if noun.tag_ in ('NNS', 'NNPS') else 'was'


def full(doc, f, x, y, side, hits, plain):
    """The frame with the own words of each party, X for the searched name and Y for another plain name."""
    parts = {i for i in f[1:] if isinstance(i, int)}
    mine = 'X' if doc[x].i in hits else fuller.words([t for t in fuller.inside(doc[x], [doc[i] for i in hits if doc[x].is_ancestor(doc[i])]) if t.i not in parts], hits)
    theirs = 'Y' if plain else fuller.words([t for t in fuller.inside(doc[y]) if t.i not in parts and t.i not in hits], hits)
    if not mine or not theirs:
        return None
    a, b = (mine, theirs) if side == 'a' else (theirs, mine)
    nation = doc[y].ent_type_ == 'NORP' and side == 'b'                   # "British soldiers", not "British's soldiers"
    text = say(doc, f)
    if nation and doc[y].pos_ != 'ADJ':                                   # "two Germans were arrested", not "two Germans's people"
        text = text.replace("A's people", "A's")
    out = ' '.join({'A': a, 'B': b, 'B.': b + '.', "A's": a + ('' if nation else "'s")}.get(w, w) for w in text.split(' '))
    out = re.sub(r"(?<=[a-z]s)'s\b", "'", re.sub(r"'s's\b", "'s", re.sub(r'\s+', ' ', out)))       # "the soldiers' contingents"
    return out[0].upper() + out[1:]


def added(some):
    """For each (doc, how the name is written, kind asked for, all forms of the searched word): the added frames."""
    lines = [x for s, (doc, anchor, kind, _) in enumerate(some) for x in bare.facts(s, doc, anchor, kind)]
    with tempfile.TemporaryDirectory() as d:
        with open(f'{d}/facts.pl', 'w') as f:
            f.write(':- encoding(utf8).\n:- discontiguous word/5, link/4, type/3, hit/3, asks/2, nation/2, party/4.\n' + '\n'.join(sorted(set(lines))))
        done = subprocess.run(['swipl', '-q', '-g', GOAL, '-t', 'halt', f'{HERE}/../noun_rules/rules.pl', f'{HERE}/../fallback_rules/defaults.pl',
                               f'{HERE}/../related_words/frames.pl', f'{HERE}/more.pl', f'{d}/facts.pl'], capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=300)
    if done.returncode or done.stderr:
        sys.exit(f'swipl: {done.returncode} {done.stderr[:2000]}')
    hits = [{t.i for m in re.finditer(rf'\b(?:{anchor})', doc.text, re.I) for t in doc.char_span(m.start(), m.end(), alignment_mode='expand')} for doc, anchor, *_ in some]
    out = [[] for _ in some]
    for line in done.stdout.splitlines():
        s, rule, side, x, y, careful, guess, grip, f = line.split('\t')
        s, x, y = int(s), int(x), int(y)
        doc, _, _, forms = some[s]
        name, rest = re.fullmatch(r'(\w+)\((.*)\)', f).groups()
        f = (name, *(int(i) if i.isdigit() else i for i in rest.split(',')))
        plain = doc[y].pos_ == 'PROPN' and 'right' in (careful, guess) and careful in ('right', 'unknown') and doc[y].ent_type_ != 'NORP'
        old = say(doc, f)
        one = {'frame': old, 'full': full(doc, f, x, y, side, hits[s], plain), 'named': plain, 'side': side, 'careful': careful, 'guess': guess, 'word': doc[y].text,
               'grip': grip, 'rule': rule, 'exact': any(re.match(rf'(?:{forms})', doc[i].lower_) for i in f[1:] if isinstance(i, int)) or bool(re.search(rf'\b(?:{forms})', old, re.I))}
        if one not in out[s]:
            out[s].append(one)
    return out


def find(some):
    """All frames of the sentences. rule is None for one that ../fuller_frames uses too, and "searched word" for one that it finds and leaves out,
    because it holds the searched word and the older rules for that word were to read it."""
    return [[{**f, 'rule': 'searched word' if f['exact'] else None} for f in old] + new for old, new in zip(fuller.find(some), added(some), strict=True)]
