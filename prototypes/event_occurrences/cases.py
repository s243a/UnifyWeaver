#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""Made-up sentences with the answer that the contract wants (cases.tsv), as spaCy links them (cases.pl).

    python3 cases.py            # every case with the right rules and with each wrong version of wrong.pl. cases.txt is the output
    python3 cases.py --parse    # writes cases.pl again. Needs spaCy's en_core_web_md, 3.8.0"""
import os
import re
import sys

import read

HERE = read.HERE
VERSIONS = 'right', 'one_verb_one_event', 'guesses_the_first', 'never_the_same', 'same_word_same_event', 'plan_is_fact', 'told_is_all', 'conflict_is_ever', 'this_is_any', 'or_is_and'


def cases():
    return [x.rstrip('\n').split('\t') for x in open(f'{HERE}/cases.tsv')]


def what(text):
    if m := re.fullmatch(r'in (\d{4})', text):
        return f'when({read.dates.day(int(m[1]))}, {read.dates.day(int(m[1]), 12, 31)})'
    if m := re.fullmatch(r'after (\d{4})', text):
        return f'when({read.dates.day(int(m[1]), 12, 31) + 1}, {read.dates.ENDS[1]})'
    way, n = re.fullmatch(r'for (more|less) than (\d+)', text).groups()
    return f'lasted({way}, {n})'


def parse():
    import spacy
    rows = cases()
    texts = list(dict.fromkeys(r[0] for r in rows))
    nlp = spacy.load('en_core_web_md')
    docs = [nlp(t) for t in texts]
    yield '% Made by cases.py --parse from cases.tsv, with en_core_web_md 3.8.0. Every sentence is made up.\n'
    yield from read.facts(docs)
    for q, (text, verb, words, when, reading, _, same) in enumerate(rows):
        d = docs[texts.index(text)]
        v = next(t.i for t in d if t.text == verb)
        if same:
            yield f'given({q}, {texts.index(text)}, {v}, {next(t.i for t in d if t.text == same)}).\n'
        yield f'asked({q}, {texts.index(text)}, {v}, {[t.i for t in d if t.text in words.split()]}, {what(when)}, {reading}).\n'


def answers(version):
    return [r[1:] for r in read.run(open(f'{HERE}/cases.pl'), f"consult('wrong.pl'), wrong({version}), cases")]


def main():
    rows = cases()
    got = {v: answers(v) for v in VERSIONS}
    for n, (text, verb, words, when, reading, want, same) in enumerate(rows):
        print(f'{want:13} {"ok  " if got["right"][n][0] == want else "MISS"} {got["right"][n][1]:34} {verb} [{words}] {when}, {reading}{f', with "{same}" declared the same event' if same else ''} | {text}')
    print()
    for v in VERSIONS:
        bad = [n for n, r in enumerate(rows) if got[v][n][0] != r[5]]
        print(f'{v:22} {len(bad):2} of {len(rows)} cases fail' + (f', such as "{rows[bad[0]][0]}" {rows[bad[0]][3]}: {got[v][bad[0]][0]}, not {rows[bad[0]][5]}' if bad else ''))


if __name__ == '__main__':
    if sys.argv[1:] == ['--parse']:
        out = ''.join(parse())
        open(f'{HERE}/cases.pl', 'w').write(out)
    else:
        main()
