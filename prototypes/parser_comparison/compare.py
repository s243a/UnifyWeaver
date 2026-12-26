#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Is spaCy's one reading among the readings of the bounded grammar? (John's question)

python compare.py          # 2,000 made-up sentences, about 10 seconds
Both parsers are reduced to who did what to whom: [verb's place, role, noun's place].
"""
import collections
import json
import os
import random
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
ONE = ['cat', 'dog', 'sheep', 'giant', 'store', 'light', 'saw', 'axe']
MANY = ['cats', 'dogs', 'sheep', 'giants', 'stores', 'smokes', 'lights', 'axes', 'wood', 'milk']
ADJECTIVE = ['cool', 'old', 'big', 'light', 'giant', 'cut', 'gray']
PAST, DONE, BASE = ['chased', 'followed', 'saw', 'bought', 'cut'], ['chased', 'followed', 'seen', 'bought', 'cut'], ['chase', 'follow', 'see', 'buy', 'cut']


def phrase(r):
    many = r.random() < .4
    det = r.choice(['the', 'some', None] if many else ['the', 'the', 'a'])
    noun = r.choice(MANY if many else ONE)
    return ' '.join(x for x in (det, *r.sample(ADJECTIVE, r.choice([0, 0, 1, 1, 2])), noun) if x), many and noun not in ('wood', 'milk')


def sentences(count, seed=0):
    r, out = random.Random(seed), set()
    while len(out) < count:
        (a, many), (b, _), (c, _) = phrase(r), phrase(r), phrase(r)
        kind = r.randrange(4)
        s = [f'{a} {r.choice(PAST)} {b}', f"{a} {'were' if many else 'was'} {r.choice(DONE)} by {b}",
             f"{a} {r.choice(['went', 'ran', 'walked'])} to {b}",
             f"{a} {r.choice(['went', 'ran', 'walked'])} to {b} to {r.choice(BASE)} {c}"][kind]
        if len(s.split()) <= 16:
            out.add((kind, s[0].upper() + s[1:] + '.'))
    return sorted(out)


def spacy_roles(doc):
    """The same rows from spaCy's tree."""
    rows, root = set(), next(t for t in doc if t.dep_ == 'ROOT')

    def add(verb, role, noun):
        rows.add((verb.i, role, noun.i))
    doer = None
    for c in root.children:
        if c.dep_ == 'nsubj':
            doer = c
            add(root, 'agent', c)
        elif c.dep_ == 'dobj':
            add(root, 'theme', c)
        elif c.dep_ == 'nsubjpass':
            add(root, 'theme', c)
        elif c.dep_ == 'agent':
            for x in c.children:
                if x.dep_ == 'pobj':
                    add(root, 'agent', x)
        elif c.dep_ == 'prep' and c.lower_ == 'to':
            for x in c.children:
                if x.dep_ == 'pobj':
                    add(root, 'destination', x)
    for v in doc:                                                   # "to buy some smokes", wherever spaCy hangs it
        if v != root and v.dep_ in ('advcl', 'xcomp', 'relcl', 'acl') and any(c.dep_ == 'aux' and c.lower_ == 'to' for c in v.children):
            if doer is not None:
                add(v, 'agent', doer)
            for c in v.children:
                if c.dep_ == 'dobj':
                    add(v, 'theme', c)
    return rows


def main():
    import spacy
    nlp = spacy.load('en_core_web_md')
    made = sentences(2000)
    text = '\n'.join(s for _, s in made) + '\n'
    done = subprocess.run(['swipl', '-q', '-g', 'main', '-t', 'halt', f'{HERE}/roles.pl'], input=text, capture_output=True, text=True, timeout=100)
    assert not done.returncode and not done.stderr, done.stderr
    count, missed = collections.Counter(), collections.defaultdict(list)
    for (kind, s), line, doc in zip(made, done.stdout.splitlines(), nlp.pipe(x for _, x in made)):
        r = json.loads(line)
        assert r['text'] == s
        if r['status'] != 'complete':
            count[kind, r['status']] += 1
            continue
        readings = {frozenset(tuple(x) for x in y) for y in r['readings']}
        how = 'several' if len(readings) > 1 else 'one'
        ok = spacy_roles(doc) in readings
        count[kind, how, ok] += 1
        if not ok:
            missed[kind, how].append(s)
    names = ['transitive', 'passive', 'motion', 'motion and purpose']
    for k, name in enumerate(names):
        for how in ('one', 'several'):
            yes, no = count[k, how, True], count[k, how, False]
            if yes + no:
                print(f"{name:20}{how + ' reading' + ('s' if how == 'several' else ''):18}spaCy agrees on {yes} of {yes + no}")
        other = {x[1]: n for x, n in count.items() if x[0] == k and len(x) == 2}
        if other:
            print(f'{name:20}not read by the grammar: {other}')
    for (k, how), some in sorted(missed.items()):
        print(f"\n{names[k]}, {how}: spaCy differs, for example")
        for s in random.Random(1).sample(some, min(4, len(some))):
            print('  ', s, '|', ' '.join(f'{t.text}/{t.pos_}/{t.dep_}' for t in nlp(s)))


if __name__ == '__main__':
    main()
