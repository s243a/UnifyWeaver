#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Do the seven rules and spaCy agree on who did what to whom?

WNDB=... python check.py sentences.json [--tags] [--show]      # --tags: spaCy says which use each word has
"""
import collections
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import words

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'missing_rules'))
import count                                                         # noqa: E402
import events                                                        # noqa: E402

SIMPLE = {events.SKIP, 'names', 'pronouns', 'is and was', 'passive without by', 'verbs without an object', 'present tense', 'helper verbs'}
TAG = {'NN': 'noun', 'NNS': 'noun', 'NNP': 'name', 'NNPS': 'name', 'JJ': 'adj', 'JJR': 'adj', 'JJS': 'adj', 'RB': 'adv', 'RBR': 'adv', 'RBS': 'adv',
       'VBD': 'verb(past)', 'VBN': 'verb(part)', 'VBZ': 'verb(pres)', 'VBP': 'verb(base)', 'VB': 'verb(base)', 'VBG': 'verb(ing)', 'CD': 'num'}


CONTENT = ('noun', 'name', 'adj', 'adv', 'verb', 'num')


def token_uses(t, tags):
    u = words.uses(t.text, t.i == 0)
    if tags and t.tag_ in TAG and any(k.split('(')[0] in CONTENT for k, _ in u):
        fixed = [(k, s) for k, s in u if k.split('(')[0] not in CONTENT]
        return fixed + [(TAG[t.tag_], 1.0)]
    return u


def prolog(docs, tags=False, given=None, rules='plain'):
    """Prolog's actions. given: {(sentence, place): {use: share}} takes the place of WordNet's shares."""
    def uses(k, t):
        u = token_uses(t, tags)
        if given and (k, t.i) in given:
            u = [x for x in u if x[0].split('(')[0] not in CONTENT] + list(given[k, t.i].items())
        return u
    lines = [json.dumps([[t.lower_, uses(k, t)] for t in d]) for k, d in enumerate(docs)]
    parts = [lines[i::4] for i in range(4)]

    def run(part):
        if not part:
            return []
        r = subprocess.run(['swipl', '-q', '-g', 'main', '-t', 'halt', f'{HERE}/clauses.pl', '--', rules], input='\n'.join(part) + '\n', capture_output=True, text=True, timeout=300)
        assert not r.returncode and not r.stderr, r.stderr[:2000]
        return [json.loads(x) for x in r.stdout.splitlines()]
    out = [None] * len(lines)
    with ThreadPoolExecutor(4) as pool:
        for i, some in enumerate(pool.map(run, parts)):
            out[i::4] = some
    return out


def spacy_events(d):
    """{verb: (who, what, rules needed)}, places counted from 0. An action that joins on to another has no subject of its own."""
    out = {}
    for v in d:
        if v.pos_ not in ('VERB', 'AUX') or v.dep_ in ('aux', 'auxpass', 'amod', 'compound', 'nmod'):
            continue
        who = next((c.i for c in v.children if c.dep_ in events.SUBJECT), None)
        what = next((c for c in v.children if c.dep_ in events.OBJECT), None)
        if what is not None and what.dep_ == 'agent':
            what = next((c for c in what.children if c.dep_ == 'pobj'), None)
        out[v.i] = who, what.i if what is not None else None, events.event_needs(v)
    return out


def compare(docs, read):
    """One row per action of either side: (sentence, verb, spaCy's, ours, verdict)."""
    rows = []
    for k, (d, acts) in enumerate(zip(docs, read)):
        ours = {v - 1: (s - 1, o - 1 if isinstance(o, int) else None, rule, round(x, 3)) for rule, v, s, o, x in acts}
        theirs = spacy_events(d)
        for v in sorted(set(ours) | set(theirs)):
            a, b = theirs.get(v), ours.get(v)
            if b is None:
                verdict = 'not read'
            elif a is None:
                verdict = 'no such action'
            else:
                verdict = 'same' if a[:2] == b[:2] else 'other subject' if a[0] != b[0] else 'other object'
            rows.append((k, v, a, b, verdict))
    return rows


def main():
    tags, show = '--tags' in sys.argv, '--show' in sys.argv
    docs = [d for _, d in count.load(sys.argv[1])]
    rows = compare(docs, prolog(docs, tags))
    theirs = [r for r in rows if r[2]]
    plain = [r for r in theirs if r[2][2] <= SIMPLE]
    ours = [r for r in rows if r[3]]
    print(len(docs), 'sentences,', len(theirs), 'actions,', len(plain), 'within the seven rules')
    print(f"within the rules, read the same: {sum(r[4] == 'same' for r in plain) / len(plain):.1%}")
    print(f"all actions, read the same: {sum(r[4] == 'same' for r in theirs) / len(theirs):.1%}")
    print(f"of the {len(ours)} actions we read:", {k: f'{n / len(ours):.1%}' for k, n in collections.Counter(r[4] for r in ours).most_common()})
    for lo, hi in ((0, .05), (.05, .3), (.3, .6), (.6, .9), (.9, 1.01)):
        some = [r[4] == 'same' for r in ours if lo <= r[3][3] < hi]
        print(f'  strength {lo} to {min(hi, 1)}: {sum(some)} of {len(some)} the same')
    if show:
        import random
        name = lambda d, i: d[i].text if i is not None else '-'      # noqa: E731
        for want in ('not read', 'no such action', 'other subject', 'other object'):
            some = [r for r in rows if r[4] == want and (want != 'not read' or r[2][2] <= SIMPLE)]
            print(f'\n{want}: {len(some)}')
            for k, v, a, b, _ in random.Random(3).sample(some, min(14, len(some))):
                d = docs[k]
                print(' ', d[max(0, v - 14):v + 10].text, '\n     spaCy', a and [name(d, a[0]), d[v].text, name(d, a[1])], '| ours', b and [name(d, b[0]), d[v].text, name(d, b[1]), b[2], b[3]])


if __name__ == '__main__':
    main()
