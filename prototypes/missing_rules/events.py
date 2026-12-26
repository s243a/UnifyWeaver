#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""The same count for one action at a time: which rules give who did what to whom, if the rest may be skipped?

python events.py sentences.json > run/events.txt      # about 30 seconds
"""
import collections
import json
import sys

import count

SKIP = 'skip what isn\'t known'
FROM = {'conj': 'two predicates or sentences', 'relcl': 'who, which, that clauses', 'acl': 'short clauses on a noun',
        'advcl': 'subordinate clauses', 'pcomp': 'subordinate clauses', 'xcomp': 'verb with a verb', 'ccomp': 'said that'}
SUBJECT, OBJECT = ('nsubj', 'nsubjpass', 'expl', 'csubj', 'csubjpass'), ('dobj', 'attr', 'acomp', 'agent', 'oprd')


def head_rules(t):
    if t.pos_ == 'PROPN':
        return {'names'}
    if t.pos_ == 'PRON':
        return {'pronouns'}
    return {'numbers and dates'} if t.pos_ == 'NUM' else set()


def event_needs(v):
    """The rules that this verb's own roles need."""
    kids, out = {}, set()
    for c in v.children:
        kids.setdefault(c.dep_, c)
    who, what = [c for d, c in kids.items() if d in SUBJECT], [c for d, c in kids.items() if d in OBJECT]
    for c in who + what:
        c = next((x for x in c.children if x.dep_ == 'pobj'), c) if c.dep_ == 'agent' else c
        if not (c.pos_ in ('PRON', 'SCONJ') and c.tag_ in ('WDT', 'WP')):
            out |= head_rules(c)
    if v.dep_ in FROM:
        out.add(FROM[v.dep_])
    if 'attr' in kids or 'acomp' in kids or v.lemma_ == 'be':
        out.add('is and was')
    elif 'auxpass' in kids:
        if 'agent' not in kids:
            out.add('passive without by')
    elif not what and v.dep_ not in ('acl', 'relcl') and not {'ccomp', 'xcomp'} & set(kids):
        if not (v.lemma_ in count.MOTION and any(c.lower_ == 'to' for c in v.children)):
            out.add('verbs without an object')
    if any(c.dep_ == 'aux' and c.tag_ != 'TO' for c in v.children):
        out.add('helper verbs')
    elif v.tag_ in ('VBZ', 'VBP') and v.lemma_ != 'be':
        out.add('present tense')
    for d, r in (('neg', 'not'), ('prt', 'verb with a particle'), ('dative', 'verb with two objects'), ('expl', 'there is'), ('ccomp', 'said that'), ('xcomp', 'verb with a verb')):
        if d in kids:
            out.add(r)
    # Does the whole sentence have anything else in it?
    known = {v.i} | {c.i for c in v.children if c.dep_ in SUBJECT + OBJECT + ('auxpass', 'aux', 'neg', 'prt', 'dative')}
    for c in who + what:
        known |= {x.i for x in c.children if x.dep_ in ('det', 'amod', 'pobj') or x.dep_ == 'compound' and 'names' in out}
    if any(t.i not in known and t.dep_ != 'punct' for t in v.doc):
        out.add(SKIP)
    return frozenset(out)


def main():
    D = [d for _, d in count.load(sys.argv[1])]
    N = [[event_needs(t) for t in d if t.pos_ in ('VERB', 'AUX') and t.dep_ not in ('aux', 'auxpass', 'amod', 'compound', 'nmod')] for d in D]
    flat = [s for x in N for s in x]
    count.RULES[SKIP] = ''
    fit, test = [s for x in N[::2] for s in x], [s for x in N[1::2] for s in x]
    print(len(flat), 'actions in', len(D), 'sentences')
    use, have = collections.Counter(r for s in flat for r in s), set()
    print(f"\n{'rule':32}{'actions that need it':>24}{'read once added (other half)':>32}")
    for r in count.order(fit):
        if use[r]:
            have.add(r)
            print(f'{r:32}{use[r]:>17} {use[r] / len(flat):>5.0%}{sum(s <= have for s in test):>25} {sum(s <= have for s in test) / len(test):>5.0%}')
    # Rules for one plain clause first, then those that join clauses.
    have = set()
    print('\nplain clauses first')
    for r in [SKIP, 'names', 'pronouns', 'is and was', 'passive without by', 'verbs without an object', 'present tense', 'helper verbs',
              'short clauses on a noun', 'subordinate clauses', 'two predicates or sentences', 'who, which, that clauses', 'verb with a verb', 'said that']:
        have.add(r)
        print(f'{r:32}{sum(s <= have for s in test) / len(test):>8.0%}')
    k = sorted(sum(t.dep_ == 'prep' for t in d) for d in D)
    print('\nprepositional phrases per sentence: median', k[len(k) // 2], ', 3 or more in', f'{sum(x > 2 for x in k) / len(k):.0%}')


if __name__ == '__main__':
    main()
