#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""The clause rules against spaCy, when a clause may borrow its subject from another one.

python joined.py sentences.json sentences.pt [--show]
spaCy leaves "won" in "she ran and won" without a subject. Here its tree is followed to the one that is meant.
"""
import collections
import random
import sys

import torch

import artifacts
import check
import choose

OBJECT_CONTROL = {'allow', 'ask', 'help', 'let', 'enable', 'encourage', 'order', 'invite', 'want', 'require', 'force', 'cause', 'lead', 'teach', 'tell',
                  'persuade', 'permit', 'expect', 'urge', 'advise', 'get', 'make', 'see', 'hear', 'watch', 'find', 'keep', 'leave', 'have', 'request'}
ANY = '?'


def own(v, kinds):
    return next((c for c in v.children if c.dep_ in kinds), None)


def subject(v, depth=0):
    """The word that does the action (or undergoes it, in a passive), or ANY if the tree doesn't say."""
    s = own(v, check.events.SUBJECT)
    if s is not None:
        if s.tag_ in ('WDT', 'WP') or s.lower_ == 'that' and s.tag_ != 'DT':
            r = v
            while r.dep_ in ('conj', 'xcomp', 'ccomp') and r.head != r:
                r = r.head
            return r.head.i if r.dep_ == 'relcl' else s.i
        return s.i
    h = v.head
    if depth > 5 or v.dep_ == 'ROOT':
        return None if v.dep_ == 'ROOT' else ANY
    if v.dep_ == 'acl':
        return h.i if v.tag_ in ('VBN', 'VBD', 'VBG') else ANY
    if v.dep_ in ('conj', 'advcl', 'xcomp') and h.pos_ in ('VERB', 'AUX'):
        o = own(h, ('dobj',))
        if v.dep_ == 'xcomp' and o is not None and h.lemma_ in OBJECT_CONTROL:
            return o.i
        return subject(h, depth + 1)
    if v.dep_ == 'pcomp' and h.head.pos_ in ('VERB', 'AUX'):
        return subject(h.head, depth + 1)
    return ANY


def truth(d):
    """{verb: (who, what, rules needed)}"""
    out = {}
    for v, (_, what, need) in check.spacy_events(d).items():
        t = d[v]
        w = own(t, check.events.OBJECT)
        if w is not None and w.dep_ == 'dobj' and w.tag_ in ('WDT', 'WP') and t.dep_ == 'relcl':
            what = t.head.i
        out[v] = subject(t), what, need
    return out


def compare(docs, read):
    rows = []
    for k, (d, acts) in enumerate(zip(docs, read, strict=True)):
        ours = {v - 1: (s - 1 if isinstance(s, int) else None, o - 1 if isinstance(o, int) else None, rule, round(x, 3)) for rule, v, s, o, x in acts}
        theirs = truth(d)
        for v in sorted(set(ours) | set(theirs)):
            a, b = theirs.get(v), ours.get(v)
            verdict = ('not read' if b is None else 'no such action' if a is None else
                       'other subject' if a[0] not in (ANY, b[0]) else 'other object' if a[1] != b[1] else 'same')
            rows.append((k, v, a, b, verdict))
    return rows


def report(name, docs, acts):
    rows = compare(docs, acts)
    ours, theirs = [r for r in rows if r[3]], [r for r in rows if r[2]]
    c = collections.Counter(r[4] for r in ours)
    print(f"{name:24} read {len(ours)} of {len(theirs)}: same {c['same'] / len(ours):.1%}, other subject {c['other subject'] / len(ours):.1%}, other object {c['other object'] / len(ours):.1%}, "
          f"no such action {c['no such action'] / len(ours):.1%} | all actions read the same {c['same'] / len(theirs):.1%}", flush=True)
    return rows


def main():
    docs = [d for _, d in check.count.load(sys.argv[1])]
    data = artifacts.data(sys.argv[2])
    g = choose.given(docs, data, artifacts.learned(f'{check.HERE}/run/use_layer.pt', 'use_layer'), guess=True)
    report('seven rules', docs, check.prolog(docs, given=g, rules='plain'))
    acts = check.prolog(docs, given=g, rules='all')
    rows = report('with the six', docs, acts)
    report("the same, spaCy's uses", docs, check.prolog(docs, tags=True, rules='all'))
    by = collections.defaultdict(collections.Counter)
    for r in rows:
        if r[3]:
            by[r[3][2]][r[4]] += 1
    for rule, c in sorted(by.items(), key=lambda x: -sum(x[1].values())):
        print(f"  {rule:18}{c['same']:>5} of {sum(c.values()):<5} the same")
    if '--show' in sys.argv:
        name = lambda d, i: d[i].text if isinstance(i, int) else str(i)      # noqa: E731
        for want in ('not read', 'no such action', 'other subject', 'other object'):
            some = [r for r in rows if r[4] == want]
            print(f'\n{want}: {len(some)}')
            for k, v, a, b, _ in random.Random(3).sample(some, min(16, len(some))):
                d = docs[k]
                print(' ', d[max(0, v - 15):v + 9].text, '\n     spaCy', a and [name(d, a[0]), d[v].text, name(d, a[1]), d[v].dep_], '| ours', b and [name(d, b[0]), d[v].text, name(d, b[1]), *b[2:]])


if __name__ == '__main__':
    main()
