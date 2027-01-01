#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""New sentences in which Prolog reads something, from those that ../topic_gates/harvest.py found and nobody has judged. No label and no score is read.

    python3 direction_draw.py test HARVEST_DIR WORK_DIR        # run/pairs.json, readings.json, order.json, flow.json, and WORK_DIR/cand
    python3 direction_draw.py practice HARVEST_DIR             # run/practice_order.json, for the sentences of ../topic_gates

HARVEST_DIR is the WORK_DIR of ../topic_gates. The word order is a cheap rival for Prolog: who stands before the action word, and does "by" or a form of "to be" turn that round?
"""
import collections
import glob
import hashlib
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, f'{HERE}/../topic_gates']
import harvest  # noqa: E402
actions = harvest.actions

EACH = 9
OLD = f'{HERE}/../topic_gates'
BY = re.compile(r'\W+(?:\w+\W+){0,2}?by\b', re.I)
BE = re.compile(r'\b(?:is|are|was|were|been|being|be)\W+(?:\w+ly\W+)?$', re.I)


def order(forms, anchor, text):
    """[1 when X comes out as the doer, -1 when the other party does, 0 when a word is missing; 1 when it looks passive]"""
    acts, names = ([m.span() for m in re.finditer(rf'\b(?:{p})', text, re.I)] for p in (forms, anchor))
    near = min(((max(q[0] - p[1], p[0] - q[1]), p, q) for p in acts for q in names if p[1] <= q[0] or q[1] <= p[0]), default=None)
    if near is None:
        return [0, 0]
    _, act, name = near
    passive = bool(BY.match(text[act[1]:]) or BE.search(text[:act[0]]))
    return [1 if (name[1] <= act[0]) != passive else -1, int(passive)]


def told(work):
    """{(pair, sentence): text} of every sentence that ../topic_gates judged. Stops unless they are exactly the ones it froze."""
    was, out = actions.read(f'{OLD}/frozen.json'), {}
    for which, name in (('practice', 'practice_texts'), ('test', 'texts')):
        rows = harvest.texts(work, which)
        if {' '.join(k): hashlib.sha256(t.encode()).hexdigest() for k, t in rows.items()} != was[name]:
            raise SystemExit(f'the {which} sentences are not the ones that ../topic_gates froze')
        out |= rows
    return out


def of_topics(work):
    """What is left out here: the paragraph, the text and the id of every sentence that ../topic_gates judged."""
    rows = told(work)
    return {'paragraph': {s.split('#')[0] for _, s in rows}, 'text': {harvest.plain(t) for t in rows.values()}}, {s for _, s in rows}


def test(work, target):
    if os.path.exists(f'{HERE}/frozen.json'):
        raise SystemExit('the test is frozen')
    before, ids = of_topics(work)
    text = {r['id']: r['text'] for w in ('practice', 'test') for r in actions.read(f'{work}/{w}_sentences.json')}
    names = {p['id']: p for w in ('practice', 'test') for p in actions.read(f'{work}/{w}_pairs.json')}
    every = [r for f in sorted(glob.glob(f'{work}/*_read_???.json')) for r in actions.read(f)]
    read = [r for r in every if r['by'] or r['to']]
    found = [r for r in read if r['sentence'] not in ids]
    rows, gone = harvest.once(found, text, before)
    some = collections.defaultdict(list)
    for r in rows:
        some[r['relation']].append(r)
    kept = [{**{n: r[n] for n in ('pair', 'relation', 'sentence', 'by', 'to')}, 'sampled': round(min(1, EACH / len(v)), 4)}
            for _, v in sorted(some.items()) for r in sorted(v, key=lambda r: harvest.order('direction', r['relation'], r['sentence']))[:EACH]]
    kept.sort(key=lambda r: (r['pair'], r['sentence']))
    mine = [names[p] for p in sorted({r['pair'] for r in kept})]
    os.makedirs(f'{target}/cand', exist_ok=True)
    for p in mine:
        actions.write(f"{target}/cand/{p['id']}.json", {'top': [{'id': r['sentence'], 'text': text[r['sentence']]} for r in kept if r['pair'] == p['id']]})
    actions.write(f'{HERE}/run/pairs.json', mine)
    actions.write(f'{HERE}/run/readings.json', kept)
    forms = actions.everything()
    actions.write(f'{HERE}/run/order.json', {f"{r['pair']} {r['sentence']}": order(forms[r['relation']][0], names[r['pair']]['anchor'], text[r['sentence']]) for r in kept})
    flow = {'sentences of ../topic_gates, before its draws': len(every), 'with a reading by Prolog': len(read), 'and never judged': len(found), 'taken out': dict(gone), 'left to draw from': len(rows),
            'drawn': len(kept), 'actions': len(some), 'pairs': len(mine)}
    actions.write(f'{HERE}/run/flow.json', flow)
    print(flow)


def practice_order(work):
    """The word order of every practice sentence, from the texts that ../topic_gates froze."""
    text, forms, out = told(work), actions.everything(), {}
    for w in ('practice', 'test'):
        names = {p['id']: p for p in actions.read(f'{OLD}/{w}_pairs.json')}
        out |= {f'{p} {s}': order(forms[names[p]['relation']][0], names[p]['anchor'], t) for (p, s), t in text.items() if p in names}
    return out


def practice(work):
    out = practice_order(work)
    actions.write(f'{HERE}/run/practice_order.json', out)
    print(len(out), 'sentences')


if __name__ == '__main__':
    {'test': test, 'practice': practice}[sys.argv[1]](*sys.argv[2:])
