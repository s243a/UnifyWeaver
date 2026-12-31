#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""New sentences for the new actions, found, cut and read by the steps of ../topic_gates/harvest.py. No label and no score is read.

    python3 kind_harvest.py find RELEVER_DIR WORK_DIR
    python3 kind_harvest.py cut  RELEVER_DIR WORK_DIR
    python3 kind_harvest.py pairs WORK_DIR
    python3 kind_harvest.py read WORK_DIR K N        # what Prolog reads, every Nth part from the Kth
    python3 kind_harvest.py practice TOPIC_DIR       # is a phrase of the right kind anywhere in the used sentences
    python3 kind_harvest.py draw WORK_DIR TOPIC_DIR DIRECTION_DIR      # the work folders of ../topic_gates and ../direction_check
    python3 kind_harvest.py model WORK_DIR K N       # after draw; then: kind_harvest.py join WORK_DIR N
"""
import collections
import glob
import hashlib
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, f'{HERE}/../direction_check']
import kind_actions as new  # noqa: E402
import direction_draw as before  # noqa: E402

LAST = f'{HERE}/../direction_check'
harvest, actions = before.harvest, before.actions
harvest.SEED, EACH, WHICH = 'kind check 20270127', 18, 'test'
actions.everything = lambda: {**new.OLD, **new.NEW}
actions.of = lambda which: new.NEW if which == WHICH else {}


def find(root, work):
    actions.everything = lambda: new.NEW               # nothing else is looked for
    harvest.find(root, work)


def earlier(topics, direction):
    """What is left out: the paragraph, the text and the id of every sentence that the last two tests judged, exactly as they froze them. Older ones went out in cut."""
    out, ids = before.of_topics(topics)
    rows = {f"{p['id']} {r['id']}": r['text'] for p in actions.read(f'{LAST}/run/pairs.json') for r in actions.read(f"{direction}/cand/{p['id']}.json")['top']}
    if {k: hashlib.sha256(t.encode()).hexdigest() for k, t in rows.items()} != actions.read(f'{LAST}/frozen.json')['texts']:
        raise SystemExit('the sentences are not the ones that ../direction_check froze')
    mine = {k.split(' ')[1] for k in rows}
    return {'paragraph': out['paragraph'] | {s.split('#')[0] for s in mine}, 'text': out['text'] | {harvest.plain(t) for t in rows.values()}}, ids | mine


def raw(folder, pattern):
    """Every reading as Prolog's runs left it, each pair and sentence once."""
    rows = [r for f in sorted(glob.glob(f'{folder}/{pattern}')) for r in actions.read(f)]
    if len({(r['relation'], r['pair'], r['sentence']) for r in rows}) != len(rows):
        raise SystemExit(f'{folder}: a reading stands there twice')
    return rows


def drawn(work, topics, direction):
    """(the readings that are drawn, their pairs, the counts, the texts): the same each time, and nothing is written."""
    told, ids = earlier(topics, direction)
    text, names = {r['id']: r['text'] for r in actions.read(f'{work}/{WHICH}_sentences.json')}, {p['id']: p for p in actions.read(f'{work}/{WHICH}_pairs.json')}
    every = raw(work, f'{WHICH}_read_???.json')
    read = [r for r in every if r['by'] or r['to']]
    found = [r for r in read if r['sentence'] not in ids]
    rows, gone = harvest.once(found, text, told)
    some = collections.defaultdict(list)
    for r in rows:
        some[r['relation']].append(r)
    kept = [{**{n: r[n] for n in ('pair', 'relation', 'sentence', 'by', 'to')}, 'somewhere': r['kind_somewhere'], 'sampled': round(min(1, EACH / len(v)), 4)}
            for _, v in sorted(some.items()) for r in sorted(v, key=lambda r: harvest.order('draw', r['relation'], r['sentence']))[:EACH]]
    kept.sort(key=lambda r: (r['pair'], r['sentence']))
    mine = [names[p] for p in sorted({r['pair'] for r in kept})]
    flow = {'new actions': len(new.NEW), 'sentences found': len(every), 'with a reading by Prolog': len(read), 'and never judged': len(found), 'taken out': dict(gone), 'left to draw from': len(rows),
            'drawn': len(kept), 'actions drawn': len(some), 'pairs': len(mine),
            'actions whose words meet those of an earlier one in a drawn sentence': new.meets([(r['relation'], text[r['sentence']]) for r in kept])}
    return kept, mine, flow, text


def draw(work, topics, direction):
    if os.path.exists(f'{HERE}/frozen.json'):
        raise SystemExit('the test is frozen')
    kept, mine, flow, text = drawn(work, topics, direction)
    os.makedirs(f'{work}/cand', exist_ok=True)
    for p in mine:
        actions.write(f"{work}/cand/{p['id']}.json", {'top': [{'id': r['sentence'], 'text': text[r['sentence']]} for r in kept if r['pair'] == p['id']]})
    for name, what in (('kind_pairs', mine), ('readings', kept), ('flow', flow)):
        actions.write(f'{HERE}/run/{name}.json', what)
    print(flow)


def model(work, k, n):
    """The language model's score of both statements, every Nth pair from the Kth, by ../topic_gates/model.py."""
    import model as scorer
    scorer.main(f'{work}/cand', f'{HERE}/run/kind_pairs.json', f'{work}/model.json', k, n)


def joined(work, n):
    parts = [actions.read(f'{work}/model.json.{i}') for i in range(int(n))]
    out = {k: v for part in parts for k, v in sorted(part.items())}
    if len(out) != sum(map(len, parts)):
        raise SystemExit('two parts score the same sentence')
    return out


def join(work, n):
    actions.write(f'{HERE}/run/model.json', joined(work, n))


def somewhere(topics):
    """{pair and sentence of practice: is any phrase but X of the right kind}, from the raw readings that the last two tests drew from.
    Those tests didn't seal this value. It is taken out now, from the files they kept, and only where pair and readings are the ones that they froze."""
    got = {(r['relation'], r['sentence']): r for r in raw(topics, '*_read_???.json')}
    rows, out = [r for f in (f'{before.OLD}/run/practice_readings.json', f'{before.OLD}/run/test_readings.json', f'{LAST}/run/readings.json') for r in actions.read(f)], {}
    for r in rows:
        mine = got[r['relation'], r['sentence']]
        if any(mine[n] != r[n] for n in ('pair', 'by', 'to')):
            raise SystemExit(f"{r['pair']} {r['sentence']}: not the reading that was drawn")
        out[f"{r['pair']} {r['sentence']}"] = mine['kind_somewhere']
    return out


def practice(topics):
    actions.write(f'{HERE}/run/practice_somewhere.json', somewhere(topics))


if __name__ == '__main__':
    what, *rest = sys.argv[1:]
    if what == 'cut':
        harvest.cut(*rest, WHICH)
    elif what in ('pairs', 'read'):
        getattr(harvest, what)(rest[0], WHICH, *rest[1:])
    else:
        {'find': find, 'draw': draw, 'practice': practice, 'model': model, 'join': join}[what](*rest)
