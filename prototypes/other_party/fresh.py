#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""New actions and sentences to try the check on. They share no action and no sentence with those it was written from.

    python3 fresh.py count RELEVER_DIR counts.json            # which names stand on both sides of an action
    python3 fresh.py pick counts.json pairs.json
    python3 fresh.py scan RELEVER_DIR pairs.json WORK_DIR
    python3 fresh.py draw pairs.json WORK_DIR POOL_DIR        # MANY sentences with the action's words for each pair, by chance
    python3 fresh.py lifted pairs.json POOL_DIR READ.json CAND_DIR

READ.json is what look.py finds in POOL_DIR. The check can only take away what the noun rules lift, so the readers get
the sentences that those rules lift, at most LIFTED of a pair, and beside them OTHERS that no rule lifts, so that they
can't tell from the packet what the rules said.
"""
import json
import os
import random
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, f'{HERE}/../who_did_what']
import relations  # noqa: E402
from relations import COMPANY, COUNTRY, GROUP, direct, toward  # noqa: E402

NEW = {
    'betray': direct(r'betray\w*', COUNTRY, 'betrayed'), 'shell': direct(r'shell(s|ed|ing|ings)\b', COUNTRY, 'shelled'),
    'isolate': direct(r'isolat\w+', COUNTRY, 'isolated'), 'provoke': direct(r'provo[ck]\w+', COUNTRY, 'provoked'),
    'urge': direct(r'urg(e|es|ed|ing)\b', COUNTRY, 'urged'), 'hack': direct(r'hack(s|ed|ing|ers?)?\b|cyber-?attack\w*', COUNTRY, 'hacked'),
    'exploit': direct(r'exploit\w*', COUNTRY, 'exploited'), 'loot': direct(r'loot(s|ed|ing|ers?)?\b|plunder\w*', COUNTRY, 'looted'),
    'overthrow': direct(r'overthr[eo]w\w*', COUNTRY, 'overthrew'), 'destabilize': direct(r'destabili[sz]\w+', COUNTRY, 'destabilized'),
    'dominate': direct(r'dominat\w+', COUNTRY, 'dominated'), 'resist': direct(r'resist\w*', COUNTRY, 'resisted'),
    'oppose': direct(r'oppos(e|es|ed|ing|ition)\b', COUNTRY, 'opposed'), 'monitor': direct(r'monitor(s|ed|ing)?\b', COUNTRY, 'monitored'),
    'welcome': direct(r'welcom\w+', COUNTRY, 'welcomed'), 'compensate': direct(r'compensat\w+', COUNTRY, 'compensated'),
    'pledge': toward(r'pledg\w+', COUNTRY, 'pledged money'), 'smuggle': toward(r'smuggl\w+', COUNTRY, 'smuggled goods', 'into '),
    'apologize': toward(r'apolog\w+', COUNTRY, 'apologized'), 'evacuate': direct(r'evacuat\w+', COUNTRY, 'evacuated'),
    'hire': direct(r'hir(e|es|ed|ing|ings)\b', COMPANY, 'hired'), 'outsource': toward(r'outsourc\w+', COMPANY, 'outsourced work'),
    'ship': toward(r'ship(s|ped|ping|ments?)\b', COMPANY, 'shipped products'), 'deliver': toward(r'deliver\w*', COMPANY, 'delivered products'),
    'promote': direct(r'promot\w+', COMPANY, 'promoted'), 'copy': direct(r'cop(y|ies|ied|ying)\b|imitat\w+', COMPANY, 'copied'),
    'bail out': direct(r'bail(s|ed|ing)?[ -]?outs?\b', COMPANY, 'bailed out'), 'develop for': toward(r'develop(s|ed|ing|ers?)\b', COMPANY, 'developed products', 'for '),
    'regulate': direct(r'regulat\w+', GROUP, 'regulated'), 'inspect': direct(r'inspect\w*', GROUP, 'inspected'),
    'nominate': direct(r'nominat\w+', GROUP, 'nominated'), 'consult': direct(r'consult\w*', GROUP, 'consulted'),
    'honor': direct(r'hono[u]?r(s|ed|ing)?\b', GROUP, 'honored'), 'rank': direct(r'rank(s|ed|ing|ings)?\b', GROUP, 'ranked'),
    'petition': direct(r'petition\w*', GROUP, 'petitioned'), 'host': direct(r'host(s|ed|ing)?\b', GROUP, 'hosted')}
OLD_NAMES = {k: v for k, v in {**relations.PRACTICE, **relations.TEST}.items()}
assert not set(NEW) & set(OLD_NAMES)
relations.PRACTICE, relations.TEST = {}, NEW
import gather  # noqa: E402
import pick_pairs  # noqa: E402

WANTED, MANY, LIFTED, OTHERS, SEED = 90, 60, 8, 60, 20261229
pick_pairs.LEAST = 3


def pick(counts, target):
    out = pick_pairs.draw(json.load(open(counts)), NEW, WANTED, set(), each=3)
    anchors = json.load(open(f'{HERE}/anchors.json'))
    rows = [{'id': f'c{i:02}', 'relation': k, 'x': n, 'anchor': anchors.get(n, re.escape(n.lower()))} for i, (k, n) in enumerate(out)]
    with open(target, 'w') as f:
        f.write('[\n' + ',\n'.join(json.dumps(r, ensure_ascii=False) for r in rows) + '\n]\n')
    print(len(rows), 'pairs,', len({r['relation'] for r in rows}), 'actions,', len({r['x'] for r in rows}), 'names')


def seen():
    """Sentences that the rules or the check were written from, or that stood beside them."""
    return {r['sentence'] for n in ('practice_rows', 'rows') for r in json.load(open(f'{HERE}/../who_did_what/run/{n}.json'))} | \
        {r['sentence'] for r in json.load(open(f'{HERE}/../noun_rules/run/answers.json'))}


def draw(pairs, work, target):
    os.makedirs(target, exist_ok=True)
    known, n = seen(), 0
    for p in json.load(open(pairs)):
        look = re.compile(r'\b(?:' + NEW[p['relation']][0] + ')', re.I)
        rows = sorted(r for r in json.load(open(f"{work}/{p['x']}.json")) if look.search(r[1]) and r[0] not in known and len(r[1]) <= 400)
        rows = random.Random(f"{SEED} {p['id']}").sample(rows, min(MANY, len(rows)))
        n += len(rows)
        with open(f"{target}/{p['id']}.json", 'w') as f:
            json.dump({'pair': p['id'], 'top': [{'id': a, 'cosine': 0, 'text': t} for a, t in rows]}, f, indent=0, ensure_ascii=False)
    print(n, 'sentences')


def lifted(pairs, pool, read, target):
    os.makedirs(target, exist_ok=True)
    rows, rng = json.load(open(read)), random.Random(SEED)
    up, rest = {}, []
    for r in rows:
        if r['old'][0] != r['old'][1]:
            up.setdefault(r['pair'], []).append(r['sentence'])
        else:
            rest.append((r['pair'], r['sentence']))
    keep = {(p, s) for p, some in sorted(up.items()) for s in rng.sample(sorted(some), min(LIFTED, len(some)))}
    n = len(keep)
    keep |= set(rng.sample(sorted(rest), min(OTHERS, len(rest))))
    for p in json.load(open(pairs)):
        top = [r for r in json.load(open(f"{pool}/{p['id']}.json"))['top'] if (p['id'], r['id']) in keep]
        with open(f"{target}/{p['id']}.json", 'w') as f:
            json.dump({'pair': p['id'], 'top': top}, f, indent=0, ensure_ascii=False)
    print(n, 'lifted and', len(keep) - n, 'others')


if __name__ == '__main__':
    {'count': pick_pairs.count, 'pick': pick, 'scan': gather.scan, 'draw': draw, 'lifted': lifted}[sys.argv[1]](*sys.argv[2:])
