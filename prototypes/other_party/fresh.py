#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""New actions and sentences to try the check on. They share no action and no sentence with those it was written from.

    python3 fresh.py count RELEVER_DIR counts.json            # which names stand on both sides of an action
    python3 fresh.py pick counts.json pairs.json
    python3 fresh.py scan RELEVER_DIR pairs.json WORK_DIR
    python3 fresh.py draw pairs.json WORK_DIR POOL_DIR        # MANY sentences with the action's words for each pair, by chance
    python3 fresh.py lifted pairs.json POOL_DIR POOL_READ.json CAND_DIR run/read.json selection.json

POOL_READ.json is what look.py finds in POOL_DIR. The check can only take away what the noun rules lift, so the readers get
the sentences that those rules lift, at most LIFTED of a pair, and beside them OTHERS that no rule lifts, so that they
can't tell from the packet what the rules said.
"""
import hashlib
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


def once(rows):
    """A dictionary, unless a key stands there twice."""
    out = dict(rows)
    if len(out) != len(rows):
        raise SystemExit('a sentence of a pair stands there twice')
    return out


def digest(rows):
    return hashlib.sha256(json.dumps(sorted(rows)).encode()).hexdigest()


def lifted(pairs, pool, read, target, mine, receipt):
    """Draws the sentences for the readers. receipt gets the drawn ids with the direction of each lift, and the counts for every pair."""
    os.makedirs(target, exist_ok=True)
    pairs, rng = json.load(open(pairs)), random.Random(SEED)
    rows = once([((r['pair'], r['sentence']), r) for r in json.load(open(read))])
    texts = once([((p['id'], r['id']), r['text']) for p in pairs for r in json.load(open(f"{pool}/{p['id']}.json"))['top']])
    action = {p['id']: p['relation'] for p in pairs}
    if set(rows) != set(texts) or any(r['relation'] != action[r['pair']] or r['old'] not in ([0, 0], [0, 1], [1, 0], [1, 1]) for r in rows.values()):
        raise SystemExit('the readings are not of this pool')
    way = {k: None if r['old'][0] == r['old'][1] else 'by' if r['old'][0] else 'to' for k, r in rows.items()}
    keep, counts = [], {}
    for p in pairs:
        some = sorted(k for k in rows if k[0] == p['id'])
        up = [k for k in some if way[k]]
        drawn = rng.sample(up, min(LIFTED, len(up)))
        keep += drawn
        counts[p['id']] = {'pool': len(some), 'one direction': len(up), 'both directions': sum(rows[k]['old'] == [1, 1] for k in some), 'drawn': len(drawn)}
    others = rng.sample(sorted(k for k in rows if not way[k]), OTHERS)
    for p in pairs:
        top = [{'id': s, 'cosine': 0, 'text': texts[i, s]} for i, s in sorted(keep + others) if i == p['id']]
        with open(f"{target}/{p['id']}.json", 'w') as f:
            json.dump({'pair': p['id'], 'top': top}, f, indent=0, ensure_ascii=False)
    with open(mine, 'w') as f:
        f.write('[\n' + ',\n'.join(json.dumps(rows[k], ensure_ascii=False) for k in sorted(keep + others)) + '\n]\n')
    with open(receipt, 'w') as f:
        json.dump({'seed': SEED, 'at most of a pair': LIFTED, 'sha256 of the pool': digest([*k, t] for k, t in texts.items()),
                   'sha256 of every old answer in the pool': digest([*k, *r['old']] for k, r in rows.items()), 'pairs': counts,
                   'lifts': {' '.join(k): way[k] for k in sorted(keep)}, 'others': [' '.join(k) for k in sorted(others)]}, f, indent=0)
    print(len(keep), 'of', sum(c['one direction'] for c in counts.values()), 'lifts, and', len(others), 'others')


if __name__ == '__main__':
    {'count': pick_pairs.count, 'pick': pick, 'scan': gather.scan, 'draw': draw, 'lifted': lifted}[sys.argv[1]](*sys.argv[2:])
