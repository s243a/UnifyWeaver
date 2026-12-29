#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""New pairs of searches to try the gate on. They share no action and no sentence with anything that was judged before.

    python3 searches.py count RELEVER_DIR counts.json            # which names stand on both sides of an action
    python3 searches.py pick counts.json pairs.json
    python3 searches.py scan RELEVER_DIR pairs.json WORK_DIR
    python3 searches.py rank ENCODER_DIR QUICK_DIR pairs.json WORK_DIR CAND_DIR K N   # every Nth name from the Kth
    python3 searches.py model CAND_DIR OUT.json K N              # the language model's score, both ways round
    python3 searches.py join run/model.json OUT.json ...         # the parts of it in one file

The steps are those of ../who_did_what: the 30 sentences closest in meaning to either statement of the pair.
"""
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, f'{HERE}/../who_did_what', f'{HERE}/../other_wordings', f'{HERE}/../other_party']
import relations  # noqa: E402
from relations import COMPANY, COUNTRY, GROUP, direct, toward  # noqa: E402

FIRST = relations.PRACTICE, relations.TEST                       # before anyone puts other actions there

NEW = {
    'encircle': direct(r'encircl\w+', COUNTRY, 'encircled'), 'intimidate': direct(r'intimidat\w+', COUNTRY, 'intimidated'),
    'subjugate': direct(r'subjugat\w+|subdu\w+', COUNTRY, 'subjugated'), 'persuade': direct(r'persua\w+', COUNTRY, 'persuaded'),
    'repel': direct(r'repel\w*|repuls\w+', COUNTRY, 'repelled'), 'beat': direct(r'beat(s|en|ing)?\b', COUNTRY, 'beat'),
    'eliminate': direct(r'eliminat\w+', COUNTRY, 'eliminated'), 'infiltrate': direct(r'infiltrat\w+', COUNTRY, 'infiltrated'),
    'retaliate': direct(r'retaliat\w+', COUNTRY, 'retaliated against'), 'challenge': direct(r'challeng\w+', COUNTRY, 'challenged'),
    'insult': direct(r'insult\w*|offended\b', COUNTRY, 'insulted'), 'rebuild': direct(r'rebuil[dt]\w*|reconstruct\w+', COUNTRY, 'helped rebuild'),
    'encourage': direct(r'encourag\w+', COUNTRY, 'encouraged'), 'punish': direct(r'punish\w*', COUNTRY, 'punished'),
    'admire': direct(r'admir(e|es|ed|ing|ation)\b', COUNTRY, 'admired'), 'surround': direct(r'surround\w*', COUNTRY, 'surrounded'),
    'abandon': direct(r'abandon\w*', COUNTRY, 'abandoned'), 'expel': direct(r'expel\w*|expuls\w+', COUNTRY, 'expelled people from'),
    'cede': toward(r'ced(e|es|ed|ing)\b|cessions?\b', COUNTRY, 'ceded territory'), 'repatriate': toward(r'repatriat\w+', COUNTRY, 'repatriated people'),
    'send envoys': toward(r'ambassadors?\b|envoys?\b', COUNTRY, 'sent an ambassador'), 'offer': toward(r'offer(s|ed|ing)?\b', COUNTRY, 'offered help'),
    'promise': toward(r'promis\w+', COUNTRY, 'promised help'), 'return': toward(r'return(s|ed|ing)?\b', COUNTRY, 'returned territory or objects'),
    'send weapons': toward(r'weapon(s|ry)?\b', COUNTRY, 'sent weapons'), 'propose': toward(r'propos\w+', COUNTRY, 'made a proposal'),
    'owe': toward(r'ow(e|es|ed|ing)\b|debts?\b', COUNTRY, 'owed money'),
    'spin off': direct(r'sp(in|ins|un|inning)[ -]?offs?\b', COMPANY, 'spun off'), 'rename': direct(r'renam\w+|rebrand\w*', COMPANY, 'renamed'),
    'recruit from': direct(r'recruit\w*', COMPANY, 'recruited people from'), 'integrate': direct(r'integrat\w+', COMPANY, 'integrated'),
    'infringe': direct(r'infring\w+', COMPANY, 'infringed patents of'), 'divest': direct(r'divest\w*', COMPANY, 'divested'),
    'block': direct(r'block(s|ed|ing)?\b', COMPANY, 'blocked'), 'inspire': direct(r'inspir\w+', COMPANY, 'inspired'),
    'reject': direct(r'reject\w*', COMPANY, 'rejected an offer from'), 'surpass': direct(r'surpass\w*|overt(ake|akes|aken|aking|ook)\b|outperform\w*', COMPANY, 'surpassed'),
    'design for': toward(r'design(s|ed|ing|ers?)?\b', COMPANY, 'designed products', 'for '),
    'manufacture for': toward(r'manufactur\w+', COMPANY, 'manufactured products', 'for '),
    'join': direct(r'join(s|ed|ing)?\b', GROUP, 'joined'), 'withdraw from': direct(r'withdr[ae]w\w*', GROUP, 'withdrew from'),
    'assess': direct(r'assess\w*', GROUP, 'assessed'), 'notify': direct(r'notif\w+', GROUP, 'notified'),
    'contact': direct(r'contact(s|ed|ing)?\b', GROUP, 'contacted'), 'approve': direct(r'approv\w+', GROUP, 'approved'),
    'establish': direct(r'establish\w*', GROUP, 'established'), 'recommend': direct(r'recommend\w*', GROUP, 'recommended'),
    'question': direct(r'question(s|ed|ing)\b', GROUP, 'questioned'), 'help': direct(r'help(s|ed|ing)?\b', GROUP, 'helped'),
    'select': direct(r'select(s|ed|ing|ion)?\b', GROUP, 'selected'), 'lead': direct(r'l(ead(s|ing|ers?)?|ed)\b', GROUP, 'led'),
    'ask': direct(r'ask(s|ed|ing)?\b|request\w*', GROUP, 'asked')}
WANTED, EACH, SEED, LEAST = 120, 3, 20261230, 3


def others():
    """Actions that were judged before."""
    now = relations.PRACTICE, relations.TEST
    relations.PRACTICE, relations.TEST = FIRST
    try:
        import look
        return set(look.OLD_ACTIONS) | set(look.NOUN_ACTIONS) | set(look.fresh.NEW)
    finally:
        relations.PRACTICE, relations.TEST = now


def judged():
    """Every sentence that was judged before, whatever for."""
    return {k.split(' ')[1] for p in ('noun_rules', 'who_did_what', 'other_party') for k in json.load(open(f'{HERE}/../{p}/run/votes.json'))['A']} | \
        {k.split(' ')[1] for k in json.load(open(f'{HERE}/../who_did_what/run/practice_votes.json'))['A']}


def use():
    """Puts the new actions where the older scripts look for them."""
    relations.PRACTICE, relations.TEST = {}, NEW
    import gather
    import pick_pairs
    pick_pairs.ALL, pick_pairs.LEAST, pick_pairs.SEED = NEW, LEAST, SEED
    return gather, pick_pairs


def pick(counts, target):
    _, pick_pairs = use()
    out = pick_pairs.draw(json.load(open(counts)), NEW, WANTED, set(), each=EACH)
    anchors = json.load(open(f'{HERE}/../other_party/anchors.json'))
    more = json.load(open(f'{HERE}/anchors.json'))
    rows = [{'id': f'g{i:03}', 'relation': k, 'x': n, 'anchor': more.get(n) or anchors.get(n) or re.escape(n.lower())} for i, (k, n) in enumerate(out)]
    with open(target, 'w') as f:
        f.write('[\n' + ',\n'.join(json.dumps(r, ensure_ascii=False) for r in rows) + '\n]\n')
    print(len(rows), 'pairs,', len({r['relation'] for r in rows}), 'actions,', len({r['x'] for r in rows}), 'names')
    print('no other way to write:', sorted({r['x'] for r in rows} - {*anchors, *more}))


def scan(root, pairs, work):
    gather, _ = use()
    gather.scan(root, pairs, work)
    known, gone = judged(), 0
    for x in sorted({p['x'] for p in json.load(open(pairs))}):
        rows = json.load(open(f'{work}/{x}.json'))
        with open(f'{work}/{x}.json', 'w') as f:
            json.dump([r for r in rows if r[0] not in known], f)
        gone += sum(r[0] in known for r in rows)
    print(gone, 'judged before and taken out')


def model(cand, target, k, n):
    use()
    import wording
    pairs = json.load(open(f'{HERE}/pairs.json'))
    jobs = [(p['id'], r['id'], w, r['text'], s) for p in pairs for r in json.load(open(f"{cand}/{p['id']}.json"))['top']
            for w, s in relations.statements(p['relation'], p['x']).items()][int(k)::int(n)]
    said = wording.Entail(os.environ['MNLI_DIR'])([j[3:] for j in jobs])
    with open(target, 'w') as f:
        json.dump([[*j[:3], s] for j, s in zip(jobs, said)], f)


def join(target, *parts):
    out = {}
    for part in parts:
        for pair, sentence, way, s in json.load(open(part)):
            out.setdefault(f'{pair} {sentence}', {})[way] = s
    with open(target, 'w') as f:
        json.dump(out, f, indent=0, sort_keys=True)


if __name__ == '__main__':
    what, *rest = sys.argv[1:]
    {'count': lambda *a: use()[1].count(*a), 'pick': pick, 'scan': scan, 'rank': lambda *a: use()[0].rank(*a), 'model': model, 'join': join}[what](*rest)
