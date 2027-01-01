#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""New actions and sentences to try the noun rules on. They share no action with the sentences the rules were written from.

    python3 pairs.py count RELEVER_DIR counts.json                      # which names stand on both sides of an action
    python3 pairs.py pick counts.json pairs.json
    python3 pairs.py scan RELEVER_DIR pairs.json WORK_DIR
    python3 pairs.py rank ENCODER_DIR pairs.json WORK_DIR OUT_DIR K N   # every Nth name from the Kth

The same steps as ../who_did_what, but only sentences with the action's words are kept, because the rules read no others.
"""
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, f'{HERE}/../who_did_what')
import relations  # noqa: E402
from relations import COMPANY, COUNTRY, GROUP, direct, toward  # noqa: E402

NEW = {
    'embargo': direct(r'embargo\w*', COUNTRY, 'imposed an embargo on'), 'boycott': direct(r'boycott\w*', COUNTRY, 'boycotted'),
    'tariff': direct(r'tariffs?\b', COUNTRY, 'imposed tariffs on'), 'strike': direct(r'(air ?)?strik(e|es|ing)\b|struck\b', COUNTRY, 'launched strikes on'),
    'raid': direct(r'raid(s|ed|ing|ers?)?\b', COUNTRY, 'raided'), 'siege': direct(r'(be)?sieg\w+', COUNTRY, 'besieged'),
    'subsidize': direct(r'subsid(y|ies|i[sz]\w+)\b', COUNTRY, 'subsidized'), 'blame': direct(r'blam\w+', COUNTRY, 'blamed'),
    'denounce': direct(r'denounc\w+|denunciation\w*', COUNTRY, 'denounced'), 'praise': direct(r'prais\w+', COUNTRY, 'praised'),
    'pressure': direct(r'pressur\w+', COUNTRY, 'put pressure on'), 'protest': direct(r'protest(s|ed|ing)?\b', COUNTRY, 'protested against'),
    'rescue': direct(r'rescu\w+', COUNTRY, 'rescued'), 'spy': direct(r'sp(y|ies|ied|ying)\b|espionage\b', COUNTRY, 'spied on'),
    'deport': toward(r'deport\w*', COUNTRY, 'deported people'), 'grant': toward(r'grant(s|ed|ing)?\b', COUNTRY, 'gave grants'),
    'intervene': toward(r'interven\w+', COUNTRY, 'intervened', 'in '), 'missile': toward(r'missiles?\b', COUNTRY, 'supplied missiles'),
    'complain': direct(r'complain\w*', COMPANY, 'filed a complaint against'), 'bid': toward(r'bid(s|der|ders|ding)?\b', COMPANY, 'made a bid', 'for '),
    'manage': direct(r'manag(e|es|ed|ing|ement|ers?)\b', COMPANY, 'managed'), 'lease': toward(r'leas(e|es|ed|ing)\b', COMPANY, 'leased property'),
    'pay': toward(r'pa(y|ys|id|ying|yments?)\b', COMPANY, 'paid money'), 'contract': toward(r'contract(s|ed|ing|ors?)?\b', COMPANY, 'awarded a contract'),
    'distribute': toward(r'distribut\w+', COMPANY, 'distributed products'), 'endorse': direct(r'endors\w+', GROUP, 'endorsed'),
    'audit': direct(r'audit\w*', GROUP, 'audited'), 'lobby': direct(r'lobb(y|ied|ies|ying|yists?)\b', GROUP, 'lobbied'),
    'award': toward(r'award(s|ed|ing)?\b', GROUP, 'gave an award'), 'evaluate': direct(r'evaluat\w+', GROUP, 'evaluated')}
assert not set(NEW) & {*relations.PRACTICE, *relations.TEST}
relations.TEST = NEW
relations.PRACTICE = {}
import gather  # noqa: E402
import pick_pairs  # noqa: E402

WANTED, KEPT = 40, 20
pick_pairs.LEAST = 3


ANCHOR = {   # other ways to write a name, and its adjective
    'European Union': r'european union|(?-i:EU)\b', 'UNHCR': r'unhcr|un refugee agency|united nations high commissioner for refugees',
    'Turkey': r'turk(ey|ish)|türkiye', 'Palestine': r'palestin', 'Tesla': r'(?-i:Tesla)\b', 'World Health Organization': r'world health organi[sz]ation|(?-i:WHO)\b',
    'Vietnam': r'vietnam', 'Ghana': r'ghana', 'Ireland': r'ireland|irish', 'Italy': r'ital(y|ian)', 'Sierra Leone': r'sierra leone',
    'Ukraine': r'ukrain', 'Greece': r'gree(ce|k)', 'Spotify': r'spotify', 'North Korea': r'north korea|(?-i:DPRK)\b', 'Disney': r'disney',
    'UNESCO': r'unesco', 'European Commission': r'european commission'}


def pick(counts, target):
    out = pick_pairs.draw(json.load(open(counts)), NEW, WANTED, set())
    rows = [{'id': f'n{i:02}', 'relation': k, 'x': n, 'anchor': ANCHOR.get(n, n.lower())} for i, (k, n) in enumerate(out)]
    open(target, 'w').write('[\n' + ',\n'.join(json.dumps(r, ensure_ascii=False) for r in rows) + '\n]\n')
    print(len(rows), 'pairs,', len({r['relation'] for r in rows}), 'actions,', len({r['x'] for r in rows}), 'names')


def seen():
    """Sentences that the rules were written from, or that stood beside them."""
    return {r['sentence'] for n in ('practice_rows', 'rows') for r in json.load(open(f'{HERE}/../who_did_what/run/{n}.json'))}


def rank(model, pairs, work, target, k, n):
    import numpy as np
    os.cpu_count = lambda: 1
    encode, known = gather.retrieve.Encoder(model), seen()
    os.makedirs(target, exist_ok=True)
    pairs = json.load(open(pairs))
    for x in sorted({p['x'] for p in pairs})[int(k)::int(n)]:
        rows = json.load(open(f'{work}/{x}.json'))
        for p in (p for p in pairs if p['x'] == x):
            look = re.compile(r'\b(?:' + NEW[p['relation']][0] + ')', re.I)
            mine = [r for r in rows if look.search(r[1]) and r[0] not in known and len(r[1]) <= 400]
            cosine = np.round((encode([t for _, t in mine], 16) @ encode(list(relations.statements(p['relation'], x).values())).T).max(1), 6)
            top = gather.candidates.best(cosine, mine, KEPT)
            json.dump({'pair': p['id'], 'sentences': len(mine), 'top': [
                {'id': mine[i][0], 'cosine': float(cosine[i]), 'text': mine[i][1]} for i in top]}, open(f"{target}/{p['id']}.json", 'w'), indent=0, ensure_ascii=False)
            print(p['id'], p['relation'], x, len(mine), flush=True)


if __name__ == '__main__':
    {'count': pick_pairs.count, 'pick': pick, 'scan': gather.scan, 'rank': rank}[sys.argv[1]](*sys.argv[2:])
