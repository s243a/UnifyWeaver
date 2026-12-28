#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""New pairs of searches for the related words. They share no action and no sentence with anything that was judged before.

    python3 seek.py count RELEVER_DIR counts.json            # which names stand on both sides of an action
    python3 seek.py pick counts.json pairs.json
    python3 seek.py seen CAND_DIR ...                            # run/seen_texts.json, hashes of every text that was judged before
    python3 seek.py scan RELEVER_DIR pairs.json WORK_DIR
    python3 seek.py rank ENCODER_DIR QUICK_DIR pairs.json WORK_DIR CAND_DIR K N   # every Nth name from the Kth
    python3 seek.py model CAND_DIR OUT.json K N              # the language model's score, both ways round
    python3 seek.py join run/model.json OUT.json ...         # the parts of it in one file

The steps are those of ../rule_gates/searches.py, with other actions.
"""
import glob
import hashlib
import importlib.util
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location('gate_searches', f'{HERE}/../rule_gates/searches.py')
before = importlib.util.module_from_spec(spec)
spec.loader.exec_module(before)
from relations import COMPANY, COUNTRY, GROUP, direct, toward  # noqa: E402

GATE_ACTIONS, OLD_ACTIONS, OLD_SENTENCES = before.NEW, before.others, before.judged
NEW = {
    'humiliate': direct(r'humiliat\w+', COUNTRY, 'humiliated'), 'devastate': direct(r'devastat\w+|ravag\w+', COUNTRY, 'devastated'),
    'destroy': direct(r'destroy\w*|destruction\b', COUNTRY, 'destroyed'), 'capture': direct(r'captur\w+', COUNTRY, 'captured'),
    'control': direct(r'control(s|led|ling|lers?)?\b', COUNTRY, 'controlled'), 'respect': direct(r'respect(s|ed|ing)?\b', COUNTRY, 'respected'),
    'fear': direct(r'fear(s|ed|ing)?\b', COUNTRY, 'feared'), 'thank': direct(r'thank(s|ed|ing)?\b', COUNTRY, 'thanked'),
    'oppress': direct(r'oppress\w*', COUNTRY, 'oppressed'), 'settle': direct(r'settle(s|d|ment|ments|r|rs)?\b|settling\b', COUNTRY, 'settled'),
    'deceive': direct(r'deceiv\w+|deception\b', COUNTRY, 'deceived'), 'disarm': direct(r'disarm\w*', COUNTRY, 'disarmed'),
    'govern': direct(r'govern(s|ed|ing|ance)?\b', COUNTRY, 'governed'), 'seize': direct(r'seiz\w+', COUNTRY, 'seized'),
    'displace': direct(r'displac\w+', COUNTRY, 'displaced'), 'trust': direct(r'(dis|mis)?trust(s|ed|ing)?\b', COUNTRY, 'trusted'),
    'ignore': direct(r'ignor(e|es|ed|ing)\b', COUNTRY, 'ignored'), 'equip': direct(r'equip(s|ped|ping|ment)?\b', COUNTRY, 'equipped'),
    'modernize': direct(r'moderni[sz]\w+', COUNTRY, 'helped modernize'), 'administer': direct(r'administ(er|ers|ered|ering|ration|rations|rators?)\b', COUNTRY, 'administered'),
    'transfer': toward(r'transfer\w*', COUNTRY, 'transferred people or goods'), 'provide': toward(r'provid(e|es|ed|ing|ers?)\b', COUNTRY, 'provided supplies'),
    'object': toward(r'object(s|ed|ing|ions?)\b', COUNTRY, 'objected'), 'respond': toward(r'respon(d\w*|ses?)\b', COUNTRY, 'responded'),
    'concede': toward(r'conced\w+|concessions?\b', COUNTRY, 'conceded something'), 'appeal': toward(r'appeal(s|ed|ing)?\b', COUNTRY, 'appealed'),
    'pay tribute': toward(r'tribut(e|es|ary|aries)\b', COUNTRY, 'paid tribute'),
    'merge into': toward(r'merg(e|es|ed|ing|ers?)\b', COMPANY, 'was merged', 'into '), 'target': direct(r'target(s|ed|ing)?\b', COMPANY, 'targeted'),
    'restructure': direct(r'(restructur|reorgani[sz])\w+', COMPANY, 'restructured'), 'operate': direct(r'operat(e|es|ed|ing|ors?)\b', COMPANY, 'operated'),
    'build for': toward(r'buil(d|ds|t|ding|ders?)\b', COMPANY, 'built products', 'for '), 'publish for': toward(r'publish\w*', COMPANY, 'published titles', 'for '),
    'poach': direct(r'poach\w*', COMPANY, 'poached people from'), 'purchase': direct(r'purchas\w+', COMPANY, 'purchased'),
    'imitate': direct(r'imitat\w+|mimic\w*', COMPANY, 'imitated'), 'retain': direct(r'retain\w*', COMPANY, 'retained'),
    'undercut': direct(r'undercut\w*', COMPANY, 'undercut'), 'employ': direct(r'employ(s|ed|ing)?\b', COMPANY, 'employed people from'),
    'instruct': direct(r'instruct\w*', GROUP, 'instructed'), 'order': direct(r'order(ed|ing)\b', GROUP, 'ordered'),
    'invite': direct(r'invit\w+', GROUP, 'invited'), 'authorize': direct(r'authori[sz]\w+', GROUP, 'authorized'),
    'appoint': direct(r'appoint\w*', GROUP, 'appointed'), 'create': direct(r'creat(e|es|ed|ing|ors?|ion)\b', GROUP, 'created'),
    'inform': direct(r'inform(s|ed|ing)\b', GROUP, 'informed'), 'cite': direct(r'cit(e|es|ed|ing)\b', GROUP, 'cited'),
    'reward': direct(r'reward\w*', GROUP, 'rewarded'), 'admit': direct(r'admit\w*|admission\b', GROUP, 'admitted'),
    'suspend': direct(r'suspen\w+', GROUP, 'suspended'), 'review': direct(r'review(s|ed|ing|ers?)?\b', GROUP, 'reviewed'),
    'reform': direct(r'reform(s|ed|ing)?\b', GROUP, 'reformed'), 'educate': direct(r'educat(e|es|ed|ing)\b', GROUP, 'educated'),
    'subcontract': direct(r'subcontract\w*', COMPANY, 'subcontracted work to')}
WANTED, EACH, SEED, LEAST = 150, 4, 20270104, 3


def actions():
    """Every action so far, these included."""
    import look
    return {**look.ACTIONS, **GATE_ACTIONS, **NEW}


def others():
    """Actions that were judged before."""
    return OLD_ACTIONS() | set(GATE_ACTIONS)


def judged():
    """Every sentence that was judged before, whatever for."""
    return OLD_SENTENCES() | {k.split(' ')[1] for k in json.load(open(f'{HERE}/../rule_gates/run/votes.json'))['A']}


# The older script does the work, with these actions, this seed and these files in place of its own.
before.NEW, before.WANTED, before.EACH, before.SEED, before.LEAST = NEW, WANTED, EACH, SEED, LEAST
before.others, before.judged = others, judged


def pick(counts, target):
    _, pick_pairs = before.use()
    out = pick_pairs.draw(json.load(open(counts)), NEW, WANTED, set(), each=EACH)
    known = {**json.load(open(f'{HERE}/../other_party/anchors.json')), **json.load(open(f'{HERE}/../rule_gates/anchors.json'))}
    more = json.load(open(f'{HERE}/anchors.json'))
    rows = [{'id': f'r{i:03}', 'relation': k, 'x': n, 'anchor': more.get(n) or known.get(n) or re.escape(n.lower())} for i, (k, n) in enumerate(out)]
    with open(target, 'w') as f:
        f.write('[\n' + ',\n'.join(json.dumps(r, ensure_ascii=False) for r in rows) + '\n]\n')
    print(len(rows), 'pairs,', len({r['relation'] for r in rows}), 'actions,', len({r['x'] for r in rows}), 'names')
    print('no other way to write:', sorted({r['x'] for r in rows} - {*known, *more}))


def digest(text):
    return hashlib.sha256(' '.join(text.split()).encode()).hexdigest()[:16]


def seen(*folders):
    """The same text can stand in two articles under two ids."""
    out = {digest(r['text']) for d in folders for p in sorted(glob.glob(f'{d}/*.json')) for r in json.load(open(p))['top']}
    with open(f'{HERE}/run/seen_texts.json', 'w') as f:
        json.dump(sorted(out), f, indent=0)
    print(len(out), 'texts')


def drop(work):
    """Takes out the texts that were judged before under another id."""
    known, gone = set(json.load(open(f'{HERE}/run/seen_texts.json'))), 0
    for path in sorted(glob.glob(f'{work}/*.json')):
        rows = json.load(open(path))
        kept = [r for r in rows if digest(r[1]) not in known]
        gone += len(rows) - len(kept)
        with open(path, 'w') as f:
            json.dump(kept, f)
    print(gone, 'texts judged before under another id and taken out')


def scan(root, pairs, work):
    before.scan(root, pairs, work)
    drop(work)


def model(cand, target, k, n):
    before.use()
    import wording
    from relations import statements
    jobs = [(p['id'], r['id'], w, r['text'], s) for p in json.load(open(f'{HERE}/pairs.json')) for r in json.load(open(f"{cand}/{p['id']}.json"))['top']
            for w, s in statements(p['relation'], p['x']).items()][int(k)::int(n)]
    said = wording.Entail(os.environ['MNLI_DIR'])([j[3:] for j in jobs])
    with open(target, 'w') as f:
        json.dump([[*j[:3], s] for j, s in zip(jobs, said)], f)


if __name__ == '__main__':
    what, *rest = sys.argv[1:]
    {'count': lambda *a: before.use()[1].count(*a), 'pick': pick, 'seen': seen, 'scan': scan, 'rank': lambda *a: before.use()[0].rank(*a), 'model': model,
     'join': before.join}[what](*rest)
