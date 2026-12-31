#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""New pairs of searches for the fuller frames. They share no action and no sentence with anything that was judged before.

    python3 seek.py count RELEVER_DIR counts.json            # which names stand on both sides of an action
    python3 seek.py pick counts.json pairs.json
    python3 seek.py seen CAND_DIR ...                            # run/seen_texts.json, hashes of the texts of the last test, beside the older ones
    python3 seek.py scan RELEVER_DIR pairs.json WORK_DIR
    python3 seek.py rank ENCODER_DIR QUICK_DIR pairs.json WORK_DIR CAND_DIR K N   # every Nth name from the Kth
    python3 seek.py model CAND_DIR OUT.json K N              # the language model's score, both ways round
    python3 seek.py join run/model.json OUT.json ...         # the parts of it in one file

The steps are those of ../related_words/seek.py, with other actions. Import this file first of all.
"""
import glob
import importlib.util
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location('related_seek', f'{HERE}/../related_words/seek.py')
last = importlib.util.module_from_spec(spec)
spec.loader.exec_module(last)
from relations import COMPANY, COUNTRY, GROUP, direct, toward  # noqa: E402

LAST_ACTIONS, OLD_ACTIONS, OLD_SENTENCES, every = last.NEW, last.others, last.judged, last.actions
OLD_TEXTS = f'{HERE}/../related_words/run/seen_texts.json'
NEW = {
    'overrun': direct(r'overr[au]n\w*', COUNTRY, 'overran'), 'plunder': direct(r'plunder\w*|pillag\w+', COUNTRY, 'plundered'),
    'assault': direct(r'assault\w*', COUNTRY, 'assaulted'), 'sabotage': direct(r'sabotag\w+', COUNTRY, 'sabotaged'),
    'weaken': direct(r'weaken\w*', COUNTRY, 'weakened'), 'undermine': direct(r'undermin\w+', COUNTRY, 'undermined'),
    'demand': toward(r'demand(s|ed|ing)?\b', COUNTRY, 'demanded something', 'from '),
    'import': toward(r'import(s|ed|ing|ers?)?\b', COUNTRY, 'imported goods', 'from '),
    'deploy': toward(r'deploy\w*', COUNTRY, 'deployed forces'), 'reassure': direct(r'reassur\w+', COUNTRY, 'reassured'),
    'congratulate': direct(r'congratulat\w+', COUNTRY, 'congratulated'), 'mock': direct(r'mock(s|ed|ing|ery)?\b|ridicul\w+', COUNTRY, 'mocked'),
    'outperform': direct(r'outperform\w*|outscor\w+', COUNTRY, 'outperformed'), 'overtake': direct(r'overt(ak\w+|ook)', COUNTRY, 'overtook'),
    'eclipse': direct(r'eclips\w+|outstrip\w*', COUNTRY, 'eclipsed'), 'rely': toward(r'(rel(y|ies|ied|ying|iance)|depend(s|ed|ent|ence)?)\b', COUNTRY, 'relied', 'on '),
    'restrict': direct(r'restrict\w*', COUNTRY, 'restricted'), 'force': direct(r'forc(ed|ing)\b|compel\w*|coerc\w+', COUNTRY, 'forced'),
    'visit': direct(r'visit(s|ed|ing)?\b', COUNTRY, 'visited'), 'chase': direct(r'(chas|pursu)(e|es|ed|ing)\b', COUNTRY, 'chased'),
    'arrest': direct(r'arrest\w*|detain\w*', COUNTRY, 'arrested people from'), 'kill': direct(r'kill(s|ed|ing|ings)?\b|massacr\w+', COUNTRY, 'killed people from'),
    'shelter': direct(r'shelter\w*|asylum\b', COUNTRY, 'sheltered people from'),
    'eject': direct(r'knock\w* out|eject\w*|oust\w*', COUNTRY, 'knocked out'),
    'exempt': direct(r'exempt\w*', COUNTRY, 'exempted'), 'disrupt': direct(r'disrupt\w*', COUNTRY, 'disrupted'),
    'allocate': toward(r'allocat\w+', COUNTRY, 'allocated money'), 'tax': direct(r'tax(es|ed|ing|ation)?\b', COUNTRY, 'taxed'),
    'install for': toward(r'install\w*', COMPANY, 'installed equipment', 'for '), 'perform for': toward(r'(perform\w*|act(ed|ing))\b', COMPANY, 'performed work', 'for '),
    'market for': toward(r'market(ed|ing|s)?\b', COMPANY, 'marketed products', 'for '), 'pull from': toward(r'pull(s|ed|ing)?\b|remov(e|es|ed|ing|al)\b', COMPANY, 'removed products', 'from '),
    'insure': direct(r'insur(e|es|ed|ing|ers?)\b', COMPANY, 'insured'), 'charge': direct(r'charg(e|es|ed|ing)\b', COMPANY, 'charged'),
    'dismantle': direct(r'dismantl\w+|liquidat\w+|dissol\w+', COMPANY, 'dismantled'), 'credit': direct(r'credit(s|ed|ing)?\b', COMPANY, 'credited'),
    'reimburse': direct(r'reimburs\w+|refund\w*|repa(y|id|ys|ying|yments?)\b', COMPANY, 'reimbursed'),
    'sign': direct(r'sign(s|ed|ing)\b', COMPANY, 'signed a contract with'),
    'bribe': direct(r'brib\w+', COMPANY, 'bribed'), 'demote': direct(r'delist\w*|downgrad\w+', COMPANY, 'downgraded'),
    'dismiss': direct(r'dismiss\w*', GROUP, 'dismissed'), 'elect': direct(r'elect(s|ed|ing)\b', GROUP, 'elected'),
    'examine': direct(r'examin\w+|scrutini\w+', GROUP, 'examined'),
    'direct': direct(r'direct(s|ed|ing)\b', GROUP, 'directed'), 'mandate': direct(r'mandat\w+|oblig(e|es|ed|ing|at\w+)\b', GROUP, 'obliged'),
    'report to': toward(r'report(s|ed|ing)?\b', GROUP, 'reported'), 'write to': toward(r'(writ(e|es|ing|ten)|wrote|letters?)\b', GROUP, 'wrote'),
    'testify': direct(r'testif\w+|testimon\w+', GROUP, 'testified about'), 'applaud': direct(r'applau\w+', GROUP, 'applauded'),
    'attract': direct(r'attract(s|ed|ing)?\b', GROUP, 'attracted'), 'mislead': direct(r'misl(ead\w*|ed)\b', GROUP, 'misled'),
    'enable': direct(r'enabl\w+|allow(s|ed|ing)?\b|permit\w*', GROUP, 'allowed'), 'describe': direct(r'(describ|portray|depict)\w*', GROUP, 'described'),
    'study': direct(r'stud(y|ied|ies|ying)\b', GROUP, 'studied'), 'teach': direct(r'(teach\w*|taught)\b', GROUP, 'taught'),
    'staff': direct(r'staff(s|ed|ing)?\b', GROUP, 'staffed'), 'defund': direct(r'defund\w*|cut(s|ting)? (off )?funding', GROUP, 'cut funding for'),
    'delegate': toward(r'delegat\w+', GROUP, 'delegated tasks'), 'coordinate': direct(r'coordinat\w+', GROUP, 'coordinated'),
    'win': direct(r'w(in|ins|inning|on)\b|victor(y|ies)\b', COUNTRY, 'won against'), 'lose': toward(r'los(e|es|ing|t)\b', COUNTRY, 'lost'),
    'send': toward(r'sen(d|ds|t|ding)\b', COUNTRY, 'sent something'), 'receive': toward(r'receiv\w+', COUNTRY, 'received something', 'from '),
    'give': toward(r'g(ive|ives|iven|iving|ave)\b', COUNTRY, 'gave something'), 'borrow': toward(r'borrow\w*|debts?\b', COUNTRY, 'borrowed money', 'from '),
    'call on': direct(r'call(s|ed|ing)? (up)?on\b', COUNTRY, 'called on'), 'release for': toward(r'releas\w+', COMPANY, 'released products', 'for '),
    'produce for': toward(r'produc(e|es|ed|ing)\b', COMPANY, 'produced goods or shows', 'for '), 'work for': toward(r'work(s|ed|ing)?\b', COMPANY, 'worked', 'for '),
    'use': direct(r'us(e|es|ed|ing)\b', COMPANY, 'used products of'), 'choose': direct(r'cho(ose|oses|osen|se|osing)\b', GROUP, 'chose'),
    'name': direct(r'nam(es|ed|ing)\b', GROUP, 'named'),
    'affect': direct(r'affect\w*', GROUP, 'affected'), 'contribute': toward(r'contribut\w+', GROUP, 'contributed')}
WANTED, EACH, SEED, LEAST, DEPTH = 225, 12, 20270111, 5, 20


def actions():
    """Every action so far, these included."""
    return {**every(), **LAST_ACTIONS, **NEW}


def others():
    """Actions that were judged before."""
    return OLD_ACTIONS() | set(LAST_ACTIONS)


def judged():
    """Every sentence that was judged before, whatever for."""
    with open(f'{HERE}/../related_words/run/votes.json') as f:
        return OLD_SENTENCES() | {k.split(' ')[1] for k in json.load(f)['A']}


# The older scripts do the work, with these actions, this seed and these files in place of their own.
last.HERE, last.NEW, last.WANTED, last.EACH, last.SEED, last.LEAST = HERE, NEW, WANTED, EACH, SEED, LEAST
before = last.before
before.NEW, before.WANTED, before.EACH, before.SEED, before.LEAST = NEW, WANTED, EACH, SEED, LEAST
before.others, before.judged = others, judged


def pick(counts, target):
    _, pick_pairs = before.use()
    with open(counts) as f:
        out = pick_pairs.draw(json.load(f), NEW, WANTED, set(), each=EACH)
    known = {}
    for path in (f'{HERE}/../other_party/anchors.json', f'{HERE}/../rule_gates/anchors.json', f'{HERE}/anchors.json'):
        with open(path) as f:
            known |= json.load(f)
    rows = [{'id': f'f{i:03}', 'relation': k, 'x': n, 'anchor': known.get(n) or re.escape(n.lower())} for i, (k, n) in enumerate(out)]
    with open(target, 'w') as f:
        f.write('[\n' + ',\n'.join(json.dumps(r, ensure_ascii=False) for r in rows) + '\n]\n')
    print(len(rows), 'pairs,', len({r['relation'] for r in rows}), 'actions,', len({r['x'] for r in rows}), 'names')
    print('no other way to write:', sorted({r['x'] for r in rows} - set(known)))


def rank(*args):
    """The older ranking, kept to the 20 closest sentences of each pair, so that more pairs can be judged."""
    gather, _ = before.use()
    gather.DEPTH = DEPTH
    gather.rank(*args)


def seen(*folders):
    """The same text can stand in two articles under two ids."""
    with open(OLD_TEXTS) as f:
        out = set(json.load(f))
    for path in sorted(p for d in folders for p in glob.glob(f'{d}/*.json')):
        with open(path) as f:
            out |= {last.digest(r['text']) for r in json.load(f)['top']}
    with open(f'{HERE}/run/seen_texts.json', 'w') as f:
        json.dump(sorted(out), f, indent=0)
    print(len(out), 'texts')


if __name__ == '__main__':
    what, *rest = sys.argv[1:]
    {'count': lambda *a: before.use()[1].count(*a), 'pick': pick, 'seen': seen, 'scan': last.scan, 'rank': rank, 'model': last.model,
     'join': before.join}[what](*rest)
