#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""New pairs of searches for the added frames. They share no action and no sentence with anything that was judged before.

    python3 seek.py count RELEVER_DIR counts.json            # which names stand on both sides of an action
    python3 seek.py pick counts.json pairs.json
    python3 seek.py seen CAND_DIR                                # run/seen_texts.json, hashes of the texts of the last test, beside the older ones
    python3 seek.py scan RELEVER_DIR pairs.json WORK_DIR
    python3 seek.py rank ENCODER_DIR QUICK_DIR pairs.json WORK_DIR CAND_DIR K N   # every Nth name from the Kth
    python3 seek.py model CAND_DIR OUT.json K N              # the language model's score, both ways round
    python3 seek.py join run/model.json OUT.json ...         # the parts of it in one file

The steps are those of ../fuller_frames/seek.py, with other actions. Import this file first of all.
"""
import importlib.util
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location('fuller_seek', f'{HERE}/../fuller_frames/seek.py')
last = importlib.util.module_from_spec(spec)
spec.loader.exec_module(last)
from relations import COMPANY, COUNTRY, GROUP, direct, toward  # noqa: E402

LAST_ACTIONS, OLD_ACTIONS, OLD_SENTENCES, every = last.NEW, last.others, last.judged, last.actions
NEW = {
    'enter': direct(r'enter(s|ed|ing)?\b', COUNTRY, 'entered'), 'claim': direct(r'claim(s|ed|ing)?\b', COUNTRY, 'claimed territory of'),
    'violate': direct(r'violat\w+', COUNTRY, 'violated the borders of'), 'imprison': direct(r'imprison\w*|jail\w*', COUNTRY, 'imprisoned people from'),
    'execute': direct(r'execut(e|es|ed|ing|ions?)\b', COUNTRY, 'executed people from'), 'recall': direct(r'recall(s|ed|ing)?\b', COUNTRY, 'recalled its ambassador from'),
    'accept': direct(r'accept(s|ed|ing|ance)?\b', COUNTRY, 'accepted people from'), 'patrol': direct(r'patrol\w*', COUNTRY, 'patrolled'),
    'reinforce': direct(r'reinforc\w+', COUNTRY, 'reinforced'), 'migrate': toward(r'(im|e)?migra(t\w+|nts?)\b', COUNTRY, 'sent migrants'),
    'travel': toward(r'travel(s|l?ed|l?ing|l?ers?)?\b', COUNTRY, 'sent travellers'), 'fly': toward(r'fl(y|ies|ew|own|ying|ights?)\b', COUNTRY, 'operated flights'),
    'tour': direct(r'tour(s|ed|ing)?\b', COUNTRY, 'toured'), 'score': toward(r'scor(e|es|ed|ing)\b', COUNTRY, 'scored', 'against '),
    'crush': direct(r'crush\w*|thrash\w*|rout(ed|ing)\b', COUNTRY, 'crushed'), 'stun': direct(r'stunn\w+|upset(s|ting)?\b|shock(s|ed|ing)?\b', COUNTRY, 'stunned'),
    'burn': direct(r'burn(s|ed|t|ing)?\b|torch(ed|ing)\b', COUNTRY, 'burned'), 'partition': direct(r'partition\w*|divid(e|es|ed|ing)\b', COUNTRY, 'divided'),
    'back': direct(r'back(s|ed|ing|ers?)\b', COUNTRY, 'backed'), 'shoot': direct(r'sh(oot|ot|oots|ooting)( down)?\b', COUNTRY, 'shot at'),
    'sink': direct(r's(ink|ank|unk|inking)\b|torpedo\w*', COUNTRY, 'sank ships of'), 'intercept': direct(r'intercept\w*', COUNTRY, 'intercepted'),
    'exclude': direct(r'exclu(d\w+|sion)\b', COUNTRY, 'excluded'), 'remind': direct(r'remind(s|ed|ing)?\b', COUNTRY, 'reminded'),
    'lease to': toward(r'rent(s|ed|ing|al)?\b', COUNTRY, 'rented land or equipment'), 'feed': direct(r'fe(d|ed|eds|eding)\b|food\b', COUNTRY, 'fed'),
    'outnumber': direct(r'outnumber\w*', COUNTRY, 'outnumbered'), 'inherit': toward(r'inherit\w*', COUNTRY, 'inherited territory', 'from '),
    'steal': toward(r'st(eal|ole|olen|eals|ealing)\b|theft', COUNTRY, 'stole something', 'from '), 'compete': toward(r'compet(e|es|ed|ing)\b', COUNTRY, 'sent competitors'),
    'dispatch': toward(r'dispatch\w*', COUNTRY, 'dispatched people'), 'pull out': direct(r'pull(s|ed|ing)? out\b|retreat\w*', COUNTRY, 'retreated from'),
    'broadcast': direct(r'broadcast\w*|air(ed|ing)\b', COMPANY, 'broadcast programs of'), 'stream': direct(r'stream(s|ed|ing)?\b', COMPANY, 'streamed content of'),
    'stock': direct(r'stock(ed|ing)\b|resell\w*|resold\b', COMPANY, 'resold products of'), 'advertise': direct(r'adverti[sz]\w+', COMPANY, 'advertised'),
    'outbid': direct(r'outb(id|ids|idding)\b|outs(ell|old|elling)\b', COMPANY, 'outbid'), 'upgrade': direct(r'upgrad\w+', COMPANY, 'upgraded'),
    'track': direct(r'track(s|ed|ing)\b', COMPANY, 'tracked'), 'bill': direct(r'bill(ed|ing)\b|invoic\w+', COMPANY, 'billed'),
    'save': direct(r'sav(e|es|ed|ing)\b', COMPANY, 'saved'), 'value': direct(r'valu(ed|ing|ation)\b', COMPANY, 'valued'),
    'defraud': direct(r'defraud\w*|fraud\b', COMPANY, 'defrauded'), 'adopt': direct(r'adopt(s|ed|ing|ion)?\b', COMPANY, 'adopted technology of'),
    'split from': toward(r'split(s|ting)?\b|separat(e|ed|es|ing|ion)\b', COMPANY, 'split', 'from '), 'assemble for': toward(r'assembl(e|es|ed|ing|y)\b', COMPANY, 'assembled products', 'for '),
    'test for': toward(r'test(s|ed|ing)?\b', COMPANY, 'tested products', 'for '), 'repair': direct(r'repair\w*', COMPANY, 'repaired products of'),
    'bundle': direct(r'bundl\w+|embed\w*', COMPANY, 'bundled products of'), 'switch to': toward(r'switch(ed|es|ing)?\b', COMPANY, 'switched'),
    'leave': direct(r'le(ave|aves|ft|aving)\b|quit\b', GROUP, 'left'), 'chair': direct(r'chair(s|ed|ing)?\b', GROUP, 'chaired'),
    'convene': direct(r'conven(e|es|ed|ing)\b', GROUP, 'convened'), 'veto': direct(r'veto\w*|overrul\w+|overturn\w*', GROUP, 'overruled'),
    'abolish': direct(r'abolish\w*|disband\w*', GROUP, 'abolished'), 'house': direct(r'hous(ed|ing|es)\b', GROUP, 'housed'),
    'interview': direct(r'interview\w*', GROUP, 'interviewed'), 'survey': direct(r'survey\w*|poll(ed|ing|s)\b', GROUP, 'surveyed'),
    'correct': direct(r'correct(s|ed|ing|ion)\b|contradict\w*', GROUP, 'contradicted'), 'mention': direct(r'mention\w*', GROUP, 'mentioned'),
    'list': direct(r'list(ed|ing)\b', GROUP, 'listed'), 'classify': direct(r'classif\w+|label(s|l?ed|l?ing)\b', GROUP, 'classified'),
    'brief': direct(r'brief(ed|ing|ings)\b|alert(s|ed|ing)?\b', GROUP, 'briefed'), 'search': direct(r'search(ed|es|ing)\b', GROUP, 'searched'),
    'prosecute': direct(r'prosecut\w+|indict\w*|subpoena\w*', GROUP, 'prosecuted'), 'shut down': direct(r'shut(s|ting)?( it| them)? down\b|clos(ed|ing)\b', GROUP, 'shut down'),
    'delay': direct(r'delay\w*|postpon\w+', GROUP, 'delayed'), 'submit to': toward(r'submi(t|ts|tted|tting|ssions?)\b', GROUP, 'submitted something'),
    'present to': toward(r'present(s|ed|ing|ations?)\b', GROUP, 'presented something'), 'refer to': toward(r'refer(s|red|ring|rals?)\b', GROUP, 'referred a case'),
    'belong to': toward(r'belong(s|ed|ing)?\b', GROUP, 'belonged'), 'apply to': toward(r'appl(y|ied|ies|ying|ications?)\b', GROUP, 'applied'),
    'assist': direct(r'assist(s|ed|ing|ance)?\b', GROUP, 'assisted'), 'observe': direct(r'observ(e|es|ed|ing|ers?)\b', GROUP, 'observed')}
WANTED, EACH, SEED, LEAST, DEPTH = 225, 12, 20270118, 5, 20


def actions():
    """Every action so far, these included."""
    return {**every(), **LAST_ACTIONS, **NEW}


def others():
    """Actions that were judged before."""
    return OLD_ACTIONS() | set(LAST_ACTIONS)


def judged():
    """Every sentence that was judged before, whatever for."""
    with open(f'{HERE}/../fuller_frames/run/votes.json') as f:
        return OLD_SENTENCES() | {k.split(' ')[1] for k in json.load(f)['A']}


# The older scripts do the work, with these actions, this seed and these files in place of their own.
digest = last.digest = last.last.digest
for each in (last, last.last):
    each.HERE, each.NEW, each.WANTED, each.EACH, each.SEED, each.LEAST = HERE, NEW, WANTED, EACH, SEED, LEAST
before = last.before
before.NEW, before.WANTED, before.EACH, before.SEED, before.LEAST = NEW, WANTED, EACH, SEED, LEAST
before.others, before.judged, last.OLD_TEXTS = others, judged, f'{HERE}/../fuller_frames/run/seen_texts.json'


def pick(counts, target):
    _, pick_pairs = before.use()
    with open(counts) as f:
        out = pick_pairs.draw(json.load(f), NEW, WANTED, set(), each=EACH)
    known = {}
    for name in ('../other_party', '../rule_gates', '../related_words', '../fuller_frames', '.'):
        with open(f'{HERE}/{name}/anchors.json') as f:
            known |= json.load(f)
    rows = [{'id': f'm{i:03}', 'relation': k, 'x': n, 'anchor': known.get(n) or re.escape(n.lower())} for i, (k, n) in enumerate(out)]
    with open(target, 'w') as f:
        f.write('[\n' + ',\n'.join(json.dumps(r, ensure_ascii=False) for r in rows) + '\n]\n')
    print(len(rows), 'pairs,', len({r['relation'] for r in rows}), 'actions,', len({r['x'] for r in rows}), 'names')
    print('no other way to write:', sorted({r['x'] for r in rows} - set(known)))


if __name__ == '__main__':
    what, *rest = sys.argv[1:]
    {'count': lambda *a: before.use()[1].count(*a), 'pick': pick, 'seen': last.seen, 'scan': last.last.scan, 'rank': last.rank, 'model': last.last.model,
     'join': before.join}[what](*rest)
