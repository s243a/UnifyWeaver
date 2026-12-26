#!/usr/bin/env python3
"""Find the pairs that are hard enough to need a person.

    python3 panel.py items RUN_DIR        writes RUN_DIR/panel_blind.txt for readers C and D
    python3 panel.py pick  RUN_DIR        writes RUN_DIR/panel.jsonl and RUN_DIR/audit_items.json

John asked on 2026-12-26 to see only the harder pairs. This rule was fixed before readers C and D
answered and before any score. C and D judge, blind, every pair that A and B did not settle and
every pair that can move the main result. They also mark the close ones. A pair goes to the person
when
  - it can move the main result, and the four readers are not unanimous on yes or no, or C or D
    calls it close; or
  - it can't, and neither yes nor no has three of the four readers.
Every other pair takes the answer of at least three of the four, or of A and B when they agree.
panel.jsonl holds "unsure" where no answer has three. audit.py takes it as both of its judges.
"""
import collections
import json
import random
import sys

import audit
import score


def pool(run):
    _, key, _, split, side = audit.load(run, f'{run}/judge_A.jsonl', f'{run}/judge_B.jsonl')
    return key, set(split) | set(side), side


def items(run):
    key, wanted, _ = pool(run)
    order = sorted(wanted)
    random.Random(audit.SEED + 2).shuffle(order)
    with open(f'{run}/panel_blind.txt', 'w') as f:
        for n in order:
            e, s = key[n]
            cand = json.load(open(f'{run}/cand/{e}.json'))
            text = next(r['text'] for r in cand['top'] if r['id'] == s)
            f.write(f"#{n} SEARCH: {cand['query']}\n{text}\n\n")
    print(len(order), 'pairs')


def hard(votes, close, moves):
    """votes: the four answers. Returns (model answer, does the person see it)."""
    answer, count = collections.Counter(votes).most_common(1)[0]
    settled = answer != 'unsure' and count >= 3
    return (answer if settled else 'unsure',
            not settled or (moves and (count < 4 or close)))


def pick(run):
    key, wanted, side = pool(run)
    first = [score.read_labels(f'{run}/judge_{c}.jsonl', len(key)) for c in 'AB']
    more, close = [], set()
    for c in 'CD':
        rows = [json.loads(line) for line in open(f'{run}/judge_{c}.jsonl') if line.strip()]
        assert sorted(r['n'] for r in rows) == sorted(wanted), c
        assert all(r['right'] in ('yes', 'no', 'unsure') and type(r['close']) is bool for r in rows)
        more.append({r['n']: r['right'] for r in rows})
        close |= {r['n'] for r in rows if r['close']}
    chosen, final = [], {}
    for n in range(len(key)):
        if n in wanted:
            final[n], person = hard([v[n] for v in first + more], n in close, n in side)
            if person:
                chosen.append(n)
        else:
            final[n] = first[0][n]
    random.Random(audit.SEED + 3).shuffle(chosen)
    with open(f'{run}/panel.jsonl', 'w') as f:
        for n, right in final.items():
            f.write(json.dumps({'n': n, 'right': right}) + '\n')
    json.dump(chosen, open(f'{run}/audit_items.json', 'w'))
    print(f'{len(chosen)} pairs for the person: {len(set(chosen) & set(side))} of {len(side)} that '
          f'can move the main result, {len(set(chosen) - set(side))} others')


if __name__ == '__main__':
    {'items': items, 'pick': pick}[sys.argv[1]](sys.argv[2])
