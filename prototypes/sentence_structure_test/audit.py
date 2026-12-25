#!/usr/bin/env python3
"""Pick the pairs a person checks, then see whether label errors could change the decision.

    python3 audit.py pick    RUN_DIR JUDGE_A JUDGE_B           > audit_items.json
    python3 audit.py combine RUN_DIR JUDGE_A JUDGE_B PERSON    > labels.jsonl
    python3 audit.py stress  eligible_queries.json RUN_DIR JUDGE_A JUDGE_B PERSON

Pairs come in this order until TOTAL is reached:
  1. every pair where the two readers differ, or either can't tell;
  2. pairs in the top 10 of only one of the two main arms, since only those move the result;
  3. at least FILLER others at random, half from the readers' yes and half from their no.
"""
import collections
import json
import random
import sys

import numpy as np

import score

TOTAL, FILLER, SEED, RUNS = 200, 40, 20261225, 1000


def labels(path):
    return {r['n']: r['right'] for r in map(json.loads, filter(str.strip, open(path)))}


def load(run, a, b):
    order = json.load(open(f'{run}/rankings.json'))
    key = [tuple(k) for k in json.load(open(f'{run}/judge_key.json'))]
    a, b = labels(a), labels(b)
    assert set(a) == set(b) == set(range(len(key)))
    split = [n for n in a if a[n] != b[n] or a[n] == 'unsure']
    moved = {(e, s) for e in order for s in set(order[e]['gold'][:10]) ^ set(order[e]['words'][:10])}
    return order, key, a, set(split), {n for n, k in enumerate(key) if k in moved}


def pick(run, a, b):
    _, key, first, split, moved = load(run, a, b)
    rng = random.Random(SEED)
    room = max(0, TOTAL - FILLER - len(split))
    by_query = collections.defaultdict(list)
    for n in sorted(moved - split):
        by_query[key[n][0]].append(n)
    for rows in by_query.values():
        rng.shuffle(rows)
    queue = []
    while any(by_query.values()):          # one from each query in turn
        queue += [rows.pop() for rows in by_query.values() if rows]
    chosen = queue[:room]
    rest = [n for n in range(len(key)) if n not in split and n not in moved]
    rng.shuffle(rest)
    want = max(FILLER, TOTAL - len(split) - len(chosen))
    yes = [n for n in rest if first[n] == 'yes'][:want // 2]
    no = [n for n in rest if first[n] == 'no'][:want - len(yes)]
    items = sorted(split) + chosen + yes + no
    rng.shuffle(items)
    print(f'{len(items)} pairs: {len(split)} differ, {len(chosen)} of {len(moved - split)} moved, '
          f'{len(yes)} other yes, {len(no)} other no', file=sys.stderr)
    return items


def combine(run, a, b, person):
    _, key, first, split, _ = load(run, a, b)
    human = labels(person)
    assert split <= set(human), 'the person has not judged every pair the readers differ on'
    return {n: human.get(n, first[n]) for n in range(len(key))}


def stress(eligible, run, a, b, person):
    order, key, first, split, moved = load(run, a, b)
    human, final = labels(person), combine(run, a, b, person)
    family = {str(q['event_id']): q['action'] for q in json.load(open(eligible))}
    wrong = {}
    for said in ('yes', 'no'):
        seen = [n for n in human if n not in split and first[n] == said]
        wrong[said] = (sum(human[n] not in (said, 'unsure') for n in seen), len(seen))
        print(f"readers' {said}: the person disagrees on {wrong[said][0]} of {len(seen)}")
    print(f'moved pairs seen by the person: {len(moved & set(human))} of {len(moved)}')
    unseen = [n for n in moved if n not in human]
    rng, seen = np.random.default_rng(SEED), collections.Counter()
    events = sorted(order)
    place = {k: n for n, k in enumerate(key)}
    for _ in range(RUNS):
        rate = {s: rng.beta(w + .5, t - w + .5) for s, (w, t) in wrong.items()}
        now = dict(final)
        for n in unseen:
            if rng.random() < rate[now[n]]:
                now[n] = 'no' if now[n] == 'yes' else 'yes'
        gain = [sum((now[place[e, s]] == 'yes') * sign for arm, sign in (('gold', 1), ('words', -1))
                    for s in order[e][arm][:10]) / 10 for e in events]
        estimate, boot, _, _ = score.intervals(gain, [family[e] for e in events], draws=1000)
        seen[score.decide(*boot, estimate)] += 1
    print('decision over', RUNS, 'plausible sets of label errors:', dict(seen))


if __name__ == '__main__':
    kind, rest = sys.argv[1], sys.argv[2:]
    if kind == 'pick':
        print(json.dumps(pick(*rest)))
    elif kind == 'combine':
        for n, right in combine(*rest).items():
            print(json.dumps({'n': n, 'right': right}))
    else:
        stress(*rest)
