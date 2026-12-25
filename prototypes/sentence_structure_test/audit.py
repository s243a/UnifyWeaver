#!/usr/bin/env python3
"""Pick the pairs a person checks, then see whether label errors could change the decision.

    python3 audit.py pick    RUN_DIR JUDGE_A JUDGE_B           > audit_items.json
    python3 audit.py combine RUN_DIR JUDGE_A JUDGE_B PERSON    > labels.jsonl
    python3 audit.py stress  eligible_queries.json RUN_DIR JUDGE_A JUDGE_B PERSON

A pair is moved when it is in the top 10 of only one of the two main arms. Shared pairs cancel,
so only moved pairs can change the main result. The person gets, in one shuffled list:
  1. every pair where the two readers differ or can't tell;
  2. every other moved pair, when all of that fits in LIMIT. Otherwise a random draw up to TOTAL,
     spread over the readers' yes and no and over which arm holds the pair;
  3. other pairs at random, if there is room up to TOTAL.
"""
import collections
import json
import random
import sys

import numpy as np

import score

TOTAL, LIMIT, SEED, RUNS = 200, 230, 20261225, 1000


def load(run, a, b):
    order, key = score.load_run(run)
    a, b = score.read_labels(a, len(key)), score.read_labels(b, len(key))
    split = {n for n in a if a[n] != b[n] or a[n] == 'unsure'}
    side = {}
    for n, (e, s) in enumerate(key):
        gold, words = s in order[e]['gold'][:10], s in order[e]['words'][:10]
        if gold != words:
            side[n] = 'enters' if gold else 'leaves'
    return order, key, a, split, side


def pick(run, a, b):
    _, key, first, split, side = load(run, a, b)
    rng = random.Random(SEED)
    moved = sorted(set(side) - split)
    if len(split) + len(moved) > LIMIT:
        strata = collections.defaultdict(list)
        for n in moved:
            strata[first[n], side[n]].append(n)
        for rows in strata.values():
            rng.shuffle(rows)
        chosen = []
        while len(split) + len(chosen) < TOTAL and any(strata.values()):
            chosen += [strata[s].pop() for s in sorted(strata) if strata[s]]
        chosen = chosen[:max(0, TOTAL - len(split))]
    else:
        chosen = moved
    others = [n for n in range(len(key)) if n not in split and n not in side]
    rng.shuffle(others)
    others = others[:max(0, TOTAL - len(split) - len(chosen))]
    items = sorted(split) + chosen + others
    rng.shuffle(items)
    print(f'{len(items)} pairs: {len(split)} the readers differ on, {len(chosen)} of {len(moved)} '
          f'other moved pairs, {len(others)} others', file=sys.stderr)
    return items


def combine(run, a, b, person):
    _, key, first, split, _ = load(run, a, b)
    human = score.read_labels(person, len(key), partial=True)
    items = json.load(open(f'{run}/audit_items.json'))
    assert split <= set(items) and len(set(items)) == len(items)
    assert set(human) == set(items), f'{len(set(items) ^ set(human))} pairs differ from the audit list'
    return {n: human.get(n, first[n]) for n in range(len(key))}


def stress(eligible, run, a, b, person):
    order, key, first, split, side = load(run, a, b)
    human = score.read_labels(person, len(key), partial=True)
    final, family = combine(run, a, b, person), score.families(eligible)
    events = sorted(order)
    unseen = sorted(set(side) - set(human))
    print(f'moved pairs the person judged: {len(set(side) & set(human))} of {len(side)}')
    for name, group in (('moved', set(side)), ('other', set(range(len(key))) - set(side))):
        for said in ('yes', 'no'):
            seen = [n for n in sorted(human) if n in group - split and first[n] == said]
            print(f"  {name}, readers' {said}: the person says {dict(collections.Counter(human[n] for n in seen))}"
                  f' on {len(seen)} seen of {sum(first[n] == said for n in group - split)}')

    def decision(label, counts, draws=score.DRAWS):
        gain = collections.Counter()
        for n, way in side.items():
            gain[key[n][0]] += (label[n] in counts) * (1 if way == 'enters' else -1) / 10
        est, boot, _, _ = score.intervals([gain[e] for e in events], [family[e] for e in events], draws)
        return f'{est:+.4f} {score.decide(*boot, est)}'

    for name, counts in score.POLICIES:
        print(f'== {name}: {decision(final, counts)}')
        if not unseen:
            print('  every moved pair was judged by the person, so no model label is in this result')
            continue
        worst = {**final, **{n: 'no' if side[n] == 'enters' else 'yes' for n in unseen}}
        best = {**final, **{n: 'yes' if side[n] == 'enters' else 'no' for n in unseen}}
        print(f'  if all {len(unseen)} unseen moved labels were as bad as possible: '
              f'{decision(worst, counts)}; as good as possible: {decision(best, counts)}')
        rates = {}
        for n in set(side) - split:
            w, t = rates.setdefault((first[n], side[n]), [0, 0])
            if n in human:
                # "Can't tell" is an error only under the policy that scores it the other way.
                rates[first[n], side[n]] = [w + ((human[n] in counts) != (first[n] in counts)), t + 1]
        for stratum, (_, t) in sorted(rates.items()):
            if not t:
                print(f'  no {stratum} pair was judged: its flip rate below is only the prior')
        rng, seen = np.random.default_rng(SEED), collections.Counter()
        for _ in range(RUNS):
            rate = {s: rng.beta(w + .5, t - w + .5) for s, (w, t) in sorted(rates.items())}
            now = dict(final)
            for n in unseen:
                if rng.random() < rate[first[n], side[n]]:
                    now[n] = 'no' if now[n] == 'yes' else 'yes'
            seen[decision(now, counts, 1000).split(' ', 1)[1]] += 1
        print(f'  assumed random flips at the rates seen on moved pairs, {RUNS} times: {dict(seen)}')


if __name__ == '__main__':
    kind, rest = sys.argv[1], sys.argv[2:]
    if kind == 'pick':
        print(json.dumps(pick(*rest)))
    elif kind == 'combine':
        for n, right in combine(*rest).items():
            print(json.dumps({'n': n, 'right': right}))
    else:
        stress(*rest)
