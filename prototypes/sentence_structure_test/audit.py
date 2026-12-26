#!/usr/bin/env python3
"""Pick the pairs a person checks, then see what the labels no person settled could change.

    python3 audit.py pick    RUN_DIR JUDGE_A JUDGE_B           > audit_items.json
    python3 audit.py combine RUN_DIR JUDGE_A JUDGE_B PERSON    > labels.jsonl
    python3 audit.py stress  eligible_queries.json RUN_DIR JUDGE_A JUDGE_B PERSON

pick made the first list of 200. panel.py replaced it, see section 7 of the plan.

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

import score

TOTAL, LIMIT, SEED = 200, 230, 20261225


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
    """The model answers with the person's on top. A pair on the person's list that can't move the
    main result may be left out and counts as "can't tell". The others may not."""
    _, key, first, split, side = load(run, a, b)
    human = score.read_labels(person, len(key), partial=True)
    items = json.load(open(f'{run}/audit_items.json'))
    assert split <= set(items) and len(set(items)) == len(items)
    assert set(human) <= set(items), 'an answer is not on the audit list'
    missing = set(items) - set(human)
    assert not missing & set(side), f'{len(missing & set(side))} pairs that matter have no answer'
    return {n: human.get(n, 'unsure' if n in missing else first[n]) for n in range(len(key))}


def stress(eligible, run, a, b, person):
    """The main result with every label no person settled as bad, then as good, as possible."""
    order, key, first, split, side = load(run, a, b)
    human = score.read_labels(person, len(key), partial=True)
    final, family = combine(run, a, b, person), score.families(eligible)
    events = sorted(order)
    print(f'moved pairs the person judged: {len(set(side) & set(human))} of {len(side)}')
    for said in ('yes', 'no', 'unsure'):
        seen = collections.Counter(human[n] for n in human if n in side and first[n] == said)
        print(f"  readers' {said}: the person says {dict(seen)}")
    print('  These pairs were picked for being hard, so they say nothing about the other labels.')

    def result(right):
        gain = collections.Counter()
        for n, way in side.items():
            gain[key[n][0]] += (n in right) * (1 if way == 'enters' else -1) / 10
        est, boot, jack, _ = score.intervals([gain[e] for e in events], [family[e] for e in events])
        one, two = score.decide(*boot, est), score.decide(*jack, est)
        print(f'    {est:+.4f}  bootstrap [{boot[0]:+.4f}, {boot[1]:+.4f}] {one}  '
              f'jackknife [{jack[0]:+.4f}, {jack[1]:+.4f}] {two}')
        return {one, two}

    decisions = set()
    for name, counts in score.POLICIES:
        print(f'  {name}')
        decisions |= result({n for n in side if final[n] in counts})
    open_pairs = {n for n in side if human.get(n, 'unsure') == 'unsure'}
    fixed = {n for n in side if n not in open_pairs and human[n] == 'yes'}
    print(f'  the {len(open_pairs)} pairs no person settled, against the gain')
    decisions |= result(fixed | {n for n in open_pairs if side[n] == 'leaves'})
    print(f'  the {len(open_pairs)} pairs no person settled, for the gain')
    decisions |= result(fixed | {n for n in open_pairs if side[n] == 'enters'})
    print('human-grounded conclusion:',
          decisions.pop() if len(decisions) == 1 else 'unresolved, the decision depends on them')


if __name__ == '__main__':
    kind, rest = sys.argv[1], sys.argv[2:]
    if kind == 'pick':
        print(json.dumps(pick(*rest)))
    elif kind == 'combine':
        for n, right in combine(*rest).items():
            print(json.dumps({'n': n, 'right': right}))
    else:
        stress(*rest)
