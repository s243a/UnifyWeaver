#!/usr/bin/env python3
"""Score the arms once the pool is judged.

    python3 score.py eligible_queries.json RUN_DIR LABELS.jsonl [--query-out FILE]

LABELS has {"n": pair, "right": "yes" | "no" | "unsure"} for each pair in RUN_DIR/judge_key.json.
"""
import argparse
import collections
import json

import numpy as np

DELTA, DRAWS, SEED = 0.02, 10_000, 20261225
T_975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
         11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145}


def decide(low, high, estimate):
    if high < DELTA:
        return 'no useful gain'
    if low > 0 and estimate >= DELTA:
        return 'structure helps'
    return 'inconclusive'


def intervals(gain, family, draws=DRAWS):
    """Family bootstrap and family jackknife of the mean gain per query."""
    names = sorted(set(family))
    total = np.array([sum(g for g, f in zip(gain, family) if f == n) for n in names])
    count = np.array([family.count(n) for n in names])
    estimate = total.sum() / count.sum()
    picks = np.random.default_rng(SEED).integers(0, len(names), (draws, len(names)))
    boot = np.percentile(total[picks].sum(1) / count[picks].sum(1), [2.5, 97.5])
    left_out = (total.sum() - total) / (count.sum() - count)
    k = len(names)
    se = np.sqrt((k - 1) / k * ((left_out - left_out.mean()) ** 2).sum())
    jack = estimate - T_975[k - 1] * se, estimate + T_975[k - 1] * se
    return estimate, boot, jack, dict(zip(names, left_out))


def precision(order, right, arms):
    return {e: {a: sum((e, s) in right for s in order[e][a][:10]) / 10 for a in arms}
            for e in order}


def report(per_query, family, arm, base, title):
    events = sorted(per_query)
    gain = [per_query[e][arm] - per_query[e][base] for e in events]
    est, boot, jack, left = intervals(gain, [family[e] for e in events])
    decision, second = decide(*boot, est), decide(*jack, est)
    print(f'{title}: {est:+.4f}  bootstrap [{boot[0]:+.4f}, {boot[1]:+.4f}]  '
          f'jackknife [{jack[0]:+.4f}, {jack[1]:+.4f}]  SD per query {np.std(gain, ddof=1):.3f}')
    print(f'  one family left out: {min(left.values()):+.4f} to {max(left.values()):+.4f}; '
          f'queries better {sum(g > 0 for g in gain)}, worse {sum(g < 0 for g in gain)}, '
          f'same {sum(g == 0 for g in gain)}')
    return decision, second


def main():
    p = argparse.ArgumentParser()
    p.add_argument('eligible')
    p.add_argument('run')
    p.add_argument('labels')
    p.add_argument('--query-out')
    a = p.parse_args()
    family = {str(q['event_id']): q['action'] for q in json.load(open(a.eligible))}
    order = json.load(open(f'{a.run}/rankings.json'))
    key = [tuple(k) for k in json.load(open(f'{a.run}/judge_key.json'))]
    label = {}
    for line in open(a.labels):
        r = json.loads(line)
        assert r['right'] in ('yes', 'no', 'unsure') and key[r['n']] not in label, r
        label[key[r['n']]] = r['right']
    assert set(label) == set(key), f'{len(set(key) - set(label))} pairs have no label'
    arms = list(next(iter(order.values())))
    for name, counts in (("can't tell = not right", {'yes'}), ("can't tell = right", {'yes', 'unsure'})):
        right = {k for k, v in label.items() if v in counts}
        per = precision(order, right, arms)
        print(f'== {name}: {len(order)} queries, {len(right)} right of {len(key)} pairs')
        print('  precision@10 ' + '  '.join(f'{x} {np.mean([per[e][x] for e in per]):.3f}' for x in arms))
        held = collections.Counter(e for e, _ in right)
        print(f'  queries with no right sentence in the pool: {sum(not held[e] for e in order)}')
        first, second = report(per, family, 'gold', 'words', 'gold roles - words')
        print(f"  DECISION: {first}{'' if first == second else ' (FRAGILE: jackknife says ' + second + ')'}")
        for arm in arms:
            if arm not in ('words', 'gold'):
                report(per, family, arm, 'words', f'{arm} - words')
        if a.query_out and counts == {'yes'}:
            json.dump(per, open(a.query_out, 'w'), indent=0)
        if '3' in per:
            report({e: v for e, v in per.items() if e != '3'}, family, 'gold', 'words',
                   'gold roles - words, without query 3')


if __name__ == '__main__':
    main()
