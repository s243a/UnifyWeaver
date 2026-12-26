#!/usr/bin/env python3
"""Score the arms once the pool is judged.

    python3 score.py eligible_queries.json RUN_DIR LABELS.jsonl [--query-out FILE]

LABELS has {"n": pair, "right": "yes" | "no" | "unsure"} for each pair in RUN_DIR/judge_key.json.
"""
import argparse
import collections
import hashlib
import json
import os

import numpy as np

DELTA, DRAWS, SEED = 0.02, 10_000, 20261225
T_975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
         11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145}


POLICIES = (("can't tell = not right", {'yes'}), ("can't tell = right", {'yes', 'unsure'}))


def read_labels(path, count, partial=False):
    """{pair: answer}. Fails on a repeated, unknown, missing or misspelt row."""
    out = {}
    for line in filter(str.strip, open(path)):
        r = json.loads(line)
        assert r['n'] in range(count) and r['n'] not in out, (path, r)
        assert r['right'] in ('yes', 'no', 'unsure'), (path, r)
        out[r['n']] = r['right']
    assert partial or len(out) == count, f'{path}: {count - len(out)} pairs have no label'
    return out


def load_run(run):
    """The rankings and the pool, checked against the frozen shortlists in RUN_DIR/cand."""
    order = json.load(open(f'{run}/rankings.json'))
    key = [tuple(k) for k in json.load(open(f'{run}/judge_key.json'))]
    assert len(set(key)) == len(key), 'a pair is in the pool twice'
    here = os.path.dirname(os.path.abspath(__file__))
    half = {str(q['event_id']): q['half'] for q in json.load(open(f'{here}/eligible_queries.json'))}
    halves = {half[e] for e in order}
    assert halves == {'development'} or set(order) == {e for e in half if half[e] == 'test'}, \
        'a test run must hold all 40 test queries and nothing else'
    assert {f'{e}.json' for e in order} == set(os.listdir(f'{run}/cand'))
    for e, arms in order.items():
        frozen = {r['id'] for r in json.load(open(f'{run}/cand/{e}.json'))['top']}
        assert all(set(ids) == frozen for ids in arms.values()), f'{e}: not the frozen shortlist'
        assert all(len(set(ids)) == len(ids) for ids in arms.values()), f'{e}: repeated sentence'
    if halves == {'test'}:
        for name, digest in json.load(open(f'{here}/run/hashes.json')).items():
            with open(f'{run}/{name}', 'rb') as f:
                assert hashlib.sha256(f.read()).hexdigest() == digest, f'{name} is not the frozen file'
    assert set(key) == {(e, s) for e in order for ids in order[e].values() for s in ids[:10]}
    return order, key


def families(path):
    rows = json.load(open(path))
    assert len({q['event_id'] for q in rows}) == len(rows)
    return {str(q['event_id']): q['action'] for q in rows}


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
    family = families(a.eligible)
    order, key = load_run(a.run)
    label = {key[n]: right for n, right in read_labels(a.labels, len(key)).items()}
    arms = list(next(iter(order.values())))
    for name, counts in POLICIES:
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
