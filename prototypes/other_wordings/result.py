#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""Score the arms' orders against the labels, as PLAN.md says.

    python3 result.py ORDERS.json LABELS.json      # LABELS: {"search sentence": "yes" | "no" | "unsure"}
"""
import json
import random
import statistics
import sys

import orders

TOP, DRAWS, SEED = 10, 10000, 20261227
PLANNED = (('model', 'words', .02), ('model + Prolog', 'model', .02))
SIDE = (('model + Prolog', 'words'), ('model', 'words + Prolog'), ('words + Prolog', 'words'), ('words', 'encoder'))


def interval(gains):
    rng, n = random.Random(SEED), len(gains)
    means = sorted(sum(rng.choices(gains, k=n)) / n for _ in range(DRAWS))
    return means[int(.025 * DRAWS)], means[int(.975 * DRAWS) - 1]


def decision(low, mean, high, size):
    if high < size:
        return 'no useful gain'
    return 'gain' if low > 0 and mean >= size else 'inconclusive'


def wins(order, right, wrong):
    """How often a right sentence stands above a wrong one. The orders have no ties."""
    at = {s: i for i, s in enumerate(order)}
    return sum(at[a] < at[b] for a in right for b in wrong) / (len(right) * len(wrong))


def measure(rows, labels, unsure='no'):
    """{arm: {measure: {search: value}}}"""
    groups = {}
    for r in rows:
        groups.setdefault(r['query'], []).append(r)
    out = {}
    for q, g in groups.items():
        said = {r['sentence']: labels[f"{q} {r['sentence']}"] for r in g}
        said = {s: unsure if v == 'unsure' else v for s, v in said.items()}
        right, wrong = [s for s in said if said[s] == 'yes'], [s for s in said if said[s] == 'no']
        made = orders.orders(g)
        base = set(made['words'][:TOP])
        for arm, order in made.items():
            m, top = out.setdefault(arm, {'precision': {}, 'recall': {}, 'wins': {}, 'wrong brought in': {}}), order[:TOP]
            hits = sum(said[s] == 'yes' for s in top)
            m['precision'][q] = hits / TOP
            m['wrong brought in'][q] = sum(said[s] != 'yes' for s in top if s not in base)
            if right:
                m['recall'][q] = hits / len(right)
            if right and wrong:
                m['wins'][q] = wins(order, right, wrong)
    return out


def compare(m, a, b, size=None):
    gains = [m[a]['precision'][q] - m[b]['precision'][q] for q in m[a]['precision']]
    low, high = interval(gains)
    mean = statistics.mean(gains)
    text = (f'{a} over {b}: {mean:+.3f} ({low:+.3f} to {high:+.3f}), better on {sum(g > 0 for g in gains)}, worse on '
            f'{sum(g < 0 for g in gains)}, same on {sum(g == 0 for g in gains)}')
    return text + (f' -> {decision(low, mean, high, size)} (size {size})' if size else '')


def report(rows, labels):
    lines = []
    for unsure in ('no', 'yes'):
        m = measure(rows, labels, unsure)
        lines.append(f"\nunsure counted as {unsure}: {len(m['words']['precision'])} searches, {len(m['words']['recall'])} "
                     f"with a right sentence, {len(m['words']['wins'])} with both")
        lines.append(f"{'':16}{'right in top 10':>16}{'recall':>9}{'right above wrong':>19}{'wrong brought in':>18}")
        for arm, v in m.items():
            mean = {k: statistics.mean(x.values()) for k, x in v.items()}
            lines.append(f"{arm:16}{mean['precision'] * TOP:>16.2f}{mean['recall']:>9.3f}{mean['wins']:>19.3f}"
                         f"{mean['wrong brought in']:>18.2f}")
        lines += ['planned: ' + compare(m, *p) for p in PLANNED] + ['also: ' + compare(m, *p) for p in SIDE]
    return '\n'.join(lines)


if __name__ == '__main__':
    print(report(json.load(open(sys.argv[1])), json.load(open(sys.argv[2]))))
