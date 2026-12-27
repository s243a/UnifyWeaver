#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""Score the arms' orders against the labels, as PLAN.md says.

    python3 result.py ORDERS.json VOTES.json      # VOTES: {reader: {"search sentence": "yes" | "no" | "unsure"}}
"""
import collections
import json
import random
import statistics
import sys

import freeze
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


def table(rows, labels, unsure):
    m = measure(rows, labels, unsure)
    lines = [f"{len(m['words']['precision'])} searches, {len(m['words']['recall'])} with a right sentence, "
             f"{len(m['words']['wins'])} with both", f"{'':16}{'right in top 10':>16}{'recall':>9}{'right above wrong':>19}{'wrong brought in':>18}"]
    for arm, v in m.items():
        mean = {k: statistics.mean(x.values()) for k, x in v.items()}
        lines.append(f"{arm:16}{mean['precision'] * TOP:>16.2f}{mean['recall']:>9.3f}{mean['wins']:>19.3f}"
                     f"{mean['wrong brought in']:>18.2f}")
    return lines + [f'{n}: ' + compare(m, *p) for n, p in zip(('PRIMARY', 'SECOND'), PLANNED)] + \
        ['also: ' + compare(m, *p) for p in SIDE]


def fired(rows, labels):
    """What Prolog said, beside the votes, for candidates with and without the search's words."""
    count = collections.Counter((r['words'], r['answer'], labels[f"{r['query']} {r['sentence']}"]) for r in rows)
    return [f"{'has the words' if w else 'other words':15}{a:10}" + ''.join(f'{v} {count[w, a, v]:<6}' for v in ('yes', 'no', 'unsure'))
            for w, a in sorted({k[:2] for k in count}, reverse=True)]


def report(rows, votes):
    out = ['\nSETTLED, unsure counted as wrong'] + table(rows, votes['settled'], 'no')
    out += ['\nSETTLED, unsure counted as right'] + table(rows, votes['settled'], 'yes')
    for name in ('A', 'B'):
        out += [f'\nREADER {name} alone, unsure counted as wrong'] + table(rows, votes[name], 'no')
    return '\n'.join(out + ['\nWHAT PROLOG SAID'] + fired(rows, votes['settled']))


if __name__ == '__main__':
    rows, votes = json.load(open(sys.argv[1])), json.load(open(sys.argv[2]))
    freeze.complete(rows, {k: votes[k] for k in ('settled', 'A', 'B')}, json.load(open(f'{freeze.HERE}/frozen.json'))['shortlist'])
    print(report(rows, votes))
