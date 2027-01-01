#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""How often does the main question come out right, if the truth is planted?

    python3 calibrate.py SPREAD RUNS SEED       # one line of JSON for each run

Uses the drawn readings and the final procedure: the penalty is picked on planted
practice answers, and then the test is scored with every shuffled deal. Each rule
gets a base rate, each kind of verb an effect with the given spread (log-odds), and
each verb one of its own with spread 1. Answers are drawn from that. Nothing here is
a judgment."""
import json
import sys

import numpy as np

import score

BASE = {'transitive': 2.2, 'passive': 3.0, 'motion': 0.5}


def plant(items, spread, rng):
    kinds = sorted({k for x in items for u in x['uses'] for _, k in u['verbs']})
    verbs = sorted({v for x in items for u in x['uses'] for v, _ in u['verbs']})
    kind, verb = dict(zip(kinds, rng.normal(0, spread, len(kinds)))), dict(zip(verbs, rng.normal(0, 1, len(verbs))))
    out = {}
    for x in items:
        odds = [BASE.get(u['rule'], 2.0) + sum(kind[k] + verb[v] for v, k in u['verbs']) for u in x['uses']]
        r = rng.random()
        out[x['id']] = 'broken' if r < .04 else 'unsure' if r < .07 else \
            'right' if rng.random() < np.prod([1 / (1 + np.exp(-o)) for o in odds]) else 'wrong'
    return out


def main(spread, runs, seed):
    items = [x for x in score.ROSTER if x['group'] == 'one']
    for n in range(int(runs)):
        keep, y = score.usable(items, plant(items, float(spread), np.random.default_rng([int(seed), n])))
        practice = np.array([x['part'] == 'practice' for x in keep])
        penalty = score.tune([x for x in keep if x['part'] == 'practice'], y[practice], None, (('kind', 'sum'),))
        first, second, said = score.main_question(keep, y, penalty, draws=2000)
        print(json.dumps({'spread': float(spread), 'first': first, 'second': second, 'claim': said, 'penalty': penalty['kind'], 'wrong': int((y == 0).sum())}), flush=True)


if __name__ == '__main__':
    main(*sys.argv[1:])
