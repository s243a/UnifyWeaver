#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""The calibration that is repeated before the test is read. CALIBRATION.md has the plan and what stops us.

    python3 calibrate_settled.py run OUT_DIR PART OF     # PART 0 to OF - 1, side by side. One line of JSON for each run
    python3 calibrate_settled.py table OUT_DIR           # run/calibration_settled.json, once, from all 800 runs

Planted answers only: no judged answer is read but the three shares in RIGHT, and no reader is called."""
import glob
import json
import math
import os
import sys

import numpy as np

import score

HERE = os.path.dirname(os.path.abspath(__file__))
SPREADS, RUNS, SEED, VERB = (0.0, 0.25, 0.5, 1.0), 200, 20270102, 1.0
RIGHT = {'motion': (75, 159), 'transitive': (173, 184), 'passive': (121, 123)}       # right, of those right or wrong in practice
BROKEN, UNSURE = 14 / 481, 1 / 481
GATES = {0.0: ('at most', 10), 1.0: ('at least', 160)}
OUT = f'{HERE}/run/calibration_settled.json'


def settled():
    with open(f'{HERE}/run/settled.json') as f:
        return json.load(f)['penalty']


def start(share, spread):
    """The log-odds at which a rule is right in ``share`` of all cases, once kinds and verbs have moved it. On average
    over every draw of them: one run has few kinds, so its own share lies elsewhere, and is written down."""
    at, weight = np.polynomial.hermite_e.hermegauss(80)
    weight, move = weight / weight.sum(), at * math.hypot(spread, VERB)
    low, high = -20.0, 20.0
    for _ in range(80):
        middle = (low + high) / 2
        low, high = (middle, high) if (weight / (1 + np.exp(-middle - move))).sum() < share else (low, middle)
    return (low + high) / 2


def plant(items, spread, rng):
    kinds = sorted({k for x in items for _, k in x['uses'][0]['verbs']})
    verbs = sorted({v for x in items for v, _ in x['uses'][0]['verbs']})
    base = {r: start(a / b, spread) for r, (a, b) in RIGHT.items()}
    kind, verb = dict(zip(kinds, rng.normal(0, spread, len(kinds)))), dict(zip(verbs, rng.normal(0, VERB, len(verbs))))
    out = {}
    for x in items:
        (use,), ((v, k),) = x['uses'], x['uses'][0]['verbs']
        r, right = rng.random(), rng.random() < 1 / (1 + math.exp(-base[use['rule']] - kind[k] - verb[v]))
        out[x['id']] = 'broken' if r < BROKEN else 'unsure' if r < BROKEN + UNSURE else 'right' if right else 'wrong'
    return out


def short(keep, y):
    """What the test's own floors would have stopped. Two planted readers can't disagree, so agreement isn't looked at."""
    test = [n for n, x in enumerate(keep) if x['part'] == 'test']
    found = {'usable': len(test), 'wrong': int((y[test] == 0).sum()), 'verbs': len({keep[n]['uses'][0]['verbs'][0][0] for n in test})}
    return found, sorted(k for k, v in found.items() if v < score.SETTINGS['stop']['test'][k])


def one(row, n, seed=SEED):
    """One run, by the settled penalties and the test's own main_question: every deal, every draw, the same claim."""
    items = [x for x in score.ROSTER if x['group'] == 'one']
    keep, y = score.usable(items, plant(items, SPREADS[row], np.random.default_rng([seed, row, n])))
    found, under = short(keep, y)
    first, second, said = score.main_question(keep, y, settled())
    rule = np.array([x['uses'][0]['rule'] for x in keep])
    return {'spread': SPREADS[row], 'run': n, 'claim': said, 'first': first, 'second': second, 'under': under, **found, 'right': {r: float(y[rule == r].mean()) for r in RIGHT}}


def run(folder, part, of):
    os.makedirs(folder, exist_ok=True)
    with open(f'{folder}/part_{int(part):03d}.jsonl', 'x') as f:
        for row, n in [(r, n) for n in range(RUNS) for r in range(len(SPREADS))][int(part)::int(of)]:
            f.write(json.dumps(one(row, n)) + '\n')
            f.flush()


def between(k, n):
    """Where 95% of a share lies (Wilson)."""
    z, p = 1.959964, k / n
    middle, wide = (p + z * z / 2 / n) / (1 + z * z / n), z * math.sqrt(p * (1 - p) / n + z * z / 4 / n / n) / (1 + z * z / n)
    return [round(middle - wide, 3), round(middle + wide, 3)]


def spread_of(shares):
    return [round(float(v), 3) for v in (np.mean(shares), *np.quantile(shares, [.025, .975]))]


def summed(rows):
    """A run that the floors would have stopped is counted, and can't say that the microtheories help."""
    if sorted((x['spread'], x['run']) for x in rows) != [(s, n) for s in SPREADS for n in range(RUNS)]:
        raise SystemExit(f'{len(rows)} runs, and not each of the {len(SPREADS) * RUNS} once')
    table = []
    for s in SPREADS:
        here = [x for x in rows if x['spread'] == s]
        says = {c: sum(x['claim'] == c and not x['under'] for x in here) for c in ('the microtheories help', 'they hurt', 'inconclusive')}
        helps = says['the microtheories help']
        table.append({'spread': s, 'runs': len(here), 'stopped by a floor': sum(bool(x['under']) for x in here), **says, 'help, 95%': between(helps, len(here)),
                      'mean gain over the rules': round(float(np.mean([x['first'][0] for x in here])), 4), 'mean gain over shuffled kinds': round(float(np.mean([x['second'][0] for x in here])), 4),
                      'right, mean and middle 95% of runs': {r: spread_of([x['right'][r] for x in here]) for r in RIGHT}})
    got = {s: next(t for t in table if t['spread'] == s)['the microtheories help'] for s in GATES}
    passed = {str(s): bool(got[s] <= least if way == 'at most' else got[s] >= least) for s, (way, least) in GATES.items()}
    return {'table': table, 'gates passed': passed, 'the test may be read as planned': all(passed.values())}


def table(folder):
    rows = [json.loads(line) for f in sorted(glob.glob(f'{folder}/part_*.jsonl')) for line in open(f)]
    made = summed(rows)
    with open(OUT, 'x') as f:
        json.dump({'penalty': settled(), 'seed': SEED, **made}, f, indent=1)
        f.write('\n')
    print(json.dumps(made, indent=1))


if __name__ == '__main__':
    {'run': run, 'table': table}[sys.argv[1]](*sys.argv[2:])
