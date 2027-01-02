#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""The calibration that is repeated before the test is read. CALIBRATION.md has the plan and what stops us.

    python3 calibrate_settled.py COMMIT      # all 800 runs, 4 side by side, and run/calibration_settled.json. Once

Before the first run a mark is made in STATE, one place for the machine. With a mark nothing begins again, also after
a crash: that needs a person to look.

Planted answers only: no judged answer is read but the three shares in RIGHT, and no reader is called. One run with
seed 1 was done before, to see how long it takes. It counts for nothing, and its claim wasn't printed."""
import os
os.environ.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')  # before numpy
import json  # noqa: E402
import math  # noqa: E402
import platform  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402

import numpy as np  # noqa: E402

import practice  # noqa: E402
import reading  # noqa: E402
import score  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
SPREADS, RUNS, SEED, VERB = (0.0, 0.25, 0.5, 1.0), 200, 20270102, 1.0
RIGHT = {'motion': (75, 159), 'transitive': (173, 184), 'passive': (121, 123)}       # right, of those right or wrong in practice
BROKEN, UNSURE = 14 / 481, 1 / 481
GATES = {0.0: ('at most', 10), 1.0: ('at least', 160)}
OUT = f'{HERE}/run/calibration_settled.json'
PARTS = 4
STATE = os.path.expanduser('~/.local/state/unifyweaver/grammar_gates_test/calibration')
FILES = ('CALIBRATION.md', 'arms.py', 'calibrate_settled.py', 'items.json', 'score.py', 'settings.json', 'run/settled.json')
COUNTS = ('usable', 'wrong', 'verbs')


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


def under(found):
    """What the test's own floors would have stopped. Two planted readers can't disagree, so agreement isn't looked at."""
    return sorted(k for k in COUNTS if found[k] < score.SETTINGS['stop']['test'][k])


def counts(keep, y):
    test = [n for n, x in enumerate(keep) if x['part'] == 'test']
    return {'usable': len(test), 'wrong': int((y[test] == 0).sum()), 'verbs': len({keep[n]['uses'][0]['verbs'][0][0] for n in test})}


def one(row, n, seed=SEED):
    """One run, by the settled penalties and the test's own main_question: every deal, every draw, the same claim."""
    items = [x for x in score.ROSTER if x['group'] == 'one']
    keep, y = score.usable(items, plant(items, SPREADS[row], np.random.default_rng([seed, row, n])))
    first, second, said = score.main_question(keep, y, settled())
    rule = np.array([x['uses'][0]['rule'] for x in keep])
    return {'spread': SPREADS[row], 'run': n, 'claim': said, 'first': first, 'second': second, **counts(keep, y), 'right': {r: float(y[rule == r].mean()) for r in RIGHT}}


def assigned(part):
    """The runs of one part, in their order."""
    return [(r, n) for n in range(RUNS) for r in range(len(SPREADS))][part::PARTS]


def bound(commit):
    """All that goes in, by hash, or a stop. Nothing is written."""
    reading.at(commit)
    practice.committed(practice.SETTLED)
    return {'commit': commit, 'files': {f: reading.sha(reading.data(f'{HERE}/{f}')) for f in FILES}, 'deals': reading.sha(json.dumps(score.DEALS, sort_keys=True)), 'penalty': settled(),
            'spreads': SPREADS, 'runs': RUNS, 'seed': SEED, 'parts': {str(p): reading.sha(json.dumps(assigned(p))) for p in range(PARTS)}, 'versions': {'python': platform.python_version(), 'numpy': np.__version__}}


def part(number, mark):
    """Only for a mark that is there, and each part once."""
    if reading.sha(reading.data(f'{STATE}/start.json')) != mark:
        raise SystemExit('another mark')
    with open(f'{STATE}/part_{number}.jsonl', 'x') as f:
        for row, n in assigned(number):
            f.write(json.dumps(one(row, n)) + '\n')
            f.flush()


def between(k, n):
    """Where 95% of a share lies (Wilson)."""
    z, p = 1.959964, k / n
    middle, wide = (p + z * z / 2 / n) / (1 + z * z / n), z * math.sqrt(p * (1 - p) / n + z * z / 4 / n / n) / (1 + z * z / n)
    return [round(middle - wide, 3), round(middle + wide, 3)]


def spread_of(shares):
    return [round(float(v), 3) for v in (np.mean(shares), *np.quantile(shares, [.025, .975]))]


def good(x):
    """One line as `one` writes it. The claim is made again from the numbers."""
    number = lambda v: type(v) is float and math.isfinite(v)
    if set(x) != {'spread', 'run', 'claim', 'first', 'second', 'right', *COUNTS} or any(type(x[k]) is not int or x[k] < 0 for k in COUNTS) or set(x['right']) != set(RIGHT) or not all(number(v) and 0 <= v <= 1 for v in x['right'].values()) \
            or not all(len(x[k]) == 3 and all(map(number, x[k])) and x[k][1] <= x[k][2] for k in ('first', 'second')) or x['claim'] != score.claim(x['first'], x['second']):
        raise SystemExit(f'a line that is not as it was written: {str(x)[:200]}')
    return {**x, 'under': under(x)}


def summed(rows):
    """A run that the floors would have stopped is counted, and can't say that the microtheories help."""
    rows = [good(x) for x in rows]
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


def table():
    began, rows, raw = reading.data(f'{STATE}/start.json'), [], {}
    for p in range(PARTS):
        raw[f'part_{p}.jsonl'] = reading.sha(text := reading.data(f'{STATE}/part_{p}.jsonl'))
        here = [json.loads(line) for line in text.decode().splitlines()]
        if [(x['spread'], x['run']) for x in here] != [(SPREADS[r], n) for r, n in assigned(p)]:
            raise SystemExit(f'part {p} has other runs than its own')
        rows += here
    made = summed(rows)
    reading.new(OUT, {'began': json.loads(began), 'mark': reading.sha(began), 'raw': raw, **made})
    print(json.dumps(made, indent=1))


def main(commit):
    what = bound(commit)
    if os.path.exists(OUT):
        raise SystemExit('ran before')
    try:
        reading.new(f'{STATE}/start.json', {'began': reading.now(), **what})
    except FileExistsError:
        raise SystemExit(f'began before on this machine: never again by itself, somebody has to look at {STATE}') from None
    mark = reading.sha(reading.data(f'{STATE}/start.json'))
    beside = [subprocess.Popen([sys.executable, os.path.abspath(__file__), 'part', str(p), mark], cwd=HERE) for p in range(PARTS)]
    if any([b.wait() for b in beside]):
        raise SystemExit('a part stopped: there is no result, and nothing is run again')
    if bound(commit) != what:
        raise SystemExit('something changed while it ran: there is no result')
    table()


if __name__ == '__main__':
    part(int(sys.argv[2]), sys.argv[3]) if sys.argv[1] == 'part' else main(sys.argv[1])
