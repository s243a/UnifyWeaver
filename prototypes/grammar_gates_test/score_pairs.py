# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Scores Part B: how close an arm's split between the two comes to the judges'.

    votes: {sentence: [points for the first from each reader, 0 to 100]}

Two readers' points are averaged. Where they are further apart than settings.json
says, a third reads the sentence and the middle one of the three counts. Nobody's
points are rescaled. Arms and judges are both kept between 2 and 98 points."""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SETTINGS = json.load(open(f'{HERE}/settings.json'))
FLOOR = SETTINGS['floor']


def needs_third(votes):
    return [s for s, v in votes.items() if len(v) == 2 and abs(v[0] - v[1]) > SETTINGS['third_reader_if_apart']]


def settled(votes):
    """{sentence: share of the first}. Stops if a third reader is missing."""
    if missing := needs_third(votes):
        raise SystemExit(f'{len(missing)} sentences need a third reader')
    return {s: float(np.median(v) if len(v) == 3 else np.mean(v)) / 100 for s, v in votes.items()}


def enough(votes):
    """Why Part B can't be scored, or None: the first two readers are too far apart on average."""
    apart = float(np.mean([abs(v[0] - v[1]) for v in votes.values()]))
    return None if apart <= SETTINGS['stop']['pairs']['mean_apart'] else {'mean_apart': apart}


def far(judged, said):
    """Cross-entropy less the judges' own, so that 0 is a perfect match."""
    q, p = np.clip(judged, FLOOR, 1 - FLOOR), np.clip(said, FLOOR, 1 - FLOOR)
    return q * np.log(q / p) + (1 - q) * np.log((1 - q) / (1 - p))


def columns(pairs, arm, types=None, fit=None):
    """What moves the log-odds of the first. Who goes and who is met always use the
    same two rules, so a gate for each rule and kind of clause is one number here:
    the learned split."""
    out = [np.ones(len(pairs))]
    if arm in ('types', 'fit'):
        names = sorted({t for p in pairs for t in (types[p['first']], types[p['second']])})
        out += [np.array([(types[p['first']] == t) * 1.0 - (types[p['second']] == t) for p in pairs]) for t in names]
    if arm == 'fit':
        out.append(np.array([fit[p['sentence']] for p in pairs]))
    return np.column_stack(out)


def train(x, q, cost=0.5, steps=50):
    b = np.zeros(x.shape[1])
    costs = np.full(len(b), cost)
    costs[0] = 0.05
    for _ in range(steps):
        p = 1 / (1 + np.exp(-x @ b))
        step = np.linalg.solve((x * (p * (1 - p))[:, None]).T @ x + np.diag(costs), x.T @ (p - q) + costs * b)
        b = b - step
        if abs(step).max() < 1e-10:
            break
    return b


def held_out(pairs, q, arm, types=None, fit=None):
    """The distance for each test sentence. Learned numbers never saw its family."""
    test = np.array([p['part'] == 'test' for p in pairs])
    if arm in ('half', 'nearer'):
        said = np.full(len(pairs), .5 if arm == 'half' else .1)
    else:
        x, family, said = columns(pairs, arm, types, fit), np.array([p['family'] for p in pairs]), np.full(len(pairs), np.nan)
        for f in sorted(set(family[test])):
            said[family == f] = 1 / (1 + np.exp(-x[family == f] @ train(x[family != f], q[family != f])))
    out = far(q, said)
    out[~test] = np.nan
    return out


def compare(pairs, worse, better, seed=1):
    """How much closer ``better`` is, with whole families drawn again."""
    there = ~np.isnan(worse)
    names, of = np.unique(np.array([p['family'] for p in pairs])[there], return_inverse=True)
    gain, size = np.bincount(of, (worse - better)[there]), np.bincount(of)
    drawn = np.random.default_rng(seed).integers(0, len(names), (SETTINGS['draws'], len(names)))
    again = gain[drawn].sum(1) / size[drawn].sum(1)
    return float(gain.sum() / size.sum()), *map(float, np.percentile(again, [2.5, 97.5]))


def report(pairs, votes, types, fit):
    share = settled(votes)
    q = np.array([share[p['sentence']] for p in pairs])
    far_from = {arm: held_out(pairs, q, arm, types, fit) for arm in ('half', 'nearer', 'split', 'types', 'fit')}
    apart = [abs(votes[p['sentence']][0] - votes[p['sentence']][1]) for p in pairs if p['part'] == 'test']
    return {'distance': {a: float(np.nanmean(d)) for a, d in far_from.items()}, 'readers apart, points': float(np.mean(apart)),
            'families': len({p['family'] for p in pairs if p['part'] == 'test'}),
            'MAIN: fit over types': compare(pairs, far_from['types'], far_from['fit']), 'types over split': compare(pairs, far_from['split'], far_from['types']),
            'split over half': compare(pairs, far_from['half'], far_from['split'])}
