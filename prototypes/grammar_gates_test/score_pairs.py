# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Scores Part B: how close an arm's split between the two comes to the judges'.

    votes: {'A': {sentence: points for the first}, 'B': {...}, 'C': {...}}

Points are whole numbers from 0 to 100. The two readers' are averaged. Where they are
further apart than settings.json says, and only there, a third reads the sentence and
the middle one of the three counts. Nobody's points are rescaled. Arms and judges are
both kept between 2 and 98 points."""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SETTINGS = json.load(open(f'{HERE}/settings.json'))
FLOOR = SETTINGS['floor']


PAIRS = json.load(open(f'{HERE}/pairs.json'))


def needs_third(votes):
    return {s for s in votes['A'] if abs(votes['A'][s] - votes['B'][s]) > SETTINGS['third_reader_if_apart']}


def settled(part, votes):
    """{sentence: share of the first}, or a stop: votes that are missing, too many or of
    another part, or readers who are too far apart."""
    if set(votes) - {'A', 'B', 'C'} or not {'A', 'B'} <= set(votes):
        raise SystemExit('votes of A, B and C')
    ids, third = {p['sentence'] for p in PAIRS if p['part'] == part}, votes.get('C', {})
    if set(votes['A']) != ids or set(votes['B']) != ids:
        raise SystemExit(f'A and B answer every sentence of {part}, and nothing else')
    if any(type(v) is not int or not 0 <= v <= 100 for r in votes.values() for v in r.values()):
        raise SystemExit('points are whole numbers from 0 to 100')
    if set(third) != needs_third(votes):
        raise SystemExit('C answers exactly the sentences on which A and B are far apart')
    apart = mean_apart(votes)
    if apart > SETTINGS['stop']['pairs']['mean_apart']:
        raise SystemExit(f'{part} can\'t be used: the readers are {apart:.0f} points apart on average')
    return {s: float(np.median([votes['A'][s], votes['B'][s], third[s]]) if s in third else (votes['A'][s] + votes['B'][s]) / 2) / 100 for s in ids}


def mean_apart(votes):
    return float(np.mean([abs(votes['A'][s] - votes['B'][s]) for s in votes['A']]))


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


def report(practice, test, types, fit):
    """``types``: {noun: kind}. ``fit``: {sentence: the first's fit less the second's}, from fit_bert.py."""
    share, pairs = {**settled('practice', practice), **settled('test', test)}, PAIRS
    if set(fit) != set(share) or not np.isfinite(list(fit.values())).all():
        raise SystemExit('a finite fit for each sentence, and for nothing else')
    if set(types) != {p[k] for p in pairs for k in ('first', 'second')}:
        raise SystemExit('a kind for each of those who could go, and for nothing else')
    q = np.array([share[p['sentence']] for p in pairs])
    far_from = {arm: held_out(pairs, q, arm, types, fit) for arm in ('half', 'nearer', 'split', 'types', 'fit')}
    return {'distance': {a: float(np.nanmean(d)) for a, d in far_from.items()}, 'readers apart, points': mean_apart(test),
            'families': len({p['family'] for p in pairs if p['part'] == 'test'}),
            'MAIN: fit over types': compare(pairs, far_from['types'], far_from['fit']), 'types over split': compare(pairs, far_from['split'], far_from['types']),
            'split over half': compare(pairs, far_from['half'], far_from['split'])}
