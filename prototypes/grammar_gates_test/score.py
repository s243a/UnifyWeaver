#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Scores Part A. Nothing calls this with real answers before John says so.

    answers: {item id: 'right' | 'wrong' | 'unsure' | 'broken'}

Each test reading is scored by numbers trained on practice and on the other
parts. So no verb of a reading was seen in training, in any shape."""
import collections
import hashlib
import json
import os

import numpy as np

import arms

HERE = os.path.dirname(os.path.abspath(__file__))
SETTINGS = json.load(open(f'{HERE}/settings.json'))


def load():
    return json.load(open(f'{HERE}/items.json'))['items']


def usable(items, answers, count_as_wrong=()):
    """The readings that are scored, and 1 for right, 0 for wrong."""
    keep = [x for x in items if answers[x['id']] in ('right', 'wrong', *count_as_wrong)]
    return keep, np.array([float(answers[x['id']] == 'right') for x in keep])


def enough(items, answers, first, second, which):
    """Why this can't be scored, or None. Fixed before any label. ``first`` and
    ``second`` are the two readers' own answers."""
    ask = SETTINGS['stop'][which]
    one = [x for x in items if x['group'] == 'one' and x['part'] == which]
    keep, y = usable(one, answers)
    a, b = ([r[x['id']] for x in one] for r in (first, second))
    same = np.mean([p == q for p, q in zip(a, b)])
    ca, cb = collections.Counter(a), collections.Counter(b)
    chance = sum(ca[k] * cb[k] for k in ca) / len(one) ** 2
    found = {'usable': len(keep), 'wrong': int((y == 0).sum()), 'verbs': len({x['uses'][0]['verbs'][0][0] for x in keep}),
             'agreement': same, 'kappa': (same - chance) / (1 - chance) if chance < 1 else 0.0}
    return {k: (found[k], least) for k, least in ask.items() if found[k] < least} or None


def held_out(items, y, arm, group, penalty, kinds=None, embeddings=None):
    """The log loss and the chance of every test reading of ``group``, by numbers
    that saw none of its verbs. Practice isn't scored (nan)."""
    table = arms.Table(items, arm, penalty, kinds)
    out, chance = np.full(len(items), np.nan), np.full(len(items), np.nan)
    pool = np.array([group == 'two' or x['group'] == 'one' for x in items])
    for away in sorted({tuple(x['folds']) for x in items if x['part'] == 'test' and x['group'] == group}):
        ask = np.array([x['part'] == 'test' and x['group'] == group and tuple(x['folds']) == away for x in items])
        use = pool & np.array([not set(x['folds']) & set(away) for x in items])
        here = table
        if arm == 'link':
            here = table.add(arms.link_columns(items, embeddings, use, SETTINGS['directions'], SETTINGS['link_ridge']), penalty['strength'])
        elif arm == 'embedding':
            here = table.add(embeddings - embeddings[use].mean(0), penalty['embedding'])
        b = arms.train(here, use, y)
        out[ask], chance[ask] = arms.losses(here, b, y)[ask], arms.chances(here, b, len(y))[ask]
    return out, chance


def shuffled(items, y, group, penalty):
    return np.mean([held_out(items, y, 'shuffled', group, penalty, arms.deal(items, n))[0] for n in range(SETTINGS['deals'])], axis=0)


def compare(items, worse, better, weights=None, seed=1, draws=None):
    """How much lower the log loss of ``better`` is, and where 95% of it lies when whole verbs are drawn again."""
    there = np.flatnonzero(~np.isnan(worse))
    w = np.ones(len(there)) if weights is None else weights[there]
    names, of = np.unique([items[n]['uses'][0]['verbs'][0][0] for n in there], return_inverse=True)
    gain, weight = np.bincount(of, (worse - better)[there] * w), np.bincount(of, w)
    drawn = np.random.default_rng(seed).integers(0, len(names), (draws or SETTINGS['draws'], len(names)))
    again = gain[drawn].sum(1) / np.maximum(weight[drawn].sum(1), 1e-12)
    low, high = np.percentile(again, [2.5, 97.5])
    return float(gain.sum() / weight.sum()), float(low), float(high)


def claim(first, second):
    """The one main claim: the microtheories help."""
    if first[1] > 0 and second[1] > 0:
        return 'the microtheories help'
    return 'they hurt' if first[2] < 0 else 'inconclusive'


def main_question(items, y, penalty, draws=None):
    rule, total = (held_out(items, y, arm, 'one', penalty)[0] for arm in ('rule', 'sum'))
    deals = shuffled(items, y, 'one', penalty)
    first, second = compare(items, rule, total, draws=draws), compare(items, deals, total, draws=draws)
    return first, second, claim(first, second)


def let_through(y, chance, keep):
    """The share of wrong readings that get through when ``keep`` of the right ones do."""
    cut = np.quantile(chance[y == 1], 1 - keep)
    return float((chance[y == 0] >= cut).mean())


def report(items, answers, embeddings, penalty=SETTINGS['penalty']):
    """Everything the plan lists, in its order."""
    keep, y = usable(items, answers)
    at = {x['id']: n for n, x in enumerate(items)}
    e = embeddings[[at[x['id']] for x in keep]]
    loss, chance = {}, {}
    for arm in ('constant', 'rule', 'sum', 'inherit', 'types', 'link', 'embedding'):
        loss[arm], chance[arm] = held_out(keep, y, arm, 'one', penalty, embeddings=e)
    loss['shuffled'] = shuffled(keep, y, 'one', penalty)
    scored = ~np.isnan(loss['rule'])
    out = {'scored': int(scored.sum()), 'right': int(y[scored].sum()), 'log loss': {a: float(l[scored].mean()) for a, l in loss.items()}}
    for name, worse, better in (('FIRST', 'rule', 'sum'), ('SECOND', 'shuffled', 'sum'), ('THIRD', 'sum', 'types'), ('FOURTH', 'types', 'link'),
                                ('FIFTH', 'embedding', 'link'), ('inherit over sum', 'sum', 'inherit')):
        out[name] = compare(keep, loss[worse], loss[better])
    out['claim'] = claim(out['FIRST'], out['SECOND'])
    everyday = np.array([x['stands_for'] for x in keep])
    out['FIRST in the everyday mix'] = compare(keep, loss['rule'], loss['sum'], everyday)
    out['wrong ones let through'] = {arm: {k: let_through(y[scored], chance[arm][scored], k) for k in (.8, .9, .95)} for arm in chance}
    for name, of in (('rule', lambda x: x['uses'][0]['rule']), ('kind', lambda x: x['uses'][0]['verbs'][0][1])):
        seen = np.array([of(x) for x in keep])
        out[f'by {name}'] = {k: {'readings': int((scored & (seen == k)).sum()), 'right': float(y[scored & (seen == k)].mean()),
                                 'gain': float((loss['rule'] - loss['sum'])[scored & (seen == k)].mean())} for k in sorted(set(seen[scored]))}
    two = {arm: held_out(keep, y, arm, 'two', penalty)[0] for arm in ('rule', 'sum', 'plain')}
    out['two verbs'] = {'readings': int((~np.isnan(two['sum'])).sum()), 'sum over rule': compare(keep, two['rule'], two['sum']),
                        'sum over plain': compare(keep, two['plain'], two['sum'])}
    for other in ('unsure', 'broken'):
        k2, y2 = usable(items, answers, (other,))
        out[f'main question with {other} as wrong'] = main_question(k2, y2, penalty)
    return out


def settle(items, answers, embeddings):
    """Penalties from practice alone: 5 parts by verb, each number of the grid in turn."""
    only = [x for x in items if x['part'] == 'practice' and x['group'] == 'one']
    keep, y = usable(only, answers)
    at = {x['id']: n for n, x in enumerate(items)}
    e = embeddings[[at[x['id']] for x in keep]]
    verbs = sorted({x['uses'][0]['verbs'][0][0] for x in keep}, key=lambda v: hashlib.sha256(f'settle {v}'.encode()).hexdigest())
    fold = {v: n % 5 for n, v in enumerate(verbs)}
    turned = [{**x, 'part': 'test', 'folds': [fold[x['uses'][0]['verbs'][0][0]]]} for x in keep]
    penalty = dict(SETTINGS['penalty'])
    for name, arm in (('kind', 'sum'), ('cross', 'inherit'), ('type', 'types'), ('strength', 'link'), ('embedding', 'embedding')):
        tried = {v: float(np.nanmean(held_out(turned, y, arm, 'one', {**penalty, name: v}, embeddings=e)[0])) for v in SETTINGS['grid'][name]}
        penalty[name] = min(tried, key=tried.get)
    return penalty
