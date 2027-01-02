#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""The arms: the language model alone, the gates for the searched word, and on top of them the bare or the fuller frames.

    python3 system.py try run/practice.json SEED            # trained on some actions, tried on the others
    python3 system.py train run/practice.json run/trained.json

The gates and their training are those of ../related_words/related.py. Only the closeness of a frame differs between bare and fuller.
"""
import collections
import json
import math
import os
import random
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, f'{HERE}/../related_words')
import related  # noqa: E402
import torch  # noqa: E402

gate, WAYS, OTHER = related.gate, related.WAYS, related.OTHER
KINDS, AVERAGE = ('bare', 'fuller'), statistics.mean


def seen_by(rows, kind):
    """The rows as related.py wants them, with the closeness of one kind of frame."""
    return [{**r, 'related': r[kind]} for r in rows]


def unread(rows):
    """Every direction that the searched word doesn't give, with its settled label. Most have no frame either."""
    return [(r, w, r['label'][w] == 'yes') for r in rows for w in WAYS if not r[w] and r['label'][w] != 'unsure']


def signals(made, row, way):
    if made['kind'] == 'nothing':
        return [1.]
    kind = {**row, 'related': row[made['kind']]}
    return [1., related.evidence(made['slopes'], kind, way)] + ([row['model'][way], row['model'][OTHER[way]]] if made['model'] else [])


def odds(made, row, way):
    z = sum(p * q for p, q in zip(made['weights'], signals(made, row, way), strict=True))
    if not math.isfinite(z):
        raise ValueError('no finite prediction')
    return z


def loss(made, row, way, right):
    z = odds(made, row, way) * (-1 if right else 1)
    return max(z, 0.) + math.log1p(math.exp(-abs(z)))


def predictor(rows, kind, slopes, model):
    """Foresees from Prolog's evidence, with or without the model's score, whether an unread direction is right."""
    made, some = {'kind': kind, 'slopes': slopes, 'model': model}, unread(rows)
    x, y = torch.tensor([signals(made, r, w) for r, w, _ in some]), torch.tensor([float(y) for *_, y in some])
    a = torch.zeros(x.shape[1], requires_grad=True)
    gate.minimize(lambda: torch.nn.functional.binary_cross_entropy_with_logits(x @ a, y, reduction='sum') + .05 * (a[1:] ** 2).sum(), [a])
    return {**made, 'weights': [round(float(v), 4) for v in a.detach()]}


def trained(rows):
    """All that the test uses, from the practice sentences alone."""
    gates, arms, foresee = gate.learn(rows), {}, {'nothing': predictor(rows, 'nothing', None, False)}
    arms['model'] = {'kind': 'bare', 'gates': None, 'slopes': None, 'weights': related.weigh(rows)}
    arms['gate'] = {'kind': 'bare', 'gates': gates, 'slopes': None, 'weights': related.weigh(rows, gates)}
    for kind in KINDS:
        some = seen_by(rows, kind)
        slopes = related.learn(some)
        arms[kind] = {'kind': kind, 'gates': gates, 'slopes': slopes, 'weights': related.weigh(some, gates, slopes)}
        foresee[kind] = predictor(rows, kind, slopes, False)
        foresee[f'model and {kind}'] = predictor(rows, kind, slopes, True)
    return {'arms': arms, 'foresee': foresee}


def score(arm, row, way):
    return related.score((arm['gates'], arm['slopes'], arm['weights']), {**row, 'related': row[arm['kind']]}, way)


def precision(arm, some, way, right):
    """The average precision of one search. right(row) says what counts."""
    made = sorted(some, key=lambda r: (-score(arm, r, way), -r['cosine'], r['sentence']))
    return gate.average_precision([right(r) for r in made])


def attempt(rows, seed, parts=8):
    """Every search and every unread direction by a system that never saw its action."""
    actions, order, lost = sorted({r['relation'] for r in rows}), collections.defaultdict(dict), collections.defaultdict(dict)
    random.Random(seed).shuffle(actions)
    for i in range(parts):
        away = set(actions[i::parts])
        near, far = ([r for r in rows if (r['relation'] in away) == t] for t in (False, True))
        made = trained(near)
        for (pair, way), some in gate.searches(far).items():
            for name, arm in made['arms'].items():
                order[name][pair, way] = precision(arm, some, way, lambda r, way=way: r['label'][way] == 'yes')
        for name, f in made['foresee'].items():
            lost[name] |= {(r['pair'], r['sentence'], w): loss(f, r, w, y) for r, w, y in unread(far)}
    return order, lost


def gain(better, worse, group):
    gains = {k: better[k] - worse[k] for k in better}
    low, high = gate.interval(gains, group)
    return f'{AVERAGE(gains.values()):+.4f} ({low:+.4f} to {high:+.4f})'


def main(what, practice, last):
    with open(practice) as f:
        rows = json.load(f)
    if what == 'train':
        with open(last, 'w') as f:
            json.dump(trained(rows), f, indent=1)
        return
    order, lost = attempt(rows, int(last))
    action = {r['pair']: r['relation'] for r in rows}
    print(len(order['model']), 'searches, average precision', {n: round(AVERAGE(d.values()), 3) for n, d in order.items()})
    for a, b in (('gate', 'model'), ('bare', 'gate'), ('fuller', 'gate'), ('fuller', 'bare'), ('fuller', 'model')):
        print(f'   {a} over {b}', gain(order[a], order[b], action))
    print(len(lost['bare']), 'unread directions, log loss', {n: round(AVERAGE(d.values()), 4) for n, d in lost.items()})
    for a, b in (('fuller', 'bare'), ('model and fuller', 'model and bare')):
        print(f'   {a} lower than {b} by', gain(lost[b], lost[a], action))


if __name__ == '__main__':
    main(*sys.argv[1:])
