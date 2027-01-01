#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""Gates that every topic can move a little, beside the general gates with the same training.

    python3 gates.py try                                   # trained on some actions, tried on the others
    python3 gates.py train                                 # run/trained.json

One item is one direction of a sentence that Prolog reads. How sure is it that the reading is right?

    general     start + the gate of each sign                            the signs are those of ../rule_gates/gate.py: a level, the rules, many, other
    level       general + share of each topic x a number for the topic
    switches    level + share of each topic x a correction for each sign
    kind        like switches, but by what the search asks for (countries, companies or organizations) in place of a topic. Nothing is read for it, so it shows what a topic adds
    both        kind and switches together

Every number for a topic begins at 0, so a topic that shows nothing is left with the general gates. PULL holds it there: the larger, the more examples it takes to move.
Each arm is fitted by itself, with all its numbers at once, so the general gates have the same chance to fit the sentences.
"""
import collections
import os
import random
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, f'{HERE}/../rule_gates']
import gate  # noqa: E402
import topics  # noqa: E402

WAYS, SIGNS, NAMES = gate.WAYS, gate.NAMES, list(topics.TOPICS)
ARMS = ('general', 'level', 'switches', 'kind', 'both')
BASE, HEATS, LEVELS, PULLS, SEEDS = 3., (.02, .05, .1), (3., 10., 30.), (3., 10., 30., 100.), (0, 1, 2)
KINDS = ('countries', 'companies', 'organizations')


def items(rows):
    """Every read direction with a label. An unsure one says nothing."""
    return [(r, w) for r in rows for w in WAYS if r[w] and r['label'][w] != 'unsure']


def hot(r):
    return [float(r['kind'] == k) for k in KINDS]


def matrix(some, arm, heat, model=False, share=None):
    """The columns of an arm, and whose number each is: base, level or switch."""
    signs = np.array([gate.vector(r, w) for r, w in some])
    parts, kinds = [np.ones((len(some), 1)), signs], ['start'] + ['base'] * signs.shape[1]
    if model:
        parts.append(np.array([[r['model'][w], r['model'][gate.OTHER[w]]] for r, w in some]) / 3)
        kinds += ['start'] * 2
    if arm != 'general':
        blocks = [hot] if arm == 'kind' else [share or (lambda r: topics.shares(r['topic'], heat))] + [hot] * (arm == 'both')
        for block in blocks:
            z = np.array([block(r) for r, _ in some])
            parts.append(z)
            kinds += ['level'] * z.shape[1]
            if arm != 'level':
                parts.append((z[:, :, None] * signs[:, None, :]).reshape(len(some), -1))
                kinds += ['switch'] * (z.shape[1] * signs.shape[1])
    return np.hstack(parts), kinds


def fit(x, y, kinds, level, pull):
    """Newton's steps for the log loss, with each number pulled back to 0."""
    hold = np.array([{'start': .01, 'base': BASE, 'level': level, 'switch': pull}[k] for k in kinds])
    b = np.zeros(x.shape[1])
    for _ in range(50):
        p = 1 / (1 + np.exp(-np.clip(x @ b, -30, 30)))
        step = np.linalg.solve((x * (p * (1 - p) + 1e-9)[:, None]).T @ x + np.diag(hold), x.T @ (y - p) - hold * b)
        b += step
        if abs(step).max() < 1e-9:
            return b
    raise ValueError('the training did not settle')


def loss(z, y):
    return np.logaddexp(0, np.where(y, -z, z))


def folds(some, parts, seed):
    names = sorted({r['relation'] for r, _ in some})
    random.Random(seed).shuffle(names)
    of = {n: i % parts for i, n in enumerate(names)}
    return np.array([of[r['relation']] for r, _ in some])


def cross(some, arm, heat, level, pull, model=False, share=None, parts=10, seed=0, made=None):
    """The log loss of every item, each by numbers that never saw its action."""
    (x, kinds), y, f, out = made or matrix(some, arm, heat, model, share), np.array([r['label'][w] == 'yes' for r, w in some]), folds(some, parts, seed), np.zeros(len(some))
    for i in range(parts):
        b = fit(x[f != i], y[f != i].astype(float), kinds, level, pull)
        out[f == i] = loss(x[f == i] @ b, y[f == i])
    return out


def interval(gain, some, draws=4000, seed=20270125):
    """95% of the means when whole actions are drawn again."""
    sums = collections.defaultdict(lambda: [0., 0])
    for g, (r, _) in zip(gain, some, strict=True):
        sums[r['relation']][0] += g
        sums[r['relation']][1] += 1
    s, rng = np.array([sums[k] for k in sorted(sums)]), np.random.default_rng(seed)
    drawn = s[rng.integers(0, len(s), (draws, len(s)))].sum(1)
    return tuple(np.percentile(drawn[:, 0] / drawn[:, 1], [2.5, 97.5]))


def choose(some):
    """The settings that foresee other actions best, for each arm by itself. Without the model's score, and the same beside it."""
    out = {'general': (HEATS[0], LEVELS[0], PULLS[0])}
    for arm in ARMS[1:]:
        tried = {}
        for h in HEATS if arm != 'kind' else HEATS[:1]:
            made = matrix(some, arm, h)
            for v in LEVELS:
                for p in PULLS if arm != 'level' else PULLS[:1]:
                    tried[h, v, p] = np.mean([cross(some, arm, h, v, p, seed=s, made=made).mean() for s in SEEDS])
        out[arm] = min(tried, key=tried.get)
    return out


def say(name, gain, some):
    low, high = interval(gain, some)
    print(f'{name}: log loss lower by {gain.mean():+.4f} ({low:+.4f} to {high:+.4f})')


def rows(which):
    """The readings with their label, their topic cosines and the model's scores."""
    import actions
    import readers
    label, kind = readers.labels(which), {k: v[1] for k, v in actions.everything().items()}
    topic, model = (actions.read(f'{HERE}/run/{which}_{x}.json') for x in ('topics', 'model'))
    reading, out = actions.read(f'{HERE}/run/{which}_readings.json'), []
    keys = {f"{r['pair']} {r['sentence']}" for r in reading}
    if len(keys) != len(reading) or not keys == set(label) == set(topic) == set(model):
        raise ValueError('the readings and the labels, topics or scores do not fit together')
    for r in reading:
        k = f"{r['pair']} {r['sentence']}"
        out.append({**r, 'kind': kind[r['relation']], 'label': label[k], 'topic': topic[k], 'model': model[k]})
    return out


def attempt():
    """On practice only: the settings, then how each arm foresees actions it was not trained on, over other ways to split them."""
    some = items(rows('practice'))
    print(len(some), 'readings,', sum(r['label'][w] == 'yes' for r, w in some), 'right,', len({r['relation'] for r, _ in some}), 'actions')
    best = choose(some)
    print(best)
    for model in (False, True):
        lost = {a: np.mean([cross(some, a, *best[a], model=model, seed=s) for s in range(10, 15)], 0) for a in ARMS}
        print('beside the model' if model else 'Prolog alone', {a: round(float(v.mean()), 4) for a, v in lost.items()})
        for a, b in (('switches', 'general'), ('both', 'kind'), ('switches', 'kind'), ('level', 'general'), ('switches', 'level'), ('kind', 'general')):
            say(f'  {a} over {b}', lost[b] - lost[a], some)


def trained():
    some = items(rows('practice'))
    best, out = choose(some), {}
    for model in (False, True):
        for a in ARMS:
            x, kinds = matrix(some, a, best[a][0], model)
            b = fit(x, np.array([float(r['label'][w] == 'yes') for r, w in some]), kinds, *best[a][1:])
            out[f'{a}{" and model" if model else ""}'] = {'heat': best[a][0], 'level': best[a][1], 'pull': best[a][2], 'numbers': [round(float(v), 6) for v in b]}
    return out


def train():
    import actions
    if os.path.exists(f'{HERE}/frozen.json'):
        raise SystemExit('the test is frozen')
    actions.write(f'{HERE}/run/trained.json', trained())


if __name__ == '__main__':
    {'try': attempt, 'train': train}[sys.argv[1]]()
