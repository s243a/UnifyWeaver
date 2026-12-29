#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""Gates for related words, beside the gates of ../rule_gates for the searched word itself.

    python3 related.py try    run/practice.json SEED                    # trained on some actions, tried on the others
    python3 related.py train  run/practice.json run/trained.json related_gates.pl

When Prolog reads the searched word in a direction, only the older gates speak. When it doesn't, a bare frame with another
word may: "Chile lost to Brazil" in a search for who beat Chile. Its gate starts at how closely the frame means the action
(closeness.py), and counts as much as the other party's level allows:
    evidence = slope of the level * closeness, up to MOST, and nothing for a closeness of 0 or less.
No frame that means it gives no evidence, and nothing is held against the sentence.
"""
import collections
import json
import math
import os
import random
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, f'{HERE}/../rule_gates')
import torch  # noqa: E402

import gate  # noqa: E402

WAYS, OTHER, LEVELS, MOST, PULL = gate.WAYS, gate.OTHER, gate.LEVELS[:4], 6., 1.


def level(frame):
    """How much is known for the other party, as in gate.level. A party of the wrong kind, the name again or a pronoun: None."""
    if frame['careful'] == 'right':
        return 'right'
    if frame['careful'] != 'unknown':
        return None
    return {'right': 'likely', 'unknown': 'open'}.get(frame['guess'], 'doubt')


def eligible(frame):
    """A frame that may count as a related word: without the searched word, and with another party that isn't surely wrong."""
    return not frame['exact'] and level(frame) is not None


def closest(frames, table):
    """{way: [closeness, level, frame]} for the frame that comes closest in that way. "by" asks what the searched name did."""
    out = {}
    for w in WAYS:
        some = []
        for f in frames:
            if not eligible(f):
                continue
            same, other = table[f['frame']]
            some.append([same if (f['side'] == 'a') == (w == 'by') else other, level(f), f['frame']])
        some = [x for x in some if x[0] > 0]
        if some:
            out[w] = max(some, key=lambda x: (x[0], -LEVELS.index(x[1]), x[2]))
    return out


def new_reading(row, way):
    """[closeness, level, frame] where a related word reads what the searched word doesn't."""
    return None if row[way] else row['related'].get(way)


def parts(row, way):
    x = new_reading(row, way)
    return [min(MOST, x[0]) * (x[1] == k) if x else 0. for k in LEVELS]


def evidence(slopes, row, way):
    return sum(slopes[k] * v for k, v in zip(LEVELS, parts(row, way), strict=True))


def learn(rows):
    """{level: slope}, to tell right from wrong beside the model's score, among directions that the searched word doesn't give."""
    some = [(r, w, y) for r, w, y in gate.items(rows) if not r[w]]
    x, y = torch.tensor([parts(r, w) for r, w, _ in some]), torch.tensor([float(y) for *_, y in some])
    m = torch.tensor([r['model'][w] for r, w, _ in some])
    b, c = torch.zeros(len(LEVELS), requires_grad=True), torch.tensor([-4., 1.], requires_grad=True)
    gate.minimize(lambda: torch.nn.functional.binary_cross_entropy_with_logits(c[0] + c[1] * m + x @ b, y, reduction='sum') + PULL / 2 * (b ** 2).sum(), [b, c])
    return {k: round(float(v), 4) for k, v in zip(LEVELS, b.detach(), strict=True)}


def columns(row, way, gates, slopes):
    return gate.columns(row, way, gates) + ([evidence(slopes, row, way), evidence(slopes, row, OTHER[way])] if slopes else [])


def weigh(rows, gates=None, slopes=None):
    """The weights of the columns, by a softmax over each search, as in gate.weigh."""
    begin = torch.tensor([1., 0., 0., 1., 0., 1., 0.][:7 if slopes else 5 if gates else 3])
    weights = begin.clone().requires_grad_()
    sets = [(torch.tensor([columns(r, w, gates, slopes) for r in v]), torch.tensor([r['label'][w] == 'yes' for r in v])) for (_, w), v in gate.searches(rows).items()]

    def loss():
        out = .05 * ((weights - begin)[1:] ** 2).sum()
        for x, y in sets:
            z = x @ weights
            out = out + z.logsumexp(0) - z[y].logsumexp(0)
        return out
    gate.minimize(loss, [weights])
    return [round(float(v), 4) for v in weights.detach()]


def train(rows):
    gates, slopes = gate.learn(rows), learn(rows)
    return {'model': (None, None, weigh(rows)), 'gate': (gates, None, weigh(rows, gates)), 'related': (gates, slopes, weigh(rows, gates, slopes))}


def score(arm, row, way):
    gates, slopes, weights = arm
    return sum(a * b for a, b in zip(columns(row, way, gates, slopes), weights, strict=True))


def signals(made, row, way):
    model = [row['model'][way], row['model'][OTHER[way]]] if made['model'] else []
    return [1., *model, *([10 * row['cosine']] if made['cosine'] else []), *([evidence(made['slopes'], row, way)] if made['slopes'] else [])]


def new_ones(rows):
    return [(r, w, y) for r, w, y in gate.items(rows) if new_reading(r, w)]


def predictors(rows, slopes):
    """What foresees whether a new reading is right."""
    out = {}
    for name, model, cosine, s in (('one rate for all', 0, 0, None), ('related', 0, 0, slopes), ('model', 1, 0, None), ('model and related', 1, 0, slopes),
                                   ('model, cosine', 1, 1, None), ('model, cosine and related', 1, 1, slopes)):
        made = {'model': model, 'cosine': cosine, 'slopes': s}
        some = new_ones(rows)
        x, y = torch.tensor([signals(made, r, w) for r, w, _ in some]), torch.tensor([float(y) for *_, y in some])
        a = torch.zeros(x.shape[1], requires_grad=True)
        gate.minimize(lambda x=x, y=y, a=a: torch.nn.functional.binary_cross_entropy_with_logits(x @ a, y, reduction='sum') + .05 * (a[1:] ** 2).sum(), [a])
        out[name] = {**made, 'weights': [round(float(v), 4) for v in a.detach()]}
    return out


def odds(made, row, way):
    """The predicted log odds that a new reading is right."""
    z = sum(p * q for p, q in zip(made['weights'], signals(made, row, way), strict=True))
    if not math.isfinite(z):
        raise ValueError('no finite prediction')
    return z


def loss(made, row, way, right):
    z = odds(made, row, way) * (-1 if right else 1)
    return max(z, 0.) + math.log1p(math.exp(-abs(z)))


def trained(rows):
    """All that the test uses, from the practice sentences alone."""
    arms = train(rows)
    return {'arms': {n: {'gates': a[0], 'slopes': a[1], 'weights': a[2]} for n, a in arms.items()}, 'errors': predictors(rows, arms['related'][1])}


def attempt(rows, seed, parts_=8):
    """Every search by gates that never saw its action, and every new reading likewise."""
    actions, order, foreseen = sorted({r['relation'] for r in rows}), collections.defaultdict(dict), collections.defaultdict(list)
    random.Random(seed).shuffle(actions)
    for i in range(parts_):
        away = set(actions[i::parts_])
        near, far = ([r for r in rows if (r['relation'] in away) == t] for t in (False, True))
        arms = train(near)
        for (pair, way), some in gate.searches(far).items():
            for name, arm in arms.items():
                made = sorted(some, key=lambda r: (-score(arm, r, way), -r['cosine'], r['sentence']))
                order[name][pair, way] = gate.average_precision([r['label'][way] == 'yes' for r in made])
        for name, made in predictors(near, arms['related'][1]).items():
            foreseen[name] += [(r['relation'], loss(made, r, w, y), y) for r, w, y in new_ones(far)]
    return order, foreseen


def main(what, practice, *rest):
    with open(practice) as f:
        rows = json.load(f)
    if what == 'try':
        order, foreseen = attempt(rows, int(rest[0]))
        action = {r['pair']: r['relation'] for r in rows}
        for name, d in order.items():
            line = f'{name:10}{len(d)} searches, average precision {statistics.mean(d.values()):.3f}'
            for base in ('model', 'gate'):
                gain = {k: d[k] - order[base][k] for k in d}
                low, high = gate.interval(gain, action)
                line += f'  over {base} {statistics.mean(gain.values()):+.3f} ({low:+.3f} to {high:+.3f})'
            print(line)
        for name, d in foreseen.items():
            print(f'{name:28}log loss {statistics.mean(v for _, v, _ in d):.3f} on {len(d)} new readings, {sum(y for *_, y in d)} right')
    else:
        made = trained(rows)
        with open(rest[0], 'w') as f:
            json.dump(made, f, indent=1)
        with open(rest[1], 'w') as f:
            f.write('% Made by related.py from the practice sentences. slope(Level, how much a closeness of 1 counts)\n'
                    + ''.join(f'slope({k}, {v}).\n' for k, v in made['arms']['related']['slopes'].items()))


if __name__ == '__main__':
    main(*sys.argv[1:])
