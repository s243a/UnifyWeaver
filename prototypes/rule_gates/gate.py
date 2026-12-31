#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""A gate that learns how far to trust what Prolog reads, beside the model alone with the same training.

    python3 gate.py try    PRACTICE.json            # trained on some actions, tried on the others
    python3 gate.py once   PRACTICE.json            # the same, with every sentence kept only once
    python3 gate.py train  PRACTICE.json gates.pl run/trained.json     # gates.pl for evidence.pl, trained.json for result.py

One item is a sentence with one direction. When Prolog reads that direction, its evidence is the sum of
  a level   what is known of the other party: right, likely, open, doubt or wrong (LEVELS)
  rules     every rule that takes part in a reading of that level
  many, other   how many pairs of rules read it (log), and whether the other direction is read too.
No reading gives no evidence. That is not an error, and nothing is held against the sentence.

STARTS are the log odds of being right that the practice labels give each level and each rule, among everything that
the other rules leave it. A gate that has judged FIRM readings or more stays at its start. The others are trained from
there, and pulled back to it. A search is then a softmax over its sentences: score = model + cosine + evidence for this
direction + evidence for the other one, each with a weight. The model alone has the same training without the evidence.
"""
import collections
import json
import math
import random
import statistics
import sys

import torch

torch.set_default_dtype(torch.float64)
WAYS = ('by', 'to')
OTHER = {'by': 'to', 'to': 'by'}
LEVELS = ('right', 'likely', 'open', 'doubt', 'wrong')
RULES = ('clause', 'two_objects', 'is_a', 'noun_action', 'helper_verb', 'name_inside', 'place_of_action', 'carried_out', 'name_before',
         'received', 'its_own', 'unit_of')
NAMES = LEVELS + RULES + ('many', 'other')
FIRM, PULL, SMOOTH = 60, 3., 10


def level(reading):
    """How much is known for the other party, from the careful check first and then from the guess."""
    careful, guess = reading[2:4]
    if careful == 'right':
        return 'right'
    if careful != 'unknown':
        return 'wrong'
    return {'right': 'likely', 'unknown': 'open'}.get(guess, 'doubt')


def signs(row, way):
    """{name: value} of what the evidence for this direction is made of. Empty without a reading."""
    if not row[way]:
        return {}
    best = min((level(x) for x in row[way]), key=LEVELS.index)
    rules = {q for x in row[way] if level(x) == best for q in x[:2]}
    return {best: 1., **{q: 1. for q in rules}, 'many': math.log(len({tuple(x[:2]) for x in row[way]})), 'other': float(bool(row[OTHER[way]]))}


def vector(row, way):
    s = signs(row, way)
    return [s.get(n, 0.) for n in NAMES]


def logit(p):
    return math.log(p / (1 - p))


def items(rows):
    """Every labelled direction once. An unsure one says nothing."""
    return [(r, w, r['label'][w] == 'yes') for r in rows for w in WAYS if r['label'][w] != 'unsure']


def minimize(loss, params):
    opt = torch.optim.LBFGS(params, max_iter=100, line_search_fn='strong_wolfe')

    def step():
        opt.zero_grad()
        out = loss()
        out.backward()
        return out
    opt.step(step)


def starts(some):
    """{name: (start, how many readings it was judged on)}. A level against no reading, a rule against the average reading."""
    seen, right = collections.Counter(), collections.Counter()
    for r, w, y in some:
        for n in ['none'] if not r[w] else ['read', *(k for k in signs(r, w) if k in LEVELS + RULES)]:
            seen[n] += 1
            right[n] += y
    if not 0 < right['read'] < seen['read']:
        raise ValueError('too few readings to start a gate from: it takes a right and a wrong one')
    read, none = right['read'] / seen['read'], (right['none'] + 1) / (seen['none'] + 2)
    out = {n: (logit((right[n] + SMOOTH * read) / (seen[n] + SMOOTH)) - logit(none if n in LEVELS else read), seen[n]) for n in LEVELS + RULES}
    # A sentence has a level and up to two rules or more, so each rule speaks at half strength.
    return {**{n: (v * (1 if n in LEVELS else .5), k) for n, (v, k) in out.items()}, 'many': (0., 0), 'other': (0., 0)}, logit(none)


def learn(rows, firm=FIRM, pull=PULL):
    """The gates: {name: {start, seen, fixed, change}}, trained to tell a right reading from a wrong one."""
    some = items(rows)
    begin, base = starts(some)
    x = torch.tensor([vector(r, w) for r, w, _ in some])
    y = torch.tensor([float(y) for *_, y in some])
    model = torch.tensor([r['model'][w] for r, w, _ in some])
    start = torch.tensor([begin[n][0] for n in NAMES])
    free = torch.tensor([float(begin[n][1] < firm) for n in NAMES])
    change, c = torch.zeros(len(NAMES), requires_grad=True), torch.tensor([base, 1.], requires_grad=True)
    minimize(lambda: torch.nn.functional.binary_cross_entropy_with_logits(c[0] + c[1] * model + x @ (start + free * change), y, reduction='sum')
             + pull / 2 * (change ** 2).sum(), [change, c])
    return {n: {'start': round(begin[n][0], 4), 'seen': begin[n][1], 'fixed': not free[i], 'change': round(float((free * change).detach()[i]), 4)}
            for i, n in enumerate(NAMES)}


def evidence(gates, row, way):
    return sum(v * (gates[n]['start'] + gates[n]['change']) for n, v in signs(row, way).items())


def columns(row, way, gates):
    o = OTHER[way]
    return [row['model'][way], row['model'][o], 10 * row['cosine']] + ([evidence(gates, row, way), evidence(gates, row, o)] if gates else [])


def searches(rows):
    """{(pair, way): its sentences}, for every search with a right sentence."""
    out = collections.defaultdict(list)
    for r in rows:
        for w in WAYS:
            out[r['pair'], w].append(r)
    return {k: v for k, v in out.items() if any(r['label'][k[1]] == 'yes' for r in v)}


def weigh(rows, gates=None):
    """The weights of the columns, by a softmax over each search: how much of it do the right sentences get?"""
    begin = torch.tensor([1., 0., 0., 1., 0.][:5 if gates else 3])
    weights = begin.clone().requires_grad_()
    sets = [(torch.tensor([columns(r, w, gates) for r in v]), torch.tensor([r['label'][w] == 'yes' for r in v])) for (_, w), v in searches(rows).items()]

    def loss():
        out = .05 * ((weights - begin)[1:] ** 2).sum()
        for x, y in sets:
            z = x @ weights
            out = out + z.logsumexp(0) - z[y].logsumexp(0)
        return out
    minimize(loss, [weights])
    return [round(float(v), 4) for v in weights.detach()]


def train(rows):
    gates = learn(rows)
    plain = {n: {**g, 'change': 0.} for n, g in learn(rows, firm=0).items()}
    return {'model': (None, weigh(rows)), 'starts': (plain, weigh(rows, plain)), 'gate': (gates, weigh(rows, gates))}


def score(arm, row, way):
    gates, weights = arm
    return sum(a * b for a, b in zip(columns(row, way, gates), weights, strict=True))


def average_precision(right):
    hits, out = 0, []
    for i, y in enumerate(right, 1):
        if y:
            hits += 1
            out.append(hits / i)
    return statistics.mean(out) if out else None


def attempt(rows, parts=8, seeds=3):
    """{arm: {search: average precision}}, each search by gates that never saw its action. Averaged over seeds."""
    out = collections.defaultdict(lambda: collections.defaultdict(list))
    actions = sorted({r['relation'] for r in rows})
    for seed in range(seeds):
        random.Random(seed).shuffle(actions)
        for i in range(parts):
            away = set(actions[i::parts])
            arms = train([r for r in rows if r['relation'] not in away])
            for (pair, way), some in searches([r for r in rows if r['relation'] in away]).items():
                for name, arm in arms.items():
                    made = sorted(some, key=lambda r: (-score(arm, r, way), -r['cosine'], r['sentence']))
                    out[name][pair, way].append(average_precision([r['label'][way] == 'yes' for r in made]))
        actions = sorted(actions)
    return {n: {k: statistics.mean(v) for k, v in d.items()} for n, d in out.items()}


def interval(gains, group, draws=4000, seed=20261230):
    groups = collections.defaultdict(list)
    for k, g in gains.items():
        groups[group[k[0]]].append(g)
    groups, rng, means = [groups[k] for k in sorted(groups)], random.Random(seed), []
    for _ in range(draws):
        drawn = [g for part in rng.choices(groups, k=len(groups)) for g in part]
        means.append(sum(drawn) / len(drawn))
    means.sort()
    return means[int(.025 * draws)], means[int(.975 * draws) - 1]


def signals(gates, model, row, way):
    """model: none, both (its score for this direction and for the other one), or both and the cosine."""
    return ([1.] + ([row['model'][way], row['model'][OTHER[way]]] if model != 'none' else []) + ([10 * row['cosine']] if model == 'both and the cosine' else [])
            + ([evidence(gates, row, way)] if gates else []))


def error(rows, gates=None, model='both'):
    """What foresees whether a reading is right: 1 less its chance is the predicted error."""
    some = [(r, w, y) for r, w, y in items(rows) if r[w]]
    x, y = torch.tensor([signals(gates, model, r, w) for r, w, _ in some]), torch.tensor([float(y) for *_, y in some])
    a = torch.zeros(x.shape[1], requires_grad=True)
    minimize(lambda: torch.nn.functional.binary_cross_entropy_with_logits(x @ a, y, reduction='sum') + .05 * (a[1:] ** 2).sum(), [a])
    return {'gates': gates, 'model': model, 'weights': [round(float(v), 4) for v in a.detach()]}


def odds(made, row, way):
    """The predicted log odds that a reading is right."""
    z = sum(p * q for p, q in zip(made['weights'], signals(made['gates'], made['model'], row, way), strict=True))
    if not math.isfinite(z):
        raise ValueError('no finite prediction')
    return z


def chance(made, row, way):
    z = odds(made, row, way)
    return 1 / (1 + math.exp(-z)) if z >= 0 else math.exp(z) / (1 + math.exp(z))


def loss(made, row, way, right):
    """Log loss, taken from the log odds, so that it stays finite however sure the prediction."""
    z = odds(made, row, way) * (-1 if right else 1)
    return max(z, 0.) + math.log1p(math.exp(-abs(z)))


def predictors(rows, gates):
    return {'one rate for all': error(rows, None, 'none'), 'gate': error(rows, gates, 'none'), 'model': error(rows), 'model and gate': error(rows, gates),
            'model, cosine': error(rows, None, 'both and the cosine'), 'model, cosine and gate': error(rows, gates, 'both and the cosine')}


def trained(rows):
    """All that the test uses, from the practice sentences alone."""
    arms = train(rows)
    return {'arms': {n: {'gates': a[0], 'weights': a[1]} for n, a in arms.items()}, 'errors': predictors(rows, arms['gate'][0])}


def foresee(rows, parts=8):
    """How well is the error of a reading foreseen, on actions that weren't trained on? Mean log loss, lower is better."""
    actions, out = sorted({r['relation'] for r in rows}), collections.defaultdict(list)
    random.Random(0).shuffle(actions)
    for i in range(parts):
        near, away = ([r for r in rows if (r['relation'] in actions[i::parts]) == t] for t in (False, True))
        for name, made in predictors(near, learn(near)).items():
            out[name] += [(r['relation'], loss(made, r, w, y)) for r, w, y in items(away) if r[w]]
    return out


def attempted(rows):
    made, action = attempt(rows, seeds=1), {r['pair']: r['relation'] for r in rows}
    print(len(made['model']), 'searches with a right sentence')
    for name, d in made.items():
        gain = {k: d[k] - made['model'][k] for k in d}
        low, high = interval(gain, action)
        print(f'{name:8}{statistics.mean(d.values()):.3f}  {statistics.mean(gain.values()):+.3f} ({low:+.3f} to {high:+.3f})  '
              + ', '.join(f"{s} {statistics.mean(g for k, g in gain.items() if k[0][0] == s):+.3f}" for s in sorted({k[0][0] for k in d})))
    for name, d in foresee(rows).items():
        print(f"foresees errors, {name:24}{statistics.mean(v for _, v in d):.3f}")


def main(what, practice, *out):
    rows = json.load(open(practice))
    if what == 'try':
        attempted(rows)
    elif what == 'once':
        first, once, actions = set(), [], collections.defaultdict(set)
        for r in rows:
            once += [r] if r['sentence'] not in first else []
            first.add(r['sentence'])
            actions[r['sentence']].add(r['relation'])
        print(f"{len(rows)} rows, {len(first)} sentences, {sum(len(v) > 1 for v in actions.values())} of them under more than one action. Each sentence once:")
        attempted(once)
    else:
        made = trained(rows)
        with open(out[1], 'w') as f:
            json.dump(made, f, indent=1)
        with open(out[0], 'w') as f:
            f.write('% Made by gate.py from the practice sentences. gate(Name, Start, Change, fixed or trained)\n' + ''.join(
                f"gate({n}, {g['start']}, {g['change']}, {'fixed' if g['fixed'] else 'trained'}).\n" for n, g in made['arms']['gate']['gates'].items()))


if __name__ == '__main__':
    main(*sys.argv[1:])
