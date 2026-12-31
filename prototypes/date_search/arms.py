#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""Do dates put a list in a better order, and how much of that needs grammar?      python3 arms.py [SEED]      from run/practice.json

Every arm is a sum of signs, trained as a softmax over each search and tried on actions that it never saw.

    asked      the language model, asked with the period
    dated      and whether the sentence holds a year at all
    years      and whether one of its bare years lies in the period: numbers compared, nothing read
    read       and the same for the dates as Prolog reads them ("from 1969 to 1974", "in the 1970s"), also for the date nearest to the name
    event      and the date that Prolog ties to the event
    assisted   years, with the readers' label in place of Prolog's answer for the sentences that are right without the period. No filter can have
               that, and it says which sentences those are. So it is a diagnostic, and no bound on what a better reading could give"""
import collections
import json
import os
import random
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, f'{HERE}/../rule_gates')
import gate  # noqa: E402
import torch  # noqa: E402

ARMS, PULL, PARTS = ('asked', 'dated', 'years', 'read', 'event', 'assisted'), .05, 8
COMPARED = (('event', 'asked'), ('event', 'years'), ('years', 'asked'), ('read', 'years'), ('assisted', 'years'))


def two(answer):
    return [float(answer == 'yes'), float(answer == 'no')]


def signs(r, arm):
    out = [r['asked'], *r['model'], r['cosine']]
    if arm != 'asked':
        out.append(float(r['years'] == 'none'))
    if arm not in ('asked', 'dated'):
        out += two(r['years'])
    if arm in ('read', 'event'):
        out += [*two(r['found']), *two({1: 'yes', -1: 'no', 0: ''}[r['near']])]
    if arm in ('event', 'assisted'):
        out += two(r['event'] if arm == 'event' or r['truth'] == 'other' else r['truth'])
    return out


def searches(rows):
    """{question: its rows}, for those with a right sentence. No order is better than another in the rest."""
    out = collections.defaultdict(list)
    for r in rows:
        out[r['question']].append(r)
    return {q: v for q, v in out.items() if any(r['truth'] == 'yes' for r in v)}


def weigh(some, arm):
    x = torch.tensor([signs(r, arm) for v in some for r in v])
    y = torch.tensor([r['truth'] == 'yes' for v in some for r in v])
    group = torch.tensor([i for i, v in enumerate(some) for _ in v])
    begin = torch.zeros(x.shape[1])
    begin[0] = 1.
    w = begin.clone().requires_grad_()

    def total(z, use):
        z = z.masked_fill(~use, -1e9)
        top = torch.full((len(some),), -1e9).scatter_reduce(0, group, z.detach(), 'amax')
        return (top + torch.zeros(len(some)).index_add(0, group, torch.exp(z - top[group])).log()).sum()
    gate.minimize(lambda: PULL * ((w - begin)[1:] ** 2).sum() + total(x @ w, torch.ones_like(y)) - total(x @ w, y), [w])
    return w.detach().tolist()


def precision(rows, arm, w):
    z = [sum(a * b for a, b in zip(signs(r, arm), w, strict=True)) for r in rows]
    order = sorted(range(len(rows)), key=lambda i: (-z[i], -rows[i]['cosine'], rows[i]['sentence']))
    return gate.average_precision([rows[i]['truth'] == 'yes' for i in order])


def attempt(rows, seed=0):
    some = searches(rows)
    actions = sorted({v[0]['relation'] for v in some.values()})
    random.Random(seed).shuffle(actions)
    fold = {a: i % PARTS for i, a in enumerate(actions)}
    where = {q: fold[v[0]['relation']] for q, v in some.items()}
    out = {}
    for arm in ARMS:
        weights = [weigh([v for q, v in some.items() if where[q] != i], arm) for i in range(PARTS)]
        out[arm] = {q: precision(v, arm, weights[where[q]]) for q, v in some.items()}
    return some, out


def gain(better, worse, some):
    """The mean gain, with an interval that draws whole actions."""
    gains = {(q, 0): better[q] - worse[q] for q in better}
    return statistics.mean(gains.values()), *gate.interval(gains, {q: v[0]['relation'] for q, v in some.items()})


def main():
    with open(f'{HERE}/run/practice.json') as f:
        rows = json.load(f)
    some, out = attempt(rows, int((sys.argv[1:] or [0])[0]))
    dated = [r for r in rows if r['truth'] != 'other']
    print(len({r['question'] for r in rows}), 'searches,', len(some), 'with a right sentence;', len(dated), 'sentences right without the period, of them', sum(r['mixed'] for r in dated), 'with dates that disagree')
    for a in ('years', 'found', 'event'):
        said = [r for r in dated if r[a] in ('yes', 'no')]
        print(f"  {a:6} answers {len(said)} of them, {sum(r[a] == r['truth'] for r in said)} as the readers do")
    for a in ARMS:
        print(f'{a:8} average precision {statistics.mean(out[a].values()):.3f}')
    for b, a in COMPARED:
        print('  {} over {}: {:+.3f} ({:+.3f} to {:+.3f})'.format(b, a, *gain(out[b], out[a], some)))


if __name__ == '__main__':
    main()
