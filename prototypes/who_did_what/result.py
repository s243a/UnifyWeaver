#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""Order the 30 sentences for both searches of every pair, and score the orders against the labels, as PLAN.md says.

    python3 result.py PAIRS.json ROWS.json VOTES.json
"""
import collections
import json
import random
import statistics
import sys

WAYS = ('by', 'to')
OTHER = {'by': 'to', 'to': 'by'}
MOVE = 1.75          # what Prolog's answer adds or takes away, the same as in ../other_wordings
AGAINST = .25        # how much of the reversed statement's score is taken away when the model is asked both ways
DRAWS, SEED, SIZE = 10000, 20261228, .02
PLANNED = (('PRIMARY', 'model + Prolog', 'model'), ('SECOND', 'model + Prolog', 'model asked both ways'))
SIDE = (('model asked both ways', 'model'), ('model + Prolog, only lifting', 'model'), ('model + Prolog', 'words + Prolog'), ('model', 'words'))


def holds(answer):
    """Prolog found the search's roles filled. What kind of thing fills the open side is left to the model."""
    return answer[0] == 'match' or answer[0] == 'partial' and answer[1].startswith('other_kind')


def direction(row, way):
    """1 when Prolog reads the sentence this way round only, -1 when only the other way round, else 0."""
    return holds(row['prolog'][way]) - holds(row['prolog'][OTHER[way]])


ARMS = {
    'words': lambda r, w: r['words'],
    'words + Prolog': lambda r, w: r['words'] + direction(r, w),
    'model': lambda r, w: r['model'][w],
    'model asked both ways': lambda r, w: r['model'][w] - AGAINST * r['model'][OTHER[w]],
    'model + Prolog, only lifting': lambda r, w: r['model'][w] + MOVE * max(0, direction(r, w)),
    'model + Prolog': lambda r, w: r['model'][w] + MOVE * direction(r, w)}


def order(rows, way, arm):
    """Best first. Ties go to the higher cosine, then the lower id."""
    return sorted(rows, key=lambda r: (-ARMS[arm](r, way), -r['cosine'], r['sentence']))


def said(vote, way):
    """A settled vote holds both ways. A single reader's is one word of codebook.md."""
    if isinstance(vote, dict):
        return vote[way]
    return 'unsure' if vote == 'unsure' else 'yes' if vote in (way, 'both') else 'no'


def average_precision(right):
    """The share of right sentences down to each right one, averaged over the right ones. None without a right one."""
    hits, out = 0, []
    for i, y in enumerate(right, 1):
        if y:
            hits += 1
            out.append(hits / i)
    return statistics.mean(out) if out else None


def measure(rows, votes, unsure='no'):
    """{arm: {measure: {(pair, way): value}}}"""
    groups, out = collections.defaultdict(list), {}
    for r in rows:
        groups[r['pair']].append(r)
    for pair, g in groups.items():
        for way in WAYS:
            def is_(r, w):
                v = said(votes[f"{r['pair']} {r['sentence']}"], w)
                return (unsure if v == 'unsure' else v) == 'yes'
            for arm in ARMS:
                made = order(g, way, arm)
                right = [is_(r, way) for r in made]
                turned = [is_(r, OTHER[way]) and not y for r, y in zip(made, right)]
                if not any(right):
                    continue
                n = sum(right)
                m = out.setdefault(arm, collections.defaultdict(dict))
                m['average precision'][pair, way] = average_precision(right)
                m['first is right'][pair, way] = float(right[0])
                m['right in top 5'][pair, way] = sum(right[:5])
                m['reversed in top 5'][pair, way] = sum(turned[:5])
                if any(turned):
                    m['right above reversed'][pair, way] = sum(sum(turned[i:]) for i, y in enumerate(right) if y) / (n * sum(turned))
    return out


def interval(gains, action):
    """95% bootstrap over actions, each with all its searches. gains: {(pair, way): gain}."""
    groups = collections.defaultdict(list)
    for (pair, _), g in gains.items():
        groups[action[pair]].append(g)
    groups, rng, means = [groups[k] for k in sorted(groups)], random.Random(SEED), []
    for _ in range(DRAWS):
        drawn = [g for part in rng.choices(groups, k=len(groups)) for g in part]
        means.append(sum(drawn) / len(drawn))
    means.sort()
    return means[int(.025 * DRAWS)], means[int(.975 * DRAWS) - 1]


def decision(low, mean, high):
    if high < SIZE:
        return 'no useful gain'
    return 'gain' if low > 0 and mean >= SIZE else 'inconclusive'


def compare(m, a, b, action, planned=False):
    one, two = m[a]['average precision'], m[b]['average precision']
    gains = {k: one[k] - two[k] for k in one}
    low, high = interval(gains, action)
    mean = statistics.mean(gains.values())
    return (f'{a} over {b}: {mean:+.3f} ({low:+.3f} to {high:+.3f}), better on {sum(g > 1e-9 for g in gains.values())}, worse on '
            f'{sum(g < -1e-9 for g in gains.values())}, same on {sum(abs(g) <= 1e-9 for g in gains.values())}'
            + (f' -> {decision(low, mean, high)} (size {SIZE})' if planned else ''))


def table(rows, votes, action, unsure='no'):
    m = measure(rows, votes, unsure)
    names = ['average precision', 'first is right', 'right in top 5', 'reversed in top 5', 'right above reversed']
    first = m['model']
    lines = [f"{len(first[names[0]])} searches with a right sentence, {len(first[names[-1]])} of them with a reversed one too, "
             f"{len({action[p] for p, _ in first[names[0]]})} actions", f"{'':30}" + ''.join(f'{n:>22}' for n in names)]
    lines += [f'{arm:30}' + ''.join(f'{statistics.mean(v[n].values()) if v[n] else float("nan"):>22.3f}' for n in names) for arm, v in m.items()]
    return lines + [f'{n}: ' + compare(m, a, b, action, True) for n, a, b in PLANNED] + ['also: ' + compare(m, a, b, action) for a, b in SIDE]


def kinds(rows, votes):
    """What the model and Prolog say of right, reversed and other sentences, over both searches of every pair."""
    count = collections.Counter()
    for r in rows:
        v = votes[f"{r['pair']} {r['sentence']}"]
        for w in WAYS:
            kind = 'right' if said(v, w) == 'yes' else 'unsure' if said(v, w) == 'unsure' else 'reversed' if said(v, OTHER[w]) == 'yes' else 'other'
            count[kind, 'accepted' if r['model'][w] > 0 else 'not accepted', {1: 'this way', -1: 'the other way', 0: 'no answer'}[direction(r, w)]] += 1
    out = [f"{'sentence':12}{'by the model':16}{'Prolog: this way':>18}{'the other way':>16}{'no answer':>12}"]
    for k in ('right', 'reversed', 'other', 'unsure'):
        for a in ('accepted', 'not accepted'):
            out.append(f'{k:12}{a:16}' + ''.join(f'{count[k, a, p]:>{n}}' for p, n in (('this way', 18), ('the other way', 16), ('no answer', 12))))
    return out


def report(pairs, rows, votes):
    action = {p['id']: p['relation'] for p in pairs}
    out = ['SETTLED, unsure counted as wrong'] + table(rows, votes['settled'], action)
    out += ['\nSETTLED, unsure counted as right'] + table(rows, votes['settled'], action, 'yes')
    for name in 'AB':
        out += [f'\nREADER {name} alone, unsure counted as wrong'] + table(rows, votes[name], action)
    return '\n'.join(out + ['\nWHAT THE MODEL AND PROLOG SAY'] + kinds(rows, votes['settled']))


if __name__ == '__main__':
    pairs, rows, votes = (json.load(open(p)) for p in sys.argv[1:4])
    if pairs[0]['id'][0] == 't':
        import freeze
        freeze.complete(rows, votes)
    print(report(pairs, rows, votes))
