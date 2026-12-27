#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""Order the 30 sentences for both searches of every pair, and score the orders against the labels, as PLAN.md says.

    python3 result.py PAIRS.json ROWS.json VOTES.json [RECEIPT.json]

VOTES holds the raw answers of A, B and C, and they are settled here. RECEIPT is written by the first run, and a repeat
has to read the same files.
"""
import collections
import json
import math
import os
import random
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import freeze  # noqa: E402
import judge  # noqa: E402

WAYS = ('by', 'to')
OTHER = {'by': 'to', 'to': 'by'}
MOVE = 1.75          # what Prolog's answer adds or takes away, the same as in ../other_wordings
AGAINST = .25        # how much of the reversed statement's score is taken away when the model is asked both ways
DRAWS, SEED, SIZE = 10000, 20261228, .02
PLANNED = (('PRIMARY', 'model + Prolog', 'model'), ('SECOND', 'model + Prolog', 'model asked both ways'),
           ('THIRD', 'model asked both ways + Prolog', 'model asked both ways'))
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
    'model + Prolog': lambda r, w: r['model'][w] + MOVE * direction(r, w),
    'model asked both ways + Prolog': lambda r, w: r['model'][w] - AGAINST * r['model'][OTHER[w]] + MOVE * direction(r, w)}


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


def interval(gains, group):
    """95% bootstrap over groups (actions, or names), each with all its searches. gains: {(pair, way): gain}."""
    groups = collections.defaultdict(list)
    for (pair, _), g in gains.items():
        groups[group[pair]].append(g)
    groups, rng, means = [groups[k] for k in sorted(groups)], random.Random(SEED), []
    if len(groups) < 2:
        return -math.inf, math.inf
    for _ in range(DRAWS):
        drawn = [g for part in rng.choices(groups, k=len(groups)) for g in part]
        means.append(sum(drawn) / len(drawn))
    means.sort()
    return means[int(.025 * DRAWS)], means[int(.975 * DRAWS) - 1]


def decision(low, mean, high):
    if high < SIZE:
        return 'no useful gain'
    return 'gain' if low > 0 and mean >= SIZE else 'inconclusive'


def compare(m, a, b, group, planned=False, only=None):
    one, two = m[a]['average precision'], m[b]['average precision']
    gains = {k: one[k] - two[k] for k in one if only is None or k in only}
    if not gains:
        return f'{a} over {b}: no search to compare' + (' -> inconclusive' if planned else '')
    low, high = interval(gains, group)
    mean = statistics.mean(gains.values())
    return (f'{a} over {b}: {mean:+.3f} ({low:+.3f} to {high:+.3f}), better on {sum(g > 1e-9 for g in gains.values())}, worse on '
            f'{sum(g < -1e-9 for g in gains.values())}, same on {sum(abs(g) <= 1e-9 for g in gains.values())}'
            + (f' -> {decision(low, mean, high)} (size {SIZE})' if planned else ''))


def table(rows, votes, pairs, unsure='no'):
    action, name = {p['id']: p['relation'] for p in pairs}, {p['id']: p['x'] for p in pairs}
    m = measure(rows, votes, unsure)
    if not m:
        return ['no search has a right sentence: inconclusive']
    names = ['average precision', 'first is right', 'right in top 5', 'reversed in top 5', 'right above reversed']
    first = m['model']
    have = set(first[names[0]])
    paired = {(p, w) for p, w in have if (p, OTHER[w]) in have}
    lines = [f"{2 * len({r['pair'] for r in rows})} searches, {len(have)} with a right sentence, {len(first[names[-1]])} of them with a reversed one too; "
             f"{len(paired) // 2} pairs with a right sentence both ways; {len({action[p] for p, _ in have})} actions, {len({name[p] for p, _ in have})} names",
             f"{'':32}" + ''.join(f'{n:>22}' for n in names)]
    lines += [f'{arm:32}' + ''.join(f'{statistics.mean(v[n].values()) if v[n] else math.nan:>22.3f}' for n in names) for arm, v in m.items()]
    for n, a, b in PLANNED:
        lines += [f'{n}: ' + compare(m, a, b, action, True), '   drawn by name: ' + compare(m, a, b, name),
                  '   pairs with a right sentence both ways: ' + compare(m, a, b, action, only=paired)]
    return lines + ['also: ' + compare(m, a, b, action) for a, b in SIDE]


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


def flips(rows, votes):
    """Sentences that state one direction only: does the model lean the right way, and what does Prolog's move change?

    Taking off the reversed statement's score widens the model's lean and never turns it. Prolog can."""
    count = collections.Counter()
    for r in rows:
        v = votes[f"{r['pair']} {r['sentence']}"]
        way = next((w for w in WAYS if v[w] == 'yes' and v[OTHER[w]] == 'no'), None)
        if way:
            lean = [ARMS[a](r, way) - ARMS[a](r, OTHER[way]) for a in ('model', 'model + Prolog')]
            count[tuple('right way' if x > 1e-9 else 'wrong way' if x < -1e-9 else 'level' for x in lean)] += 1
    return [f'{a} by the model, {b} with Prolog: {n}' for (a, b), n in sorted(count.items())]


def report(pairs, rows, votes):
    votes = dict(votes, settled=judge.settled(votes['A'], votes['B'], votes['C']))
    both = [k for k, v in votes['settled'].items() if v == {'by': 'yes', 'to': 'yes'}]
    out = [f'{len(both)} sentences state both directions', '\nSETTLED, unsure counted as wrong'] + table(rows, votes['settled'], pairs)
    out += ['\nSETTLED, unsure counted as right'] + table(rows, votes['settled'], pairs, 'yes')
    for name in 'AB':
        out += [f'\nREADER {name} alone, unsure counted as wrong'] + table(rows, votes[name], pairs)
    return '\n'.join(out + ['\nWHAT THE MODEL AND PROLOG SAY, counted over both searches of a pair'] + kinds(rows, votes['settled'])
                     + ['\nWHICH WAY A SENTENCE LEANS, where it states one direction only'] + flips(rows, votes['settled']))


def main(pairs, rows, votes, receipt=None):
    files = pairs, rows, votes
    pairs, rows, votes = map(freeze.strict, files)
    if any(p['id'][0] == 't' for p in pairs):
        if freeze.sha(files[0]) != freeze.strict(f'{freeze.HERE}/frozen.json')['code']['test.json']:
            raise ValueError('not the frozen pairs')
        freeze.complete(rows, votes)
    if receipt:
        freeze.receipt(receipt, files)
    print(report(pairs, rows, votes))


if __name__ == '__main__':
    main(*sys.argv[1:])
