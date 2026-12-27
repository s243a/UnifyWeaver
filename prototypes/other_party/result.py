#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""Which lifts of the noun rules does each check keep, and which of those were right? PLAN.md says what is counted.

    python3 result.py limit READ.json MODEL.json VOTES.json [...]   # the model's limit, from the sentences already used
    NAMES=... python3 result.py freeze CAND_DIR                  # writes frozen.json, before a reader starts
    MNLI_DIR=... python3 result.py model PAIRS.json CAND_DIR OUT.json
    NAMES=... python3 result.py score CAND_DIR READ.json MODEL.json VOTES.json
"""
import collections
import hashlib
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, f'{HERE}/../who_did_what']
import judge  # noqa: E402

WAYS, DRAWS, SEED = ('by', 'to'), 10000, 20261229
# Entailment score below which the model alone drops a lift. Set on the used sentences, where it loses as many right
# lifts as the check does (python3 result.py limit), and then fixed.
LIMIT = 3.151


def lift(row):
    """The one direction that the noun rules hold for, or None."""
    by, to = row['old']
    return None if by == to else WAYS[to]


CHECKS = {
    'the check': lambda r, w, m: any(x[2] in ('right', 'unknown') for x in r[w]),
    'only the right kind': lambda r, w, m: any(x[2] == 'right' for x in r[w]),
    'kind without grammar': lambda r, w, m: r['kind_somewhere'],
    'model alone': lambda r, w, m: m[w] >= LIMIT,
    'model and the check': lambda r, w, m: m[w] >= LIMIT and any(x[2] in ('right', 'unknown') for x in r[w])}


def lifts(rows, votes):
    """(row, whether the lift is right) for every lifted sentence that the readers could tell."""
    v = {n: {tuple(k.split(' ')): a for k, a in x.items()} for n, x in votes.items()}
    label = judge.settled(v['A'], v['B'], v['C'])
    for r in rows:
        said = label.get((r['pair'], r['sentence']), {}).get(lift(r), 'unsure')
        if said != 'unsure':
            yield r, said == 'yes'


def outcomes(rows, model, votes):
    """[action, right or false, {check: kept}] for every such sentence."""
    return [(r['relation'], ok, {n: bool(c(r, lift(r), model[f"{r['pair']} {r['sentence']}"])) for n, c in CHECKS.items()}) for r, ok in lifts(rows, votes)]


def gain(some, name):
    """Share of false lifts dropped, less the share of right lifts dropped."""
    n, lost = collections.Counter(r for _, r, _ in some), collections.Counter(r for _, r, k in some if not k[name])
    return lost[False] / n[False] - lost[True] / n[True] if n[True] and n[False] else 0


def interval(some, name, against=None):
    groups, rng = collections.defaultdict(list), random.Random(SEED)
    for x in some:
        groups[x[0]].append(x)
    keys, got = sorted(groups), []
    for _ in range(DRAWS):
        drawn = [x for k in rng.choices(keys, k=len(keys)) for x in groups[k]]
        got.append(gain(drawn, name) - (gain(drawn, against) if against else 0))
    got.sort()
    return got[int(.025 * DRAWS)], got[int(.975 * DRAWS) - 1]


def inputs(cand):
    files = [f'{HERE}/{n}' for n in ('names.py', 'kinds.py', 'party.pl', 'look.py', 'fresh.py', 'result.py', 'pairs.json', 'anchors.json', '../noun_rules/rules.pl',
                                     '../fallback_rules/defaults.pl', '../fallback_rules/from_spacy.py', '../fallback_rules/word_types.py', '../who_did_what/codebook.md',
                                     '../who_did_what/judge.py', '../other_wordings/wording.py')]
    out = {os.path.relpath(f, HERE): hashlib.sha256(open(f, 'rb').read()).hexdigest() for f in files}
    out['names.json'] = hashlib.sha256(open(os.environ['NAMES'], 'rb').read()).hexdigest()
    texts = {p['id']: {r['id']: hashlib.sha256(r['text'].encode()).hexdigest()[:16] for r in json.load(open(f"{cand}/{p['id']}.json"))['top']}
             for p in json.load(open(f'{HERE}/pairs.json'))}
    return {'files': out, 'texts': texts}


def freeze(cand):
    with open(f'{HERE}/frozen.json', 'w') as f:
        json.dump(inputs(cand), f, indent=0)


def score(cand, read, model, votes):
    if inputs(cand) != json.load(open(f'{HERE}/frozen.json')):
        raise SystemExit('the code, the rules, the names or the sentences are not the frozen ones')
    texts = json.load(open(f'{HERE}/frozen.json'))['texts']
    rows, votes = [r for r in json.load(open(read)) if r['sentence'] in texts[r['pair']]], json.load(open(votes))
    if {f'{p} {s}' for p, some in texts.items() for s in some} != set(votes['A']):
        raise SystemExit('the votes are not on the frozen sentences')
    asked = sum(lift(r) is not None and f"{r['pair']} {r['sentence']}" in votes['A'] for r in rows)
    out = outcomes(rows, json.load(open(model)), votes)
    right = sum(r for _, r, _ in out)
    print(f'{len(out)} lifts: {right} right, {len(out) - right} false. The readers could not tell on {asked - len(out)} more.')
    for name in CHECKS:
        kept = [r for _, r, k in out if k[name]]
        lo, hi = interval(out, name)
        print(f'{name:22} keeps {sum(kept):3} right, {len(kept) - sum(kept):3} false ({sum(kept) / max(1, len(kept)):.0%} right)   gain {gain(out, name):+.3f} ({lo:+.3f} to {hi:+.3f})')
    trust = collections.defaultdict(collections.Counter)
    for r, ok in lifts(rows, votes):
        fits = {x[2] for x in r[lift(r)]}
        trust['right kind' if 'right' in fits else 'unknown' if 'unknown' in fits else 'wrong or nobody'][ok] += 1
    for name, c in sorted(trust.items()):
        print(f'{name:22} {c[True]} of {c[True] + c[False]} lifts are right')
    for a, b in (('the check', 'kind without grammar'), ('the check', 'model alone'), ('model and the check', 'model alone')):
        lo, hi = interval(out, a, b)
        print(f'{a} less {b}: {gain(out, a) - gain(out, b):+.3f} ({lo:+.3f} to {hi:+.3f})')


def used(files):
    for read, model, votes in zip(files[::3], files[1::3], files[2::3]):
        m = json.load(open(model))
        if isinstance(m, list):                                       # ../who_did_what keeps the scores in its rows
            m = {f"{r['pair']} {r['sentence']}": r['model'] for r in m}
        rows, v = json.load(open(read)), json.load(open(votes))
        yield from ((r, m[f"{r['pair']} {r['sentence']}"][lift(r)], ok) for r, ok in lifts(rows, v))


def limit(*files):
    rows = list(used(files))
    right = sorted(m for _, m, ok in rows if ok)
    lost = sum(ok and not CHECKS['the check'](r, lift(r), None) for r, _, ok in rows)
    at = right[lost]
    print(f"{len(right)} right lifts, the check loses {lost}; limit {at}, which keeps {sum(m >= at for m in right)} right and {sum(m >= at and not ok for _, m, ok in rows)} of {len(rows) - len(right)} false")


def ask(pairs, cand, target):
    sys.path.insert(0, f'{HERE}/../other_wordings')
    import look  # noqa: F401  (puts every action into relations)
    import relations
    import wording
    keys, asks = [], []
    for p in json.load(open(pairs)):
        said = relations.statements(p['relation'], p['x'])
        for r in json.load(open(f"{cand}/{p['id']}.json"))['top']:
            keys.append(f"{p['id']} {r['id']}")
            asks += [(r['text'], said[w]) for w in WAYS]
    got = wording.Entail(os.environ['MNLI_DIR'])(asks)
    json.dump({k: dict(zip(WAYS, got[2 * i:2 * i + 2])) for i, k in enumerate(keys)}, open(target, 'w'), indent=0)


if __name__ == '__main__':
    {'freeze': freeze, 'limit': limit, 'score': score, 'model': ask}[sys.argv[1]](*sys.argv[2:])
