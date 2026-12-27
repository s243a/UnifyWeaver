#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""Which lifts of the noun rules does each check keep, and which of those were right? PLAN.md says what is counted.

    python3 result.py limit READ.json MODEL.json VOTES.json [...]   # the model's limit, from the sentences already used
    MNLI_DIR=... python3 result.py model PAIRS.json CAND_DIR OUT.json
    NAMES=... WNDB=... MNLI_DIR=... python3 result.py freeze CAND_DIR           # writes frozen.json, before a reader starts
    ... python3 result.py packets|third|labels CAND_DIR ...                     # ../who_did_what/judge.py, after checking the freeze
    ... python3 result.py score CAND_DIR
"""
import collections
import hashlib
import json
import math
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, f'{HERE}/../who_did_what']
import judge  # noqa: E402

WAYS, DRAWS, SEED = ('by', 'to'), 10000, 20261229
# Entailment score below which the model alone drops a lift. Set on the used sentences, where it loses as many right
# lifts as the check does (python3 result.py limit), and then fixed.
LIMIT = 2.691
# Fewer than this, or more than this share of draws without both classes, and the result is inconclusive.
LEAST_RIGHT, LEAST_FALSE, LEAST_ACTIONS, MOST_EMPTY = 40, 40, 15, 0.01
KEEP = 0.8                                                       # a check that loses more right lifts than this isn't called a help
FREE = ('right', 'unknown')


def lift(row):
    """The one direction that the noun rules hold for, or None. A check never changes it."""
    by, to = row['old']
    return None if by == to else WAYS[to]


CHECKS = {
    'the check': lambda r, w, m: any(x[2] in FREE for x in r[w]),
    'the guess': lambda r, w, m: any(x[3] in FREE for x in r[w]),
    'kind without grammar': lambda r, w, m: r['kind_somewhere'],
    'model alone': lambda r, w, m: m[w] >= LIMIT,
    'model and the check': lambda r, w, m: m[w] >= LIMIT and any(x[2] in FREE for x in r[w])}


def key(row):
    return f"{row['pair']} {row['sentence']}"


def unpack(votes):
    return [{tuple(k.split(' ')): a for k, a in votes[n].items()} for n in 'ABC']


def lifts(rows, label, unsure=None):
    """(row, whether the lift is right) for every lifted sentence. unsure says what a sentence nobody could settle counts as."""
    for r in rows:
        said = label.get((r['pair'], r['sentence']), {}).get(lift(r))
        if said in ('yes', 'no') or said == 'unsure' and unsure is not None:
            yield r, unsure if said == 'unsure' else said == 'yes'


def outcomes(rows, model, label, unsure=None):
    """[action, right or false, {check: kept}] for every such sentence."""
    return [(r['relation'], ok, {n: bool(c(r, lift(r), model[key(r)])) for n, c in CHECKS.items()}) for r, ok in lifts(rows, label, unsure)]


def gain(some, name):
    """Share of false lifts dropped, less the share of right lifts dropped. None without both classes."""
    n, lost = collections.Counter(r for _, r, _ in some), collections.Counter(r for _, r, k in some if not k[name])
    return lost[False] / n[False] - lost[True] / n[True] if n[True] and n[False] else None


def interval(some, measure):
    """(low, high, share of draws without a value), drawing whole actions."""
    groups, rng = collections.defaultdict(list), random.Random(SEED)
    for x in some:
        groups[x[0]].append(x)
    keys, got = sorted(groups), []
    for _ in range(DRAWS):
        got.append(measure([x for k in rng.choices(keys, k=len(keys)) for x in groups[k]]))
    known = sorted(g for g in got if g is not None)
    if not known:
        return None, None, 1.0
    return known[int(.025 * len(known))], known[int(.975 * len(known)) - 1], 1 - len(known) / DRAWS


def enough(some):
    n = collections.Counter(r for _, r, _ in some)
    return n[True] >= LEAST_RIGHT and n[False] >= LEAST_FALSE and len({a for a, *_ in some}) >= LEAST_ACTIONS


def verdict(some):
    """The primary answer, by the rules in PLAN.md."""
    if not enough(some):
        return 'inconclusive: too few lifts of one class, or too few actions'
    low, high, empty = interval(some, lambda x: gain(x, 'the check'))
    if empty > MOST_EMPTY:
        return 'inconclusive: too many draws without both classes'
    kept = sum(k['the check'] for _, r, k in some if r) / sum(r for _, r, _ in some)
    if low > 0:
        return 'the check helps' if kept >= KEEP else 'the check drops more false lifts than right ones, but it loses too many right ones'
    return 'the check does harm' if high < 0 else 'no gain shown'


def used(files):
    for read, model, votes in zip(files[::3], files[1::3], files[2::3]):
        m = json.load(open(model))
        if isinstance(m, list):                                       # ../who_did_what keeps the scores in its rows
            m = {key(r): r['model'] for r in m}
        yield from ((r, m[key(r)][lift(r)], ok) for r, ok in lifts(json.load(open(read)), judge.settled(*unpack(json.load(open(votes))))))


def limit(*files):
    rows = list(used(files))
    right = sorted(m for _, m, ok in rows if ok)
    print(len(right), 'right and', len(rows) - len(right), 'false lifts')
    for name in ('the check', 'the guess'):
        lost = sum(ok and not CHECKS[name](r, lift(r), None) for r, _, ok in rows)
        at = right[lost]
        print(f"{name} keeps {len(right) - lost} right and {sum(not ok and CHECKS[name](r, lift(r), None) for r, _, ok in rows)} false. "
              f"The model at {at} keeps {sum(m >= at for m in right)} right and {sum(m >= at and not ok for _, m, ok in rows)} false")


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


CODE = ('PLAN.md', 'names.py', 'kinds.py', 'party.pl', 'look.py', 'fresh.py', 'result.py', 'pairs.json', 'anchors.json', 'counts.json', 'selection.json', 'run/read.json',
        'run/model.json', '../noun_rules/rules.pl', '../noun_rules/check.py', '../noun_rules/pairs.py', '../fallback_rules/defaults.pl', '../fallback_rules/from_spacy.py',
        '../fallback_rules/word_types.py', '../who_did_what/codebook.md', '../who_did_what/judge.py', '../who_did_what/read.py', '../who_did_what/relations.py',
        '../other_wordings/wording.py')


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def inputs(cand):
    """Everything that a repeat needs to be the same: code, readings, scores, data, models, versions and texts."""
    import importlib.metadata as versions
    out = {n: sha(f'{HERE}/{n}') for n in CODE}
    out['names.json'] = sha(os.environ['NAMES'])
    out['WordNet index.sense'] = sha(f"{os.environ['WNDB']}/index.sense")
    out |= {f'mnli {n}': sha(f"{os.environ['MNLI_DIR']}/{n}") for n in sorted(os.listdir(os.environ['MNLI_DIR'])) if n.endswith(('.json', '.txt', '.bin', '.safetensors', '.model'))}
    texts = {}
    for p in json.load(open(f'{HERE}/pairs.json')):
        for r in json.load(open(f"{cand}/{p['id']}.json"))['top']:
            if f"{p['id']} {r['id']}" in texts:
                raise SystemExit(f"{p['id']} {r['id']} stands there twice")
            texts[f"{p['id']} {r['id']}"] = hashlib.sha256(r['text'].encode()).hexdigest()[:16]
    return {'files': out, 'versions': {n: versions.version(n) for n in ('spacy', 'en_core_web_md', 'torch', 'transformers')}, 'texts': texts}


def pairs_once(rows):
    """json.load keeps the last of two equal keys. This stops instead."""
    out = dict(rows)
    if len(out) != len(rows):
        raise SystemExit('a key stands there twice')
    return out


def load(name):
    return json.load(open(f'{HERE}/{name}'), object_pairs_hook=pairs_once)


def whole(texts, rows, model, chosen, action):
    """Stops unless there is exactly one reading and one finite pair of scores for each frozen text, and each lift has its frozen direction."""
    keys = [key(r) for r in rows]
    if len(set(keys)) != len(keys) or set(keys) != set(texts) or set(model) != set(texts):
        raise SystemExit('the readings, the scores and the texts are not the same sentences, once each')
    if any(r['relation'] != action[r['pair']] or r['old'] not in ([0, 0], [0, 1], [1, 0], [1, 1]) for r in rows):
        raise SystemExit('a reading has another action, or an old answer that is not 0 or 1')
    if any(set(m) != set(WAYS) or not all(isinstance(x, (int, float)) and math.isfinite(x) for x in m.values()) for m in model.values()):
        raise SystemExit('a score is missing')
    if {key(r): lift(r) for r in rows if lift(r)} != chosen['lifts'] or {key(r) for r in rows if not lift(r)} != set(chosen['others']):
        raise SystemExit('a lift has another direction than when it was drawn')


def actions():
    return {p['id']: p['relation'] for p in load('pairs.json')}


def freeze(cand):
    import fresh
    now = inputs(cand)
    whole(now['texts'], load('run/read.json'), load('run/model.json'), load('selection.json'), actions())
    old = {p['relation'] for f in ('../who_did_what/practice.json', '../who_did_what/test.json', '../noun_rules/pairs.json') for p in load(f)}
    if old & {p['relation'] for p in load('pairs.json')} or fresh.seen() & {k.split(' ')[1] for k in now['texts']}:
        raise SystemExit('an action or a sentence was used before')
    with open(f'{HERE}/frozen.json', 'w') as f:
        json.dump(now, f, indent=0)


def frozen(cand):
    if inputs(cand) != load('frozen.json'):
        raise SystemExit('the code, the data, the models or the sentences are not the frozen ones')


def packets(cand, *rest):
    frozen(cand)
    judge.packets(f'{HERE}/pairs.json', cand, *rest)


def third(cand, *rest):
    frozen(cand)
    judge.third(f'{HERE}/pairs.json', cand, *rest)


def labels(cand, folder):
    frozen(cand)
    judge.labels(f'{HERE}/pairs.json', cand, folder, f'{HERE}/run/votes.json')
    with open(f'{HERE}/run/votes.sha256', 'w') as f:                # committed before the first count
        f.write(sha(f'{HERE}/run/votes.json') + '\n')


def table(rows, model, label, title, unsure=None):
    out = outcomes(rows, model, label, unsure)
    n = collections.Counter(ok for _, ok, _ in out)
    print(f'\n{title}: {n[True]} right and {n[False]} false lifts, {len({a for a, *_ in out})} actions')
    return out


def say(x, how='+.3f'):
    return 'none' if x is None else format(x, how)


def kept_share(name, right):
    """The share of right (or false) lifts that a check keeps, None when there are none."""
    def share(some):
        of = [k[name] for _, ok, k in some if ok == right]
        return sum(of) / len(of) if of else None
    return share


def report(out):
    print(verdict(out))
    for name in out[0][2] if out else ():
        print(name)
        for what, right in (('right', True), ('false', False)):
            share = kept_share(name, right)
            of = [k[name] for _, ok, k in out if ok == right]
            low, high, _ = interval(out, share)
            print(f"   keeps {sum(of):3} of {len(of):3} {what} lifts, {say(share(out), '.0%')} ({say(low, '.0%')} to {say(high, '.0%')})")
        low, high, empty = interval(out, lambda x: gain(x, name))
        print(f'   gain {say(gain(out, name))} ({say(low)} to {say(high)}; {empty:.1%} of the draws have no value)')


def score(cand):
    frozen(cand)
    if open(f'{HERE}/run/votes.sha256').read().strip() != sha(f'{HERE}/run/votes.json'):
        raise SystemExit('the votes changed after they were locked')
    rows, model, votes, chosen, texts = load('run/read.json'), load('run/model.json'), load('run/votes.json'), load('selection.json'), load('frozen.json')['texts']
    whole(texts, rows, model, chosen, actions())
    a, b, c = unpack(votes)
    if {' '.join(k) for k in a} != set(texts):
        raise SystemExit('the votes are not on the frozen sentences')
    label = judge.settled(a, b, c)
    drawn = [r for r in rows if lift(r)]
    for what in ('pool', 'one direction', 'both directions', 'drawn'):
        print(f"{what}: {sum(p[what] for p in chosen['pairs'].values())}", end='; ')
    print(f"other sentences: {len(chosen['others'])}; lifts nobody could settle: {sum(label[r['pair'], r['sentence']][lift(r)] == 'unsure' for r in drawn)}")
    out = table(rows, model, label, 'PRIMARY')
    report(out)
    for x, y in (('the check', 'kind without grammar'), ('the check', 'model alone'), ('model and the check', 'model alone'), ('the guess', 'the check')):
        def less(some):
            p, q = gain(some, x), gain(some, y)
            return None if p is None else p - q
        low, high, _ = interval(out, less)
        print(f'{x} less {y}: {say(less(out))} ({say(low)} to {say(high)})')
    print('\nhow often a lift is right, by what is known of the other party')
    trust = collections.defaultdict(collections.Counter)
    for r, ok in lifts(rows, label):
        fits = {x[2] for x in r[lift(r)]}
        trust[next((f for f in FREE if f in fits), 'wrong, same or unresolved')][ok] += 1
    for name, n in sorted(trust.items()):
        print(f'{name:28}{n[True]} of {n[True] + n[False]}')
    for title, other, unsure in (('unsettled ones counted as right', label, True), ('unsettled ones counted as false', label, False),
                                 ('reader A alone', judge.settled(a, a, {k: a[k] for k in judge.open_pairs(a, a)}), None),
                                 ('reader B alone', judge.settled(b, b, {k: b[k] for k in judge.open_pairs(b, b)}), None)):
        some = table(rows, model, other, title, unsure)
        low, high, _ = interval(some, lambda x: gain(x, 'the check'))
        print(f"the check: gain {say(gain(some, 'the check'))} ({say(low)} to {say(high)}); {verdict(some)}")


if __name__ == '__main__':
    {'limit': limit, 'model': ask, 'freeze': freeze, 'packets': packets, 'third': third, 'labels': labels, 'score': score}[sys.argv[1]](*sys.argv[2:])
