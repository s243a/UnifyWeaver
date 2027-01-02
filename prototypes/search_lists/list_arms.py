#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""Do Prolog's signs put a search list in a better order than the language model alone?

    python3 list_arms.py somewhere CAND_DIR ...    # run/practice_somewhere.json, from the used sentences. Their text stays outside the repository
    python3 list_arms.py new CAND_DIR              # run/somewhere.json, the same for the new lists
    python3 list_arms.py try SEED                  # on the used lists: trained on some actions, tried on the others
    python3 list_arms.py train                     # run/trained.json

One item is a sentence in one of the two searches of its pair. Every arm sums a few signs:

    model    the language model's score of the search's statement and of the reverse, and the cosine
    checks   and the two checks of ../kind_check: whether Prolog reads this direction, the reverse or both, what is known of the party that it reads,
             and whether any phrase but X in the sentence is of the right kind, whatever its place
    whole    and, where the searched word itself isn't read, how closely another action that Prolog reads there means the searched one (../more_frames)
"""
import collections
import functools
import json
import os
import random
import statistics
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import seek  # noqa: E402  (first of all: it notes the older actions before anything replaces them)

more = seek.load('used_of_lists', 'more_frames/used')
judge = seek.load('judge_of_lists', 'who_did_what/judge')
sys.path.insert(0, f'{HERE}/../rule_gates')
import gate  # noqa: E402
import torch  # noqa: E402

read, WAYS, LAST = seek.read, gate.WAYS, f'{HERE}/../more_frames'
OTHER, ARMS, LEVELS = dict(zip(WAYS, WAYS[::-1])), ('model', 'checks', 'whole'), tuple(n for n in gate.LEVELS if n != 'open')          # "open" is the ordinary case
KEEP, PULL = .8, .05                                                      # the share of the right ones that the cutoff keeps in practice


def names():
    return ['score', 'score of the reverse', 'cosine', 'read this way', 'read in reverse', 'read both ways', 'right kind anywhere', *(f'party is {n}' for n in LEVELS), 'close', 'close in reverse']


def closeness(row, way):
    return max(0., row['more'][way][0]) if way in row['more'] and not row[way] else 0.


def signs(row, way, arm):
    back = OTHER[way]
    out = [row['model'][way], row['model'][back], row['cosine']]
    if arm != 'model':
        level = min((gate.level(x) for x in row[way]), key=gate.LEVELS.index) if row[way] else None
        out += [float(bool(row[way])), float(bool(row[back])), float(bool(row[way]) and bool(row[back])), float(row['somewhere']), *(float(level == n) for n in LEVELS)]
    if arm == 'whole':
        out += [closeness(row, way), closeness(row, back)]
    return out


@functools.lru_cache(1)
def practice():
    """The used lists: those that ../more_frames trained on, and the ones of its own test. The labels are used up."""
    votes, model, texts, bare, own = (read(f'{LAST}/{n}.json') for n in ('run/votes', 'run/model', 'frozen', 'run/bare', 'run/own'))
    said = judge.settled(*({tuple(k.split(' ')): a for k, a in votes[n].items()} for n in 'ABC'))
    frames, rows = {f'{p} {s}': x for p, s, x in read(f'{LAST}/run/frames.json')}, read(f'{LAST}/run/practice.json')
    for r in read(f'{LAST}/run/readings.json'):
        k = f"{r['pair']} {r['sentence']}"
        rows.append({**{n: r[n] for n in ('pair', 'relation', 'sentence', *WAYS)}, 'cosine': texts['texts'][k][0], 'model': model[k], 'label': said[r['pair'], r['sentence']],
                     **more.closer.closest(frames[k], bare.get(r['relation'], {}), own.get(r['relation'], {}))})
    there = set(read(f'{HERE}/run/practice_somewhere.json'))
    known, keys = set(k[2:] for k in there), [f"{r['pair']} {r['sentence']}" for r in rows]
    if known != set(keys) or len(there) != len(keys):
        raise SystemExit('run/practice_somewhere.json is not about the used sentences')
    return [{**r, 'somewhere': f'1 {k}' in there} for r, k in zip(rows, keys, strict=True)]


def seen_somewhere(pairs, want, folders):
    """Is any phrase but X of the right kind? '1 pair sentence' is a yes. The test is that of ../other_party/look.py, which wrote it down
    only for sentences that hold the searched word. Here it is asked of every sentence, in practice and in the test."""
    import re

    import kinds
    import spacy
    texts = {(p, r['id']): r['text'] for d in folders for p in pairs if os.path.exists(f'{d}/{p}.json') for r in read(f'{d}/{p}.json')['top'] if (p, r['id']) in want}
    if set(texts) != want:
        raise SystemExit(f'{len(want - set(texts))} sentences are not in these folders')
    done, out = seek.actions(), []
    for (p, s), doc in zip(texts, spacy.load('en_core_web_md').pipe(texts.values()), strict=True):
        kind, x = done[pairs[p]['relation']][1], pairs[p]['anchor']
        mine = {t.i for m in re.finditer(rf'\b(?:{x})', doc.text, re.I) for t in doc.char_span(m.start(), m.end(), alignment_mode='expand')}
        yes = any(kinds.fits(t, kind, x)[1] == 'right' for t in doc if t.pos_ in ('NOUN', 'PROPN', 'ADJ', 'NUM', 'SYM') and t.i not in mine and (t.pos_ != 'PROPN' or t.dep_ != 'compound'))
        out.append(f'{int(yes)} {p} {s}')
    return sorted(out, key=lambda k: k.split(' ')[1:])


def used_somewhere(*folders):
    pairs = {p['id']: p for f in ('who_did_what/practice', 'who_did_what/test', 'noun_rules/pairs', 'rule_gates/pairs', 'related_words/pairs', 'fuller_frames/pairs', 'more_frames/pairs')
             for p in read(f'{HERE}/../{f}.json')}
    return seen_somewhere(pairs, {(r['pair'], r['sentence']) for f in ('practice', 'readings') for r in read(f'{LAST}/run/{f}.json')}, folders)


def new_somewhere(cand):
    pairs = {p['id']: p for p in read(f'{HERE}/pairs.json')}
    return seen_somewhere(pairs, {(p, r['id']) for p in pairs for r in seek.twenty(cand, p)}, [cand])


def somewhere(target, out):
    seek.lines(f'{HERE}/run/{target}.json', out)
    print(len(out), 'sentences,', sum(k[0] == '1' for k in out), 'with the right kind somewhere')


def lists(rows, arm):
    """{search: (its signs, what is right, its rows)}, for every search with a right sentence."""
    return {(p, w): (torch.tensor([signs(r, w, arm) for r in v]), torch.tensor([r['label'][w] == 'yes' for r in v]), v) for (p, w), v in gate.searches(rows).items()}


def weigh(some):
    """The weights by a softmax over each search. They start at the model's score alone and are pulled back to it."""
    x, y = torch.cat([a for a, *_ in some]), torch.cat([b for _, b, *_ in some])
    group = torch.cat([torch.full((len(b),), i) for i, (_, b, *_) in enumerate(some)])
    begin = torch.zeros(x.shape[1])
    begin[0] = 1.
    weights = begin.clone().requires_grad_()

    def total(z, use):
        z = z.masked_fill(~use, -1e9)
        top = torch.full((len(some),), -1e9).scatter_reduce(0, group, z.detach(), 'amax')
        return (top + torch.zeros(len(some)).index_add(0, group, torch.exp(z - top[group])).log()).sum()
    gate.minimize(lambda: PULL * ((weights - begin)[1:] ** 2).sum() + total(x @ weights, torch.ones_like(y)) - total(x @ weights, y), [weights])
    return [round(float(v), 4) for v in weights.detach()]


def precision(weights, x, y, rows):
    """The average precision of one search. A tie goes to the closer sentence, then by its id."""
    z = (x.double() @ torch.tensor(weights, dtype=torch.double)).tolist()
    order = sorted(range(len(z)), key=lambda i: (-z[i], -rows[i]['cosine'], rows[i]['sentence']))
    return gate.average_precision([bool(y[i]) for i in order])


def statements(rows):
    return [(r, w) for r in rows for w in WAYS if r['label'][w] != 'unsure']


def means(rows):
    """The mean of every sign and how often it isn't zero, to see that the used and the new sentences were asked the same things. No label is used."""
    x = np.array([signs(r, w, 'whole') for r in rows for w in WAYS])
    return {n: [round(float(v), 3) for v in (c.mean(), (c != 0).mean())] for n, c in zip(names(), x.T, strict=True)}


def table(some, arm):
    return np.array([[1., *signs(r, w, arm)] for r, w in some]), np.array([r['label'][w] == 'yes' for r, w in some])


def fit(x, y):
    """The chance that a statement is right, over all searches together, also those with nothing right."""
    from scipy.optimize import minimize

    def loss(b):
        z = x @ b
        return np.logaddexp(0, -z * (2. * y - 1)).sum() + PULL * (b[1:] ** 2).sum(), x.T @ (1 / (1 + np.exp(-z)) - y) + 2 * PULL * np.r_[0, b[1:]]
    return minimize(loss, np.zeros(x.shape[1]), jac=True, method='L-BFGS-B', options={'maxiter': 2000}).x


def lost(z, y):
    return np.logaddexp(0, -z * (2. * y - 1))


def cutoff(z, y):
    return float(np.quantile(z[y], 1 - KEEP))


def folds(rows, seed, parts=8):
    actions = sorted({r['relation'] for r in rows})
    random.Random(seed).shuffle(actions)
    return {a: i % parts for i, a in enumerate(actions)}


def attempted(rows, seed):
    """Every search and every statement by numbers that never saw its action."""
    fold, order, foresee, some = folds(rows, seed), collections.defaultdict(dict), {}, statements(rows)
    where = np.array([fold[r['relation']] for r, _ in some])
    for arm in ARMS:
        every, (x, y), z = lists(rows, arm), table(some, arm), np.zeros(len(some))
        for i in range(max(where) + 1):
            weights = weigh([v for v in every.values() if fold[v[2][0]['relation']] != i])
            order[arm] |= {k: precision(weights, *v) for k, v in every.items() if fold[v[2][0]['relation']] == i}
            z[where == i] = x[where == i] @ fit(x[where != i], y[where != i])
        foresee[arm] = z
    return order, foresee, some, y


def gain(better, worse, action):
    gains = {k: better[k] - worse[k] for k in better}
    return statistics.mean(gains.values()), *gate.interval(gains, action)


def by_action(gains, some, draws=10000):
    names, place = np.unique([r['relation'] for r, _ in some], return_inverse=True)
    total, size = np.bincount(place, gains), np.bincount(place)
    drawn = np.random.default_rng(20270201).integers(0, len(names), (draws, len(names)))
    return gains.mean(), *np.percentile(total[drawn].sum(1) / size[drawn].sum(1), [2.5, 97.5])


def attempt(seed):
    rows = practice()
    order, foresee, some, y = attempted(rows, int(seed))
    action = {r['pair']: r['relation'] for r in rows}
    print(len(rows), 'sentences,', len(action), 'pairs,', len(set(action.values())), 'actions;', len(order['model']), 'searches with a right sentence')
    for a in ARMS:
        shown = foresee[a] >= cutoff(foresee[a], y)
        print(f'{a:7} average precision {statistics.mean(order[a].values()):.3f}; log loss {lost(foresee[a], y).mean():.4f}; with {KEEP:.0%} of the right ones shown, {(shown & ~y).sum()} wrong ones shown')
    for b, a in (('whole', 'model'), ('checks', 'model'), ('whole', 'checks')):
        print(f'  {b} over {a}: average precision {{:+.4f}} ({{:+.4f}} to {{:+.4f}})'.format(*gain(order[b], order[a], action)),
              '; log loss lower by {:+.4f} ({:+.4f} to {:+.4f})'.format(*by_action(lost(foresee[a], y) - lost(foresee[b], y), some)))


def trained():
    rows = practice()
    _, foresee, some, y = attempted(rows, 0)
    return {a: {'order': weigh(list(lists(rows, a).values())), 'foresee': [round(float(v), 6) for v in fit(*table(some, a))], 'cutoff': round(cutoff(foresee[a], y), 6)} for a in ARMS}


def train():
    if os.path.exists(f'{HERE}/frozen.json'):
        raise SystemExit('the test is frozen')
    with open(f'{HERE}/run/trained.json', 'w') as f:
        json.dump(trained(), f, indent=1)


if __name__ == '__main__':
    what, *rest = sys.argv[1:]
    torch.set_num_threads(1)
    {'somewhere': lambda *a: somewhere('practice_somewhere', used_somewhere(*a)), 'new': lambda cand: somewhere('somewhere', new_somewhere(cand)), 'try': attempt, 'train': train}[what](*rest)
