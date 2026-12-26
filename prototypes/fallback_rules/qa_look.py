#!/usr/bin/env python3
"""Does the question-answering model find the good sentences that the rules miss?

python qa_look.py ANSWERS_LEARN.jsonl QA_LEARN.jsonl ANSWERS_APPLY.jsonl QA_APPLY.jsonl
"""
import math
import random
import sys

import numpy as np

from shares import read, right_first, strengths


def merged(answers, qa):
    score = {(r['query'], r['sentence']): r['score'] for r in read(qa)}
    return [{**r, 'qa': score[r['query'], r['sentence']]} for r in read(answers)]


def logistic(x, y, ridge=1.0, steps=50):
    """Newton's method, with a small pull towards zero on everything but the intercept."""
    x = np.c_[np.ones(len(x)), x]
    pull, w = np.diag([0] + [ridge] * (x.shape[1] - 1)), np.zeros(x.shape[1])
    for _ in range(steps):
        p = 1 / (1 + np.exp(-x @ w))
        w -= np.linalg.solve(x.T @ (x * (p * (1 - p))[:, None]) + pull, x.T @ (p - y) + pull @ w)
    return w


def fit(rows, check):
    """Strengths and weights from these rows. Returns a score. check adds whether Prolog kept the model's answer."""
    odds = {a: math.log(p / (1 - p)) for a, p in strengths(rows, 'answer').items()}
    row = lambda r: [odds[r['answer']], r['qa'] / 10] + [float(r['pointed'] == 'checked')] * check
    judged = [r for r in rows if r['label'] in ('yes', 'no')]
    w = logistic(np.array([row(r) for r in judged]), np.array([r['label'] == 'yes' for r in judged], float))
    return lambda r: float(w[0] + w[1:] @ row(r)), odds


def left_out(rows, check):
    """Every search is scored by strengths and weights fitted without it."""
    fitted = {q: fit([r for r in rows if r['query'] != q], check) for q in {r['query'] for r in rows}}
    return lambda r: fitted[r['query']][0](r), lambda r: fitted[r['query']][1][r['answer']]


def per_search(rows, ways):
    out = {}
    for q in sorted({r['query'] for r in rows}):
        part = [r for r in rows if r['query'] == q]
        got = {way: right_first(part, score) for way, score in ways.items()}
        if got['model'][1]:
            out[q] = {way: won for way, (won, _) in got.items()} | {'n': got['model'][1]}
    return out


def resampled(searches, a, b, by_pairs, draws=4000):
    """The gain of a over b, and its middle 95% when whole searches are drawn again."""
    rows = list(searches.values())
    weigh = lambda x: x['n'] if by_pairs else 1
    gain = lambda s: sum((x[a] - x[b]) * weigh(x) for x in s) / sum(map(weigh, s))
    rng = random.Random(1)
    d = sorted(gain(rng.choices(rows, k=len(rows))) for _ in range(draws))
    return gain(rows), d[int(draws * .025)], d[int(draws * .975)]


def main():
    learn, use = merged(*sys.argv[1:3]), merged(*sys.argv[3:5])
    mix, odds = fit(learn, False)
    checked, _ = fit(learn, True)
    mix_out, rules_out = left_out(learn, False)
    checked_out, _ = left_out(learn, True)
    simple = {'cosine': lambda r: r['cosine'], 'model': lambda r: r['qa']}
    for name, rows, ways in (
            ('the 40 searches, each scored without itself', learn,
             {**simple, 'rules': rules_out, 'rules + model': mix_out, 'rules + model + check': checked_out}),
            ('the 12 practice searches, fitted on the 40', use,
             {**simple, 'rules': lambda r: odds[r['answer']], 'rules + model': mix, 'rules + model + check': checked})):
        left = [r for r in rows if r['answer'] == 'unknown']
        for what, part in (('all', rows), ('no rule answered', left)):
            got = per_search(part, ways)
            pairs = sum(x['n'] for x in got.values())
            print(f'\n{name}, {what}: {len(got)} searches with both, {pairs} pairs')
            print(f"  {'right one ahead':24}{'by pairs':>9}{'by search':>11}")
            for way in ways:
                print(f"  {way:24}{sum(x[way] * x['n'] for x in got.values()) / pairs:9.2f}"
                      f'{sum(x[way] for x in got.values()) / len(got):11.2f}')
            for a, b in (('model', 'cosine'), ('model', 'rules'), ('rules + model', 'model'), ('rules + model', 'cosine')):
                print(f'  {a} over {b}: ' + ', '.join(
                    '{} {:+.2f} ({:+.2f} to {:+.2f})'.format(k, *resampled(got, a, b, v))
                    for k, v in (('by pairs', True), ('by search', False))))
        for what, part in (('all', left), ('checked by Prolog', [r for r in left if r['pointed'] == 'checked'])):
            c = [r['label'] for r in part]
            print(f"  no rule answered, {what}: {c.count('yes')} right, {c.count('no')} wrong")


if __name__ == '__main__':
    main()
