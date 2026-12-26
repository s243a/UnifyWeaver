#!/usr/bin/env python3
"""Does the question-answering model find the good sentences that the rules miss?

python qa_look.py ANSWERS_LEARN.jsonl QA_LEARN.jsonl ANSWERS_APPLY.jsonl QA_APPLY.jsonl
"""
import math
import sys

import numpy as np

from shares import read, right_first, strengths


def merged(answers, qa):
    score = {(r['query'], r['sentence']): r['score'] for r in read(qa)}
    return [{**r, 'qa': score[r['query'], r['sentence']]} for r in read(answers)]


def ahead(rows, score):
    yes, no = ([score(r) for r in rows if r['label'] == lab] for lab in ('yes', 'no'))
    return sum((a > b) + (a == b) / 2 for a in yes for b in no) / (len(yes) * len(no))


def logistic(x, y, ridge=1.0, steps=50):
    """Newton's method, with a small pull towards zero on everything but the intercept."""
    x = np.c_[np.ones(len(x)), x]
    pull, w = np.diag([0] + [ridge] * (x.shape[1] - 1)), np.zeros(x.shape[1])
    for _ in range(steps):
        p = 1 / (1 + np.exp(-x @ w))
        w -= np.linalg.solve(x.T @ (x * (p * (1 - p))[:, None]) + pull, x.T @ (p - y) + pull @ w)
    return w


def main():
    learn, use = merged(*sys.argv[1:3]), merged(*sys.argv[3:5])
    odds = {a: math.log(p / (1 - p)) for a, p in strengths(learn, 'answer').items()}
    both = lambda r: [odds[r['answer']], r['qa'] / 10, float(r['pointed'] == 'checked')]
    judged = [r for r in learn if r['label'] in ('yes', 'no')]
    w = logistic(np.array([both(r) for r in judged]), np.array([r['label'] == 'yes' for r in judged], float))
    ways = {'cosine': lambda r: r['cosine'], 'rules': lambda r: odds[r['answer']], 'model': lambda r: r['qa'],
            'rules + model + check': lambda r: float(w[0] + w[1:] @ both(r))}
    print('weights', dict(zip(('intercept', 'rules', 'model / 10', 'checked'), w.round(2).tolist())))
    for name, rows in (('learned here', learn), ('applied here', use)):
        left = [r for r in rows if r['answer'] == 'unknown']
        for what, part in (('all', rows), ('no rule answered', left)):
            print(f"\n{name}, {what}: {sum(r['label'] == 'yes' for r in part)} right, {sum(r['label'] == 'no' for r in part)} wrong")
            for way, score in ways.items():
                won, n = right_first(part, score)
                print(f'  {way:22} right one ahead {ahead(part, score):.2f} of all pairs, {won:.2f} of {n} in the same search')
        top = sorted((r for r in left if r['label'] in ('yes', 'no')), key=lambda r: -r['qa'])
        for what, part in (('top quarter by the model', top[:len(top) // 4]),
                           ('... and checked', [r for r in top[:len(top) // 4] if r['pointed'] == 'checked']),
                           ('checked, any score', [r for r in top if r['pointed'] == 'checked'])):
            y = sum(r['label'] == 'yes' for r in part)
            print(f'  no rule answered, {what}: {y} right, {len(part) - y} wrong')


if __name__ == '__main__':
    main()
