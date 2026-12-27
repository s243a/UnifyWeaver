#!/usr/bin/env python3
"""Turn answers into strengths and shares, so that a sentence is judged against its alternatives.

python shares.py LEARN.jsonl APPLY.jsonl
The strength of an answer is how often it was right in LEARN, pulled towards the average when
there are few cases. It is a share of selected, judged sentences and not a calibrated probability.
The shares of one search are a softmax over the log odds of its sentences with the search's words.
A share only compares: a search with no good sentence still has a biggest share, so the strength
is reported beside it.
"""
import collections
import json
import math
import sys


def read(path):
    return [json.loads(line) for line in open(path)]


def strengths(rows, field, pull=4):
    judged = [r for r in rows if r['label'] in ('yes', 'no')]
    if len({r['label'] for r in judged}) < 2:
        raise ValueError('strengths need both right and wrong sentences')
    base = sum(r['label'] == 'yes' for r in judged) / len(judged)
    count = collections.Counter((r[field], r['label']) for r in judged)
    return {a: (count[a, 'yes'] + pull * base) / (count[a, 'yes'] + count[a, 'no'] + pull)
            for a in ('match', 'partial', 'unknown', 'mismatch')}


def shares(rows, score):
    """A softmax inside each search."""
    total = collections.defaultdict(float)
    for r in rows:
        total[r['query']] += math.exp(score(r))
    return [math.exp(score(r)) / total[r['query']] for r in rows]


def right_first(rows, score):
    """How often a right sentence scores above a wrong one of the same search. A tie counts half."""
    won = n = 0
    for a in rows:
        for b in rows:
            if a['query'] == b['query'] and a['label'] == 'yes' and b['label'] == 'no':
                n += 1
                won += (score(a) > score(b)) + (score(a) == score(b)) / 2
    return (won / n if n else math.nan), n


def main():
    learn, use = map(read, sys.argv[1:3])
    odds = {}
    for field in ('one_rule', 'answer'):
        s = strengths(learn, field)
        odds[field] = {a: math.log(p / (1 - p)) for a, p in s.items()}
        print(f'{field:9}', '  '.join(f'{a} {p:.2f}' for a, p in s.items()))
    for name, score in (('cosine', lambda r: r['cosine']),
                        ('one rule', lambda r: odds['one_rule'][r['one_rule']]),
                        ('fallback', lambda r: odds['answer'][r['answer']])):
        won, n = right_first(use, score)
        print(f'{name:9} right one ahead {won:.2f} of {n} pairs in the same search')
    best = collections.defaultdict(set)
    for r in use:
        best[r['query']].add(r['answer'])
    print(f"searches with a match: {sum('match' in b for b in best.values())} of {len(best)}; in the others, say that nothing matched")
    share = shares(use, lambda r: odds['answer'][r['answer']])
    by = collections.defaultdict(list)
    size = collections.Counter(r['query'] for r in use)
    for r, p in zip(use, share):
        by[r['label']].append(p * size[r['query']])
    print('share against an even split:', '  '.join(f'{k} {sum(v) / len(v):.2f} ({len(v)})' for k, v in by.items()))


if __name__ == '__main__':
    main()
