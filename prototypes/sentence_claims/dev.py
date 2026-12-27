# SPDX-License-Identifier: MIT OR Apache-2.0
"""Practice scores while the rules are being written. Prints every miss.

    python3 dev.py            # practice.tsv
    python3 dev.py pairs      # the 127 role and voice pairs, whose answers were known
"""
import collections
import sys

import read
import spacy


def practice():
    for line in open(f'{read.HERE}/practice.tsv'):
        a, b, forward, backward = line.rstrip('\n').split('\t')
        yield '', a, b, forward
        yield '', b, a, backward


def pairs():
    sys.path.insert(0, f'{read.HERE}/../role_voice_scoring')  # both folders have a score.py
    import score
    for p, _, a, b, gold in score.directions(score.load()[0]):
        yield p['group'] + (' given' if p['given'] else ''), a, b, gold


def main(which='practice'):
    nlp = spacy.load('en_core_web_sm')
    rows = list(pairs() if which == 'pairs' else practice())
    said = read.ask(nlp, [(a, b) for _, a, b, _ in rows])
    flat = read.ask(nlp, [(a, b) for _, a, b, _ in rows], 'main_flat')
    seen = {}
    right = collections.Counter()
    for (group, a, b, gold), claims, plain in zip(rows, said, flat, strict=True):
        x, y = (seen.setdefault(s, read.arms.read(nlp(s))) for s in (a, b))
        roles = read.arms.with_roles(x, y, x[2], y[2])
        right['words'] += read.arms.by_words(x, y) == gold
        right['roles'] += roles == gold
        right['events'] += plain == gold
        right['claims'] += claims == gold
        right['wrong yes or no'] += claims in ('yes', 'no') and claims != gold
        if claims != gold:
            print(f'{gold:>8} said {claims:<8}{group:<20}{a}  ->  {b}')
    print(len(rows), dict(right))


if __name__ == '__main__':
    main(*sys.argv[1:])
