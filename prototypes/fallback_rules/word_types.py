#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""What kind of thing does a common noun name? WordNet files every meaning under person, group, location, time, ...

WNDB=<WordNet 3.0 folder> python word_types.py chair region team
Each kind gets the share of the word's uses that WordNet's counts give it, with one added per meaning.
"""
import collections
import functools
import os
import sys

# WordNet's lexicographer files (lexnames).
FILES = {'14': 'org', '15': 'place', '18': 'person', '28': 'time'}


@functools.lru_cache(1)
def table():
    out = collections.defaultdict(list)
    with open(os.path.join(os.environ['WNDB'], 'index.sense'), encoding='utf-8') as f:
        for line in f:
            key, _, _, count = line.split()
            lemma, rest = key.split('%')
            if rest[0] == '1':
                out[lemma].append((FILES.get(rest.split(':')[1], 'thing'), int(count) + 1))
    return out


def shares(lemma):
    """{kind: share}, empty for a word that WordNet doesn't have."""
    count = collections.Counter()
    for kind, n in table().get(lemma.lower().replace(' ', '_'), []):
        count[kind] += n
    total = sum(count.values())
    return {k: n / total for k, n in count.most_common()}


def kind(lemma, sure=0.5):
    """The kind that has more than `sure` of the uses, or None."""
    s = shares(lemma)
    top = next(iter(s), None)
    return top if top and s[top] > sure else None


if __name__ == '__main__':
    for w in sys.argv[1:]:
        print(w, {k: round(v, 2) for k, v in shares(w).items()})
