#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Part B: written sentences where a purpose could belong to either of two.

    python3 pairs.py          # makes pairs.json from sets.txt, and stops if a check fails

Each line of sets.txt gives four sentences. Who goes and whom they go to change
places, and so do the two purposes:

    the cat went to the dog that ran to the store to bury a bone
    the dog went to the cat that ran to the store to bury a bone     ... and both with "to chase a mouse"

SWI-Prolog must find exactly two readings of each, one for each of the two."""
import collections
import hashlib
import itertools
import json
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
MOTION = ['went', 'walked', 'ran', 'drove', 'came', 'returned', 'traveled', 'hurried', 'rushed']
ON_LEGS = ['went', 'walked', 'ran', 'came', 'returned', 'hurried', 'rushed']
PRACTICE = 6                                    # one in so many sets, by hash


def sets():
    kind, out = None, []
    with open(f'{HERE}/sets.txt', encoding='utf-8') as f:
        lines = f.read().splitlines()
    for line in lines:
        if line.startswith('#'):
            kind = line[2:].split(':')[0]
        else:
            one, other, place, mine, yours = (x.strip() for x in line.split('|'))
            out.append({'kind': kind, 'one': one, 'other': other, 'place': place, 'goals': [mine, yours]})
    return out


def parts(s):
    """What no two sets may share."""
    words = [w for g in s['goals'] for w in (g.split()[0], g.split()[-1])]
    return [s['one'], s['other'], s['place'], *words, ' '.join(s['motion'])]


def families(made):
    """Sets that share anything belong together: {set: family}"""
    parent = list(range(len(made)))

    def root(n):
        while parent[n] != n:
            n = parent[n]
        return n
    seen = {}
    for n, s in enumerate(made):
        for p in parts(s):
            parent[root(n)] = root(seen.setdefault(p, n))
    return [root(n) for n in range(len(made))]


def rows(sentence, motion):
    """The words as readings.pl takes them."""
    words, out = sentence.split(), []
    goal = len(words) - 3
    for n, w in enumerate(words):
        if w in ('the', 'a', 'some', 'to', 'that'):
            out.append({'text': w, 'is': 'D', 'function': w})
        elif n == goal:
            out.append({'text': w, 'is': 'B', 'lemma': w})
        elif w in motion and n in (2, 7):
            out.append({'text': w, 'is': 'V', 'lemma': w})
        else:
            out.append({'text': w, 'is': 'N', 'lemma': w, 'plural': n == len(words) - 1 and w.endswith('s') and not w.endswith('ss')})
    return out


def read(batch):
    """What readings.pl says of each list of words."""
    with tempfile.TemporaryDirectory() as d:
        with open(f'{d}/words.jsonl', 'w') as f:
            f.writelines(json.dumps({'words': w}) + '\n' for w in batch)
        subprocess.run(['swipl', f'{HERE}/readings.pl', f'{d}/words.jsonl', f'{d}/out.jsonl'], check=True)
        with open(f'{d}/out.jsonl') as f:
            return [json.loads(x) for x in f]


def doer(reading):
    """'first' if the one who goes in the main clause has the purpose, 'second' if the other has."""
    return 'first' if any(u['rule'] == 'motion_purpose' for u in reading) else 'second'


def make():
    made, used = sets(), set()
    for s in sorted(made, key=lambda s: s['kind'] != 'odd'):          # those have fewer verbs to choose from
        verbs = ON_LEGS if s['kind'] == 'odd' else MOTION
        ranked = sorted(itertools.permutations(verbs, 2), key=lambda p: hashlib.sha256(f'{s["one"]} {p}'.encode()).hexdigest())
        s['motion'] = next(p for p in ranked if p not in used)
        used.add(s['motion'])
    family = families(made)
    order = sorted(set(family), key=lambda f: hashlib.sha256(f'practice {made[f]["one"]}'.encode()).hexdigest())
    practice = set(order[:len(order) // PRACTICE])
    items = []
    for n, s in enumerate(made):
        for swapped in (0, 1):
            first, second = (s['other'], s['one']) if swapped else (s['one'], s['other'])
            for g, goal in enumerate(s['goals']):
                text = f'the {first} {s["motion"][0]} to the {second} that {s["motion"][1]} to the {s["place"]} to {goal}'
                items.append({'set': n, 'family': family[n], 'kind': s['kind'], 'part': 'practice' if family[n] in practice else 'test',
                              'first': first, 'second': second, 'goal': goal, 'fits': 'first' if (g == 0) != bool(swapped) else 'second',
                              'motion': s['motion'], 'place': s['place'], 'sentence': text})
    for item, r in zip(items, read([rows(i['sentence'], i['motion']) for i in items])):
        if (r['status'], r['trees']) != ('complete', 2) or [doer(x) for x in r['readings']] != ['second', 'first']:
            raise SystemExit(f'{item["sentence"]}: {r["status"]}, {r["trees"]}')
        item['readings'] = r['readings']
    return items


if __name__ == '__main__':
    made = make()
    with open(f'{HERE}/pairs.json', 'w') as f:
        f.write('[\n' + ',\n'.join(json.dumps(i) for i in made) + '\n]\n')
    print(len(made), 'sentences,', len({i['set'] for i in made}), 'sets,', len({i['family'] for i in made}), 'families;',
          collections.Counter(i['part'] for i in made), collections.Counter(i['kind'] for i in made))
    sizes = collections.Counter(i['family'] for i in made)
    print('families with more than one set:', [[i['first'] for i in made if i['family'] == f][::4] for f, c in sizes.items() if c > 4])
