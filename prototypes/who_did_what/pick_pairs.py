#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""Pick the pairs of searches: an action and a name X that stands on both sides of it. Nothing but names and counts is read.

    python3 pick_pairs.py count RELEVER_DIR counts.json
    python3 pick_pairs.py pick counts.json TEST.json PRACTICE.json

count: for each action and name, in how many articles the name stands shortly before the action word and in how many
after it, in one sentence. Word order is not direction ("bombed by France"). pick keeps names with at least LEAST of
each and at most BIGGEST sentences, and draws with a fixed seed. PRACTICE and TEST share no action and no name.
"""
import collections
import gzip
import json
import os
import random
import re
import sys
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import relations  # noqa: E402

SEED, LEAST, BIGGEST, NEAR, LONGEST = 20261228, 5, 35000, 50, 300
WANTED = {'test': 60, 'practice': 20}
ALL = {**relations.PRACTICE, **relations.TEST}
NAME = re.compile(r"[A-Z][\w'&-]*\w(?:\.? [A-Z][\w'&-]*\w)*")


def count_part(path):
    looks = {k: re.compile(r'\b(?:' + v[0] + ')', re.I) for k, v in ALL.items()}
    some = re.compile(r'\b(?:' + '|'.join(f'(?:{v[0]})' for v in ALL.values()) + ')', re.I)
    known = set().union(*relations.NAMES.values())
    seen, count, named = set(), collections.defaultdict(lambda: [0, 0]), collections.Counter()
    for line in gzip.open(path, 'rt'):
        r = json.loads(line)
        for s in re.split(r'(?<=[.!?]) (?=[A-Z])', ' '.join(r['text'].split())):
            names = [(m.start(), m.end(), m[0]) for m in NAME.finditer(s) if m[0] in known]
            named.update({n for *_, n in names})
            if not names or len(s) > LONGEST or not some.search(s):
                continue
            for k, look in looks.items():
                m = look.search(s)
                for a, b, n in names if m else ():
                    side = int(b > m.start())
                    key = (k, n, r['title'], side)
                    if n in relations.NAMES[ALL[k][1]] and key not in seen and (abs(b - m.start()) <= NEAR or abs(a - m.end()) <= NEAR):
                        seen.add(key)
                        count[k, n][side] += 1
    return dict(count), named


def count(root, target):
    total, named = collections.defaultdict(lambda: [0, 0]), collections.Counter()
    with ProcessPoolExecutor(4) as pool:
        for c, n in pool.map(count_part, [f'{root}/data/corpus/corpus.part-0{i}.jsonl.gz' for i in range(8)]):
            named.update(n)
            for k, (a, b) in c.items():
                total[k][0] += a
                total[k][1] += b
    rows = [[k, n, a, b, named[n]] for (k, n), (a, b) in sorted(total.items()) if min(a, b) >= LEAST]
    open(target, 'w').write('[\n' + ',\n'.join(json.dumps(r, ensure_ascii=False) for r in rows) + '\n]\n')


def draw(rows, actions, wanted, taken, each=2):
    """One pair of every action, then a second. A name is used at most twice, and never one of taken."""
    rng, used, out = random.Random(f'{SEED} {min(actions)}'), collections.Counter(), []
    groups = {k: sorted(n for a, n, b, c, m in rows if a == k and m <= BIGGEST and n not in taken
                        and n in relations.NAMES[actions[k][1]]) for k in sorted(actions)}
    order = sorted(groups)
    rng.shuffle(order)
    for k in order:
        rng.shuffle(groups[k])
    for _ in range(each):
        for k in order:
            n = next((n for n in groups[k] if used[n] < 2 and (k, n) not in out), None)
            if n and len(out) < wanted:
                used[n] += 1
                out.append((k, n))
    return sorted(out)


def pick(counts, test, practice):
    rows, taken = json.load(open(counts)), set()
    for path, actions, name in ((test, relations.TEST, 'test'), (practice, relations.PRACTICE, 'practice')):
        pairs = draw(rows, actions, WANTED[name], taken)
        taken |= {n for _, n in pairs}
        out = [{'id': f'{name[0]}{i:02}', 'relation': k, 'x': n} for i, (k, n) in enumerate(pairs)]
        open(path, 'w').write('[\n' + ',\n'.join(json.dumps(r, ensure_ascii=False) for r in out) + '\n]\n')
        print(name, len(out), 'pairs,', len({k for k, _ in pairs}), 'actions,', len({n for _, n in pairs}), 'names')


if __name__ == '__main__':
    {'count': count, 'pick': pick}[sys.argv[1]](*sys.argv[2:])
