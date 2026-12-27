#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""python sample.py RELEVER_DIR sentences.json [from to]     # 4,000 Wikipedia sentences, one per article"""
import glob
import gzip
import json
import random
import re
import sys
from concurrent.futures import ProcessPoolExecutor


def read(path):
    r, best = random.Random(path.rsplit('/', 1)[1]), {}
    for line in gzip.open(path, 'rt'):
        x = json.loads(line)
        k = r.random()
        if x['title'] not in best or k < best[x['title']][0]:
            best[x['title']] = (k, x['_id'], x['text'])
    return best


def main():
    best = {}
    with ProcessPoolExecutor(4) as pool:
        for part in pool.map(read, sorted(glob.glob(f'{sys.argv[1]}/data/corpus/*.gz'))):
            for t, v in part.items():
                if t not in best or v[0] < best[t][0]:
                    best[t] = v
    r, out = random.Random(0), []
    for title in sorted(best):
        _, i, text = best[title]
        # Whole sentences only: a capital first, a full stop last, on one line.
        s = [x for line in text.split('\n') for x in re.split(r'(?<=[.!?]) (?=[A-Z"])', line.strip().lstrip('. '))
             if re.match(r'^["A-Z].*[a-z0-9)"\]]\.$', x) and 4 <= len(x.split()) <= 80]
        if s:
            out.append({'id': i, 'title': title, 'text': r.choice(s)})
    r.shuffle(out)
    print(len(best), 'articles,', len(out), 'with a whole sentence')
    a, b = map(int, sys.argv[3:5]) if len(sys.argv) > 3 else (0, 4000)
    json.dump(out[a:b], open(sys.argv[2], 'w'), ensure_ascii=False)


if __name__ == '__main__':
    main()
