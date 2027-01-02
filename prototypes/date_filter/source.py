#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""Where the sentences come from, and which ones are left out.

    python source.py pin RELEVER_DIR from to       run/source.json: the corpus files by hash, and the slice of articles
    python source.py draw RELEVER_DIR out.json     that slice, by ../missing_rules/sample.py, after checking the files
    python source.py earlier CAND_DIR [write]      run/earlier_texts.json, from the candidates that ../search_lists froze
"""
import glob
import hashlib
import json
import os
import subprocess
import sys

import statements

HERE = os.path.dirname(os.path.abspath(__file__))
SOURCE, EARLIER = f'{HERE}/run/source.json', f'{HERE}/run/earlier_texts.json'


def sha(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def read(path):
    with open(path) as f:
        return json.load(f)


def corpus(folder):
    return {os.path.basename(p): sha(p) for p in sorted(glob.glob(f'{folder}/data/corpus/*.gz'))}


def pin(folder, a, b):
    with open(SOURCE, 'w') as f:
        json.dump({'corpus': corpus(folder), 'articles': [int(a), int(b)]}, f, indent=0, sort_keys=True)


def draw(folder, target):
    said = read(SOURCE)
    if not said['corpus'] or corpus(folder) != said['corpus']:
        raise SystemExit('not the pinned corpus')
    if os.path.exists(target):
        raise SystemExit(f'{target} is there already')
    subprocess.run([sys.executable, f'{HERE}/../missing_rules/sample.py', folder, target, *map(str, said['articles'])], check=True)
    rows, (a, b) = read(target), said['articles']
    if len(rows) != b - a or any(len({r[k] for r in rows}) != len(rows) for k in ('id', 'title')):
        raise SystemExit('not one sentence for each article of the slice')


def candidates(folder):
    """The normalized digests of all texts in the candidate files that ../search_lists/frozen.json pinned."""
    pinned = {k: v for k, v in read(f'{HERE}/../search_lists/frozen.json')['raw'].items() if k.startswith('cand/')}
    names = {f'cand/{f}' for f in os.listdir(folder)}
    if names != set(pinned) or any(sha(f'{folder}/{k[5:]}') != v for k, v in pinned.items()):
        raise SystemExit('not the pinned candidates')
    return sorted({statements.digest(t) for k in sorted(pinned) for t in texts(read(f'{folder}/{k[5:]}'))})


def texts(value):
    """Every 'text' in a file, however deep."""
    if isinstance(value, dict):
        for k, v in value.items():
            if k == 'text' and isinstance(v, str):
                yield v
            else:
                yield from texts(v)
    elif isinstance(value, list):
        for v in value:
            yield from texts(v)


def earlier(folder, write=''):
    found = candidates(folder)
    if write:
        with open(EARLIER, 'w') as f:
            json.dump(found, f, indent=0)
    elif found != sorted(read(EARLIER)):
        raise SystemExit('run/earlier_texts.json is not what the candidates give')
    print(len(found), 'texts, from the pinned candidates')


if __name__ == '__main__':
    {'pin': pin, 'draw': draw, 'earlier': earlier}[sys.argv[1]](*sys.argv[2:])
