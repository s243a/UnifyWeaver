#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Check the sentence sets of EVIDENCE.md: python evidence.py sentences.json [...]

Prints each file's name in evidence.json, found by a hash of its article ids, and refuses unknown files, repeated ids,
and an article that is in two of the sets given (the practice set is part of the first set, and is allowed there).
"""
import hashlib
import itertools
import json
import os
import sys


def ids_hash(ids):
    return hashlib.sha256('\n'.join(sorted(ids)).encode()).hexdigest()


def main():
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'evidence.json')) as f:
        known = {v['ids_sha256']: k for k, v in json.load(f)['sentence_sets'].items()}
    seen = {}
    for path in sys.argv[1:]:
        with open(path) as f:
            ids = [r['id'] for r in json.load(f)]
        name = known.get(ids_hash(ids))
        if not name or len(set(ids)) != len(ids):
            raise SystemExit(f'{path}: not one of the sets, or an article twice')
        seen[name] = set(ids)
        print(f'{path}: {name}, {len(ids)} articles')
    for a, b in itertools.combinations(seen, 2):
        if seen[a] & seen[b] and not {a, b} & {'practice', 'use lessons'}:
            raise SystemExit(f'{a} and {b} share {len(seen[a] & seen[b])} articles')


if __name__ == '__main__':
    main()
