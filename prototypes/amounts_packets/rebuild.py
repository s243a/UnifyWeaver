#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""python3 rebuild.py RELEVER_DIR WORK     makes the frozen packets of ../amounts again, from the public corpus

No sentence is in this repository. statements.json only says which letters of each sentence name the thing, and what the statement says
about it. Everything is checked by hash against what was frozen. Only Python's own library is needed."""
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import types

HERE = os.path.dirname(os.path.abspath(__file__))
TEST = f'{HERE}/../amounts'
sys.modules['read'] = types.SimpleNamespace(HERE=TEST)          # packets.py takes only the folder from it, and the real one needs more than Python
sys.path.insert(0, TEST)
import packets  # noqa: E402


def read(path):
    with open(path) as f:
        return json.load(f)


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while part := f.read(1 << 20):
            h.update(part)
    return h.hexdigest()


def main():
    relever, work = sys.argv[1:]
    was, source = read(f'{TEST}/frozen.json'), read(f'{TEST}/run/source.json')
    folder = f'{relever}/data/corpus'
    if {f: sha(f'{folder}/{f}') for f in os.listdir(folder) if f.endswith('.gz')} != source['corpus']:
        raise SystemExit('not the pinned corpus')
    with tempfile.TemporaryDirectory() as d:
        subprocess.run([sys.executable, f'{HERE}/../missing_rules/sample.py', relever, f'{d}/s.json', *map(str, source['articles'])], check=True)
        if sha(f'{d}/s.json') != was['raw']['sentences.json']:
            raise SystemExit('not the frozen sentences')
        text = {x['id']: x['text'] for x in read(f'{d}/s.json')}
    items = []
    with open(f'{TEST}/run/items.jsonl') as f:
        for x, (the, a, n, up, says) in zip(map(json.loads, f), read(f'{HERE}/statements.json'), strict=True):
            s = text[x['id']]
            name = s[a:a + n]
            items.append({'sentence': s, 'statement': f'{the}{name[0].upper() + name[1:] if up else name} {says}.'})
            if packets.sha(s) != x['sha256'] or packets.sha(items[-1]['statement']) != x['statement']:
                raise SystemExit(f"{x['n_item']}: not the frozen item")
    os.makedirs(f'{work}/packets')
    for name, whole in packets.split(enumerate(items)).items():
        if packets.sha(whole) != was['raw'][f'packets/{name}.txt']:
            raise SystemExit(f'{name}: not the frozen packet')
        with open(f'{work}/packets/{name}.txt', 'xb') as f:
            f.write(whole.encode())
    print(len(items), 'items, all packets as frozen')


if __name__ == '__main__':
    main()
