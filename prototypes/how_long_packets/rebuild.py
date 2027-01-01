#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""python3 rebuild.py RELEVER_DIR WORK     makes the frozen packets of ../how_long again, from the public corpus

No sentence is in this repository. clauses.json only says which letters of each sentence its event is made of. Everything is checked by
hash against what was frozen. Only Python's own library is needed."""
import hashlib
import json
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
TEST = f'{HERE}/../how_long'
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
        for x, parts in zip(map(json.loads, f), read(f'{HERE}/clauses.json'), strict=True):
            s = text[x['id']]
            c = ''.join(s[a:a + n] for a, n in parts)
            c, when = c[0].upper() + c[1:], f"for {x['way']} than {x['years']} years"
            items.append({'sentence': s, 'clause': c, 'when': when, 'statement': f'{c} {when}.'})
            if packets.sha(s) != x['sha256'] or packets.sha(items[-1]['statement']) != x['statement']:
                raise SystemExit(f"{x['n']}: not the frozen item")
    os.makedirs(f'{work}/packets')
    for name, whole in packets.split(enumerate(items)).items():
        if packets.sha(whole) != was['raw'][f'packets/{name}.txt']:
            raise SystemExit(f'{name}: not the frozen packet')
        with open(f'{work}/packets/{name}.txt', 'xb') as f:
            f.write(whole.encode())
    print(len(items), 'items, all packets as frozen')


if __name__ == '__main__':
    main()
