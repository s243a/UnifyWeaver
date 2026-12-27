#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""The 30 sentences of each pair of searches. Both directions share them, so only direction tells the two apart.

    python3 gather.py scan RELEVER_DIR PAIRS.json WORK_DIR                         # every sentence that names X
    python3 gather.py rank ENCODER_DIR QUICK_DIR PAIRS.json WORK_DIR OUT_DIR K N   # every Nth pair from the Kth

A sentence is ranked by the higher of its cosines with the pair's two statements. No parse and no label is read.
"""
import glob
import gzip
import json
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, f'{HERE}/../other_wordings', f'{HERE}/../sentence_structure_test']
import candidates  # noqa: E402
import relations  # noqa: E402
import retrieve  # noqa: E402

DEPTH, QUICK = 30, 1000


def scan_part(job):
    path, anchors = job
    some = re.compile('|'.join(rf'\b(?:{a})' for a in anchors.values()), re.I)
    need = {r['_id'] for r in map(json.loads, gzip.open(path, 'rt')) if some.search(r['text'])}
    out = {x: {} for x in anchors}
    looks = {x: re.compile(rf'\b(?:{a})', re.I) for x, a in anchors.items()}
    for rows in retrieve.scan((path, need)).values():
        for sid, text in rows:
            for x, look in looks.items():
                if look.search(text) and (text not in out[x] or sid < out[x][text]):
                    out[x][text] = sid
    return out


def scan(root, pairs, work):
    anchors = {p['x']: p['anchor'] for p in json.load(open(pairs))}
    kept = {x: {} for x in anchors}
    with ProcessPoolExecutor(4) as pool:
        for part in pool.map(scan_part, [(p, anchors) for p in sorted(glob.glob(f'{root}/data/corpus/*.gz'))]):
            for x, rows in part.items():
                for text, sid in rows.items():
                    if text not in kept[x] or sid < kept[x][text]:
                        kept[x][text] = sid
    os.makedirs(work, exist_ok=True)
    for x, rows in kept.items():
        json.dump(sorted((s, t) for t, s in rows.items()), open(f'{work}/{x}.json', 'w'))
    print(len(kept), 'names,', sum(map(len, kept.values())), 'sentences')


def rank(model, quick, pairs, work, target, k, n):
    os.cpu_count = lambda: 1
    encode, rough = retrieve.Encoder(model), retrieve.Encoder(quick)
    os.makedirs(target, exist_ok=True)
    todo = {}
    for p in json.load(open(pairs)):
        todo.setdefault(p['x'], []).append(p)
    for x in sorted(todo)[int(k)::int(n)]:
        mine = [p for p in todo[x] if not os.path.exists(f"{target}/{p['id']}.json")]
        if not mine:
            continue
        rows = json.load(open(f'{work}/{x}.json'))
        texts = [t for _, t in rows]
        seen = rough(texts, 16)
        for p in mine:
            asks = list(relations.statements(p['relation'], x).values())
            first = candidates.best(np.round((seen @ rough(asks).T).max(1), 6), rows, QUICK)
            few = [rows[i] for i in first]
            cosine = np.round((encode([t for _, t in few], 16) @ encode(asks).T).max(1), 6)
            top = candidates.best(cosine, few, DEPTH)
            json.dump({'pair': p['id'], 'sentences': len(rows), 'lowest quick place': max(top) + 1,
                       'top': [{'id': few[i][0], 'cosine': float(cosine[i]), 'text': few[i][1]} for i in top]},
                      open(f"{target}/{p['id']}.part", 'w'), indent=0, ensure_ascii=False)
            os.replace(f"{target}/{p['id']}.part", f"{target}/{p['id']}.json")
            print(p['id'], len(rows), max(top) + 1, flush=True)


if __name__ == '__main__':
    {'scan': scan, 'rank': rank}[sys.argv[1]](*sys.argv[2:])
