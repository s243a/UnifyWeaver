#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""The top 30 sentences of each new search by cosine, the same way as the first test (its retrieve.py), kept apart.

    python3 candidates.py scan RELEVER_DIR WORK_DIR            # sentences of the paragraphs RELEVER judged, no labels
    python3 candidates.py rank MODEL_DIR QUICK_DIR WORK_DIR OUT_DIR K N    # every Nth search from the Kth, one thread each

QUICK_DIR holds the same encoder in 8 bits. It only picks the 1,000 sentences that the real encoder then ranks.

It reads which paragraphs were judged for a search, never whether they were judged right.
"""
import glob
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(1, f'{HERE}/../sentence_structure_test')
import manifest  # noqa: E402
import retrieve  # noqa: E402

DEPTH, QUICK = 30, 1000


def searches():
    return [str(r['event_id']) for r in json.load(open(f'{HERE}/searches.json'))]


def scan(root, work):
    need = {e: retrieve.judged(root, e) for e in searches()}
    every, paragraphs = set().union(*need.values()), {}
    with ProcessPoolExecutor(4) as pool:
        for part in pool.map(retrieve.scan, [(p, every) for p in sorted(glob.glob(f'{root}/data/corpus/*.gz'))]):
            paragraphs.update(part)
    if every - set(paragraphs):
        raise ValueError(f'{len(every - set(paragraphs))} judged paragraphs are missing')
    queries = {str(q['event_id']): q['sentence'] for q in json.load(open(f'{root}/data/queries/queries.json'))}
    os.makedirs(work, exist_ok=True)
    for e in need:
        kept = {}
        for pid in sorted(need[e]):
            for sid, text in paragraphs[pid]:
                if text not in kept or sid < kept[text]:
                    kept[text] = sid
        json.dump({'query': queries[e], 'rows': sorted((s, t) for t, s in kept.items())}, open(f'{work}/{e}.json', 'w'))
    print(len(need), 'searches,', len(every), 'paragraphs')


def cosines(encode, query, texts):
    c = encode(texts, 16) @ encode([query])[0]
    if not np.isfinite(c).all() or np.abs(c).max() > 1.01:
        raise ValueError(query)
    return np.round(c, manifest.SETTINGS['cosine_decimals'])


def best(cosine, rows, depth):
    return sorted(range(len(rows)), key=lambda i: (-cosine[i], rows[i][0]))[:depth]


def rank(model, quick, work, target, k, n):
    os.cpu_count = lambda: 1                                    # the encoder takes its thread count from here
    encode, rough = retrieve.Encoder(model), retrieve.Encoder(quick)
    os.makedirs(target, exist_ok=True)
    for e in searches()[int(k)::int(n)]:
        if os.path.exists(f'{target}/{e}.json'):
            continue
        d = json.load(open(f'{work}/{e}.json'))
        kept = best(cosines(rough, d['query'], [t for _, t in d['rows']]), d['rows'], QUICK)
        rows = [d['rows'][i] for i in kept]
        cosine = cosines(encode, d['query'], [t for _, t in rows])
        top = best(cosine, rows, DEPTH)
        json.dump({'query': d['query'], 'sentences': len(d['rows']), 'lowest quick place': max(top) + 1,
                   'top': [{'id': rows[i][0], 'cosine': float(cosine[i]), 'text': rows[i][1]} for i in top]},
                  open(f'{target}/{e}.part', 'w'), indent=0, ensure_ascii=False)
        os.replace(f'{target}/{e}.part', f'{target}/{e}.json')
        print(e, len(d['rows']), max(top) + 1, flush=True)


if __name__ == '__main__':
    {'scan': scan, 'rank': rank}[sys.argv[1]](*sys.argv[2:])
