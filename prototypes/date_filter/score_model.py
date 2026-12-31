#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""MNLI_DIR=... python score_model.py items.json SCORES_DIR part parts     three scores a statement, from ../other_wordings/wording.py

Each part says which items, which weights and which share of them it holds, and join() takes nothing else."""
import json
import math
import os
import sys

import source

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(f'{HERE}/../other_wordings')


def asked(items):
    return [(x['sentence'], y) for x in items for y in (x['statement'], x['opposite'], x['clause'] + '.')]


def part(source_file, folder, k, n, scores, model):
    items = source.read(source_file)['items'][k::n]
    said = {'items': source.sha(source_file), 'model': model, 'part': [k, n], 'scores': {x['text']: [round(float(v), 4) for v in scores[3 * i:3 * i + 3]] for i, x in enumerate(items)}}
    with open(f'{folder}/part{k}of{n}.json', 'x') as f:
        json.dump(said, f)


def join(source_file, folder, model):
    items, out = source.read(source_file)['items'], {}
    names = sorted(os.listdir(folder))
    for k, name in enumerate(names):
        x = source.read(f'{folder}/{name}')
        mine = [i['text'] for i in items[k::len(names)]]
        if name != f'part{k}of{len(names)}.json' or set(x) != {'items', 'model', 'part', 'scores'} or x['part'] != [k, len(names)]:
            raise SystemExit(f'scores/{name}: not a part')
        if x['items'] != source.sha(source_file) or x['model'] != model:
            raise SystemExit(f'scores/{name}: of other items or another model')
        if list(x['scores']) != mine or not all(len(v) == 3 and all(isinstance(s, float) and math.isfinite(s) for s in v) for v in x['scores'].values()):
            raise SystemExit(f'scores/{name}: not the scores of its items')
        out.update(x['scores'])
    if set(out) != {x['text'] for x in items}:
        raise SystemExit('the scores are not those of the items')
    return out


def main():
    import torch
    import wording
    torch.set_num_threads(2)
    items, folder, k, n = sys.argv[1], sys.argv[2], *map(int, sys.argv[3:])
    model = wording.Entail(os.environ['MNLI_DIR'])          # stops unless the files have the pinned hashes
    part(items, folder, k, n, model(asked(source.read(items)['items'][k::n])), wording.SHA256)


if __name__ == '__main__':
    main()
