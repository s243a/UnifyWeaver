#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""MNLI_DIR=... python score_model.py items.json SCORES_DIR part parts     four scores a statement, from ../other_wordings/wording.py

On the statement as asked and in the sentence's unit, each with "more" and "less" swapped too. Each part says which items, which weights
and which share of them it holds, and join() takes nothing else."""
import json
import math
import os
import sys

import arms
import gather
import statements

source = gather.source


def asked(items):
    return [(x['sentence'], s) for x in items for y in (x['statement'], x['converted']) for s in (y, statements.swapped(y))]


def part(source_file, folder, k, n, scores, model):
    items = source.read(source_file)['items'][k::n]
    said = {'items': source.sha(source_file), 'model': model, 'part': [k, n], 'scores': {x['text']: [round(float(v), 4) for v in scores[4 * i:4 * i + 4]] for i, x in enumerate(items)}}
    with open(f'{folder}/part{k}of{n}.json', 'x') as f:
        json.dump(said, f)


def join(source_file, folder, model):
    """{text: {name of the score: its value}}"""
    items, out = source.read(source_file)['items'], {}
    names = sorted(os.listdir(folder))
    for k, name in enumerate(names):
        x = source.read(f'{folder}/{name}')
        if name != f'part{k}of{len(names)}.json' or set(x) != {'items', 'model', 'part', 'scores'} or x['part'] != [k, len(names)]:
            raise SystemExit(f'scores/{name}: not a part')
        if x['items'] != source.sha(source_file) or x['model'] != model:
            raise SystemExit(f'scores/{name}: of other items or another model')
        if list(x['scores']) != [i['text'] for i in items[k::len(names)]] or not all(len(v) == 4 and all(isinstance(s, float) and math.isfinite(s) for s in v) for v in x['scores'].values()):
            raise SystemExit(f'scores/{name}: not the scores of its items')
        out.update({t: dict(zip(arms.SCORES, v)) for t, v in x['scores'].items()})
    if set(out) != {x['text'] for x in items}:
        raise SystemExit('the scores are not those of the items')
    return out


def main():
    import torch
    sys.path.append(f'{gather.HERE}/../other_wordings')
    import wording
    torch.set_num_threads(2)
    items, folder, k, n = sys.argv[1], sys.argv[2], *map(int, sys.argv[3:])
    model = wording.Entail(os.environ['MNLI_DIR'])          # stops unless the files have the pinned hashes
    part(items, folder, k, n, model(asked(source.read(items)['items'][k::n])), wording.SHA256)


if __name__ == '__main__':
    main()
