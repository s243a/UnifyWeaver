#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""MNLI_DIR=... python score_model.py items.json out.json [part parts]     three scores a statement, from ../other_wordings/wording.py"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(f'{HERE}/../other_wordings')


def main():
    import torch
    import wording
    torch.set_num_threads(2)
    source, target, *part = sys.argv[1:]
    k, n = map(int, part) if part else (0, 1)
    items = json.load(open(source))['items'][k::n]
    said = wording.Entail(os.environ['MNLI_DIR'])([(x['sentence'], y) for x in items for y in (x['statement'], x['opposite'], x['clause'] + '.')])
    json.dump({x['text']: [round(v, 4) for v in said[3 * i:3 * i + 3]] for i, x in enumerate(items)}, open(target, 'x'))


if __name__ == '__main__':
    main()
