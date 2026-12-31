#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""python packets.py items.json OUT_DIR SIZE     q000.jsonl ...: the sentence, the event and the period, and nothing else"""
import json
import sys


def packet(items, first):
    out = []
    for n, x in enumerate(items, first):
        row = {'n': n, 'sentence': x['sentence'], 'event': x['clause'], 'when': x['when']}
        if not all(isinstance(row[k], str) and len(row[k].split()) >= 2 for k in ('sentence', 'event', 'when')) or f"{row['event']} {row['when']}." != x['statement']:
            raise ValueError(f'{n}: not a statement')
        out.append(json.dumps(row, ensure_ascii=False))
    return '\n'.join(out) + '\n'


def main():
    source, folder, size = sys.argv[1], sys.argv[2], int(sys.argv[3])
    items = json.load(open(source))['items']
    for k in range(0, len(items), size):
        with open(f'{folder}/q{k // size:03}.jsonl', 'x') as f:
            f.write(packet(items[k:k + size], k))
    print(len(items), 'items')


if __name__ == '__main__':
    main()
