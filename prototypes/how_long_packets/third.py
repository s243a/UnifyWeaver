#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""python3 third.py WORK     writes the third reader's packets, t000.txt ..., from the first two readers' replies. Prints no answer."""
import os
import sys

sys.path.insert(0, f'{os.path.dirname(os.path.abspath(__file__))}/../how_long')
import packets  # noqa: E402


def main():
    work = sys.argv[1]
    names = sorted(f[:-4] for f in os.listdir(f'{work}/packets') if f.startswith('q'))
    texts = []
    for p in ('packets/{}.txt', 'replies/{}_A.txt', 'replies/{}_B.txt'):
        texts.append([])
        for n in names:
            with open(f'{work}/{p.format(n)}', encoding='utf-8', newline='') as f:
                texts[-1].append(f.read())
    for name, text in packets.differing(*texts).items():
        with open(f'{work}/packets/{name}.txt', 'xb') as f:
            f.write(text.encode())
        print(name, len(packets.asked(text)), 'items, sha256', packets.sha(text))


if __name__ == '__main__':
    main()
