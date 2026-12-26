#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Who did what to whom, from the one model against spaCy.

python check_actions.py sentences.json out.json [part parts]      # about a minute for 700 sentences on 2 cores
python check_actions.py --score sentences.json out.json [out.json ...]
"""
import json
import sys

import torch

from reader import Reader, fill


@torch.inference_mode()
def read(texts):
    net = Reader.load()
    out = []
    seen = [net.look(x) for x in texts]
    fill(seen)
    for t in seen:
        acts, _ = net.finish(t)
        out.append([[r, v + 1, 'none' if s is None else s + 1, 'none' if o is None else o + 1, x] for r, v, s, o, x, _ in acts])
    return out


def main():
    if sys.argv[1] == '--score':
        import check
        import joined
        place = {r['id']: k for k, r in enumerate(json.load(open(sys.argv[2])))}
        kept = [(place[r['id']], d) for r, d in check.count.load(sys.argv[2])]                     # leaves out headings and lists
        got = {int(k): v for p in sys.argv[3:] for k, v in json.load(open(p)).items()}
        joined.report('one model', [d for _, d in kept], [got[k] for k, _ in kept])
        return
    rows = json.load(open(sys.argv[1]))
    part, parts = map(int, sys.argv[3:5]) if len(sys.argv) > 3 else (0, 1)
    ks = list(range(len(rows)))[part::parts]
    json.dump(dict(zip(ks, read([rows[k]['text'] for k in ks]))), open(sys.argv[2], 'w'))


if __name__ == '__main__':
    main()
