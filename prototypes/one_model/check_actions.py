#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Who did what to whom, from the one model against spaCy.

python check_actions.py sentences.json out.json [part parts] [--layers a.pt b.pt ...]      # a minute for 700 sentences on 2 cores
python check_actions.py --score sentences.json out.json [out.json ...]

--layers: read again with these word-use layers, on the same pass of BERT.
"""
import json
import sys

import torch

from reader import HERE, Reader, artifacts, fill, use_layer


def finished(net, seen):
    fill(seen)
    out = []
    for t in seen:
        acts, _ = net.finish(t)
        out.append([[r, v + 1, 'none' if s is None else s + 1, 'none' if o is None else o + 1, x] for r, v, s, o, x, _ in acts])
    return out


@torch.inference_mode()
def read(texts, layers):
    """{layer: actions of each text}"""
    net = Reader.load(f'{HERE}/../clause_rules/run/use_layer.pt')
    out = {name: [] for name in ['as it was', *layers]}
    for a in range(0, len(texts), 200):                                    # attention is big
        seen = [net.look(x) for x in texts[a:a + 200]]
        for name in out:
            if name != 'as it was':
                for t in seen:
                    t.scores = use_layer.scores(artifacts.learned(name, 'use_layer'), t.states)
            out[name] += finished(net, seen)
    return out


def together(parts, ids):
    """The parts of one run as {layer: {article id: actions}}. Every id once, no id missing, one action per verb."""
    out = {}
    for name in parts[0]:
        got = {}
        for p in parts:
            if set(p) != set(parts[0]):
                raise ValueError('the parts were read with different layers')
            for i, acts in p[name]:
                if i in got:
                    raise ValueError(f'{i} was read twice')
                if len({a[1] for a in acts}) != len(acts):
                    raise ValueError(f'{i} has two actions for one verb')
                got[i] = acts
        if set(got) != set(ids) or len(set(ids)) != len(ids):
            raise ValueError(f'{len(set(ids) - set(got))} sentences missing, {len(set(got) - set(ids))} unknown, {len(ids) - len(set(ids))} repeated')
        out[name] = got
    return out


def main():
    if sys.argv[1] == '--score':
        import check
        import joined
        ids = [r['id'] for r in json.load(open(sys.argv[2]))]
        got = together([json.load(open(p)) for p in sys.argv[3:]], ids)
        kept = check.count.load(sys.argv[2])                               # leaves out headings and lists
        print(f'{len(ids)} texts, {len(kept)} of them sentences')
        for name in got:
            joined.report(name.rsplit('/', 1)[-1], [d for _, d in kept], [got[name][r['id']] for r, _ in kept])
        return
    args = sys.argv[1:]
    layers = args[args.index('--layers') + 1:] if '--layers' in args else []
    args = args[:args.index('--layers')] if layers else args
    rows = json.load(open(args[0]))
    part, parts = map(int, args[2:4]) if len(args) > 2 else (0, 1)
    ks = list(range(len(rows)))[part::parts]
    json.dump({name: [[rows[k]['id'], a] for k, a in zip(ks, x, strict=True)] for name, x in read([rows[k]['text'] for k in ks], layers).items()}, open(args[1], 'w'))


if __name__ == '__main__':
    main()
