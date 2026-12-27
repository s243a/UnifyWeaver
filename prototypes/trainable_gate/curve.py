#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Does it help to start from the learned numbers? Train on a few conflicts, from there and from zero.

WNDB=... python curve.py
"""
import os
import random
import tempfile

import torch
import train


def model_from(start_at_zero, rows):
    """The generated model. From zero, the spec's 4.42 and 1.49 become 0."""
    with tempfile.TemporaryDirectory() as d:
        os.makedirs(f'{d}/a/b')
        os.symlink(f'{train.HERE}/../../src', f'{d}/src')
        for name in ('gate_main.pl', 'gate_spec.pl'):
            with open(f'{train.HERE}/{name}') as f:
                text = f.read()
            if start_at_zero:
                text = text.replace('(4.42 + D0)', '(0.0 + D0)').replace('(1.49 + D1)', '(0.0 + D1)')
            with open(f'{d}/a/b/{name}', 'w') as f:
                f.write(text)
        with open(f'{d}/facts.pl', 'w') as f:
            f.write(train.facts(rows))
        train.swipl('generate', f'{d}/facts.pl', d, main=f'{d}/a/b/gate_main.pl')
        return train.load(d)


def main():
    rows, part, right = train.conflicts()
    y = right[part['test']]
    for start_at_zero in (False, True):
        model, data = model_from(start_at_zero, rows)
        x, teacher = train.tensors(data)
        print('from zero' if start_at_zero else 'from the learned numbers')
        for k in (0, 5, 10, 20, 40, 82):
            hits, losses = [], []
            for seed in range(20 if 0 < k < 82 else 1):
                some = random.Random(seed).sample(part['fit'], k)
                student = train.train(model, x, teacher, some) if k else model.Student()
                trust = student(**x).detach()[part['test']].softmax(-1)[:, 0]
                hits.append(int(((trust > .5) == y).sum()))
                losses.append(float(-torch.where(y, trust, 1 - trust).log().mean()))
            print(f'  {k:2} conflicts: right {sum(hits) / len(hits):.1f} of {len(y)}, log loss {sum(losses) / len(losses):.3f}')


if __name__ == '__main__':
    main()
