#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""The arms: the language model alone, the gates for the searched word, and on top of them the fuller frames without or with the added ones.

    python3 arms.py try run/practice.json SEED            # trained on some actions, tried on the others
    python3 arms.py train run/practice.json run/trained.json

The training is that of ../fuller_frames/system.py, unchanged. It only compares other kinds of frames.
"""
import importlib.util
import json
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location('fuller_system', f'{HERE}/../fuller_frames/system.py')
system = importlib.util.module_from_spec(spec)
spec.loader.exec_module(system)
system.KINDS = KINDS = ('fuller', 'more')
trained, attempt, gain, related = system.trained, system.attempt, system.gain, system.related


def main(what, practice, last):
    with open(practice) as f:
        rows = json.load(f)
    if what == 'train':
        with open(last, 'w') as f:
            json.dump(trained(rows), f, indent=1)
        return
    order, lost = attempt(rows, int(last))
    action, written = {r['pair']: r['relation'] for r in rows}, {r['pair'] for r in rows if r['pair'][0] == 'f'}
    print(len(order['model']), 'searches, average precision', {n: round(statistics.mean(d.values()), 3) for n, d in order.items()})
    for who, mine in (('all', lambda p: True), ('without the last test', lambda p: p not in written), ('the last test, from which the rules were written', lambda p: p in written)):
        o, d = ({n: {k: v for k, v in x.items() if mine(k[0])} for n, x in some.items()} for some in (order, lost))
        print(f'{who}: {len(d["more"])} unread directions, log loss of more lower than fuller by', gain(d['fuller'], d['more'], action),
              '\n   beside the model', gain(d['model and fuller'], d['model and more'], action), '\n   average precision, more over fuller', gain(o['more'], o['fuller'], action),
              '\n   more over the gate', gain(o['more'], o['gate'], action), '\n   more over the model', gain(o['more'], o['model'], action))


if __name__ == '__main__':
    main(*sys.argv[1:])
