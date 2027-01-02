#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""Where the new lists went wrong. Written after the score, so this describes and proves nothing. It changes no number of the test.

    ... python3 after/look.py WORK_DIR     # as in ../list_result.py. Prints counts and no sentence
"""
import collections
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import list_readers  # noqa: E402
import list_result as result  # noqa: E402

arms = result.arms
STEPS = ('none', 'under 2', '2 to 3', '3 to 4', '4 or more', 'the searched word itself')


def step(row, way):
    v = arms.closeness(row, way)
    return STEPS[5] if row[way] else STEPS[0] if v == 0 else STEPS[1] if v < 2 else STEPS[2] if v < 3 else STEPS[3] if v < 4 else STEPS[4]


def rates(rows):
    """{how close the action that Prolog reads is: (right statements, all statements, share)}"""
    n = collections.Counter((step(r, w), r['label'][w] == 'yes') for r, w in arms.statements(rows))
    return {s: (n[s, True], n[s, True] + n[s, False], round(n[s, True] / max(1, n[s, True] + n[s, False]), 3)) for s in STEPS}


def swapped(rows, trained, searches):
    """In how many of these searches a sentence with a related word passed one without: (wrong over right, right over wrong)."""
    out = [0, 0]
    for (_, way), (x, y, some) in searches.items():
        a, b = (x.double()[:, :len(trained[n]['order'])] @ arms.torch.tensor(trained[n]['order'], dtype=arms.torch.double) for n in ('model', 'whole'))
        close = [arms.closeness(r, way) > 0 for r in some]
        for k in range(2):
            out[k] += any(bool(y[i]) == bool(k) and bool(y[j]) != bool(k) and close[i] and not close[j] and a[i] < a[j] and b[i] > b[j] for i in range(len(y)) for j in range(len(y)))
    return out


def main(work):
    label, trained = list_readers.labels(), result.read(result.TRAINED)
    rows = [{**r, 'label': label[r['pair'], r['sentence']]} for r in result.rows(result.texts(work))]
    some = arms.statements(rows)
    y = np.array([r['label'][w] == 'yes' for r, w in some])
    print('Wrong statements shown when each arm shows the same share of the right ones:')
    for a in arms.ARMS:
        z = arms.table(some, a)[0] @ np.array(trained[a]['foresee'])
        print(f'  {a:7}', {f'{s:.0%}': int(((z >= np.quantile(z[y], 1 - s)) & ~y).sum()) for s in (.6, .7, .8, .9)})
    order = {a: {k: arms.precision(trained[a]['order'], *v) for k, v in arms.lists(rows, a).items()} for a in ('model', 'whole')}
    every = arms.lists(rows, 'whole')
    for name, sign in (('worse', -1), ('better', 1)):
        mine = {k: v for k, v in every.items() if sign * (order['whole'][k] - order['model'][k]) > 1e-9}
        wrong, right = swapped(rows, trained, mine)
        print(f'{len(mine)} searches in a {name} order. A wrong sentence with a related word passed a right one without in {wrong}, a right one passed a wrong one in {right}')
    print('How often a statement is right, by how close the action that Prolog reads is:')
    used = arms.practice()
    for name, part in (('new lists', rows), ('last used list', [r for r in used if r['pair'][0] == 'm']), ('all used lists', used)):
        print(f'  {name}:', rates(part))


if __name__ == '__main__':
    arms.torch.set_num_threads(1)
    main(*sys.argv[1:])
