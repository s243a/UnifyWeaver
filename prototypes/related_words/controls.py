#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""Pairs of a frame and an action whose answer is plain, written before their closeness was looked at.

    MNLI_DIR=... python3 controls.py run/controls.json

same: A did it to B. other: B did it to A. neither: a different action, the opposite, or only the wish.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CONTROLS = {
    'same': [('beat', 'A defeated B.'), ('beat', 'A won against B.'), ('beat', "This is about A's victory over B."), ('buy', 'A acquired B.'), ('buy', 'A purchased B.'),
             ('colonize', 'A was a colonizer of B.'), ('support', 'A backed B.'), ('fund', 'A financed B.'), ('criticize', 'A blasted B.'), ('export', 'A shipped goods to B.'),
             ('lend', 'A gave B a loan.'), ('invade', 'A sent an invasion force into B.'), ('own', 'A was the owner of B.'), ('donate', 'A gave aid to B.')],
    'other': [('beat', 'A lost to B.'), ('beat', 'A fell to B.'), ('colonize', 'A was a colony of B.'), ('own', 'A was a subsidiary of B.'), ('own', "A was B's subsidiary."),
              ('lend', 'A borrowed money from B.'), ('fund', 'A received funding from B.'), ('buy', 'A was a purchase of B.'), ('export', 'A imported goods from B.'),
              ('surrender', 'A accepted the surrender of B.')],
    'neither': [('beat', 'A played against B.'), ('beat', 'A met B.'), ('buy', 'A sued B.'), ('buy', 'A sold B.'), ('support', 'A opposed B.'), ('invade', 'A bordered B.'),
                ('invade', 'A criticized B.'), ('own', 'A partnered with B.'), ('own', 'A competed with B.'), ('colonize', 'A traded with B.'), ('criticize', 'A praised B.'),
                ('fund', 'A audited B.'), ('lend', 'A signed a treaty with B.'), ('defend', 'A attacked B.'), ('liberate', 'A occupied B.'), ('export', 'A visited B.'),
                ('beat', 'A wanted to defeat B.'), ('buy', 'A considered buying B.'), ('invade', 'A threatened B.'), ('recognize', 'A ignored B.')]}


def says(same, other):
    return 'neither' if max(same, other) <= 0 else 'same' if same > other else 'other'


def main(target):
    import closeness
    import seek
    import wording
    rows = [(want, a, f) for want, some in CONTROLS.items() for a, f in some]
    said = wording.Entail(os.environ['MNLI_DIR'])([t for _, a, f in rows for t in closeness.asked(seek.actions(), a, f)])
    out = []
    for i, (want, a, f) in enumerate(rows):
        s = said[4 * i:4 * i + 4]
        same, other = round((s[0] + s[2]) / 2, 3), round((s[1] + s[3]) / 2, 3)
        out.append([want, a, f, same, other, says(same, other)])
    with open(target, 'w') as f:
        f.write('[\n' + ',\n'.join(json.dumps(r) for r in out) + '\n]\n')
    for want in CONTROLS:
        some = [r for r in out if r[0] == want]
        print(want, sum(r[5] == want for r in some), 'of', len(some), [r[1:] for r in some if r[5] != want])


if __name__ == '__main__':
    main(*sys.argv[1:])
