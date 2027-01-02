#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""Who did what to whom: counts what roles.py wrote, beside the judged answers of direction_check, kind_check and topic_gates.

    python3 roles_count.py SET=PART.json ...

One count is one sentence, one name and one side of the action: today's rules say that the name did it, or had it done to it."""
import collections
import json
import os
import sys

UP = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def judged(name):
    v = json.load(open(f'{UP}/{name}/run/' + ('test_votes.json' if name == 'topic_gates' else 'votes.json')))
    return {k: v['C'].get(k, a) for k, a in v['A'].items()}


def mark(found):
    """A stand-in for what the sentence says of the action: the best mark in the group counts, and it needn't be that of the very occurrence judged. "no event" is a word
    that claims.pl doesn't take for an event itself, most often a noun."""
    own = [r for r in found if r[9] == 'own']
    return 'no event' if not own else 'claimed' if any(r[10] == 'pos' for r in own) else min(r[11] for r in own)


def main():
    c, sides = collections.Counter(), collections.defaultdict(list)
    for name, part in (a.split('=') for a in sys.argv[1:]):
        says = judged(name)
        for r in json.load(open(part)):
            if r[7] == 'no_sign_against':
                sides[name, r[0], r[1], r[2], says[f'{r[0]} {r[1]}']].append(r)
    for (*_, way, label), found in sides.items():
        c[mark(found), 'unsure' if label == 'unsure' else 'right' if label in (way, 'both') else 'wrong'] += 1
    print(f'who did what: {len(sides)} times that today\'s rules speak for a side')
    for k in sorted({k for k, _ in c}):
        print(f'    {k:11}' + ''.join(f'  {o} {c[k, o]:4}' for o in ('right', 'wrong', 'unsure')))


if __name__ == '__main__':
    main()
