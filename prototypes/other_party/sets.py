#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""Right answers, wrong answers and no answers for each set of rules, on labelled sentences.

    python3 sets.py READ.json VOTES.json [READ.json VOTES.json ...]

A reading counts for a set when both of its rules are in the set, one for the searched name and one for the other party.
An answer is one direction only. It is wrong when the sentence doesn't state that direction. A sentence that states one
direction and gets no answer is a miss, which is not an error.
"""
import collections
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, f'{HERE}/../who_did_what']
import judge  # noqa: E402

ORDER = ['clause', 'two_objects', 'is_a', 'noun_action', 'helper_verb', 'name_inside', 'place_of_action', 'carried_out', 'name_before', 'received', 'its_own', 'unit_of']
WAYS = ('by', 'to')


def labelled(files):
    for read, votes in zip(files[::2], files[1::2]):
        v = {n: {tuple(k.split(' ')): a for k, a in x.items()} for n, x in json.load(open(votes)).items()}
        label = judge.settled(v['A'], v['B'], v['C'])
        for r in json.load(open(read)):
            said = label.get((r['pair'], r['sentence']))
            if said and 'unsure' not in said.values():
                yield r, said


def answer(row, rules, checked):
    """by, to, or None when the rules find neither or both."""
    found = [w for w in WAYS if any(x[0] in rules and x[1] in rules and (x[2] in ('right', 'unknown') if checked else x[2] != 'unresolved') for x in row[w])]
    return found[0] if len(found) == 1 else None


def count(rows, rules, checked):
    c = collections.Counter()
    for r, said in rows:
        a = answer(r, rules, checked)
        if a:
            c['right' if said[a] == 'yes' else 'wrong'] += 1
        elif 'yes' in said.values():
            c['none'] += 1
    return c


def line(name, a, b):
    def say(c):
        return f"{c['right']:5} {c['wrong']:5} {c['wrong'] / max(1, c['right'] + c['wrong']):6.0%} {c['none']:7}"
    print(f'{name:28}{say(a)}   |{say(b)}')


def main(*files):
    rows = list(labelled(files))
    print(f"{len(rows)} sentences, {sum('yes' in s.values() for _, s in rows)} with a statement\n{'':28}{'rules alone':^26}   |{'with the check':^26}")
    print(f"{'':28}{'right wrong  error no answer':26} | right wrong  error no answer")
    for i in range(len(ORDER)):
        some = ORDER[:i + 1]
        line(('+ ' if i else '') + ORDER[i], *(count(rows, some, c) for c in (False, True)))
    print('\nall rules but one')
    for x in ORDER:
        line('- ' + x, *(count(rows, [r for r in ORDER if r != x], c) for c in (False, True)))
    print('\none rule by itself')
    for x in ORDER:
        line(x, *(count(rows, [x], c) for c in (False, True)))


if __name__ == '__main__':
    main(*sys.argv[1:])
