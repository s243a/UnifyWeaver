#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""After the test, for description only: does the result hang on the two answer files in which "none" was filled in by a script?

    ... python3 sensitivity.py CAND_DIR         # run/sensitivity.txt; ... as in result.py

Reader B was told to write one answer per sentence. For two of its ten packets it listed only the answers other than "none" and a script wrote "none" for the
rest. Both readers say that they had judged every sentence, but a sentence that was passed over would look the same. So the rows can't be told apart from judged ones,
and the whole packets are left out, or reader A alone decides there. The votes and run/result.txt stay as they are, nothing is judged again and no weight is changed.
"""
import collections
import sys

import result

PACKETS, SIZE = {'B_69': 69, 'B_138': 138}, 23                                     # the packet's name is the place of its first pair


def affected():
    pairs = result.load('pairs.json')
    return {name: [p['id'] for p in pairs[i:i + SIZE]] for name, i in PACKETS.items()}


def main(cand):
    some, votes = result.rows(result.older.frozen(cand)), result.unpack(result.load('run/votes.json'))
    trained, pairs = result.load('run/trained.json'), result.load('pairs.json')
    action, away = {p['id']: p['relation'] for p in pairs}, {p for ps in affected().values() for p in ps}
    settled = result.judge.settled(*votes)
    only_a = {k: ({w: result.older.said(votes[0][k], w) for w in result.WAYS} if k[0] in away else v) for k, v in settled.items()}
    out = []
    for name, ps in affected().items():
        mine = collections.Counter(v for k, v in votes[1].items() if k[0] in ps)
        out.append(f'{name}: pairs {ps[0]} to {ps[-1]}, {sum(mine.values())} sentences, "none" filled in for {mine["none"]}, {sum(mine.values()) - mine["none"]} written by the reader')
    arms = {**trained['arms'], **result.before()}
    for title, rows, labels in (('As scored', some, settled), ('Without the 46 pairs of these packets', [r for r in some if r['pair'] not in away], settled),
                                ('With all pairs, reader A alone deciding on these 46', some, only_a)):
        base = result.labelled(rows, labels)
        new, m = result.asked(base), result.measures(base, arms)
        have = set(m['model']['average precision'])
        out += ['', f'{title}: {len(rows)} sentences, {len(have)} searches with a right sentence, {len({action[p] for p, _ in have})} actions',
                '   FIRST: ' + ' -> '.join(result.foreseen(new, trained['foresee'], action, 'fuller', 'bare')),
                '      where at least one reads: ' + result.foreseen([x for x in new if x[1] in x[0]['bare'] or x[1] in x[0]['fuller']], trained['foresee'], action, 'fuller', 'bare')[0]]
        for tag, a, b in (('SECOND', 'fuller', 'gate'), ('THIRD', 'fuller', 'model'), ('also', 'fuller', 'bare'), ('the earlier system', 'earlier bare', 'earlier gate')):
            got, line = result.compare(m, a, b, action)
            out.append(f'   {tag}: {line} -> {result.verdict(got)}')
    text = '\n'.join(out) + '\n'
    result.once(f'{result.HERE}/run/sensitivity.txt', text)
    print(text, end='')


if __name__ == '__main__':
    main(*sys.argv[1:])
