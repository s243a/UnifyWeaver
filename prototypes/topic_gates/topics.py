#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""How much does a sentence belong to each topic? The model says so, from a line that describes the topic. No label is read.

    ENCODER_DIR=... python3 topics.py CAND_DIR PAIRS.json OUT.json      # {"pair sentence": [cosine for each topic]}

The topics were written down before any cosine was looked at. A share is a softmax over the five cosines, so a sentence can belong to two topics in part.
"""
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import actions  # noqa: E402

TOPICS = {'war': 'War, military attacks, occupation, troops and weapons.', 'politics': 'Politics, diplomacy, governments, laws and international relations.',
          'money': 'Trade between countries, loans, foreign aid and investment.', 'business': 'Companies, their products, technology, contracts and customers.',
          'sport': 'Sports matches, national teams, goals and tournaments.'}


def shares(cosines, heat):
    top = max(cosines)
    z = [math.exp((c - top) / heat) for c in cosines]
    return [v / sum(z) for v in z]


def main(cand, pairs, target):
    sys.path.insert(0, f'{HERE}/../sentence_structure_test')
    import retrieve
    encode, rows = retrieve.Encoder(os.environ['ENCODER_DIR']), []
    for p in actions.read(pairs):
        rows += [(f"{p['id']} {r['id']}", r['text']) for r in actions.read(f"{cand}/{p['id']}.json")['top']]
    lines = encode(list(TOPICS.values()))
    text = encode([t for _, t in rows]) @ lines.T
    actions.write(target, {k: [round(float(v), 5) for v in a] for (k, _), a in zip(rows, text, strict=True)})
    print(len(rows), 'sentences')


if __name__ == '__main__':
    main(*sys.argv[1:])
