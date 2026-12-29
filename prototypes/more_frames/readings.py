#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""What Prolog reads in the new sentences. No label is read.

    NAMES=... WNDB=... BERT_DIR=... python3 readings.py exact pairs.json CAND_DIR run/readings.json     # the searched word, as in ../rule_gates
    NAMES=... WNDB=...              python3 readings.py frames CAND_DIR PART.json K N                   # every frame, with the words of the sentence
                                    python3 readings.py gather FRAMES.json PART.json ...                # keep these out of the repository
    then closer.py jobs, score and tables
"""
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import seek  # noqa: E402  (first of all: it notes the older actions before anything replaces them)
import closer  # noqa: E402

meaning = closer.meaning


def older(folder):
    spec = importlib.util.spec_from_file_location(f'{folder}_readings', f'{HERE}/../{folder}/readings.py')
    out = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(out)
    return out


def frames(cand, target, k, n):
    import more
    import spacy
    rows = [(p, r) for p in meaning.read(f'{HERE}/pairs.json') for r in meaning.read(f"{cand}/{p['id']}.json")['top']][int(k)::int(n)]
    docs = list(spacy.load('en_core_web_md').pipe(r['text'] for _, r in rows))
    found = more.find([(d, p['anchor'], seek.NEW[p['relation']][1], seek.NEW[p['relation']][0]) for d, (p, _) in zip(docs, rows, strict=True)])
    meaning.lines(target, [[p['id'], r['id'], x] for (p, r), x in zip(rows, found, strict=True)])
    print(len(rows), 'sentences,', sum(map(bool, found)), 'with a frame,', sum(any(f['rule'] for f in x) for x in found), 'with one that ../fuller_frames leaves out')


if __name__ == '__main__':
    {'exact': lambda *a: older('related_words').exact(*a), 'frames': frames, 'gather': lambda *a: older('fuller_frames').gather(*a)}[sys.argv[1]](*sys.argv[2:])
