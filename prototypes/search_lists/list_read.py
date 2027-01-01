#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""What Prolog reads in the new lists, by the unchanged scripts of ../more_frames. No label is read.

    python3 list_read.py exact CAND_DIR                    # run/readings.json: the searched word, and whether the right kind stands anywhere
    python3 list_read.py frames CAND_DIR PART.json K N     # every frame, with the words of the sentence. Keep these out of the repository
    python3 list_read.py gather FRAMES.json PART.json ...
    python3 list_read.py jobs FRAMES.json TEXTS.json
    python3 list_read.py score TEXTS.json PART.json K N    # how closely the frames mean the action
    python3 list_read.py tables FRAMES.json PART.json ...  # run/frames.json, run/bare.json, run/own.json
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import seek  # noqa: E402  (first of all: it notes the older actions, and the older scripts find it under this name)

older = seek.load('readings_of_lists', 'more_frames/readings')
older.HERE, closer, PAIRS = HERE, older.closer, f'{HERE}/pairs.json'

if __name__ == '__main__':
    what, *rest = sys.argv[1:]
    {'exact': lambda cand: older.older('related_words').exact(PAIRS, cand, f'{HERE}/run/readings.json'), 'frames': older.frames, 'gather': lambda *a: older.older('fuller_frames').gather(*a),
     'jobs': lambda source, target: closer.jobs(source, PAIRS, target), 'score': closer.meaning.score,
     'tables': lambda source, *parts: closer.tables(source, PAIRS, *(f'{HERE}/run/{n}.json' for n in ('frames', 'bare', 'own')), *parts)}[what](*rest)
