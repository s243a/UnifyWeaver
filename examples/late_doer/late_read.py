#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""The fresh reading of the late-doer wordings: shape_read.py as it is, with these two packets pinned.

Gemini reads late1 and late2, then Claude, each packet in a new session that is given the packet
and nothing else. Commands and steps are those of ../sentence_shape_transfer/shape_read.py and its
READING.md, with this file's name in place of that one. Only Python's own library is needed.

    python3 late_read.py check WORK      and so on: setup, send, file, claude, finish
"""
import importlib.util
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location('late_copy_of_shape_read', os.path.join(HERE, '..', 'sentence_shape_transfer', 'shape_read.py'))
R = importlib.util.module_from_spec(_spec)          # a copy of its own, so that the shapes test keeps its lock
_spec.loader.exec_module(R)

PINNED, BEFORE = f'{HERE}/late_packets_v1.json', f'{R.HERE}/shape_packets_v2.json'


def readers():
    """The two programs as they were fixed for the shapes test, but for their versions."""
    with open(BEFORE, encoding='utf-8') as f:
        return {r: {k: v for k, v in x.items() if k != 'version'} for r, x in json.load(f)['readers'].items()}


def lock(_work):
    with open(PINNED, encoding='utf-8') as f:
        return {**json.load(f), 'readers': readers()}


R.lock = lock
COMMANDS = {'check': R.check, 'setup': R.setup, 'claude': R.claude, 'send': R.send, 'file': R.file, 'finish': R.finish}

if __name__ == '__main__':
    if len(sys.argv) < 3 or sys.argv[1] not in COMMANDS:
        raise SystemExit(__doc__)
    COMMANDS[sys.argv[1]](*sys.argv[2:])
