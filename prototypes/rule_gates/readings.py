#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""Prolog's readings of the new sentences, by ../other_party/look.py with the new actions. No label is read.

    NAMES=names.json WNDB=... BERT_DIR=... python3 readings.py PAIRS.json CAND_DIR OUT.json
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, f'{HERE}/../other_party']
import look  # noqa: E402
import relations  # noqa: E402
import searches  # noqa: E402

look.ACTIONS = {**look.ACTIONS, **searches.NEW}
relations.TEST, relations.PRACTICE = look.ACTIONS, {}

if __name__ == '__main__':
    look.main(*sys.argv[1:])
