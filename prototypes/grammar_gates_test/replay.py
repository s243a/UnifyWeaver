#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""python3 replay.py WORK...     would the logs of earlier readings have passed reading.py's checks?

Reads logs/ of each folder and changes nothing. It prints the kinds of event, the names of fields and pass or fail,
and no message or answer. NAME_A.log and NAME_C.log are Claude's, NAME_B.log is the transcript of Gemini's program."""
import collections
import os
import re
import sys

import reading


def shape(value, name=''):
    """A record without what it says: field names, and only values that are a plain word in capitals, a number of fields, or true and false."""
    if isinstance(value, dict):
        return {k: shape(v, k) for k, v in value.items()}
    if isinstance(value, list):
        return [shape(v) for v in value[:1]] + [f'{len(value)} in all'] * (len(value) != 1)
    if isinstance(value, str):
        return value if re.fullmatch('[A-Z][A-Z_]{2,40}', value) else 'text'
    return value if isinstance(value, bool) or value is None else 'number'


def main(works):
    for n, work in enumerate(works, 1):
        seen, shown = collections.Counter(), set()
        for f in sorted(os.listdir(f'{work}/logs')):
            m = re.fullmatch(r'(.+)_([ABC])(\.bad)?\.log', f)
            if not m:
                continue
            log = reading.data(f'{work}/logs/{f}')
            try:
                events = reading.events_of(log)
                if m[2] == 'B':
                    sent, reply = (reading.data(p).decode() if os.path.exists(p) else None for p in (f'{work}/packets/{m[1]}.txt', f'{work}/replies/{m[1]}_B{m[3] or ""}.txt'))
                    says = 'no packet or reply beside it' if None in (sent, reply) else 'pass' if reading.whole(log, sent, reply) else 'FAIL'
                    kinds = str([shape(e) for e in events])
                else:
                    _, said = reading.parse('claude', log, b'')
                    says = 'pass' if said['tool_calls'] == 0 else 'FAIL: a tool'
                    kinds = str(list(dict.fromkeys(f"{e.get('type')} {e.get('subtype', '')}".strip() for e in events)))
            except SystemExit as e:
                says, kinds = f'FAIL: {e}', ''
            seen['Gemini' if m[2] == 'B' else 'Claude', says] += 1
            if (m[2] == 'B', kinds) not in shown and len(shown) < 8:
                shown.add((m[2] == 'B', kinds))
                print(f'folder {n},', 'Gemini' if m[2] == 'B' else 'Claude', 'log:', kinds)
        for (who, says), k in sorted(seen.items()):
            print(f'folder {n}: {who}, {k} logs: {says}')


if __name__ == '__main__':
    main(sys.argv[1:])
