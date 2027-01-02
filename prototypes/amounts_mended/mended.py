#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""The one change after the freeze. README.md says why. The frozen files stay as they are.

    python3 mended.py file WORK q000 said.json      like ../amounts/reading.py, for Gemini. It can also file the one reply that reading.py refused
    python3 mended.py thread WORK t000 said.json    like ../amounts/reading.py, for C
    python mended.py third | collect | score | again WORK      like ../amounts/result.py

A packet and its log must still be the same, but for U+FEFF. It has no width and no ink, and agy leaves it out of the log."""
import json
import os
import re
import sys

sys.path.insert(0, f'{os.path.dirname(os.path.abspath(__file__))}/../amounts')
import reading  # noqa: E402

GONE = '\ufeff'
base, strict, strings, same = reading.base, reading.base.holds, reading.base.strings, reading.same


def holds(log, sent, reply):
    """As before, or for a packet that has this character, the same without it. The reply must be as it was."""
    if strict(log, sent, reply) or GONE not in sent:
        return strict(log, sent, reply)
    base.strings = lambda value: (t.replace(GONE, '') for t in strings(value))
    try:
        return strict(log, sent.replace(GONE, ''), reply)
    finally:
        base.strings = strings


def file(work, name, found):
    stopped, x, sent = f'{work}/STOPPED', json.loads(base.data(found)), base.data(f'{work}/packets/{name}.txt').decode()
    was = base.data(stopped).decode() if os.path.exists(stopped) else ''
    if was and not (GONE in sent and re.fullmatch(rf'\S+ {name}_B: the log is missing, cut short or another one\n', was)):
        raise SystemExit('stopped for another reason: nothing was filed')
    log = base.data(x['log_file'])
    needed = not strict(log, sent, base.data(x['reply_file']).decode())
    base.holds = holds
    base.file(work, name, found)
    if needed:
        base.new(f'{work}/mended/{name}_B.json', {'packet': name, 'left out of the log': sent.count(GONE), 'log': base.packets.sha(log), 'after a stop': bool(was)})
    if was:
        os.rename(stopped, f'{work}/STOPPED.mended')


def main(step, *rest):
    reading.same = lambda text: same(text.replace(GONE, ''))
    if step in ('file', 'thread'):
        {'file': file, 'thread': reading.thread}[step](*rest)
    elif step in ('third', 'collect', 'score', 'again'):
        import result
        result.score(*rest, True) if step == 'again' else getattr(result, step)(*rest)
    else:
        raise SystemExit(__doc__)


if __name__ == '__main__':
    main(*sys.argv[1:])
