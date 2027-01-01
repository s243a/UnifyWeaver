#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""One packet, one new session. Only Python's own library is needed. READING.md has the steps.

    python3 reading.py check | setup | claude | send | file     as ../how_long/reading.py says, for A (Claude) and B (Gemini)
    python3 reading.py setup WORK kimi setup.json               what a practice thread in Slack showed
    python3 reading.py post WORK t000                           writes down that C gets this packet now, and puts its messages in WORK/slack/t000/
    python3 reading.py thread WORK t000 said.json               files C's reply, with the whole thread as its log
"""
import contextlib
import html
import importlib.util
import json
import os
import re
import sys

import packets

spec = importlib.util.spec_from_file_location('reading_of_lengths', f'{packets.HERE}/../how_long/reading.py')
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)          # it imports the packets.py above
data, new, begin, stop = base.data, base.new, base.begin, base.stop
SAID = {'reply_file', 'log_file', 'version', 'model', 'session', 'attest'}


def squash(text):
    """Letters and digits only, because Slack changes marks, spaces and line ends."""
    return re.sub(r'[\W_]+', '', html.unescape(text)).casefold()


def holds(log, sent, reply):
    """Is this the thread that has these messages, in order, and then each line of this reply, in order? The log may be a tool's JSON or its text."""
    with contextlib.suppress(ValueError):
        log = '\n'.join(base.strings(json.loads(log)))
    log, at = squash(log), 0
    for part in (*sent, *reply.strip().splitlines()):
        at = log.find(squash(part), at) + len(squash(part))
        if not squash(part) or at < len(squash(part)):
            return False
    return True


def setup(work, program, found=''):
    if program != 'kimi':
        return base.setup(work, program, found)
    row = json.loads(data(found))
    if set(row) != packets.SETUP or row['program'] != 'kimi' or row['attest'] != packets.SLACK_SETUP or row['tools_offered'] != packets.NOT_SHOWN or not row['evidence'] or any(packets.sha(data(p)) != h for p, h in row['evidence'].items()):
        raise SystemExit('not what shows the setup')
    new(f'{work}/setup/kimi.json', row)
    print('kimi is set up')


def claude(work, name, reader):
    if reader != 'A':
        raise SystemExit('Claude is A')
    base.claude(work, name, reader)


def post(work, name):
    sent, _ = begin(work, name, 'C')
    for i, m in enumerate(packets.messages(sent.decode())):
        new(f'{work}/slack/{name}/{i:02}.txt', m.encode())
    print(f'post the first as a new thread and the others under it, in order: {work}/slack/{name}/')


def thread(work, name, found):
    here, x = f'{name}_C', json.loads(data(found))
    k = 2 if os.path.exists(f'{work}/receipts/{here}.try2.json') else 1
    if any(os.path.exists(f'{work}/receipts/{here}{e}.json') for e in ('', '.bad' if k == 1 else '.bad2')):
        raise SystemExit(f'{name} is filed already')
    if set(x) != SAID or not all(isinstance(v, str) and v for v in x.values()) or x['attest'] != packets.SLACK_SESSION:
        raise SystemExit(f'the file needs exactly {sorted(SAID)}, and what it says must be true')
    row, sent = json.loads(data(f'{work}/receipts/{here}.try{k}.json')), data(f'{work}/packets/{name}.txt').decode()
    log, reply = data(x.pop('log_file')), data(x.pop('reply_file')).decode()
    if row['sent'] != packets.sha(sent) or not holds(log.decode(), packets.messages(sent), reply):
        stop(work, f'{here}: the thread does not hold this packet and this reply')
    first = f'{work}/receipts/{here}.bad.json'
    fine = packets.answers(reply, packets.asked(sent)) is not None
    end = '' if fine else '.bad' if k == 1 else '.bad2'
    new(f'{work}/logs/{here}{end}.log', log)
    new(f'{work}/replies/{here}{end}.txt', reply.encode())
    new(f'{work}/receipts/{here}{end}.json', {**x, **row, 'program': 'kimi', 'tools_offered': packets.NOT_SHOWN, 'tool_calls': packets.NOT_SHOWN, 'reply': packets.sha(reply), 'log': packets.sha(log), 'first_try': packets.sha(data(first)) if k == 2 else None})
    print(here, 'filed' if fine else 'NOT in the right form' + (': once more, in a new thread' if k == 1 else ' twice: ask first'))


if __name__ == '__main__':
    {'check': base.check, 'setup': setup, 'claude': claude, 'send': base.send, 'file': base.file, 'post': post, 'thread': thread}[sys.argv[1]](*sys.argv[2:])
