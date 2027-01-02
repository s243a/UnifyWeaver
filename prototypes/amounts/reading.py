#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""One packet, one new session. Only Python's own library is needed. READING.md has the steps.

    python3 reading.py check | setup | claude | send | file     as ../how_long/reading.py says, for A (Claude) and B (Gemini)
    python3 reading.py setup WORK kimi setup.json               what a practice thread in Slack showed
    python3 reading.py post WORK t000                           writes down that C gets this packet now, and puts its messages in WORK/slack/t000/
    python3 reading.py thread WORK t000 said.json               files C's reply, with the whole thread as its log
"""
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
SAID = {'reply_file', 'log_file', 'told_file', 'address', 'version', 'model', 'session', 'attest'}
HEAD = re.compile(r'^(?:=== THREAD PARENT MESSAGE ===|--- Reply (\d+) of (\d+) ---)\nFrom: .* \((\w+)\)\nTime: .*\nMessage TS: ([\d.]+)\n', re.M)


def thread_of(log):
    """[(who, when, text)] from what the Slack tool gives back for a thread, all of it or nothing. Every line that somebody typed starts with "> " there, so no message can look like another one's head."""
    x = json.loads(log)
    if 'no more messages' not in x['pagination_info']:
        raise ValueError('not the whole thread')
    text, out = x['messages'], []
    heads = list(HEAD.finditer(text))
    for k, h in enumerate(heads):
        lines = text[h.end():heads[k + 1].start() if k + 1 < len(heads) else len(text)].splitlines()
        rest = [v for v in lines if v[:1] != '>']
        if (h[1] is None) != (k == 0) or k and (int(h[1]), int(h[2])) != (k, len(heads) - 1) or any(v and not re.fullmatch(r'=== THREAD REPLIES .* ===', v) for v in rest):
            raise ValueError('a thread of another form')
        out.append((h[3], h[4], '\n'.join(re.sub('^> ?', '', v) for v in lines if v[:1] == '>')))
    if len({t for _, t, _ in out}) != len(out) or not out:
        raise ValueError('a message twice, or none')
    return out


def same(text):
    """What Slack leaves of a text: every word, number and mark but those that set type, and white space as one space. 1.5 stays 1.5.
    In the lines of an item every mark counts, because no item has one that sets type."""
    lines = [v.strip() for v in re.sub(r'<(?:https?|mailto)[^|>]*\|([^>]*)>', r'\1', html.unescape(text)).splitlines()]
    lines = [re.sub(r'^(?:- |\u2022 |#+ )', '', v) for v in lines if not re.fullmatch(r'\|?[-| ]+\|?', v)]
    return ' '.join(' '.join(v if v.startswith(('sentence: ', 'statement: ')) else re.sub(r'[*_`#|]', ' ', v) for v in lines).split())


def signed(text):
    """(the text, the line with which a tool signs it or nothing). Slack's own count of the replies is no part of either."""
    lines = text.rstrip().split('\n')
    if re.fullmatch(r'Thread: \d+ repl(?:y|ies) \(latest: [^)]*\)', lines[-1]):
        lines.pop()
    sign = lines.pop() if lines and lines[-1].startswith('*Sent using*') else ''
    return '\n'.join(lines).strip(), sign


def read_thread(log, sent, how):
    """(the reply, when the thread began), if the thread is exactly the packet's messages from the poster, maybe the one allowed message, and one reply from the reader."""
    every = thread_of(log)
    want = [(how['poster'], m) for m in packets.messages(sent)]
    *posts, (who, _, reply) = every
    if len(posts) == len(want) + 1 and how['dispatch']:
        want.append((how['poster'], how['dispatch']))
    if len(posts) != len(want) or who != how['reader']:
        raise ValueError('not one reply, from the reader, after the packet')
    for (poster, m), (w, _, text) in zip(want, posts):
        bare, sign = signed(text)
        if w != poster or same(bare) != same(m):
            raise ValueError('not the words of the packet')
        if poster == how['reader'] and sign == how['signed']:
            raise ValueError('nothing tells the poster from the reader')
    reply, sign = signed(reply)
    if sign != how['signed']:
        raise ValueError('not signed as in practice')
    return reply, every[0][1]


def setup(work, program, found=''):
    if program != 'kimi':
        return base.setup(work, program, found)
    row = json.loads(data(found))
    if set(row) != packets.SETUP | packets.SLACK_KEYS or row['program'] != 'kimi' or row['attest'] != packets.SLACK_SETUP or row['tools_offered'] != packets.NOT_SHOWN or not row['evidence'] or any(packets.sha(data(p)) != h for p, h in row['evidence'].items()):
        raise SystemExit('not what shows the setup')
    if not all(isinstance(row[k], str) for k in packets.SLACK_KEYS) or not row['poster'] or not row['reader'] or any(not row[k].startswith(packets.SELF) for k in ('version', 'model')):
        raise SystemExit('who posts, who answers, and a version and a model that are only what it calls itself')
    last = [thread_of(data(p).decode())[-1] for p in row['evidence']]
    if not any(who == row['reader'] and signed(text)[1] == row['signed'] and re.fullmatch(r'(?:\d+ (?:yes|no|unknown|broken)\n?)+', signed(text)[0]) for who, _, text in last):
        raise SystemExit('no practice thread ends with a reply of this reader in the right form')
    new(f'{work}/setup/kimi.json', row)
    print('kimi is set up')


def claude(work, name, reader):
    if reader != 'A':
        raise SystemExit('Claude is A')
    base.claude(work, name, reader)


def post(work, name):
    sent, row = begin(work, name, 'C')
    for i, m in enumerate(packets.messages(sent.decode())):
        new(f'{work}/slack/{name}.{row["try"]}/{i:02}.txt', m.encode())
    print(f'post the first as a new thread and the others under it, in order: {work}/slack/{name}.{row["try"]}/\nThen John gives Kimi this, in a new chat, with the address of the thread:\n')
    print(packets.PROMPT.format(items=len(packets.asked(sent.decode()))))


def thread(work, name, found):
    here, x = f'{name}_C', json.loads(data(found))
    k = 2 if os.path.exists(f'{work}/receipts/{here}.try2.json') else 1
    if any(os.path.exists(f'{work}/receipts/{here}{e}.json') for e in ('', '.bad' if k == 1 else '.bad2')):
        raise SystemExit(f'{name} is filed already')
    if set(x) != SAID or not all(isinstance(v, str) and v for v in x.values()) or x['attest'] != packets.SLACK_SESSION or any(not x[v].startswith(packets.SELF) for v in ('version', 'model')):
        raise SystemExit(f'the file needs exactly {sorted(SAID)}, and what it says must be true')
    row, sent, how = json.loads(data(f'{work}/receipts/{here}.try{k}.json')), data(f'{work}/packets/{name}.txt').decode(), json.loads(data(f'{work}/setup/kimi.json'))
    log, reply, told = data(x.pop('log_file')), data(x.pop('reply_file')).decode(), data(x.pop('told_file'))
    try:
        if not told.strip() or x['session'].replace('.', '') not in x['address']:
            raise ValueError('not what the reader said about itself, or the address of another thread')
        if row['sent'] != packets.sha(sent) or read_thread(log.decode(), sent, how) != (reply.strip(), x['session']):
            raise ValueError('another packet, reply or thread')
    except (ValueError, KeyError) as e:
        stop(work, f'{here}: {e}')
    first = f'{work}/receipts/{here}.bad.json'
    fine = packets.answers(reply, packets.asked(sent)) is not None
    end = '' if fine else '.bad' if k == 1 else '.bad2'
    new(f'{work}/logs/{here}{end}.log', log)
    new(f'{work}/logs/{here}{end}.told.txt', told)
    new(f'{work}/replies/{here}{end}.txt', reply.encode())
    new(f'{work}/receipts/{here}{end}.json', {**x, **row, 'told': packets.sha(told), 'program': 'kimi', 'tools_offered': packets.NOT_SHOWN, 'tool_calls': packets.NOT_SHOWN, 'reply': packets.sha(reply), 'log': packets.sha(log), 'first_try': packets.sha(data(first)) if k == 2 else None})
    print(here, 'filed' if fine else 'NOT in the right form' + (': once more, in a new thread' if k == 1 else ' twice: ask first'))


if __name__ == '__main__':
    {'check': base.check, 'setup': setup, 'claude': claude, 'send': base.send, 'file': base.file, 'post': post, 'thread': thread}[sys.argv[1]](*sys.argv[2:])
