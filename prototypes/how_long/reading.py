#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""One packet, one new session. Only Python's own library is needed. READING.md has the steps.

    python3 reading.py check WORK                     the packets are the frozen ones, by hash
    python3 reading.py claude WORK q000 A             runs Claude Code without tools, notes or settings, and files what it gives
    python3 reading.py file WORK q000 B said.json     files a reply that another program gave; said.json has what the receipt asks for

WORK has packets/. This adds replies/, receipts/ and logs/. Logs hold account details and stay on the machine. No answer is printed."""
import datetime
import json
import os
import subprocess
import sys
import tempfile

import packets

CLAUDE = ['claude', '-p', '--safe-mode', '--tools', '', '--strict-mcp-config', '--setting-sources', '', '--disable-slash-commands',
          '--system-prompt', 'You answer what the message asks.', '--output-format', 'stream-json', '--verbose']


def data(path):
    with open(path, 'rb') as f:
        return f.read()


def frozen():
    with open(f'{packets.HERE}/frozen.json') as f:
        return json.load(f)['raw']


def check(work):
    """The packets that a reader may get. Those for the third reader aren't frozen: result.py makes them and checks them again."""
    was = {k[8:]: v for k, v in frozen().items() if k.startswith('packets/')}
    there = {f: packets.sha(data(f'{work}/packets/{f}')) for f in os.listdir(f'{work}/packets') if not f.startswith('t')}
    if was != there:
        raise SystemExit('the packets are not the frozen ones')
    print(len(was), 'packets, as frozen')


def read_log(log):
    """What Claude Code's own event log says about its session: (reply, parts of the receipt)."""
    events = [json.loads(x) for x in log.decode().splitlines() if x.strip()]
    starts, ends = [e for e in events if e.get('subtype') == 'init'], [e for e in events if e.get('type') == 'result']
    if len(starts) != 1 or len(ends) != 1 or ends[0].get('is_error') or not isinstance(ends[0].get('result'), str):
        raise SystemExit('the log is not whole')
    first, last = starts[0], ends[0]
    if first['tools'] or first['mcp_servers'] or any(first.get(k) for k in ('slash_commands', 'skills')) or any(x.get('path') != 'builtin' for x in first.get('plugins', [])):
        raise SystemExit('the session was given tools or the like: stop, and ask')
    calls = sum(c.get('type') in ('tool_use', 'server_tool_use') for e in events if e.get('type') == 'assistant' for c in e['message']['content'])
    if len({e['session_id'] for e in events if 'session_id' in e}) != 1:
        raise SystemExit('more than one session in the log')
    return last['result'], {'version': first['claude_code_version'], 'model': first['model'], 'session': first['session_id'], 'tools_offered': 0, 'tool_calls': calls}


def put(work, name, reader, reply, log, said):
    """Files one try. The first reply in a wrong form is kept as .bad.txt, and the packet may go to one more new session. Nothing else allows a second try."""
    sent = data(f'{work}/packets/{name}.txt')
    for d in ('replies', 'receipts', 'logs'):
        os.makedirs(f'{work}/{d}', exist_ok=True)
    here, bad = f'{name}_{reader}', f'{work}/receipts/{name}_{reader}.bad.json'
    first = json.loads(data(bad)) if os.path.exists(bad) else None
    row = {'packet': name, 'reader': reader, 'program': packets.READERS[reader], 'sent': packets.sha(sent), 'reply': packets.sha(reply), 'log': packets.sha(log),
           'first_try': first and {k: first[k] for k in ('session', 'reply', 'log', 'tool_calls')}, **said}
    if set(row) != packets.RECEIPT:
        raise SystemExit(f'the receipt needs {sorted(set(row) ^ packets.RECEIPT)}')
    fine = packets.answers(reply, packets.asked(sent.decode())) is not None
    end = '' if fine else '.bad' if first is None else '.bad2'
    for path, what in ((f'replies/{here}{end}.txt', reply.encode()), (f'logs/{here}{end}.log', log), (f'receipts/{here}{end}.json', json.dumps(row, indent=1).encode())):
        with open(f'{work}/{path}', 'xb') as f:
            f.write(what)
    if row['tool_calls']:
        raise SystemExit(f'{here}: a tool was asked for. This reader stops here, with no second try')
    print(here, 'filed' if fine else 'NOT in the right form' + (': once more, in a new session' if first is None else ' twice: stop, and ask'))


def may(work, name, reader):
    """A reader's packet is sent once, and once more only after a reply in a wrong form."""
    here = f'{work}/receipts/{name}_{reader}'
    if os.path.exists(f'{work}/logs/{name}_{reader}.failed.log'):
        raise SystemExit(f'{name} failed for {reader}: ask before anything else')
    if os.path.exists(f'{here}.json') or os.path.exists(f'{here}.bad2.json') or os.path.exists(f'{here}.bad.json') and json.loads(data(f'{here}.bad.json'))['tool_calls']:
        raise SystemExit(f'{name} went to {reader} already')


def claude(work, name, reader):
    may(work, name, reader)
    started = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')
    with tempfile.TemporaryDirectory() as empty:
        p = subprocess.run(CLAUDE, input=data(f'{work}/packets/{name}.txt'), cwd=empty, capture_output=True, timeout=1800)
    try:
        if p.returncode:
            raise SystemExit(f'the program stopped: {p.stderr.decode()[-500:]}')
        reply, said = read_log(p.stdout)
    except BaseException:
        os.makedirs(f'{work}/logs', exist_ok=True)
        with open(f'{work}/logs/{name}_{reader}.failed.log', 'xb') as f:
            f.write(p.stdout + p.stderr)
        raise
    put(work, name, reader, reply, p.stdout, {'started': started, 'also_given': "the account's email address and the date, by the program", **said})


def file(work, name, reader, said):
    """said.json: reply_file, log_file, version, model, session, started, tools_offered, tool_calls, also_given"""
    may(work, name, reader)
    x = json.loads(data(said))
    put(work, name, reader, data(x.pop('reply_file')).decode(), data(x.pop('log_file')), x)


if __name__ == '__main__':
    {'check': check, 'claude': claude, 'file': file}[sys.argv[1]](*sys.argv[2:])
