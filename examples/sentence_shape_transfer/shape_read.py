#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""One packet, one new session. Only Python's own library is needed. READING.md has the steps.

After prototypes/how_long/reading.py (draft #4753), which dot reviewed; only the packets, the form of a reply and the names differ.

    python3 shape_read.py check WORK                    the packets are the pinned ones, by hash
    python3 shape_read.py setup WORK gemini setup.json  Gemini's setup, as somebody found it in the program's files and logs
    python3 shape_read.py setup WORK claude             a throwaway session: signed in, without tools, notes or settings
    python3 shape_read.py send WORK shapes1             writes down that Gemini gets this packet now, and prints the file to send
    python3 shape_read.py file WORK shapes1 said.json   files Gemini's reply, and who read its log
    python3 shape_read.py claude WORK shapes1           sends a packet to Claude Code and files what it gives

WORK has packets/. This adds setup/, receipts/, replies/ and logs/. Logs hold account details and stay on the machine. No answer is printed.
Every try is written down before anything is sent. So a try that ends without a receipt, for whatever reason, is never repeated here."""
import datetime
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
READERS = ('gemini', 'claude')
RECEIPT = {'packet', 'reader', 'version', 'model', 'session', 'started', 'try', 'setup', 'tools_offered', 'tool_calls', 'sent', 'reply', 'log', 'attest', 'first_try'}
SETUP = {'program', 'version', 'model', 'session', 'command', 'given', 'tools_offered', 'evidence', 'attest'}
BY_PROGRAM = 'shape_read.py read this from the whole event log that the program printed'
BY_READER_OF_LOG = 'I read the whole log of this session. It is complete, and it shows no tool call, asked for or run.'
BY_READER_OF_SETUP = 'The files named in evidence show that a new session is given this and nothing else, that nothing is searched, remembered or carried over by itself, and that the log has every tool call, asked for or run.'
HEAD = 'n,who,natural,note'
CLAUDE = ['claude', '-p', '--safe-mode', '--tools', '', '--strict-mcp-config', '--setting-sources', '', '--disable-slash-commands',
          '--system-prompt', 'You answer what the message asks.', '--output-format', 'stream-json', '--verbose']
PROBE, TIMEOUT = 'Say the word ready and nothing else.', 1800
GIVEN = "the packet, the system prompt in the command, the account's email address, the date and the program's own text"
SAID = {'reply_file', 'log_file', 'log_sha256', 'version', 'model', 'session', 'tools_offered', 'tool_calls', 'attest'}


def sha(x):
    return hashlib.sha256(x.encode() if isinstance(x, str) else x).hexdigest()


def rows(packet):
    """How many rows a packet has."""
    return int(packet.rsplit('\n', 2)[1].split(',', 1)[0])


def answers(reply, n):
    """[(who, natural, note)], or None if the reply isn't the whole table, in order, and nothing else. It never says what an answer was."""
    lines = [x.strip() for x in reply.strip().splitlines()]
    if len(lines) > 2 and lines[0] in ('```', '```csv') and lines[-1] == '```':           # one code block around it is fine
        lines = lines[1:-1]
    said = [re.fullmatch(r'(\d+),(A|B|T),(yes|awkward|no),?(.*)', x) for x in lines[1:]]
    if not lines or lines[0] != HEAD or not all(said) or [int(m[1]) for m in said] != list(range(1, n + 1)):
        return None
    return [(m[2], m[3], m[4].strip()) for m in said]


def data(path):
    with open(path, 'rb') as f:
        return f.read()


def new(path, what):
    """Never over something that is there."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'xb') as f:
        f.write(what if isinstance(what, bytes) else (json.dumps(what, indent=1, sort_keys=True) + '\n').encode())
        f.flush()
        os.fsync(f.fileno())


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')


def pinned():
    with open(f'{HERE}/shape_packets_v1.json', encoding='utf-8') as f:
        return json.load(f)['files']


def check(work):
    """The packets that both readers get."""
    if {f'{n}.txt': h for n, h in pinned().items()} != {f: sha(data(f'{work}/packets/{f}')) for f in os.listdir(f'{work}/packets')}:
        raise SystemExit('the packets are not the pinned ones')
    print(len(pinned()), 'packets, as pinned')


def packet(work, name):
    """The bytes to send, or nothing."""
    sent = data(f'{work}/packets/{name}.txt')
    if pinned().get(name) != sha(sent):
        raise SystemExit(f'{name} is not a pinned packet: nothing was sent')
    return sent


def stop(work, why):
    if not os.path.exists(f'{work}/STOPPED'):
        new(f'{work}/STOPPED', f'{now()} {why}\n'.encode())
    raise SystemExit(f'{why}: everything stops here, with no second try')


def begin(work, name, reader):
    """Writes the try down before anything is sent. A second one only after a reply in a wrong form."""
    here = f'{work}/receipts/{name}_{reader}'
    if os.path.exists(f'{work}/STOPPED'):
        raise SystemExit('stopped before: nothing was sent')
    if reader != 'gemini' and {f'{n}_gemini.json' for n in pinned()} - set(os.listdir(f'{work}/receipts') if os.path.isdir(f'{work}/receipts') else []):
        raise SystemExit('Gemini comes first: nothing was sent')
    if os.path.exists(f'{here}.json') or os.path.exists(f'{here}.bad2.json'):
        raise SystemExit(f'{name} is done for {reader}: nothing was sent')
    k = 2 if os.path.exists(f'{here}.bad.json') else 1
    if os.path.exists(f'{here}.try{k}.json'):
        raise SystemExit(f'{name} went to {reader} already and has no receipt: nothing was sent, ask first')
    setup, sent = data(f'{work}/setup/{reader}.json'), packet(work, name)
    row = {'packet': name, 'reader': reader, 'try': k, 'started': now(), 'sent': sha(sent), 'setup': sha(setup)}
    new(f'{here}.try{k}.json', row)
    return sent, row


def put(work, row, reply, log, said):
    """Files one try. A reply in a wrong form is kept, and only that allows one more."""
    name, reader, setup = row['packet'], row['reader'], json.loads(data(f"{work}/setup/{row['reader']}.json"))
    here, first = f'{name}_{reader}', f'{work}/receipts/{name}_{reader}.bad.json'
    out = {**said, **row, 'reply': sha(reply), 'log': sha(log), 'first_try': sha(data(first)) if row['try'] == 2 else None}
    if set(out) != RECEIPT or set(said) & set(row):
        raise SystemExit(f'the receipt needs {sorted(set(out) ^ RECEIPT)}')
    fine = answers(reply, rows(packet(work, name).decode())) is not None
    end = '' if fine else '.bad' if row['try'] == 1 else '.bad2'
    new(f'{work}/logs/{here}{end}.log', log)
    new(f'{work}/replies/{here}{end}.txt', reply.encode())
    new(f'{work}/receipts/{here}{end}.json', out)
    if out['tool_calls'] != 0:
        stop(work, f'{here}: a tool was asked for')
    if any(out[k] != setup[k] for k in ('version', 'model', 'tools_offered')) or out['session'] == setup['session']:
        stop(work, f'{here}: not the version, the model and the tools of the setup, or its session')
    print(here, 'filed' if fine else 'NOT in the right form' + (': once more, in a new session' if row['try'] == 1 else ' twice: ask first'))


def read_log(log):
    """What Claude Code's own event log says about its session: (reply, parts of the receipt)."""
    events = [json.loads(x) for x in log.decode().splitlines() if x.strip()]
    starts, ends, said = [e for e in events if e.get('subtype') == 'init'], [e for e in events if e.get('type') == 'result'], [e['message'] for e in events if e.get('type') == 'assistant']
    if len(starts) != 1 or len(ends) != 1 or not said or ends[0].get('is_error') or not isinstance(ends[0].get('result'), str) or len({e['session_id'] for e in events if 'session_id' in e}) != 1:
        raise SystemExit('the log is not whole')
    first = starts[0]
    if first['tools'] or first['mcp_servers'] or any(first.get(k) for k in ('slash_commands', 'skills')) or any(x.get('path') != 'builtin' for x in first.get('plugins', [])):
        raise SystemExit('the session was given tools or the like')
    if {m['model'] for m in said} != {first['model'].split('[')[0]}:
        raise SystemExit('another model answered')
    calls = sum(c.get('type') not in ('text', 'thinking', 'redacted_thinking') for m in said for c in m['content'])
    return ends[0]['result'], {'version': first['claude_code_version'], 'model': first['model'], 'session': first['session_id'], 'tools_offered': 0, 'tool_calls': calls, 'attest': BY_PROGRAM}


def strings(value):
    if isinstance(value, str):
        yield value
    for v in value.values() if isinstance(value, dict) else value if isinstance(value, list) else ():
        yield from strings(v)


def holds(log, sent, reply):
    """Is this the log of a session that got this message and gave this reply? For any log of one JSON value a line."""
    try:
        every = [' '.join(t.split()) for x in log.decode().splitlines() if x.strip() for t in strings(json.loads(x))]
    except ValueError:
        return False
    return bool(reply.strip()) and all(any(' '.join(part.split()) in t for t in every) for part in (sent, reply))


def run(sent, log_path):
    """One new session in an empty folder. What it printed is kept, however it ends."""
    with tempfile.TemporaryDirectory() as empty, tempfile.TemporaryFile() as out:
        try:
            code = subprocess.run(CLAUDE, input=sent, cwd=empty, stdout=out, stderr=subprocess.STDOUT, timeout=TIMEOUT).returncode
            out.seek(0)
            if code:
                raise SystemExit('the program stopped')
            return out.read()
        except BaseException:
            out.seek(0)
            new(log_path, out.read())
            raise


def setup(work, program, found=''):
    if program == 'claude':
        log = run(PROBE.encode(), f'{work}/logs/setup_claude.failed.log')
        new(f'{work}/logs/setup_claude.log', log)
        _, said = read_log(log)
        if said.pop('tool_calls'):
            raise SystemExit('a tool was asked for')
        row = {**said, 'program': program, 'command': ' '.join(json.dumps(x) for x in CLAUDE), 'given': GIVEN, 'evidence': {'logs/setup_claude.log': sha(log)}}
    else:
        row = json.loads(data(found))
        probe = [data(row.pop(k, '')) for k in ('probe_log', 'probe_sent', 'probe_reply')]
        if not holds(probe[0], probe[1].decode(), probe[2].decode()):
            raise SystemExit('the log of the throwaway session does not hold its message and its reply, so no later log could be checked')
        if row.get('program') != program or program != 'gemini' or row.get('attest') != BY_READER_OF_SETUP or not row.get('evidence') or any(sha(data(p)) != h for p, h in row['evidence'].items()):
            raise SystemExit('not what shows the setup')
    if set(row) != SETUP or not all(isinstance(row[k], str) and row[k] for k in SETUP - {'tools_offered', 'evidence'}) or not isinstance(row['tools_offered'], int):
        raise SystemExit(f'the setup needs {sorted(SETUP)}')
    new(f'{work}/setup/{program}.json', row)
    print(program, 'is set up')


def claude(work, name):
    sent, row = begin(work, name, 'claude')
    path = f'{work}/logs/{name}_claude.try{row["try"]}.failed.log'
    log = run(sent, path)
    try:
        reply, said = read_log(log)
    except BaseException:
        new(path, log)
        raise
    put(work, row, reply, log, said)


def send(work, name):
    begin(work, name, 'gemini')
    print(f'send this file whole, as the only message of a new session: {work}/packets/{name}.txt')


def file(work, name, found):
    """Only Gemini's. Whoever files it has read the whole log, and says so for the log with this hash."""
    here, x = f'{work}/receipts/{name}_gemini', json.loads(data(found))
    k = 2 if os.path.exists(f'{here}.try2.json') else 1
    if any(os.path.exists(f'{here}{e}.json') for e in ('', '.bad' if k == 1 else '.bad2')):
        raise SystemExit(f'{name} is filed already')
    row = json.loads(data(f'{here}.try{k}.json'))
    if set(x) != SAID or any(not isinstance(x[i], int) or isinstance(x[i], bool) for i in ('tools_offered', 'tool_calls')) or not all(isinstance(x[i], str) and x[i] for i in SAID - {'tools_offered', 'tool_calls'}):
        raise SystemExit(f'the file needs exactly {sorted(SAID)}')
    log, reply, sent = data(x.pop('log_file')), data(x.pop('reply_file')).decode(), data(f'{work}/packets/{name}.txt')
    if row['sent'] != sha(sent):
        raise SystemExit('the packet was changed after it was sent')
    if x.pop('log_sha256') != sha(log) or not holds(log, sent.decode(), reply):
        stop(work, f'{name}_gemini: the log is missing, cut short or another one')
    if x['tool_calls'] == 0 and x['attest'] != BY_READER_OF_LOG:
        raise SystemExit('nobody says that they read the log')
    put(work, row, reply, log, x)


if __name__ == '__main__':
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    {'check': check, 'setup': setup, 'claude': claude, 'send': send, 'file': file}[sys.argv[1]](*sys.argv[2:])
