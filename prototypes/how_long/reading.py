#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""One packet, one new session. Only Python's own library is needed. READING.md has the steps.

    python3 reading.py check WORK                    the packets are the frozen ones, by hash
    python3 reading.py setup WORK claude             a throwaway session: signed in, without tools, notes or settings. Its version and model bind all others
    python3 reading.py setup WORK gemini setup.json  the same, as somebody found it in the program's files and logs
    python3 reading.py claude WORK q000 A            sends a packet to Claude Code and files what it gives; also C
    python3 reading.py send WORK q000                writes down that Gemini gets this packet now, and prints the file to send
    python3 reading.py file WORK q000 said.json      files Gemini's reply, and who read its log

WORK has packets/. This adds setup/, receipts/, replies/ and logs/. Logs hold account details and stay on the machine. No answer is printed.
Every try is written down before anything is sent. So a try that ends without a receipt, for whatever reason, is never repeated here."""
import datetime
import json
import os
import subprocess
import sys
import tempfile

import packets

CLAUDE = ['claude', '-p', '--safe-mode', '--tools', '', '--strict-mcp-config', '--setting-sources', '', '--disable-slash-commands',
          '--system-prompt', 'You answer what the message asks.', '--output-format', 'stream-json', '--verbose']
PROBE, TIMEOUT = 'Say the word ready and nothing else.', 1800
GIVEN = "the packet, the system prompt in the command, the account's email address, the date and the program's own text"
SAID = {'reply_file', 'log_file', 'log_sha256', 'version', 'model', 'session', 'tools_offered', 'tool_calls', 'attest'}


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


def frozen():
    with open(f'{packets.HERE}/frozen.json') as f:
        return {k[8:]: v for k, v in json.load(f)['raw'].items() if k.startswith('packets/')}


def check(work):
    """The packets that the first two readers get."""
    was = frozen()
    if was != {f: packets.sha(data(f'{work}/packets/{f}')) for f in os.listdir(f'{work}/packets') if not f.startswith('t')}:
        raise SystemExit('the packets are not the frozen ones')
    print(len(was), 'packets, as frozen')


def packet(work, name, reader):
    """The bytes to send: a frozen packet, or for C one that the first two replies give again."""
    sent = data(f'{work}/packets/{name}.txt')
    if reader == 'C':
        names = sorted(frozen())
        again = packets.differing(*([data(p.format(work, n[:-4])).decode() for n in names] for p in ('{}/packets/{}.txt', '{}/replies/{}_A.txt', '{}/replies/{}_B.txt')))
        fine = again.get(name, '').encode() == sent
    else:
        fine = frozen().get(f'{name}.txt') == packets.sha(sent)
    if not fine or not name.startswith('t' if reader == 'C' else 'q'):
        raise SystemExit(f'{name} is not a packet for {reader}: nothing was sent')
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
    if reader != 'B' and {f'{n[:-4]}_B.json' for n in frozen()} - set(os.listdir(f'{work}/receipts') if os.path.isdir(f'{work}/receipts') else []):
        raise SystemExit('Gemini comes first: nothing was sent')
    if os.path.exists(f'{here}.json') or os.path.exists(f'{here}.bad2.json'):
        raise SystemExit(f'{name} is done for {reader}: nothing was sent')
    k = 2 if os.path.exists(f'{here}.bad.json') else 1
    if os.path.exists(f'{here}.try{k}.json'):
        raise SystemExit(f'{name} went to {reader} already and has no receipt: nothing was sent, ask first')
    setup, sent = data(f'{work}/setup/{packets.READERS[reader]}.json'), packet(work, name, reader)
    row = {'packet': name, 'reader': reader, 'try': k, 'started': now(), 'sent': packets.sha(sent), 'setup': packets.sha(setup)}
    new(f'{here}.try{k}.json', row)
    return sent, row


def put(work, row, reply, log, said):
    """Files one try. A reply in a wrong form is kept, and only that allows one more."""
    name, reader, setup = row['packet'], row['reader'], json.loads(data(f"{work}/setup/{packets.READERS[row['reader']]}.json"))
    here, first = f'{name}_{reader}', f'{work}/receipts/{name}_{reader}.bad.json'
    out = {**said, **row, 'program': packets.READERS[reader], 'reply': packets.sha(reply), 'log': packets.sha(log), 'first_try': packets.sha(data(first)) if row['try'] == 2 else None}
    if set(out) != packets.RECEIPT or set(said) & set(row):
        raise SystemExit(f'the receipt needs {sorted(set(out) ^ packets.RECEIPT)}')
    fine = packets.answers(reply, packets.asked(data(f'{work}/packets/{name}.txt').decode())) is not None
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
    return ends[0]['result'], {'version': first['claude_code_version'], 'model': first['model'], 'session': first['session_id'], 'tools_offered': 0, 'tool_calls': calls, 'attest': packets.BY_PROGRAM}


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
        row = {**said, 'program': program, 'command': ' '.join(json.dumps(x) for x in CLAUDE), 'given': GIVEN, 'evidence': {'logs/setup_claude.log': packets.sha(log)}}
    else:
        row = json.loads(data(found))
        probe = [data(row.pop(k, '')) for k in ('probe_log', 'probe_sent', 'probe_reply')]
        if not holds(probe[0], probe[1].decode(), probe[2].decode()):
            raise SystemExit('the log of the throwaway session does not hold its message and its reply, so no later log could be checked')
        if row.get('program') != program or program != 'gemini' or row.get('attest') != packets.BY_READER_OF_SETUP or not row.get('evidence') or any(packets.sha(data(p)) != h for p, h in row['evidence'].items()):
            raise SystemExit('not what shows the setup')
    if set(row) != packets.SETUP or not all(isinstance(row[k], str) and row[k] for k in packets.SETUP - {'tools_offered', 'evidence'}) or not isinstance(row['tools_offered'], int):
        raise SystemExit(f'the setup needs {sorted(packets.SETUP)}')
    new(f'{work}/setup/{program}.json', row)
    print(program, 'is set up')


def claude(work, name, reader):
    if reader not in ('A', 'C'):
        raise SystemExit('Claude is A or C')
    sent, row = begin(work, name, reader)
    path = f'{work}/logs/{name}_{reader}.try{row["try"]}.failed.log'
    log = run(sent, path)
    try:
        reply, said = read_log(log)
    except BaseException:
        new(path, log)
        raise
    put(work, row, reply, log, said)


def send(work, name):
    begin(work, name, 'B')
    print(f'send this file whole, as the only message of a new session: {work}/packets/{name}.txt')


def file(work, name, found):
    """Only Gemini's. Whoever files it has read the whole log, and says so for the log with this hash."""
    here, x = f'{work}/receipts/{name}_B', json.loads(data(found))
    k = 2 if os.path.exists(f'{here}.try2.json') else 1
    if any(os.path.exists(f'{here}{e}.json') for e in ('', '.bad' if k == 1 else '.bad2')):
        raise SystemExit(f'{name} is filed already')
    row = json.loads(data(f'{here}.try{k}.json'))
    if set(x) != SAID or any(not isinstance(x[i], int) or isinstance(x[i], bool) for i in ('tools_offered', 'tool_calls')) or not all(isinstance(x[i], str) and x[i] for i in SAID - {'tools_offered', 'tool_calls'}):
        raise SystemExit(f'the file needs exactly {sorted(SAID)}')
    log, reply, sent = data(x.pop('log_file')), data(x.pop('reply_file')).decode(), data(f'{work}/packets/{name}.txt')
    if row['sent'] != packets.sha(sent):
        raise SystemExit('the packet was changed after it was sent')
    if x.pop('log_sha256') != packets.sha(log) or not holds(log, sent.decode(), reply):
        stop(work, f'{name}_B: the log is missing, cut short or another one')
    if x['tool_calls'] == 0 and x['attest'] != packets.BY_READER_OF_LOG:
        raise SystemExit('nobody says that they read the log')
    put(work, row, reply, log, x)


if __name__ == '__main__':
    {'check': check, 'setup': setup, 'claude': claude, 'send': send, 'file': file}[sys.argv[1]](*sys.argv[2:])
