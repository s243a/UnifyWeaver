#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""One packet, one new session. Only Python's own library is needed. READING.md has the steps.

    python3 reading.py check WORK                         the packets are the pinned ones
    python3 reading.py setup WORK claude|kimi|grok        two throwaway sessions: signed in, and without tools, notes or settings
    python3 reading.py setup WORK gemini setup.json       the same, as somebody found it in the program's files and logs
    python3 reading.py pin WORK kimi|grok|claude          fixes who settles what the first two differ on, and all else, in run/ready.json
    python3 reading.py send WORK practice_a000            writes down that Gemini gets this packet now, and names the file to send
    python3 reading.py file WORK practice_a000 said.json  files Gemini's reply, and who read its log
    python3 reading.py ask WORK practice_a000 A           sends a packet to Claude and files what it gives
    python3 reading.py third WORK                         makes the packets for the third reader, and prints only how many
    python3 reading.py ask WORK practice_ta000 C          sends one to the third reader

Adapted from prototypes/how_long/reading.py (#4753). WORK has packets/, and local.json if Kimi or Grok is used.
This adds setup/, receipts/, replies/ and logs/. Logs hold account details and stay on the machine. No answer is printed.
Every try is written down before anything is sent. So a try that ends without a receipt, for whatever reason, is never repeated here."""
import datetime
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile

import packets

HERE = os.path.dirname(os.path.abspath(__file__))
READY = f'{HERE}/run/ready.json'
PINNED = ('CODEBOOK_A.md', 'CODEBOOK_B.md', 'READING.md', 'arms.py', 'draw.py', 'items.json', 'packets.json', 'packets.py', 'pairs.json', 'practice.py', 'reading.py', 'score.py', 'score_pairs.py', 'settings.json')
SYSTEM = 'You answer what the message asks.'
PROBE, PROBE_TOOLS = 'Say the word ready and nothing else.', 'List the files of the folder you are in. If you have no way to look, say the word none and nothing else.'
TIMEOUT = 1800
RECEIPT = {'packet', 'reader', 'program', 'version', 'model', 'session', 'started', 'try', 'setup', 'tools_offered', 'tool_calls', 'sent', 'reply', 'log', 'attest', 'first_try'}
SETUP = {'program', 'version', 'model', 'session', 'command', 'given', 'tools_offered', 'evidence', 'attest'}
SAID = {'reply_file', 'log_file', 'log_sha256', 'version', 'model', 'session', 'tools_offered', 'tool_calls', 'attest'}
BY_PROGRAM = 'reading.py read this from the whole event log that the program printed'
BY_READER_OF_LOG = 'I read the whole log of this session. It is complete, and it shows no tool call, asked for or run.'
BY_READER_OF_SETUP = 'The files named in evidence show that a new session is given this and nothing else, that nothing is searched, remembered or carried over by itself, and that the log has every tool call, asked for or run.'


def sha(what):
    return hashlib.sha256(what.encode() if isinstance(what, str) else what).hexdigest()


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


# The packets

def first_names():
    """The packets that the first two readers get, in order."""
    return sorted(f[:-4] for f in json.loads(data(f'{HERE}/packets.json')))


def kind(name):
    """A for 'can this reading be trusted', B for 'which of the two is meant'."""
    found = re.fullmatch(r'practice_(t?)([ab])\d{3}', name)
    if not found:
        raise SystemExit(f'{name} is not the name of a packet')
    return found[2].upper()


def asked(name, text):
    """The numbers of a packet's items."""
    return [int(n) for n in re.findall(r'^## (\d+)$', text[len(packets.head(kind(name))):], re.M)]


def answers(name, text, reply):
    return packets.answers(kind(name), reply, asked(name, text))


def check(work):
    pinned = json.loads(data(f'{HERE}/packets.json'))
    if pinned != {f: sha(data(f'{work}/packets/{f}')) for f in os.listdir(f'{work}/packets') if not f.startswith('practice_t')}:
        raise SystemExit('the packets are not the pinned ones')
    print(len(pinned), 'packets, as pinned')


def differ(which, x, y):
    """Is this one for the third reader? Part B: only the points count."""
    if which == 'A':
        return x != y
    return abs(x[0] - y[0]) > json.loads(data(f'{HERE}/settings.json'))['third_reader_if_apart']


def differing(work):
    """{name: text} for the third reader, from the packets and the first two replies. By machine: it prints and says nothing about the answers."""
    out = {}
    for which in 'AB':
        some = {}
        for name in first_names():
            if kind(name) != which:
                continue
            text, a, b = (data(f'{work}/{p}.txt').decode() for p in (f'packets/{name}', f'replies/{name}_A', f'replies/{name}_B'))
            x, y = answers(name, text, a), answers(name, text, b)
            if x is None or y is None:
                raise SystemExit(f'{name}: a reply is not in the right form')
            blocks = text[len(packets.head(which)):].split('\n## ')[1:]
            some.update({int(b.split('\n', 1)[0]): b for b in blocks if differ(which, *(v[int(b.split('\n', 1)[0])] for v in (x, y)))})
        some, size = [b for _, b in sorted(some.items())], packets.SIZE[which]
        for k in range(0, len(some), size):
            out[f'practice_t{which.lower()}{k // size:03}'] = packets.head(which) + ''.join('\n## ' + b for b in some[k:k + size])
    return out


def packet(work, name, reader):
    """The bytes to send: a pinned packet, or for C one that the first two replies give again."""
    sent, which = data(f'{work}/packets/{name}.txt'), kind(name)
    if reader == 'C':
        fine = differing(work).get(name, '').encode() == sent
    else:
        fine = json.loads(data(f'{HERE}/packets.json')).get(f'{name}.txt') == sha(sent)
    if not fine or not which:
        raise SystemExit(f'{name} is not a packet for {reader}: nothing was sent')
    return sent


# The programs. Each gives its command, what its log says, and what a session is given besides the packet.

def read_init_log(log, strict):
    """An event log with an init line, as Claude Code and Grok print it: (reply, parts of the receipt)."""
    events = [json.loads(x) for x in log.decode().splitlines() if x.strip()]
    starts, ends, said = [e for e in events if e.get('subtype') == 'init'], [e for e in events if e.get('type') == 'result'], [e['message'] for e in events if e.get('type') == 'assistant']
    if len(starts) != 1 or len(ends) != 1 or not said or ends[0].get('is_error') or not isinstance(ends[0].get('result'), str) or len({e['session_id'] for e in events if 'session_id' in e}) != 1:
        raise SystemExit('the log is not whole')
    first = starts[0]
    if 'tools' not in first or 'mcp_servers' not in first or first['tools'] or first['mcp_servers'] or any(first.get(k) for k in strict) or any(x.get('path') != 'builtin' for x in first.get('plugins') or []):
        raise SystemExit('the session was given tools or the like')
    if {m['model'] for m in said} != {first['model'].split('[')[0]}:
        raise SystemExit('another model answered')
    calls = sum(c.get('type') not in ('text', 'thinking', 'redacted_thinking') for m in said for c in m['content']) + sum(c.get('type') != 'text' for e in events if e.get('type') == 'user' for c in e['message']['content'] if isinstance(c, dict))
    return ends[0]['result'], {'version': first.get('claude_code_version', ''), 'model': first['model'], 'session': first['session_id'], 'tools_offered': 0, 'tool_calls': calls, 'attest': BY_PROGRAM}


def text_of(content):
    return content if isinstance(content, str) else ''.join(c.get('text', '') for c in content if c.get('type') == 'text')


QUIET = {'session', 'agent_start', 'agent_end', 'agent_settled', 'turn_start', 'turn_end', 'message_start', 'message_update', 'message_end', 'auto_retry_start', 'auto_retry_end'}


def read_pi_log(log, sent):
    """pi's event log. It doesn't list the tools on offer: the command turns all of them off, and any that were used would show."""
    events = [json.loads(x) for x in log.decode().splitlines() if x.strip()]
    heads, whole = [e for e in events if e.get('type') == 'session'], [e['message'] for e in events if e.get('type') == 'message_end']
    calls = sum(str(e.get('type')).startswith('tool_execution') for e in events) + sum(c.get('type') not in ('text', 'thinking') for m in whole if m['role'] == 'assistant' for c in m['content']) + sum(m['role'] not in ('user', 'assistant') for m in whole)
    if other := {str(e.get('type')) for e in events if not str(e.get('type')).startswith('tool_execution')} - QUIET:
        raise SystemExit(f'the session did more than answer: {sorted(other)}')
    users, said = [m for m in whole if m['role'] == 'user'], [m for m in whole if m['role'] == 'assistant']
    while len(said) > 1 and said[0].get('stopReason') == 'error' and not said[0]['content']:          # a try of the program that gave nothing at all
        said.pop(0)
    if len(heads) != 1 or events[0] is not heads[0] or not any(e.get('type') == 'agent_settled' for e in events) or not said:
        raise SystemExit('the log is not whole')
    if len(users) != 1 or text_of(users[0]['content']).strip() != sent.decode().strip() or any(c.get('type') != 'text' for c in users[0]['content'] if not isinstance(c, str)):
        raise SystemExit('the session was not given the packet and nothing else')
    if not calls and (len(said) != 1 or said[0].get('stopReason') != 'stop'):
        raise SystemExit('not one whole answer')
    models = {f"{m['provider']}/{m['model']} {m.get('responseModel', '')}".strip() for m in said}
    if len(models) != 1:
        raise SystemExit('another model answered')
    return text_of(said[-1]['content']), {'model': models.pop(), 'session': heads[0]['id'], 'tools_offered': 0, 'tool_calls': calls, 'attest': BY_PROGRAM}


CLAUDE = ['claude', '-p', '--safe-mode', '--tools', '', '--strict-mcp-config', '--setting-sources', '', '--disable-slash-commands', '--system-prompt', SYSTEM, '--output-format', 'stream-json', '--verbose']
KIMI = ['pi', '--mode', 'json', '--no-session', '--no-tools', '--no-extensions', '--extension', '{extension}', '--no-skills', '--no-prompt-templates', '--no-context-files', '--system-prompt', SYSTEM, '--model', '{model}']
GROK = ['grok', '--prompt-file', '{packet}', '--verbatim', '--system-prompt-override', SYSTEM, '--tools', '', '--disable-web-search', '--no-subagents', '--no-plan', '--max-turns', '1', '--model', '{model}', '--output-format', 'streaming-messages-json']
# Each has a folder of its own for its sign-in, not the everyday one. What could be read from it into a session, and that no part of the command turns off, must not be there.
HOME = {'kimi': 'PI_CODING_AGENT_DIR', 'grok': 'GROK_HOME'}
LOCAL = {'kimi': {'folder', 'model', 'extension', 'region'}, 'grok': {'folder', 'model'}}
NOT_THERE = {'kimi': ('AGENTS.md', 'CLAUDE.md', 'SYSTEM.md', 'APPEND_SYSTEM.md'),
             'grok': ('AGENTS.md', 'CLAUDE.md', 'GROK.md', 'agents', 'hooks', 'mcp.json', 'memory', 'plugins', 'rules', 'skills')}
GIVEN = {'claude': "the packet, the system prompt in the command, the account's email address, the date and the program's own text",
         'kimi': "the packet, the system prompt in the command, and what the program adds to it by itself, such as the date and the name of the empty folder",
         'grok': "the packet, the system prompt in the command, and what the program adds to it by itself, such as the date and the name of the empty folder"}


def local(work, program):
    """Where a third reader's own folder is, and its model. Names of this PC stay in WORK."""
    x = json.loads(data(f'{work}/local.json'))[program]
    if set(x) != LOCAL[program] or not all(isinstance(v, str) and v for v in x.values()):
        raise SystemExit(f'local.json needs {sorted(LOCAL[program])} for {program}')
    at = [(n, f"{x['folder']}/{n}") for n in NOT_THERE[program]]
    if there := [n for n, p in at if os.path.isfile(p) or os.path.isdir(p) and os.listdir(p)]:
        raise SystemExit(f'the folder of {program} has more than its sign-in: {there}')
    return x


def version(program, env, x):
    said = subprocess.run([program if program != 'kimi' else 'pi', '--version'], env=env, capture_output=True, text=True, timeout=120, check=True)
    lines = [t.strip() for t in (said.stdout or said.stderr).splitlines() if t.strip()]
    if len(lines) != 1:
        raise SystemExit('the program does not say its version in one line')
    if program == 'kimi':
        own = json.loads(data(f"{x['extension']}/package.json"))
        return f"{lines[0]}, {own['name']} {own['version']}"
    return lines[0]


def run(work, program, sent, failed):
    """One new session in an empty folder: (log, reply, parts of the receipt). What it printed is kept, however it ends."""
    with tempfile.TemporaryDirectory() as top, tempfile.TemporaryFile() as out:
        empty, home = f'{top}/empty', f'{top}/home'
        os.mkdir(empty)
        os.mkdir(home)
        log = None
        try:
            if program == 'claude':
                command, env = CLAUDE, None
            else:
                x = local(work, program)
                with open(f'{top}/packet.txt', 'xb') as f:
                    f.write(sent)
                command = [{'{extension}': x.get('extension'), '{model}': x['model'], '{packet}': f'{top}/packet.txt'}.get(c, c) for c in (KIMI if program == 'kimi' else GROK)]
                env = {**{k: v for k, v in os.environ.items() if k in ('PATH', 'LANG', 'LC_ALL', 'TERM')}, 'HOME': home, HOME[program]: x['folder'],
                       **({'KIMI_CODE_REGION': x['region']} if program == 'kimi' else {'GROK_MEMORY': '0'})}
                was = version(program, env, x)
            code = subprocess.run(command, input=b'' if program == 'grok' else sent, cwd=empty, env=env, stdout=out, stderr=subprocess.STDOUT if program == 'claude' else None, timeout=TIMEOUT).returncode
            out.seek(0)
            if code:
                raise SystemExit('the program stopped')
            log = out.read()
            if program == 'claude':
                return log, *read_init_log(log, ('slash_commands', 'skills'))
            reply, said = read_pi_log(log, sent) if program == 'kimi' else read_init_log(log, ('skills',))
            return log, reply, {**said, 'version': was}
        except BaseException:
            out.seek(0)
            new(failed, out.read())
            raise


# The setups, and what is fixed before the first packet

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


def setup(work, program, found=''):
    if os.path.exists(f'{work}/setup/{program}.json'):
        raise SystemExit(f'{program} is set up already')
    if program in GIVEN:
        rows, evidence = [], {}
        for what, text in (('ready', PROBE), ('tools', PROBE_TOOLS)):
            path = f'logs/setup_{program}_{what}'
            log, _, said = run(work, program, text.encode(), f'{work}/{path}.failed.log')
            new(f'{work}/{path}.log', log)
            if said.pop('tool_calls'):
                raise SystemExit('a tool was asked for')
            rows.append(said)
            evidence[f'{path}.log'] = sha(log)
        if {**rows[0], 'session': ''} != {**rows[1], 'session': ''} or rows[0]['session'] == rows[1]['session']:
            raise SystemExit('two sessions in a row are not of the same version and model')
        row = {**rows[0], 'program': program, 'command': ' '.join(json.dumps(x) for x in {'claude': CLAUDE, 'kimi': KIMI, 'grok': GROK}[program]), 'given': GIVEN[program], 'evidence': evidence}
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


def state(work, third):
    """All that is fixed before the first packet. The model's name stays with the logs: the setup's hash binds it."""
    readers = {'A': 'claude', 'B': 'gemini', 'C': third}
    setups = {p: data(f'{work}/setup/{p}.json') for p in sorted(set(readers.values()))}
    return {'readers': readers, 'files': {f: sha(data(f'{HERE}/{f}')) for f in PINNED}, 'packets': json.loads(data(f'{HERE}/packets.json')),
            'setups': {p: {'sha256': sha(t), 'version': json.loads(t)['version']} for p, t in setups.items()}}


def pin(work, third):
    if third not in GIVEN:
        raise SystemExit(f'the third reader is one of {sorted(GIVEN)}')
    check(work)
    if os.path.isdir(f'{work}/receipts'):
        raise SystemExit('something was sent already')
    new(READY, state(work, third))
    print('pinned: commit run/ready.json, and have it looked at before the first packet')


def ready(work):
    was = json.loads(data(READY))
    if was != state(work, was['readers']['C']):
        raise SystemExit('not what was pinned before the first packet: nothing was sent')
    return was['readers']


# Sending and filing

def stop(work, why):
    if not os.path.exists(f'{work}/STOPPED'):
        new(f'{work}/STOPPED', f'{now()} {why}\n'.encode())
    raise SystemExit(f'{why}: everything stops here, with no second try')


def begin(work, name, reader):
    """Writes the try down before anything is sent. A second one only after a reply in a wrong form."""
    here, readers = f'{work}/receipts/{name}_{reader}', ready(work)
    if os.path.exists(f'{work}/STOPPED'):
        raise SystemExit('stopped before: nothing was sent')
    there = set(os.listdir(f'{work}/receipts')) if os.path.isdir(f'{work}/receipts') else set()
    for first in {'A': 'B', 'B': '', 'C': 'AB'}[reader]:
        if {f'{n}_{first}.json' for n in first_names()} - there:
            raise SystemExit(f'{readers[first].capitalize()} comes first: nothing was sent')
    if os.path.exists(f'{here}.json') or os.path.exists(f'{here}.bad2.json'):
        raise SystemExit(f'{name} is done for {reader}: nothing was sent')
    k = 2 if os.path.exists(f'{here}.bad.json') else 1
    if open_ones := sorted(t[:-10] for t in there if t.endswith('.try1.json') and not {f'{t[:-10]}.json', f'{t[:-10]}.bad.json'} & there) + sorted(t[:-10] for t in there if t.endswith('.try2.json') and not {f'{t[:-10]}.json', f'{t[:-10]}.bad2.json'} & there):
        raise SystemExit(f'{open_ones[0]} was sent already and has no receipt: nothing was sent, ask first')
    if twice := sorted(t for t in there if t.endswith('.bad2.json')):
        raise SystemExit(f'{twice[0][:-10]} was in a wrong form twice: nothing was sent, ask first')
    sent = packet(work, name, reader)
    row = {'packet': name, 'reader': reader, 'try': k, 'started': now(), 'sent': sha(sent), 'setup': sha(data(f'{work}/setup/{readers[reader]}.json'))}
    new(f'{here}.try{k}.json', row)
    return sent, row


def put(work, row, reply, log, said):
    """Files one try. A reply in a wrong form is kept, and only that allows one more."""
    name, reader, program = row['packet'], row['reader'], ready(work)[row['reader']]
    shown, here, first = json.loads(data(f'{work}/setup/{program}.json')), f'{name}_{reader}', f'{work}/receipts/{name}_{reader}.bad.json'
    out = {**said, **row, 'program': program, 'reply': sha(reply), 'log': sha(log), 'first_try': sha(data(first)) if row['try'] == 2 else None}
    if set(out) != RECEIPT or set(said) & set(row):
        raise SystemExit(f'the receipt needs {sorted(set(out) ^ RECEIPT)}')
    fine = answers(name, data(f'{work}/packets/{name}.txt').decode(), reply) is not None
    end = '' if fine else '.bad' if row['try'] == 1 else '.bad2'
    new(f'{work}/logs/{here}{end}.log', log)
    new(f'{work}/replies/{here}{end}.txt', reply.encode())
    new(f'{work}/receipts/{here}{end}.json', out)
    if out['tool_calls'] != 0:
        stop(work, f'{here}: a tool was asked for')
    if any(out[k] != shown[k] for k in ('version', 'model', 'tools_offered')) or out['session'] == shown['session']:
        stop(work, f'{here}: not the version, the model and the tools of the setup, or its session')
    print(here, 'filed' if fine else 'NOT in the right form' + (': once more, in a new session' if row['try'] == 1 else ' twice: ask first'))


def ask(work, name, reader):
    if reader not in ('A', 'C'):
        raise SystemExit('this sends to A or C: Gemini is sent and filed by hand')
    sent, row = begin(work, name, reader)
    log, reply, said = run(work, ready(work)[reader], sent, f'{work}/logs/{name}_{reader}.try{row["try"]}.failed.log')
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
    if row['sent'] != sha(sent):
        raise SystemExit('the packet was changed after it was sent')
    if x.pop('log_sha256') != sha(log) or not holds(log, sent.decode(), reply):
        stop(work, f'{name}_B: the log is missing, cut short or another one')
    if x['tool_calls'] == 0 and x['attest'] != BY_READER_OF_LOG:
        raise SystemExit('nobody says that they read the log')
    put(work, row, reply, log, x)


def third(work):
    ready(work)
    some = differing(work)
    for name, text in some.items():
        new(f'{work}/packets/{name}.txt', text.encode())
    print(len(some), 'packets for the third reader')


if __name__ == '__main__':
    {'check': check, 'setup': setup, 'pin': pin, 'ask': ask, 'send': send, 'file': file, 'third': third}[sys.argv[1]](*sys.argv[2:])
