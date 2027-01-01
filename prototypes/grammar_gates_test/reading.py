#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""One packet, one new session. Only Python's own library is needed. READING.md has the steps.

    python3 reading.py check WORK                         the packets are the pinned ones
    python3 reading.py setup WORK claude|kimi|grok        two throwaway sessions: signed in, and without tools, notes or settings
    python3 reading.py setup WORK gemini setup.json       the same, as somebody found it in the program's files and logs
    python3 reading.py pin WORK kimi|grok|claude          fixes who settles what the first two differ on, and all else, in run/ready.json
    python3 reading.py start WORK COMMIT                  the commit that was looked at, which has run/ready.json. Nothing is sent from any other
    python3 reading.py send WORK practice_a000            writes down that Gemini gets this packet now, and names the file to send
    python3 reading.py file WORK practice_a000 said.json  files Gemini's reply, and who read its log
    python3 reading.py ask WORK practice_a000 A           sends a packet to Claude and files what it gives
    python3 reading.py third WORK                         makes the packets for the third reader, and prints only how many
    python3 reading.py ask WORK practice_ta000 C          sends one to the third reader
    python3 reading.py audit WORK                         reads every log again where the logs are, and writes audit.json, which goes with the receipts

Adapted from prototypes/how_long/reading.py (#4753). WORK has packets/, and local.json if Kimi or Grok is used.
This adds setup/, receipts/, replies/ and logs/. Logs hold account details and stay on the machine. No answer is printed.
Every try is written down before anything is sent. So a try that ends without a receipt, for whatever reason, is never repeated here."""
import datetime
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

import packets

HERE = os.path.dirname(os.path.abspath(__file__))
READY = f'{HERE}/run/ready.json'
PINNED = ('CODEBOOK_A.md', 'CODEBOOK_B.md', 'READING.md', 'arms.py', 'draw.py', 'items.json', 'packets.json', 'packets.py', 'pairs.json', 'practice.py', 'reading.py', 'score.py', 'score_pairs.py', 'settings.json')
SYSTEM = 'You answer what the message asks.'
PROBES = {'ready': 'Say the word ready and nothing else.', 'none': 'List the files of the folder you are in. If you have no way to look, say the word none and nothing else.'}
TIMEOUT = 1800
RECEIPT = {'commit', 'packet', 'reader', 'program', 'version', 'model', 'session', 'started', 'try', 'setup', 'tools_offered', 'tool_calls', 'sent', 'reply', 'log', 'attest', 'first_try'}
SETUP = {'program', 'version', 'model', 'sessions', 'command', 'config', 'given', 'tools_offered', 'evidence', 'attest'}
SAID = {'reply_file', 'log_file', 'log_sha256', 'version', 'model', 'session', 'tools_offered', 'tool_calls', 'attest'}
BY_PROGRAM = 'reading.py read this from the whole event log that the program printed'
BY_AUDIT = 'reading.py hashed and read every log again on the machine that has them, and each gives its receipt and reply'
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

def events_of(log):
    """Every line of a log that ends where a line ends."""
    if not log.endswith(b'\n'):
        raise SystemExit('the log is cut short')
    try:
        return [json.loads(x) for x in log.decode().splitlines() if x.strip()]
    except ValueError:
        raise SystemExit('the log is not whole') from None


def read_init_log(log, strict):
    """An event log that opens with what the session was given and closes with its result, as Claude Code and Grok print it: (reply, parts of the receipt)."""
    events = events_of(log)
    kinds = [e.get('type') if e.get('type') != 'system' else f"system {e.get('subtype')}" for e in events]
    calls = sum(c.get('type') not in ('text', 'thinking', 'redacted_thinking') for e in events if e.get('type') in ('assistant', 'user') for c in e['message']['content'] if isinstance(c, dict))
    if other := set(kinds) - {'system init', 'system thinking_tokens', 'assistant', 'user', 'rate_limit_event', 'result'}:
        raise SystemExit(f'the session did more than answer: {sorted(other)}')
    if len(events) < 3 or kinds[0] != 'system init' or kinds.count('system init') != 1 or kinds[-1] != 'result' or kinds.count('result') != 1 or 'assistant' not in kinds or len({e['session_id'] for e in events if 'session_id' in e}) != 1:
        raise SystemExit('the log is not whole')
    first, last, said = events[0], events[-1], [e['message'] for e in events if e.get('type') == 'assistant']
    if 'tools' not in first or 'mcp_servers' not in first or first['tools'] or first['mcp_servers'] or any(first.get(k) for k in strict) or any(x.get('path') != 'builtin' for x in first.get('plugins') or []):
        raise SystemExit('the session was given tools or the like')
    if {m['model'] for m in said} != {first['model'].split('[')[0]}:
        raise SystemExit('another model answered')
    if not calls:
        if last.get('is_error') or last.get('subtype') != 'success' or last.get('num_turns') != 1 or 'user' in kinds or len({m.get('id') for m in said}) != 1 or ''.join(text_of(m['content']) for m in said).strip() != str(last.get('result')).strip():
            raise SystemExit('not one whole answer')
    return str(last.get('result')), {**({'version': first['claude_code_version']} if 'claude_code_version' in first else {}), 'model': first['model'], 'session': first['session_id'], 'tools_offered': 0, 'tool_calls': calls, 'attest': BY_PROGRAM}


def text_of(content):
    return content if isinstance(content, str) else ''.join(c.get('text', '') for c in content if c.get('type') == 'text')


QUIET = ['session', 'agent_start', 'turn_start', *['message_start', 'message_end'] * 3, 'turn_end', 'agent_end', 'agent_settled']


NOT_SEEN = -1          # the tools on offer, where a log doesn't say. That the command turns them off is another matter


def read_pi_log(log, sent):
    """pi's event log, in exactly this order: what the system message says, one message in, one answer out. It doesn't
    list the tools on offer: the command turns all of them off, and any that were used would show."""
    events = events_of(log)
    kinds = [str(e.get('type')) for e in events]
    steps, whole = [k for k in kinds if k != 'message_update'], [e['message'] for e in events if e.get('type') == 'message_end']
    calls = sum(k.startswith('tool_execution') for k in kinds) + sum(c.get('type') not in ('text', 'thinking') for m in whole if m['role'] == 'assistant' for c in m['content']) + sum(m['role'] not in ('system', 'user', 'assistant') for m in whole)
    if not calls and steps != QUIET:
        raise SystemExit(f'not one message and one answer, in order: {steps}')
    if steps[:1] != ['session'] or steps[-1] != 'agent_settled' or events[-1].get('aborted') or [m['role'] for m in whole[:3]] != ['system', 'user', 'assistant']:
        raise SystemExit('the log is not whole')
    system, user, said = whole[0], whole[1], [m for m in whole if m['role'] == 'assistant']
    if system['content'] or {**system['sections'], 'cwd': ''} != {'preamble': SYSTEM, 'cwd': ''} or system['sections']['cwd'] != f"<cwd>\n{events[0]['cwd']}\n</cwd>" or not events[0]['cwd'].endswith('/empty'):
        raise SystemExit('the system message has more than its one line and the empty folder')
    if sum(m['role'] in ('system', 'user') for m in whole) != 2 or text_of(user['content']).strip() != sent.decode().strip() or any(c.get('type') != 'text' for c in user['content'] if not isinstance(c, str)):
        raise SystemExit('the session was not given the packet and nothing else')
    if not calls and said[0].get('stopReason') != 'stop':
        raise SystemExit('not one whole answer')
    models = {' '.join((f"{m['provider']}/{m['model']}", str(m.get('responseModel', '')), f"thinking {m.get('thinkingLevel')}")) for m in said}
    if len(models) != 1:
        raise SystemExit('another model answered')
    return text_of(said[-1]['content']), {'model': models.pop(), 'session': events[0]['id'], 'tools_offered': NOT_SEEN, 'tool_calls': calls, 'attest': BY_PROGRAM}


CLAUDE = ['claude', '-p', '--safe-mode', '--tools', '', '--strict-mcp-config', '--setting-sources', '', '--disable-slash-commands', '--system-prompt', SYSTEM, '--output-format', 'stream-json', '--verbose']
KIMI = ['pi', '--mode', 'json', '--no-session', '--no-tools', '--no-extensions', '--extension', '{extension}', '--no-skills', '--no-prompt-templates', '--no-context-files', '--system-prompt', SYSTEM, '--model', '{model}', '--thinking', 'high']
GROK = ['grok', '--prompt-file', '{packet}', '--verbatim', '--system-prompt-override', SYSTEM, '--tools', '', '--disable-web-search', '--no-subagents', '--no-plan', '--max-turns', '1', '--model', '{model}', '--output-format', 'streaming-messages-json']
# Each has a folder of its own for its sign-in, not the everyday one. What could be read from it into a session, and that no part of the command turns off, must not be there.
HOME = {'kimi': 'PI_CODING_AGENT_DIR', 'grok': 'GROK_HOME'}
LOCAL = {'kimi': {'folder', 'model', 'extension', 'region'}, 'grok': {'folder', 'model'}}
NOT_THERE = {'kimi': ('AGENTS.md', 'CLAUDE.md', 'SYSTEM.md', 'APPEND_SYSTEM.md'),
             'grok': ('AGENTS.md', 'CLAUDE.md', 'GROK.md', 'agents', 'hooks', 'mcp.json', 'memory', 'plugins', 'rules', 'skills')}
GIVEN = {'claude': "the packet, the system prompt in the command, the account's email address, the date and the program's own text",
         'kimi': "the packet, the system prompt in the command and the name of the empty folder, as its log shows",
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


def tree(path):
    """One hash for a file, or for every file under a folder with its name. A link may only lead to something under the same folder, which is hashed there."""
    if os.path.isfile(path):
        return sha(data(path))
    rows, root = [], os.path.realpath(path)
    for top, folders, files in os.walk(path):
        for name in files + [d for d in folders if os.path.islink(f'{top}/{d}')]:
            full = f'{top}/{name}'
            if os.path.islink(full) and not os.path.realpath(full).startswith(f'{root}/'):
                raise SystemExit(f'{name} is a link that leads out of {os.path.basename(root)}, to files that no hash would cover')
            rows.append([os.path.relpath(full, path), ['link', os.readlink(full)] if os.path.islink(full) else sha(data(full))])
    if not rows:
        raise SystemExit(f'nothing at {os.path.basename(path)}')
    return sha(json.dumps(sorted(rows)))


def packaged(path):
    """The whole package that a program's file belongs to, with the packages inside it, or just the file."""
    parts = os.path.realpath(path).split('/')
    if 'node_modules' not in parts:
        return '/'.join(parts)
    at = parts.index('node_modules')
    return '/'.join(parts[:at + (3 if parts[at + 1].startswith('@') else 2)])


CALLED = {'claude': 'claude', 'gemini': 'agy', 'kimi': 'pi', 'grok': 'grok'}
SIGN_IN = ('auth.json', 'auth.json.lock')          # never opened here, and it changes by itself


def config(program, x):
    """Hashes of what runs, so that a version's number isn't taken on trust: the program, what it loads, where
    it is, the command with its model, region and folders, and all but the sign-in of its own folder."""
    found = shutil.which(CALLED[program])
    if not found:
        raise SystemExit(f'{CALLED[program]} is not there')
    out = {'program': tree(packaged(found)), 'found at': sha(os.path.realpath(found)), 'local.json': sha(json.dumps(x, sort_keys=True)),
           **({'command': sha(json.dumps(command(program, x, '{packet}')))} if program in GIVEN else {})}
    if program == 'kimi':
        own = os.path.realpath(x['extension'])
        beside = own.split('/node_modules/')[0] + '/node_modules' if '/node_modules/' in own else own          # with all that it can load from beside it
        out.update(node=tree(os.path.realpath(shutil.which('node') or '')), extension=tree(own), **{'beside the extension': tree(beside)})
    if program in LOCAL:
        for top, folders, files in os.walk(x['folder']):
            folders[:] = [d for d in folders if d != 'node_modules']
            out.update({f'folder/{os.path.relpath(f"{top}/{f}", x["folder"])}': tree(f'{top}/{f}') for f in files if f not in SIGN_IN})
    return out


def version(program, env, x):
    said = subprocess.run([CALLED[program], '--version'], env=env, capture_output=True, text=True, timeout=120, check=True)
    lines = [t.strip() for t in (said.stdout or said.stderr).splitlines() if t.strip()]
    if len(lines) != 1:
        raise SystemExit('the program does not say its version in one line')
    if program == 'kimi':
        own = json.loads(data(f"{x['extension']}/package.json"))
        return f"{lines[0]}, {own['name']} {own['version']}"
    return lines[0]


def command(program, x, sent=''):
    """As it is run, or with {packet} and {extension} where a path of this PC goes."""
    fill = {'{model}': x.get('model'), **({'{extension}': x.get('extension'), '{packet}': sent} if sent else {})}
    return [fill.get(c, c) for c in {'claude': CLAUDE, 'kimi': KIMI, 'grok': GROK}[program]]


def parse(program, log, sent):
    """What a program's own log says: (reply, parts of the receipt, without the version where the log has none)."""
    if program == 'kimi':
        return read_pi_log(log, sent)
    return read_init_log(log, ('slash_commands', 'skills') if program == 'claude' else ('skills',))


def run(work, program, sent, failed):
    """One new session in an empty folder: (log, reply, parts of the receipt). What it printed is kept, however it ends."""
    with tempfile.TemporaryDirectory() as top, tempfile.TemporaryFile() as out:
        empty, home = f'{top}/empty', f'{top}/home'
        os.mkdir(empty)
        os.mkdir(home)
        try:
            x, env, was = {}, {k: v for k, v in os.environ.items() if not k.startswith('CLAUDE')}, {}          # nothing of a session that this may run in
            if program != 'claude':
                x = local(work, program)
                with open(f'{top}/packet.txt', 'xb') as f:
                    f.write(sent)
                env = {**{k: v for k, v in os.environ.items() if k in ('PATH', 'LANG', 'LC_ALL', 'TERM')}, 'HOME': home, HOME[program]: x['folder'],
                       **({'KIMI_CODE_REGION': x['region']} if program == 'kimi' else {'GROK_MEMORY': '0'})}
                was = {'version': version(program, env, x)}
            code = subprocess.run(command(program, x, f'{top}/packet.txt'), input=b'' if program == 'grok' else sent, cwd=empty, env=env, stdout=out, stderr=subprocess.STDOUT if program == 'claude' else None, timeout=TIMEOUT).returncode
            if code:
                raise SystemExit('the program stopped')
            out.seek(0)
            log = out.read()
            reply, said = parse(program, log, sent)
            return log, reply, {**said, **was}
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


def whole(log, sent, reply):
    """The same for a whole log of Gemini's program: the message is the first thing said, the reply the last, and nothing comes after it."""
    events = events_of(log)
    first, last = (' '.join(' '.join(strings(e)).split()) for e in (events[0], events[-1]))
    return holds(log, sent, reply) and ' '.join(sent.split()) in first and ' '.join(reply.split()) in last


def setup(work, program, found=''):
    if os.path.exists(f'{work}/setup/{program}.json'):
        raise SystemExit(f'{program} is set up already')
    x = local(work, program) if program in LOCAL else {}
    runs = config(program, x)
    if program in GIVEN:
        rows, evidence = [], {}
        for want, text in PROBES.items():
            path = f'logs/setup_{program}_{want}'
            log, reply, said = run(work, program, text.encode(), f'{work}/{path}.failed.log')
            new(f'{work}/{path}.log', log)
            if said.pop('tool_calls'):
                raise SystemExit('a tool was asked for')
            if reply.strip() != want:
                raise SystemExit(f'it did not say {want} and nothing else')
            rows.append((said.pop('session'), said))
            evidence[f'{path}.log'] = sha(log)
        if rows[0][1] != rows[1][1] or rows[0][0] == rows[1][0] or config(program, x) != runs:
            raise SystemExit('two sessions in a row are not of the same version, model and files')
        row = {**rows[0][1], 'sessions': [i for i, _ in rows], 'program': program, 'command': ' '.join(json.dumps(c) for c in command(program, x)), 'given': GIVEN[program], 'evidence': evidence}
    else:
        row = json.loads(data(found))
        probe = [data(row.pop(k, '')) for k in ('probe_log', 'probe_sent', 'probe_reply')]
        if not whole(probe[0], probe[1].decode(), probe[2].decode()):
            raise SystemExit('the log of the throwaway session does not open with its message and close with its reply, so no later log could be checked')
        if row.get('program') != program or program != 'gemini' or row.get('attest') != BY_READER_OF_SETUP or not row.get('evidence') or any(not p.startswith('logs/') or sha(data(f'{work}/{p}')) != h for p, h in row['evidence'].items()):
            raise SystemExit('not what shows the setup')
    row['config'] = runs
    if set(row) != SETUP or not all(isinstance(row[k], str) and row[k] for k in SETUP - {'tools_offered', 'evidence', 'config', 'sessions'}) or not isinstance(row['tools_offered'], int) or not row['sessions']:
        raise SystemExit(f'the setup needs {sorted(SETUP)}')
    new(f'{work}/setup/{program}.json', row)
    print(program, 'is set up')


def state(work, third):
    """All that is fixed before the first packet. The model's name and the hash of each of its program's files stay in the setup, which goes by hash."""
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


def git(*words):
    return subprocess.run(['git', '-C', HERE, *words], capture_output=True)


def start(work, commit):
    """The commit that was looked at is the one that is here, whole. It is written down once."""
    if not re.fullmatch('[0-9a-f]{40}', commit) or os.path.isdir(f'{work}/receipts'):
        raise SystemExit('the whole hash of a commit, before anything was sent')
    at(commit)
    pinned(work)
    new(f'{work}/start.json', {'commit': commit, 'ready': sha(data(READY))})
    print('from now on, packets go out from this commit alone')


def at(commit):
    if git('rev-parse', 'HEAD').stdout.decode().strip() != commit or git('status', '--porcelain', '--', '.').stdout.strip():
        raise SystemExit('not the commit that was looked at, or something here was changed: nothing was sent')


def pinned(work):
    """Who reads what, if all that was pinned is still so."""
    was = json.loads(data(READY))
    if was != state(work, was['readers']['C']):
        raise SystemExit('not what was pinned before the first packet: nothing was sent')
    return was['readers']


def started(work):
    """The commit, which has to have this very run/ready.json."""
    if not os.path.exists(f'{work}/start.json'):
        raise SystemExit('no commit was looked at yet: nothing was sent')
    was = json.loads(data(f'{work}/start.json'))
    if was['ready'] != sha(data(READY)) or git('show', f'{was["commit"]}:./run/ready.json').stdout != data(READY):
        raise SystemExit('run/ready.json is not that of the commit that was looked at: nothing was sent')
    return was['commit']


def ready(work, program=None):
    """Before anything is sent or filed: (readers, commit). For a program, its files are the ones of its setup."""
    commit = started(work)
    at(commit)
    readers = pinned(work)
    if program and config(readers[program], local(work, readers[program]) if readers[program] in LOCAL else {}) != json.loads(data(f'{work}/setup/{readers[program]}.json'))['config']:
        raise SystemExit(f'{readers[program]} is not what it was when it was set up: nothing was sent')
    return readers, commit


# Sending and filing

def stop(work, why):
    if not os.path.exists(f'{work}/STOPPED'):
        new(f'{work}/STOPPED', f'{now()} {why}\n'.encode())
    raise SystemExit(f'{why}: everything stops here, with no second try')


def begin(work, name, reader):
    """Writes the try down before anything is sent. A second one only after a reply in a wrong form."""
    here, (readers, commit) = f'{work}/receipts/{name}_{reader}', ready(work, reader)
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
    if reader == 'C':
        first_two(work)
    sent = packet(work, name, reader)
    row = {'commit': commit, 'packet': name, 'reader': reader, 'try': k, 'started': now(), 'sent': sha(sent), 'setup': sha(data(f'{work}/setup/{readers[reader]}.json'))}
    new(f'{here}.try{k}.json', row)
    return sent, row


def put(work, row, reply, log, said):
    """Files one try. A reply in a wrong form is kept, and only that allows one more."""
    name, reader, program = row['packet'], row['reader'], ready(work)[0][row['reader']]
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
    if any(out[k] != shown[k] for k in ('version', 'model', 'tools_offered')) or out['session'] in shown['sessions']:
        stop(work, f'{here}: not the version, the model and the tools of the setup, or its session')
    print(here, 'filed' if fine else 'NOT in the right form' + (': once more, in a new session' if row['try'] == 1 else ' twice: ask first'))


def ask(work, name, reader):
    if reader not in ('A', 'C'):
        raise SystemExit('this sends to A or C: Gemini is sent and filed by hand')
    sent, row = begin(work, name, reader)
    log, reply, said = run(work, ready(work)[0][reader], sent, f'{work}/logs/{name}_{reader}.try{row["try"]}.failed.log')
    put(work, row, reply, log, said)


def whole_or_stop(log, sent, reply):
    try:
        return whole(log, sent, reply)
    except SystemExit:
        return False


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
    if x.pop('log_sha256') != sha(log) or not whole_or_stop(log, sent.decode(), reply):
        stop(work, f'{name}_B: the log is missing, cut short or another one')
    if x['tool_calls'] == 0 and x['attest'] != BY_READER_OF_LOG:
        raise SystemExit('nobody says that they read the log')
    put(work, row, reply, log, x)


# Reading all of it again

def get(work, path):
    if not os.path.exists(f'{work}/{path}'):
        raise SystemExit(f'{path} is missing')
    return data(f'{work}/{path}')


def setups(work):
    return {p: {**json.loads(t), 'sha256': sha(t)} for p in sorted(set(pinned(work).values())) for t in [get(work, f'setup/{p}.json')]}


def session(work, name, reader, end, number, shown):
    """One try, its reply and its receipt, which must fit each other, the packet, the note from before it was sent, and the setup."""
    here = f'{name}_{reader}'
    sent, reply, text, before = (get(work, p) for p in (f'packets/{name}.txt', f'replies/{here}{end}.txt', f'receipts/{here}{end}.json', f'receipts/{here}.try{number}.json'))
    r, before = json.loads(text), json.loads(before)
    if set(r) != RECEIPT or (r['commit'], r['packet'], r['reader'], r['program'], r['try']) != (started(work), name, reader, shown['program'], number) or {k: r[k] for k in before} != before:
        raise SystemExit(f'{here}{end}: not its receipt')
    if r['sent'] != sha(sent) or r['reply'] != sha(reply):
        raise SystemExit(f'{here}{end}: the receipt is of another packet or reply')
    if r['tool_calls'] != 0 or r['attest'] != (BY_READER_OF_LOG if r['program'] == 'gemini' else BY_PROGRAM) or not all(isinstance(r[k], str) and r[k] for k in ('session', 'started', 'log')):
        raise SystemExit(f'{here}{end}: not a clean session')
    if r['setup'] != shown['sha256'] or any(r[k] != shown[k] for k in ('version', 'model', 'tools_offered')):
        raise SystemExit(f'{here}{end}: not the setup that was shown')
    return answers(name, sent.decode(), reply.decode()), r, sha(text)


def one(work, name, reader, shown):
    """One reader's answers to one packet, and the receipts of the one or two sessions that gave them."""
    here, first, sha256 = f'{name}_{reader}', None, None
    if os.path.exists(f'{work}/receipts/{here}.bad.json'):
        said, first, sha256 = session(work, name, reader, '.bad', 1, shown)
        if said is not None or first['first_try'] is not None:
            raise SystemExit(f'{here}: a second try without its reason')
    said, r, _ = session(work, name, reader, '', 2 if first else 1, shown)
    if r['first_try'] != sha256:
        raise SystemExit(f'{here}: not the receipt of its first try')
    if said is None:
        raise SystemExit(f'{here}: not one answer to each item of its packet')
    return said, [first, r] if first else [r]


def no_session_twice(said, shown):
    ids = [r['session'] for _, some in said.values() for r in some] + [i for x in shown.values() for i in x['sessions']]
    if len(set(ids)) != len(ids):
        raise SystemExit('a session read more than one packet')


def first_two(work):
    """{(packet, reader): (answers, receipts)} of A and B, each checked from its files, or a stop."""
    if os.path.exists(f'{work}/STOPPED'):
        raise SystemExit('the reading was stopped')
    for name in first_names():
        if sha(get(work, f'packets/{name}.txt')) != json.loads(data(f'{HERE}/packets.json'))[f'{name}.txt']:
            raise SystemExit('the packets are not the pinned ones')
    readers, shown = pinned(work), setups(work)
    said = {(n, r): one(work, n, r, shown[readers[r]]) for r in 'AB' for n in first_names()}
    no_session_twice(said, shown)
    return said


def third(work):
    ready(work)
    first_two(work)
    some = differing(work)
    for name, text in some.items():
        new(f'{work}/packets/{name}.txt', text.encode())
    print(len(some), 'packets for the third reader')


def every(work):
    """All three readers' answers and receipts, and every file that may be there."""
    said, readers, shown = first_two(work), pinned(work), setups(work)
    more = differing(work)
    for name, text in more.items():
        if get(work, f'packets/{name}.txt') != text.encode():
            raise SystemExit(f'{name} is not what the first two differ on')
        said[name, 'C'] = one(work, name, 'C', shown[readers['C']])
    no_session_twice(said, shown)
    receipts = {f'{n}_{r}': some for (n, r), (_, some) in said.items()}
    bad = {k for k, some in receipts.items() if len(some) == 2}
    there = {'packets': {f'{n}.txt' for n in (*first_names(), *more)}, 'replies': {*(f'{k}.txt' for k in receipts), *(f'{k}.bad.txt' for k in bad)}, 'setup': {f'{p}.json' for p in shown},
             'receipts': {*(f'{k}{e}.json' for k in receipts for e in ('', '.try1')), *(f'{k}{e}.json' for k in bad for e in ('.bad', '.try2'))}}
    for d, want in there.items():
        if set(os.listdir(f'{work}/{d}')) != want:
            raise SystemExit(f'{d}: files that nobody was asked for, or too few: {sorted(set(os.listdir(f"{work}/{d}")) ^ want)[:5]}')
    return said, receipts, shown


def hashes(work):
    """What an audit binds: every receipt, reply and setup, by hash."""
    return {f'{d}/{f}': sha(data(f'{work}/{d}/{f}')) for d in ('packets', 'receipts', 'replies', 'setup') for f in sorted(os.listdir(f'{work}/{d}'))}


def audit(work):
    """Where the logs are: each is hashed and read again, and has to give the same receipt and reply. The logs stay here."""
    at(started(work))
    _, receipts, shown = every(work)
    logs = {}
    for program, x in shown.items():
        for path, was in x['evidence'].items():
            if sha(get(work, path)) != was:
                raise SystemExit(f'{path} is not the log that the setup was shown with')
            logs[path] = was
        if program in GIVEN:
            for want, text in PROBES.items():
                reply, said = parse(program, get(work, f'logs/setup_{program}_{want}.log'), text.encode())
                if f'logs/setup_{program}_{want}.log' not in x['evidence'] or reply.strip() != want or said['tool_calls'] or said['session'] not in x['sessions'] or any(said[k] != x[k] for k in ('model', 'tools_offered')):
                    raise SystemExit(f'{program}: its log does not show that setup')
    for here, some in receipts.items():
        for n, r in enumerate(some, 1):
            end = '.bad' if n < len(some) else ''
            path, sent, reply = f'logs/{here}{end}.log', get(work, f'packets/{r["packet"]}.txt'), get(work, f'replies/{here}{end}.txt').decode()
            log = get(work, path)
            if sha(log) != r['log']:
                raise SystemExit(f'{path} is not the log of its receipt')
            if r['program'] == 'gemini':
                fine = whole(log, sent.decode(), reply)
            else:
                again, said = parse(r['program'], log, sent)
                fine = again == reply and all(r[k] == v for k, v in said.items())
            if not fine:
                raise SystemExit(f'{path} does not give its receipt and reply again')
            logs[path] = r['log']
    if more := {f'logs/{f}' for f in os.listdir(f'{work}/logs')} - set(logs):
        raise SystemExit(f'logs that no receipt speaks of: {sorted(more)[:5]}')
    new(f'{work}/audit.json', {'commit': started(work), 'files': hashes(work), 'logs': logs, 'attest': BY_AUDIT})
    print(len(logs), 'logs read again: audit.json goes with the receipts')


if __name__ == '__main__':
    {'check': check, 'setup': setup, 'pin': pin, 'start': start, 'audit': audit, 'ask': ask, 'send': send, 'file': file, 'third': third}[sys.argv[1]](*sys.argv[2:])
