#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Goes through the whole reading of the test: Gemini, Claude, what they differ on, Kimi, the audit. No answer is printed.

    python3 drive.py WORK

real.py decides what may be sent and filed. This adds Gemini's program (agy), which real.py doesn't run itself, and
checks each of its sessions in three places: the events it printed, its own whole transcript, and the system text that
it kept. It is the script that read practice, for the test's packets.

agy is the program that the setup was shown with: its files are compared before each packet, and that very file is run.
No setting can name another one, or another place for its transcripts.

A file WORK/PAUSE stops it cleanly before the next packet. Started again, it goes on behind the last packet that has
its receipt. Once something odd was seen after a packet went out, it writes WORK/STOPPED, and then nothing goes out
again and nothing can be audited or collected: a person has to look."""
import contextlib
import datetime
import hashlib
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import real  # noqa: E402

R = real.reading
HOME = Path.home() / '.gemini/antigravity-cli'
SYSTEM_TEXT = '35f65263f91d21690d953bc8106eea9499a2c7ea0773c257a29040d4ef2f6cd0'          # of agy 1.6.7, as the setup and every session of practice had it
WRAP = re.compile(r'<USER_REQUEST>\n(.*)\n</USER_REQUEST>\n<ADDITIONAL_METADATA>\nThe current local time is: \d{4}-\d\d-\d\dT\d\d:\d\d:\d\d[+-]\d\d:\d\d\.\n</ADDITIONAL_METADATA>\n<USER_SETTINGS_CHANGE>\n'
                  r"The user changed setting `Model Selection` from None to Gemini Neon \(High\)\. No need to comment on this change if the user doesn't ask about it\. "
                  r'If reporting what model you are, please use a human readable name instead of the exact string\.\n</USER_SETTINGS_CHANGE>', re.S)


def now():
    return datetime.datetime.now(datetime.timezone.utc).strftime('%F %T UTC')


def say(*words):
    print(*words, flush=True)


def step(*words):
    """One step of real.py, in a process of its own. Its last line is shown: it never holds an answer."""
    r = subprocess.run([sys.executable, str(HERE / 'real.py'), *map(str, words)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    last = (r.stdout.strip().splitlines() or ['(nothing)'])[-1]
    if 'send this file' not in last:
        say('  real.py:', last)
    return r.returncode


def system_text(session):
    """What agy kept of the text before the packet, by hash."""
    with contextlib.closing(sqlite3.connect(f'file:{HOME}/conversations/{session}.db?mode=ro', uri=True)) as c:
        kept = b''.join(r[0] for r in c.execute('select data from gen_metadata')).decode('utf8', 'replace')
    return hashlib.sha256(kept[kept.find('<identity>'):kept.find('</cli_overrides>')].encode()).hexdigest()


def lines(raw):
    try:
        return [json.loads(x) for x in raw.decode().splitlines() if x.strip()]
    except ValueError:
        return []


class Drive:
    def __init__(self, work):
        self.work = Path(work).resolve()
        (self.work / 'agy').mkdir(exist_ok=True)

    def stop(self, why, final=True):
        if final and not (self.work / 'STOPPED').exists():
            (self.work / 'STOPPED').write_text(f'{now()} {why}\n')
        say('STOPPED:', why, now())
        sys.exit(3)

    def program(self):
        """agy's own file, if all of it is what the setup was shown with."""
        was, found = json.loads((self.work / 'setup/gemini.json').read_text())['config'], os.path.realpath(shutil.which('agy') or '')
        if R.config('gemini', {}) != was or R.sha(found) != was['found at']:
            self.stop('agy is not what it was when it was set up: nothing was sent', final=False)
        return found

    def receipt(self, name, who, end=''):
        return (self.work / f'receipts/{name}_{who}{end}.json').exists()

    def done(self, name, who, k):
        """True if it is filed, False if one more is allowed, else a stop."""
        if (self.work / 'STOPPED').exists():
            self.stop(f'{name}_{who}: real.py stopped everything')
        if self.receipt(name, who):
            return True
        if k == 1 and self.receipt(name, who, '.bad'):
            return False
        self.stop(f'{name}_{who}: a wrong form twice, or no receipt')

    def gemini(self, name, k):
        work, tag = self.work, f'{name}_B.try{k}'
        folder, log, out = work / 'sessions' / tag, work / f'agy/{tag}.agy.log', work / f'agy/{tag}.events.jsonl'
        if folder.exists():
            self.stop(f'{tag}: its folder is there already')
        program = self.program()
        if step('send', work, name):
            self.stop(f'{tag}: nothing was sent', final=(work / f'receipts/{name}_B.try{k}.json').exists())
        folder.mkdir(parents=True)
        text = (work / f'packets/{name}.txt').read_bytes().decode().rstrip('\n')
        with open(out, 'xb') as f, open(work / f'agy/{tag}.stderr.txt', 'xb') as e:
            try:
                code = subprocess.run(['agy', '--output-format', 'stream-json', '--log-file', str(log), '-p', text], executable=program, cwd=folder, stdin=subprocess.DEVNULL, stdout=f, stderr=e, timeout=R.TIMEOUT).returncode
            except subprocess.TimeoutExpired:
                self.stop(f'{tag}: too long')
        raw = out.read_bytes()
        events = lines(raw)
        if code or not raw.endswith(b'\n') or not events or events[0].get('event') != 'init' or events[-1].get('event') != 'result' or events[-1]['result'].get('status') != 'SUCCESS':
            self.stop(f'{tag}: exit {code}, or the event log is missing or cut short')
        session, result, offered = events[0]['conversation_id'], events[-1]['result'], len(events[0]['init']['tools'])
        kept = HOME / f'brain/{session}/.system_generated/logs/transcript_full.jsonl'
        if not kept.exists() or not log.exists():
            self.stop(f'{tag}: a log is missing')
        transcript = kept.read_bytes()
        steps = lines(transcript)
        if not steps:
            self.stop(f"{tag}: the transcript can't be read")
        odd = {s.get('step_index') for s in (e.get('step_update', {}) for e in events[1:-1]) if s.get('step_type') not in ('user_input', 'agent_response') or 'tool_name' in s or 'tool_info' in s}
        calls = max(len(odd), sum(len(s.get('tool_calls') or []) for s in steps), sum(s.get('type') not in ('USER_INPUT', 'PLANNER_RESPONSE') for s in steps))
        wrapped = WRAP.fullmatch(str(steps[0].get('content')))
        only = bool(wrapped) and wrapped[1].strip() == text.strip()
        whole = R.whole_or_stop(transcript, text, result['response']) and result.get('num_turns') == 1
        same = system_text(session) == SYSTEM_TEXT
        version, model = re.search(r'Language server version: (\S+)', log.read_text(errors='replace')), next((s['model'] for s in steps if s.get('model')), 'not shown')
        say(f'{tag}: session {session} version {version and version[1]} model {model} tools offered {offered} tool calls {calls} one finished answer {whole} only the packet {only} system text as set up {same}')
        if calls or not (only and whole and same):
            self.stop(f'{tag}: the log is not clean, and nothing was filed')
        reply, said = work / f'agy/{tag}.reply.txt', work / f'agy/{tag}.said.json'
        reply.write_bytes(result['response'].encode())
        said.write_text(json.dumps({'reply_file': str(reply), 'log_file': str(kept), 'log_sha256': hashlib.sha256(transcript).hexdigest(), 'version': version[1] if version else 'not shown', 'model': model, 'session': session,
                                    'tools_offered': offered, 'tool_calls': calls, 'attest': R.BY_READER_OF_LOG}, indent=1))
        if step('file', work, name, said):
            self.stop(f'{tag}: it could not be filed')

    def ask(self, who):
        def go(name, k):
            if step('ask', self.work, name, who):
                self.stop(f'{name}_{who}.try{k}: real.py stopped', final=(self.work / f'receipts/{name}_{who}.try{k}.json').exists())
        return go

    def read_all(self, who, names, one):
        left = [n for n in names if not self.receipt(n, who)]
        say(f'{who} start {now()}, {len(names)} packets, {len(names) - len(left)} filed before')
        for name in left:
            if (self.work / 'PAUSE').exists():
                say('PAUSED before', f'{name}_{who}', now())
                sys.exit(4)
            for k in (1, 2):
                if k == 1 and self.receipt(name, who, '.bad'):
                    continue
                one(name, k)
                if self.done(name, who, k):
                    break
        say(f'{who} end {now()}, filed {sum(self.receipt(n, who) for n in names)}, second tries {sum(self.receipt(n, who, ".bad") for n in names)}')

    def all(self):
        if (self.work / 'STOPPED').exists():
            self.stop('stopped before')
        first, third = R.first_names(), lambda: sorted(p.stem for p in (self.work / 'packets').glob('test_t*.txt'))
        self.read_all('B', first, self.gemini)
        self.read_all('A', first, self.ask('A'))
        if not third():
            if step('third', self.work):
                self.stop('the packets for the third reader could not be made', final=False)
        self.read_all('C', third(), self.ask('C'))
        if not (self.work / 'audit.json').exists() and step('audit', self.work):
            self.stop('the audit', final=False)
        say('all done', now())


if __name__ == '__main__':
    Drive(sys.argv[1]).all()
