#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""The reading of the test itself. REAL.md has the steps and the rules.

    python3 real.py pins WORK                  real_packets.json and real_places.json, where the private records are
    python3 real.py rebuild CORPUS_DIR WORK    the packets again from the public corpus, where the readers run
    python3 real.py prepare OLD WORK           takes the setups over from practice's WORK, with the logs that show them
    python3 real.py check|pin|start|send|file|ask|third|audit ...     as in reading.py
    python3 real.py again WORK PACKET READER   after a session that gave no answer at all, such as at a usage limit: lets that packet go once more
    python3 real.py collect WORK               checks every receipt, and writes run/test_votes.json and run/test_receipts.json

reading.py, practice.py and rebuild.py ran for practice and are pinned by it, so they stay as they are. The test is read
by the same code. Only the names in SWAPS differ, and each has to be there exactly as often as it says."""
import json
import os
import re
import shutil
import sys
import types

HERE = os.path.dirname(os.path.abspath(__file__))
NAMES = (('practice_', 'test_'), ("'practice'", "'test'"), ('packets.json', 'real_packets.json'), ('/places.json', '/real_places.json'), ('run/ready.json', 'run/real_ready.json'))
SWAPS = {'reading.py': (7, 0, 6, 0, 7), 'practice.py': (4, 3, 0, 0, 0), 'rebuild.py': (1, 2, 2, 1, 0)}
# All that the reading, the numbers and the scores rest on. What practice left is in it, so that it stays as it is.
PINNED = ('CALIBRATION.md', 'CODEBOOK_A.md', 'CODEBOOK_B.md', 'READING.md', 'REAL.md', 'arms.py', 'draw.py', 'drive.py', 'fit_bert.py', 'items.json', 'noun_kinds.json', 'packets.json', 'packets.py', 'pairs.json', 'practice.py',
          'reading.py', 'real.py', 'real_packets.json', 'real_places.json', 'rebuild.py', 'score.py', 'score_once.py', 'score_pairs.py', 'settings.json', 'vectors.py',
          'run/calibration_settled.json', 'run/practice_receipts.json', 'run/practice_vectors.json', 'run/practice_votes.json', 'run/ready.json', 'run/settled.json', '../attention_links/bert.py')


def taken(name, **given):
    """A module with the test's names in it, and under its own name to nobody else."""
    with open(f'{HERE}/{name}', encoding='utf-8') as f:
        text = f.read()
    found = tuple(text.count(a) for a, _ in NAMES)
    if found != SWAPS[name]:
        raise SystemExit(f'{name} has the names {found} times, not {SWAPS[name]}')
    for a, b in NAMES:
        text = text.replace(a, b)
    for k in given:                                        # what it would import under practice's name
        if text.count(f'\nimport {k}\n') != 1:
            raise SystemExit(f'{name} does not import {k} once')
        text = text.replace(f'\nimport {k}\n', '\n')
    module = types.ModuleType(f'{name[:-3]}_of_the_test')
    module.__file__ = f'{HERE}/{name}'
    module.__dict__.update(given)
    exec(compile(text, module.__file__, 'exec'), module.__dict__)
    return module


sys.path.insert(0, HERE)
import packets  # noqa: E402

reading = taken('reading.py')
reading.PINNED = PINNED
after = taken('practice.py', reading=reading)
again = taken('rebuild.py')


def made(work):
    return {**packets.made('A', 'test', work), **packets.made('B', 'test')}


def pins(work):
    """Once, from the private records. Places of practice are in places.json."""
    reading.new(f'{HERE}/real_packets.json', {n: reading.sha(t) for n, t in made(work).items()})
    again.places(work)


def prepare(old, work):
    """The same programs, shown already. Each later step compares them with their setups, file by file."""
    if os.path.exists(f'{work}/setup') or os.path.exists(f'{work}/receipts') or os.path.exists(f'{work}/logs'):
        raise SystemExit('something is there already')
    was = json.loads(reading.data(f'{HERE}/run/ready.json'))['setups']
    paths = ['local.json', 'agy/system_text.sha256']
    for program, x in was.items():
        text = reading.data(f'{old}/setup/{program}.json')
        if reading.sha(text) != x['sha256']:
            raise SystemExit(f'not the setup of {program} that practice was read with')
        for path, h in json.loads(text)['evidence'].items():
            if not re.fullmatch(r'logs/[\w.-]+', path) or reading.sha(reading.data(f'{old}/{path}')) != h:
                raise SystemExit(f'{path} is not the log that the setup was shown with')
            paths.append(path)
        paths.append(f'setup/{program}.json')
    for path in paths:
        os.makedirs(os.path.dirname(f'{work}/{path}'), exist_ok=True)
        shutil.copyfile(f'{old}/{path}', f'{work}/{path}')
    print(len(was), 'setups taken over')


def sentences(work):
    """{id: sentence} of the test and its helpers, from the packets."""
    items = json.loads(reading.data(f'{HERE}/items.json'))['items']
    ids = sorted((x['id'] for x in items if x['part'] in ('test', 'helper')), key=lambda i: reading.sha(f'packet {i}'))
    out = {}
    for name in reading.first_names():
        if reading.kind(name) == 'A':
            for block in reading.data(f'{work}/packets/{name}.txt').decode()[len(packets.head('A')):].split('\n## ')[1:]:
                number, line = block.split('\n')[:2]
                if not line.startswith('sentence: ') or ids[int(number)] in out:
                    raise SystemExit(f'{name}: not as the packets are made')
                out[ids[int(number)]] = line[len('sentence: '):]
    if set(out) != set(ids):
        raise SystemExit('a sentence for each reading, and no other')
    return dict(sorted(out.items()))


# A line of an answer, as a codebook asks for it, wherever it stands in a log
ANSWER = re.compile(r'\d+ +(?:right|wrong|unsure|broken|\d+ +(?:common|odd|impossible))\b')
ASKED_FOR = re.compile(r'tool_use|toolCall|tool_call|tool_name')
TWICE = 2


def from_the_reader(log):
    """What a log holds besides the message that was sent and the system's text."""
    for line in log.decode(errors='replace').splitlines():
        try:
            x = json.loads(line)
        except ValueError:
            x = None
        if not isinstance(x, dict):
            yield line
        elif not ((x.get('message') or {}).get('role') in ('user', 'system') or x.get('type') == 'USER_INPUT' or (x.get('step_update') or {}).get('step_type') == 'user_input'):
            yield json.dumps(x)


def lost(work, name, reader):
    """The files of a try that has no receipt, if they show that no answer came and no tool was asked for. Else a stop."""
    here = f'{name}_{reader}'
    tries = [k for k in (1, 2) if os.path.exists(f'{work}/receipts/{here}.try{k}.json')]
    if os.path.exists(f'{work}/STOPPED') or not tries or any(os.path.exists(f'{work}/receipts/{here}{e}.json') for e in ('', '.bad2', *(['.bad'] if tries == [1] else []))):
        raise SystemExit(f'{here} has its receipt, was never sent, or something odd was seen: it does not go again')
    tag = f'{here}.try{tries[-1]}'
    files = [f'receipts/{tag}.json', *([f'agy/{tag}.{e}' for e in ('events.jsonl', 'stderr.txt', 'agy.log')] if reader == 'B' else [f'logs/{tag}.failed.log'])]
    if not os.path.exists(f'{work}/{files[1]}'):
        raise SystemExit(f'{files[1]} is missing, so nothing shows that no answer came')
    files = [f for f in files if os.path.exists(f'{work}/{f}')]
    logs = [reading.data(f'{work}/{f}') for f in files[1:]]
    if reader == 'B':
        home = os.environ.get('AGY_HOME', os.path.expanduser('~/.gemini/antigravity-cli'))
        for session in set(re.findall(rb'"conversation_id": ?"([\w-]+)"', logs[0])):
            kept = f'{home}/brain/{session.decode()}/.system_generated/logs/transcript_full.jsonl'
            if os.path.exists(kept):
                logs.append(reading.data(kept))
    if any(ANSWER.search(x) or ASKED_FOR.search(x) for log in logs for x in from_the_reader(log)):
        raise SystemExit(f'{here}: a part of an answer or a tool is in its log. It does not go again')
    return files


def once_more(work, name, reader):
    """Puts such a try aside, with nothing deleted, so that the packet can be sent again. The rule is from before the reading, and it
    can't see what an answer says: with one line of an answer in the log it refuses."""
    reading.ready(work)
    files, here = lost(work, name, reader), f'{name}_{reader}'
    before = sum(d.startswith(f'{here}.') for d in os.listdir(f'{work}/unanswered')) if os.path.isdir(f'{work}/unanswered') else 0
    if before == TWICE:
        raise SystemExit(f'{here} gave no answer {TWICE + 1} times: ask first')
    aside = f'{work}/unanswered/{here}.{before + 1}'
    reading.new(f'{aside}/note.json', {'packet': name, 'reader': reader, 'try': json.loads(reading.data(f'{work}/{files[0]}')), 'files': {f: reading.sha(reading.data(f'{work}/{f}')) for f in files}, 'aside': reading.now()})
    for f in files + ([f'sessions/{os.path.basename(files[0])[:-5]}'] if reader == 'B' else []):
        if os.path.exists(f'{work}/{f}'):
            os.rename(f'{work}/{f}', f'{aside}/{os.path.basename(f)}')
    print(here, 'gave no answer, and may go once more')


def gathered(work, was=after.gathered):
    """As practice's, and with each session that gave no answer."""
    votes, receipts = was(work)
    notes = sorted(os.listdir(f'{work}/unanswered')) if os.path.isdir(f'{work}/unanswered') else []
    return votes, {**receipts, 'unanswered': [json.loads(reading.data(f'{work}/unanswered/{n}/note.json')) for n in notes]}


after.gathered = gathered
STEPS = {'pins': pins, 'rebuild': again.main, 'prepare': prepare, 'again': once_more, 'collect': after.collect,
         **{k: getattr(reading, k) for k in ('check', 'pin', 'start', 'send', 'file', 'ask', 'third', 'audit')}}
if __name__ == '__main__':
    STEPS[sys.argv[1]](*sys.argv[2:])
