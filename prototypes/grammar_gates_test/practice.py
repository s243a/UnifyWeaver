#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""What comes after the practice reading. Nothing here sends anything.

    python3 practice.py collect WORK              checks every receipt, and writes run/practice_votes.json and run/practice_receipts.json
    python3 practice.py settle WORK vectors.json  the penalties, once, in run/settled.json, tied to these votes by hash. Commit the votes first

WORK also needs texts.json, the private sentences. The world answers of Part B (common, odd, impossible) are
kept beside the votes: no score uses them. settle stops by itself where settings.json says so."""
import collections
import json
import os
import subprocess
import sys

import packets
import reading

RUN = f'{reading.HERE}/run'
VOTES, RECEIPTS, SETTLED = (f'{RUN}/{n}.json' for n in ('practice_votes', 'practice_receipts', 'settled'))


def get(work, path):
    if not os.path.exists(f'{work}/{path}'):
        raise SystemExit(f'{path} is missing')
    return reading.data(f'{work}/{path}')


def session(work, name, reader, end, number, setup):
    """One try, its reply and its receipt, which must fit each other, the packet, the note from before it was sent, and the setup."""
    here = f'{name}_{reader}'
    sent, reply, text, before = (get(work, p) for p in (f'packets/{name}.txt', f'replies/{here}{end}.txt', f'receipts/{here}{end}.json', f'receipts/{here}.try{number}.json'))
    r, before = json.loads(text), json.loads(before)
    if set(r) != reading.RECEIPT or (r['packet'], r['reader'], r['program'], r['try']) != (name, reader, setup['program'], number) or {k: r[k] for k in before} != before:
        raise SystemExit(f'{here}{end}: not its receipt')
    if r['sent'] != reading.sha(sent) or r['reply'] != reading.sha(reply):
        raise SystemExit(f'{here}{end}: the receipt is of another packet or reply')
    if r['tool_calls'] != 0 or r['attest'] != (reading.BY_READER_OF_LOG if r['program'] == 'gemini' else reading.BY_PROGRAM) or not all(isinstance(r[k], str) and r[k] for k in ('session', 'started', 'log')):
        raise SystemExit(f'{here}{end}: not a clean session')
    if r['setup'] != setup['sha256'] or any(r[k] != setup[k] for k in ('version', 'model', 'tools_offered')):
        raise SystemExit(f'{here}{end}: not the setup that was shown')
    return reading.answers(name, sent.decode(), reply.decode()), r, reading.sha(text)


def one(work, name, reader, setup):
    """One reader's answers to one packet, and the receipts of the one or two sessions that gave them."""
    here, first, sha256 = f'{name}_{reader}', None, None
    if os.path.exists(f'{work}/receipts/{here}.bad.json'):
        said, first, sha256 = session(work, name, reader, '.bad', 1, setup)
        if said is not None or first['first_try'] is not None:
            raise SystemExit(f'{here}: a second try without its reason')
    said, r, _ = session(work, name, reader, '', 2 if first else 1, setup)
    if r['first_try'] != sha256:
        raise SystemExit(f'{here}: not the receipt of its first try')
    if said is None:
        raise SystemExit(f'{here}: not one answer to each item of its packet')
    return said, [first, r] if first else [r]


def gathered(work):
    """All votes and receipts, read again from the files: ({part: {reader: {id: answer}}}, receipts)."""
    readers = reading.ready(work)
    if os.path.exists(f'{work}/STOPPED'):
        raise SystemExit('the reading was stopped')
    shown = {p: {**json.loads(t), 'sha256': reading.sha(t)} for p in sorted(set(readers.values())) for t in [get(work, f'setup/{p}.json')]}
    names, more = reading.first_names(), {}
    every = [(n, r) for r in 'AB' for n in names]
    said = {(n, r): one(work, n, r, shown[readers[r]]) for n, r in every}
    for name, text in (more := reading.differing(work)).items():
        if get(work, f'packets/{name}.txt') != text.encode():
            raise SystemExit(f'{name} is not what the first two differ on')
        said[name, 'C'] = one(work, name, 'C', shown[readers['C']])
    receipts = {f'{n}_{r}': some for (n, r), (_, some) in said.items()}
    bad = {k for k, some in receipts.items() if len(some) == 2}
    there = {'packets': {f'{n}.txt' for n in (*names, *more)}, 'replies': {*(f'{k}.txt' for k in receipts), *(f'{k}.bad.txt' for k in bad)}, 'setup': {f'{p}.json' for p in shown},
             'receipts': {*(f'{k}{e}.json' for k in receipts for e in ('', '.try1')), *(f'{k}{e}.json' for k in bad for e in ('.bad', '.try2'))}}
    for d, want in there.items():
        if set(os.listdir(f'{work}/{d}')) != want:
            raise SystemExit(f'{d}: files that nobody was asked for, or too few: {sorted(set(os.listdir(f"{work}/{d}")) ^ want)[:5]}')
    sessions = [r['session'] for some in receipts.values() for r in some] + [x['session'] for x in shown.values()]
    if len(set(sessions)) != len(sessions):
        raise SystemExit('a session read more than one packet')
    votes = {'A': collections.defaultdict(dict), 'B': collections.defaultdict(dict), 'world': collections.defaultdict(dict)}
    for which, key in (('A', 'id'), ('B', 'sentence')):
        name_of = {n: x[key] for n, x, _ in packets.chosen(which, 'practice', work)}
        for (name, reader), (some, _) in said.items():
            if reading.kind(name) == which:
                for n, answer in some.items():
                    votes[which][reader][name_of[n]] = answer if which == 'A' else answer[0]
                    if which == 'B':
                        votes['world'][reader][name_of[n]] = answer[1]
    import score
    import score_pairs
    score.decided('practice', votes['A'])
    if set(votes['B'].get('C', {})) != score_pairs.needs_third(votes['B']):
        raise SystemExit('C answers exactly the sentences on which A and B are far apart')
    return votes, {'setup': without_model(shown), 'read': without_model(receipts)}


def without_model(value):
    """The names of the models are kept with the logs. The setup's hash binds them."""
    if isinstance(value, dict):
        return {k: without_model(v) for k, v in value.items() if k != 'model'}
    return [without_model(v) for v in value] if isinstance(value, list) else value


def collect(work):
    votes, receipts = gathered(work)
    reading.new(VOTES, votes)
    reading.new(RECEIPTS, receipts)
    print('the votes and receipts are written: commit them before anybody looks')


def committed(path):
    shown = subprocess.run(['git', '-C', reading.HERE, 'show', f'HEAD:./{os.path.relpath(path, reading.HERE)}'], capture_output=True)
    if shown.returncode or shown.stdout != reading.data(path):
        raise SystemExit(f'commit {os.path.basename(path)} first')


def settle(work, vectors):
    import score
    import score_pairs
    if os.path.exists(SETTLED):
        raise SystemExit('settled before')
    for path in (reading.READY, VOTES, RECEIPTS):
        committed(path)
    votes, receipts = gathered(work)
    if (json.loads(json.dumps(votes)), receipts) != (json.loads(reading.data(VOTES)), json.loads(reading.data(RECEIPTS))):
        raise SystemExit('the votes are not those of the replies')
    score_pairs.settled('practice', votes['B'])
    penalty = score.settle(votes['A'], json.loads(reading.data(vectors)))
    reading.new(SETTLED, {'penalty': penalty, 'from': {**{os.path.basename(p): reading.sha(reading.data(p)) for p in (reading.READY, VOTES, RECEIPTS, f'{reading.HERE}/settings.json')}, 'vectors': reading.sha(reading.data(vectors))}})
    print('settled: commit run/settled.json before any verb of the test is judged')


if __name__ == '__main__':
    {'collect': collect, 'settle': settle}[sys.argv[1]](*sys.argv[2:])
