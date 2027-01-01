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


def gathered(work):
    """All votes and receipts, read again from the files: ({part: {reader: {id: answer}}}, receipts)."""
    said, receipts, shown = reading.every(work)
    if not os.path.exists(f'{work}/audit.json'):
        raise SystemExit('audit.json is missing: the logs were not read again where they are')
    audit = json.loads(reading.data(f'{work}/audit.json'))
    logs = {r['log'] for some in receipts.values() for r in some} | {h for x in shown.values() for h in x['evidence'].values()}
    if set(audit) != {'commit', 'files', 'logs', 'attest'} or audit['attest'] != reading.BY_AUDIT or audit['commit'] != reading.started(work) or audit['files'] != reading.hashes(work) or set(audit['logs'].values()) != logs:
        raise SystemExit('the audit is of other files')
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
    return votes, {'setup': without_model(shown), 'read': without_model(receipts), 'audit': reading.sha(reading.data(f'{work}/audit.json'))}


def without_model(value):
    """The models' names and the names of files on the PC are kept with the logs. The setup's hash binds them."""
    if isinstance(value, dict):
        return {k: without_model(v) for k, v in value.items() if k not in ('model', 'config')}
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
