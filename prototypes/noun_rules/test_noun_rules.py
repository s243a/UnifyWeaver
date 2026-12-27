# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def test_the_actions_are_new():
    code = "import pairs, json; print(json.dumps(sorted(pairs.NEW)))"      # pairs.py changes relations.py's tables, so not in this process
    new = set(json.loads(subprocess.run([sys.executable, '-c', code], cwd=HERE, capture_output=True, text=True, check=True).stdout))
    old = {r['relation'] for n in ('test', 'practice') for r in json.load(open(f'{HERE}/../who_did_what/{n}.json'))}
    rows = json.load(open(f'{HERE}/pairs.json'))
    assert len(new) == 30 and not new & old and {r['relation'] for r in rows} <= new
    assert all(re.match(r['anchor'], r['x'], re.I) for r in rows)


def test_the_result_follows_from_the_answers():
    rows = json.load(open(f'{HERE}/run/answers.json'))
    noun = [r for r in rows if r['noun']]
    one, rest = [r for r in noun if r['label'] == 'one'], [r for r in noun if r['label'] == 'neither']
    assert [(sum(r[n] == r['way'] for r in one), sum(r[n] == -r['way'] for r in one), sum(r[n] != 0 for r in rest)) for n in ('old', 'new')] == [(4, 0, 8), (12, 0, 27)]
    frozen = json.load(open(f'{HERE}/frozen.json'))['texts']
    assert {(r['pair'], r['sentence']) for r in rows} == {(p, s) for p, some in frozen.items() for s in some}
