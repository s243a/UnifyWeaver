# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
import os
import shutil
import subprocess

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))


@pytest.mark.skipif(not shutil.which('swipl'), reason='needs swipl')
def test_right_versions_pass_and_wrong_ones_fail():
    p = subprocess.run(['swipl', '-q', '-g', 'main', '-t', 'halt', f'{HERE}/controls.pl'], capture_output=True, text=True, timeout=120, stdin=subprocess.DEVNULL)
    assert p.returncode == 0 and not p.stderr and p.stdout == open(f'{HERE}/controls.txt').read()
    rows = [x.split('\t') for x in p.stdout.splitlines()[:-1]]
    assert len(rows) == 28 and all((r[2] == 'right') == r[3].startswith('0 of ') for r in rows)
