#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Fresh-process LOAD timings, not backend or CI throughput times.

No cache eviction or network/artifact work. The first family includes shared
compiler dependencies; per-family numbers depend on order and warm OS caches.
"""
import argparse
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import time

ROOT = Path(__file__).resolve().parents[2]
FAMILIES = ['scala', 'elixir', 'wat', 'haskell', 'python', 'javascript', 'go',
            'rust', 'c', 'cpp', 'kotlin', 'fsharp', 'r']


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--swipl', required=True)
    ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--baseline', type=Path)
    ap.add_argument('--repeats', type=int, default=3)
    a = ap.parse_args()
    if a.out.exists() or not 1 <= a.repeats <= 20:
        raise SystemExit('new --out and 1..20 repeats required')
    cases = [('candidate-all', ROOT, 'all', 'python')]
    cases += [(f'candidate-{f}', ROOT, 'selected', f) for f in FAMILIES]
    if a.baseline:
        cases.insert(0, ('baseline-eager', a.baseline, None, 'python'))
    records = []
    for name, root, mode, target in cases:
        for repeat in range(a.repeats):
            env = os.environ.copy()
            env.pop('CONFORMANCE_LOAD_MODE', None)
            env['CONFORMANCE_TARGETS'] = target
            if mode:
                env['CONFORMANCE_LOAD_MODE'] = mode
            cmd = [a.swipl, '-q', '-f', 'init.pl', '-s',
                   'tests/test_wam_cross_target_conformance.pl', '-g', 'halt(0)']
            start = time.perf_counter()
            r = subprocess.run(cmd, cwd=root, env=env, text=True, capture_output=True, timeout=60)
            wall = time.perf_counter() - start
            if r.returncode or 'ERROR:' in r.stderr:
                raise RuntimeError(f'{name} failed {r.returncode}: {r.stderr}')
            parts = {f: float(t) for f, t in re.findall(r'^\[conformance-load\] (\w+) ([\d.]+) seconds$', r.stderr, re.M)}
            records.append(dict(case=name, root=str(root), repeat=repeat + 1, command=cmd,
                                mode=mode, target=target, exit=r.returncode, seconds=wall, parts=parts))
    names = [name for name, *_ in cases]
    summary = {name: {'median_seconds': statistics.median(r['seconds'] for r in records if r['case'] == name),
                      'range_seconds': [min(r['seconds'] for r in records if r['case'] == name),
                                        max(r['seconds'] for r in records if r['case'] == name)]}
               for name in names}
    version = subprocess.run([a.swipl, '--version'], text=True, capture_output=True, check=True).stdout.strip()
    a.out.write_text(json.dumps({'swipl': version, 'kind': 'fresh-process-load-only',
                                'cache_control': 'none', 'summary': summary, 'records': records}, indent=2) + '\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
