#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""Record every input of the test before a reader starts, and stop a run on anything else.

    ENCODER_DIR=... QUICK_DIR=... MNLI_DIR=... BERT_DIR=... python3 freeze.py write CAND_DIR > frozen.json
    ...                                                     python3 freeze.py check CAND_DIR
"""
import importlib.util
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location('other_freeze', f'{HERE}/../other_wordings/freeze.py')
_other = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_other)
sha, text_sha = _other.sha, _other.text_sha

PAIRS, DEPTH = 60, 30
NEAR = [c for c in _other.CODE if c.startswith('../')] + ['../other_wordings/wording.py', '../other_wordings/candidates.py', '../other_wordings/freeze.py']
CODE = ['relations.py', 'pick_pairs.py', 'gather.py', 'judge.py', 'read.py', 'result.py', 'freeze.py', 'codebook.md', 'counts.json',
        'test.json', 'practice.json', *(c for c in NEAR if not c.endswith('JUDGE_CODEBOOK.md'))]


def shortlist(cand):
    """{pair: [[sentence id, cosine, hash of the text], ...]}. Stops unless it is 60 pairs of 30 sentences."""
    out = {}
    for p in json.load(open(f'{HERE}/test.json')):
        top = json.load(open(f"{cand}/{p['id']}.json"))['top']
        if len(top) != DEPTH or len({r['id'] for r in top}) != DEPTH or not all(math.isfinite(r['cosine']) for r in top):
            raise ValueError(f"pair {p['id']} has a wrong shortlist")
        out[p['id']] = [[r['id'], r['cosine'], text_sha(r['text'])] for r in top]
    if len(out) != PAIRS:
        raise ValueError(f'{len(out)} pairs')
    return out


def build(cand):
    sys.path.insert(0, HERE)
    import relations
    import result
    return {'settings': {'move': result.MOVE, 'against': result.AGAINST, 'draws': result.DRAWS, 'seed': result.SEED, 'size': result.SIZE,
                         'planned': [list(p) for p in result.PLANNED], 'arms': list(result.ARMS)},
            'packages': {p: _other.versions.version(p) for p in _other.PACKAGES},
            'code': {c: sha(f'{HERE}/{c}') for c in CODE},
            'models': {f'{d}/{n}': sha(f'{os.environ[d]}/{n}') for d, names in _other.MODELS.items() for n in names},
            'statements': {p['id']: relations.statements(p['relation'], p['x']) for p in json.load(open(f'{HERE}/test.json'))},
            'shortlist': shortlist(cand)}


def before_reading(pairs, cand):
    """Stops unless the pairs, the codebook and every candidate's id, cosine and text are as frozen."""
    frozen = strict(f'{HERE}/frozen.json')
    if sha(pairs) != frozen['code']['test.json'] or sha(f'{HERE}/codebook.md') != frozen['code']['codebook.md']:
        raise ValueError('not the frozen pairs or codebook')
    if json.loads(json.dumps(shortlist(cand))) != frozen['shortlist']:
        raise ValueError('not the frozen sentences')


def strict(path):
    """json.load that stops on a key that is given twice."""
    def once(items):
        if len(dict(items)) != len(items):
            raise ValueError(f'{path}: a key is given twice')
        return dict(items)
    return json.load(open(path), object_pairs_hook=once)


def check(cand):
    """Stops unless everything is as frozen."""
    frozen, now = strict(f'{HERE}/frozen.json'), json.loads(json.dumps(build(cand)))
    off = [k for k in {**frozen, **now} if frozen.get(k) != now.get(k)]
    if off:
        raise ValueError(f'not as frozen: {off}')


def complete(rows, votes, shorts=None):
    """Stops unless the rows and every set of votes cover the frozen sentences, each once, with finite numbers."""
    shorts = shorts or strict(f'{HERE}/frozen.json')['shortlist']
    want = {(p, s[0]): s[1] for p, top in shorts.items() for s in top}
    keys = [(r['pair'], r['sentence']) for r in rows]
    if len(keys) != len(set(keys)) or set(keys) != set(want):
        raise ValueError('the rows are not the frozen sentences')
    for r in rows:
        if r['cosine'] != want[r['pair'], r['sentence']] or r['words'] not in (0, 1) or set(r['model']) != {'by', 'to'} or \
                not all(math.isfinite(x) for x in r['model'].values()) or set(r['prolog']) != {'by', 'to'} or \
                not {a for a, _ in r['prolog'].values()} <= {'match', 'partial', 'unknown', 'mismatch', 'no words'}:
            raise ValueError(f'a bad row: {r}')
    names = {f'{p} {s}' for p, s in want}
    if set(votes) != {'A', 'B', 'C'} or any(set(votes[n]) != names for n in 'AB'):
        raise ValueError('the votes are not on the frozen sentences')
    if not {v for n in 'ABC' for v in votes[n].values()} <= {'by', 'to', 'both', 'none', 'unsure'}:
        raise ValueError('a bad vote')


def receipt(path, files):
    """The first run writes the hashes of what it read. A later run stops on anything else."""
    now = {os.path.basename(f): sha(f) for f in files}
    if not os.path.exists(path):
        json.dump(now, open(path, 'w'), indent=1)
    elif strict(path) != now:
        raise ValueError('not the files of the first run')


if __name__ == '__main__':
    if sys.argv[1] == 'check':
        check(sys.argv[2])
        print('as frozen')
    else:
        d = build(sys.argv[2])
        body = [f'{json.dumps(k)}: {json.dumps(v, indent=1, ensure_ascii=False)}' for k, v in d.items() if k != 'shortlist']
        shorts = ',\n'.join(f'{json.dumps(p)}: {json.dumps(v)}' for p, v in d['shortlist'].items())
        print('{\n' + ',\n'.join(body) + ',\n"shortlist": {\n' + shorts + '\n}\n}')
