#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""Record every input of the test before a reader starts, and stop a run on anything else.

    ENCODER_DIR=... QUICK_DIR=... MNLI_DIR=... BERT_DIR=... python3 freeze.py CAND_DIR > frozen.json
"""
import hashlib
import importlib.metadata as versions
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SEARCHES, DEPTH = 100, 30
CODE = ['pick_searches.py', 'candidates.py', 'wording.py', 'judge.py', 'orders.py', 'result.py', 'freeze.py',
        'searches.json', 'words.json', 'questions.json', '../sentence_structure_test/arms.py',
        '../sentence_structure_test/parse_roles.py', '../sentence_structure_test/retrieve.py',
        '../sentence_structure_test/JUDGE_CODEBOOK.md', '../fallback_rules/from_spacy.py', '../fallback_rules/suggest.py',
        '../fallback_rules/rules.pl', '../fallback_rules/defaults.pl', '../fallback_rules/qa.py', '../attention_links/bert.py']
MODELS = {'ENCODER_DIR': ['model.onnx', 'tokenizer.json'], 'QUICK_DIR': ['model.onnx', 'tokenizer.json'],
          'MNLI_DIR': ['weights.bin', 'vocab.json', 'merges.txt', 'config.json'], 'BERT_DIR': ['weights.bin', 'vocab.txt']}
PACKAGES = ('numpy', 'onnxruntime', 'tokenizers', 'torch', 'transformers', 'spacy', 'en-core-web-md', 'en-core-web-sm')


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while block := f.read(1 << 20):
            h.update(block)
    return h.hexdigest()


def text_sha(text):
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def shortlist(cand):
    """{search: [[sentence id, cosine, hash of the text], ...]}. Stops unless it is 100 searches of 30 sentences."""
    out = {}
    for r in json.load(open(f'{HERE}/searches.json')):
        e = str(r['event_id'])
        top = json.load(open(f'{cand}/{e}.json'))['top']
        out[e] = [[x['id'], x['cosine'], text_sha(x['text'])] for x in top]
        if len(top) != DEPTH or len({x['id'] for x in top}) != DEPTH or not all(math.isfinite(x['cosine']) for x in top):
            raise ValueError(f'search {e} has a wrong shortlist')
    if len(out) != SEARCHES:
        raise ValueError(f'{len(out)} searches')
    return out


def build(cand):
    import orders
    import result
    import wording
    asks = json.load(open(f'{HERE}/questions.json'))
    return {'settings': {'match': orders.MATCH, 'opening': orders.OPENING, 'top': result.TOP, 'draws': result.DRAWS,
                         'seed': result.SEED, 'planned': [list(p) for p in result.PLANNED]},
            'packages': {p: versions.version(p) for p in PACKAGES},
            'code': {c: sha(f'{HERE}/{c}') for c in CODE},
            'models': {f'{d}/{n}': sha(f'{os.environ[d]}/{n}') for d, names in MODELS.items() for n in names},
            'statements': {e: wording.statement(q, orders.OPENING) for e, q in asks.items()},
            'shortlist': shortlist(cand)}


def check(cand):
    """Stops unless everything is as frozen."""
    frozen, now = json.load(open(f'{HERE}/frozen.json')), json.loads(json.dumps(build(cand)))
    off = [k for k in frozen if frozen[k] != now.get(k)]
    if off or set(frozen) != set(now):
        raise ValueError(f'not as frozen: {off}')


def complete(rows, votes, shorts):
    """Stops unless the rows and every set of votes cover the frozen pairs, each once, with finite numbers."""
    want = {(e, s[0]): s[1] for e, top in shorts.items() for s in top}
    keys = [(r['query'], r['sentence']) for r in rows]
    if len(keys) != len(set(keys)) or set(keys) != set(want):
        raise ValueError('the rows are not the frozen pairs')
    for r in rows:
        if r['cosine'] != want[r['query'], r['sentence']] or not math.isfinite(r['model']) or r['words'] not in (0, 1) \
                or r['answer'] not in ('match', 'partial', 'unknown', 'mismatch', 'no words'):
            raise ValueError(f'a bad row: {r}')
    for name, v in votes.items():
        if set(v) != {f'{e} {s}' for e, s in want} or not set(v.values()) <= {'yes', 'no', 'unsure'}:
            raise ValueError(f'the votes of {name} are not the frozen pairs')


if __name__ == '__main__':
    d = build(sys.argv[1])
    body = [f'{json.dumps(k)}: {json.dumps(v, indent=1, ensure_ascii=False)}' for k, v in d.items() if k != 'shortlist']
    shorts = ',\n'.join(f'{json.dumps(e)}: {json.dumps(v)}' for e, v in d['shortlist'].items())
    print('{\n' + ',\n'.join(body) + ',\n"shortlist": {\n' + shorts + '\n}\n}')
