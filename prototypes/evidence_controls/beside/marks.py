#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""The marks of ../../sentence_claims for the words that today's rules go by."""
import importlib.util
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CLAIMS = f'{HERE}/../../sentence_claims'


def claims():
    """Its read.py. Two prototypes have a module called arms, so the other one is put back afterwards."""
    other, path = sys.modules.pop('arms', None), list(sys.path)
    spec = importlib.util.spec_from_file_location('claims_read', f'{CLAIMS}/read.py')
    out = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(out)
    sys.path[:] = path
    sys.modules.pop('arms')
    if other:
        sys.modules['arms'] = other
    return out


def marks(docs, asked):
    """asked: [(number of the doc, word)] -> [(own, above or nothing; pos, neg, none, depends or nothing; why)], as in marks.pl"""
    read = claims()
    data = {'sentences': [{'text': str(k), 'tokens': read.tokens(d)} for k, d in enumerate(docs)], 'pairs': [[str(k), str(i)] for k, i in asked]}
    p = subprocess.run(['swipl', '-q', '-g', 'marks', '-t', 'halt', 'marks.pl'], cwd=HERE, input=json.dumps(data), capture_output=True, text=True, timeout=300)
    out = [tuple(x.split('\t')) for x in p.stdout.splitlines()]
    if p.returncode or p.stderr.strip() or len(out) != len(asked):
        raise RuntimeError(p.stderr[-2000:] or 'a mark is missing')
    return out


if __name__ == '__main__':
    import spacy
    docs = [spacy.load('en_core_web_md')(t) for t in sys.argv[1:]]
    asked = [(k, t.i) for k, d in enumerate(docs) for t in d if t.pos_ in ('VERB', 'AUX', 'NOUN')]
    for (k, i), m in zip(asked, marks(docs, asked)):
        print(docs[k][i].text, *m)
