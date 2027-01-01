#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""python exclude.py RELEVER_DIR WORK     finds the sentences of every earlier test and practice in the corpus, with their articles

Earlier runs kept only the hash of each text. This goes once through the corpus and finds each text again. The texts that spaCy had cut
out in another way are found by their passage in run/earlier_passages.json, and then all of that passage counts. WORK/earlier.json has the
texts, for the near copies, and stays out of the repository. run/left_out.json has the hashes of the articles and the counts.
It leaves out more than it must: most of these texts were only in a list that a program looked through, and nobody judged them.
"""
import glob
import gzip
import hashlib
import json
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
TEXTS = 'search_lists/run/seen_texts', 'date_filter/run/earlier_texts', 'how_long/run/practice_texts'
ROWS = 'date_filter/run/practice', 'date_filter/run/items', 'how_long/run/practice', 'how_long/run/items', 'amounts/run/practice'
END = re.compile(r'(?<=[.!?]) (?=[A-Z"])')          # as ../missing_rules/sample.py cuts a text into sentences


def digest(text):
    return hashlib.sha256(' '.join(text.split()).encode()).hexdigest()[:16]


def article(title):
    return hashlib.sha256(title.encode()).hexdigest()[:16]


def hashes():
    """The normalized digests of all texts that an earlier test or practice of this kind held, read by somebody or not."""
    out = set()
    for f in TEXTS:
        with open(f'{HERE}/../{f}.json') as g:
            out |= set(json.load(g))
    for f in ROWS:
        with open(f'{HERE}/../{f}.jsonl') as g:
            out |= {json.loads(x)['text'] for x in g}
    return out


def pieces(text):
    """Each line, each sentence, and each sentence without the stray full stops in front that sample.py takes off."""
    for line in text.split('\n'):
        yield line
        for s in END.split(line.strip().lstrip('. ')):
            yield s
        yield from END.split(line)


def look(job):
    path, want, passages = job
    found = set()
    with gzip.open(path, 'rt') as f:
        for line in f:
            x = json.loads(line)
            found |= {(d, x['title'], ' '.join(s.split())) for s in pieces(x['text']) for d in [digest(s)] if d in want or x['_id'] in passages}
    return found


def main(folder, work):
    want = hashes()
    with open(f'{HERE}/run/earlier_passages.json') as f:
        passages = set(json.load(f))
    with ProcessPoolExecutor(4) as pool:
        found = set().union(*pool.map(look, [(p, want, passages) for p in sorted(glob.glob(f'{folder}/data/corpus/*.gz'))]))
    texts = {d: s for d, _, s in sorted(found)}
    titles = sorted({article(t) for _, t, _ in found})
    count = {'texts': len(want), 'found again by their hash': len(want & set(texts)), 'texts of theirs and of the passages': len(texts), 'articles': len(titles)}
    with open(f'{work}/earlier.json', 'x') as f:
        json.dump(texts, f, ensure_ascii=False)
    with open(f'{HERE}/run/left_out.json', 'w') as f:
        json.dump({'count': count, 'articles': titles}, f, indent=0)
        f.write('\n')
    print(count)


if __name__ == '__main__':
    main(*sys.argv[1:])
