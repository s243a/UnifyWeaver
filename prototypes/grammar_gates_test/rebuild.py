#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Makes practice's 11 packets again from the public corpus, for the machine where the readers run.

    python3 rebuild.py CORPUS_DIR WORK       writes WORK/packets/, checked by the hashes in packets.json
    python3 rebuild.py places WORK           how places.json was made, where the private records are

No sentence is in this repository: places.json only says where in the corpus each one is, and which letters
each part of its reading is made of. Only Python's own library is needed. Under half a minute."""
import glob
import gzip
import hashlib
import json
import os
import sys

import packets

HERE = packets.HERE
PLACES = f'{HERE}/places.json'


def found(row):
    """For each word of the clause, where its pieces start in the sentence and how long they are. A name has several."""
    out, at = [], row['at']
    for w in row['words']:
        out.append([])
        for piece in w['text'].split():
            at = row['sentence'].index(piece, at)
            out[-1] += [at, len(piece)]
            at += len(piece)
    if at > row['at'] + len(row['clause']):
        raise SystemExit(f'{row["paragraph"]}: a word outside its clause')
    return out


def places(work):
    texts = {(t['paragraph'], t['sentence_at'], t['at'], len(t['clause'])): t for t in json.load(open(f'{work}/texts.json'))}
    rows = []
    for _, x, _ in packets.chosen('A', 'practice', work):
        t = next(t for (p, s, a, n), t in texts.items() if f'{p}:{s}+{a}+{n}' == x['id'])
        where = found(t)
        rows.append([t['paragraph'], t['sentence_at'], len(t['sentence']), t['at'], len(t['clause']),
                     [[[where[v] for v in u['verbs']], {r: [where[p] for p in ps] for r, ps in u['roles'].items()}] for u in t['uses']]])
    with open(PLACES, 'w') as f:
        f.write('[\n' + ',\n'.join(json.dumps(r, separators=(',', ':')) for r in rows) + '\n]\n')
    print(len(rows), 'places')


def record(row, text):
    """As much of a record as a packet shows."""
    _, sentence_at, long, at, n, uses = row
    sentence, words = text[sentence_at:sentence_at + long], []

    def put(spans):
        words.extend({'text': ' '.join(sentence[a:a + k] for a, k in zip(w[::2], w[1::2]))} for w in spans)
        return list(range(len(words) - len(spans), len(words)))

    return {'sentence': sentence, 'clause': sentence[at:at + n], 'uses': [{'verbs': put(v), 'roles': {r: put(s) for r, s in roles.items()}} for v, roles in uses], 'words': words}


def main(corpus, work):
    rows, text = json.load(open(PLACES)), {}
    want = {f'"{r[0]}"'.encode() for r in rows}
    for path in sorted(glob.glob(f'{corpus}/*.jsonl.gz')):
        with gzip.open(path) as f:
            for line in f:
                if line.split(b',', 1)[0].split(b':', 1)[-1].strip() in want:
                    x = json.loads(line)
                    body = ' '.join(x['text'].split())          # as gather.py reads it
                    text[x['_id']] = body[len(x['title']):].lstrip(' .') if body.startswith(x['title']) else body
    if missing := {r[0] for r in rows} - set(text):
        raise SystemExit(f'{len(missing)} paragraphs are not in this corpus')
    files = {**packets.split('A', [(n, packets.block_a(record(r, text[r[0]]))) for n, r in enumerate(rows)]), **packets.split('B', [(n, lines) for n, _, lines in packets.chosen('B', 'practice')])}
    files = {f'practice_{name}.txt': t.encode() for name, t in files.items()}
    if {n: hashlib.sha256(t).hexdigest() for n, t in files.items()} != json.load(open(f'{HERE}/packets.json')):
        raise SystemExit('not the pinned packets')
    os.makedirs(f'{work}/packets')
    for name, t in files.items():
        with open(f'{work}/packets/{name}', 'xb') as f:
            f.write(t)
    print(len(files), 'packets, as pinned')


if __name__ == '__main__':
    places(sys.argv[2]) if sys.argv[1] == 'places' else main(*sys.argv[1:])
