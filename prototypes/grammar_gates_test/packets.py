#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""The whole message for a reader, and what a reply must look like.

    python3 packets.py A practice|test WORK OUT_DIR
    python3 packets.py B practice|test OUT_DIR
    python3 packets.py pin WORK                     # writes the hashes of practice's packets to packets.json

Packets are only written if every private record is the one that was drawn, and if the
bytes are the pinned ones. The test's packets are pinned with the freeze, after practice.

A packet has the codebook, how to answer, and the items: no score, no kind of verb,
no arm and nothing about what is hoped for. Every reader gets the same order, by hash."""
import hashlib
import json
import os
import re
import sys

import draw

HERE = os.path.dirname(os.path.abspath(__file__))
SIZE = {'A': 50, 'B': 40}
FORM = {'A': r'(\d+) (right|wrong|unsure|broken)', 'B': r'(\d+) (\d{1,3}) (common|odd|impossible)'}
LIKE = {'A': 'with the item\'s number and one of the four words: `12 right`',
        'B': 'with the item\'s number, the points of the one named first, and one of the three words: `12 70 odd`'}
ASK = '''
# How to answer

Answer every item, in order, one line each, {}. Write nothing else, before, between or after. Use no tool, open no file and look nothing up.

# The items
'''
NAMES = {'agent': 'who did it', 'theme': 'what it was done to', 'destination': 'where it went', 'goal': 'to what'}


def words(row, places):
    return ' '.join(row['words'][p]['text'] for p in places)


def reading(row):
    """A reading in plain words, a line for each deed."""
    out = []
    for u in row['uses']:
        verbs, roles = u['verbs'], u['roles']
        line = [f'deed: {words(row, verbs[:1])}', *(f'{NAMES[r]}: {words(row, roles[r])}' for r in ('agent', 'theme', 'destination') if r in roles)]
        if 'goal' in roles:
            line.append(f'in order to: {words(row, verbs[1:])} {words(row, roles["goal"])}')
        out.append('- ' + ' | '.join(line))
    return out


def block_a(row):
    lines = [f'sentence: {row["sentence"]}']
    if row['clause'] != row['sentence'][:-1]:
        lines.append(f'the part that was read: {row["clause"]}')
    return lines + ['reading:', *reading(row)]


def block_b(pair):
    return [f'sentence: {pair["sentence"]}', f'first: the {pair["first"]}', f'second: the {pair["second"]}', f'the deed: {pair["goal"]}']


def head(which):
    with open(f'{HERE}/CODEBOOK_{which}.md', encoding='utf-8') as f:
        return f.read() + ASK.format(LIKE[which])


def split(which, blocks):
    """{name: the whole message}. ``blocks`` are (number, lines)."""
    size, out = SIZE[which], {}
    for k in range(0, len(blocks), size):
        for _, lines in blocks[k:k + size]:
            if any('\n' in x for x in lines):
                raise ValueError('a line break inside an item')
        out[f'{which.lower()}{k // size:03}'] = head(which) + ''.join(f'\n## {n}\n' + '\n'.join(lines) + '\n' for n, lines in blocks[k:k + size])
    return out


def answers(which, reply, numbers):
    """{number: answer}, or None if the reply isn't one line for each item, in order, and nothing else."""
    said = [re.fullmatch(FORM[which], x.strip()) for x in reply.strip().splitlines()]
    if not all(said) or [int(m[1]) for m in said] != list(numbers):
        return None
    if which == 'A':
        return {int(m[1]): m[2] for m in said}
    return None if any(int(m[2]) > 100 for m in said) else {int(m[1]): (int(m[2]), m[3]) for m in said}


def same(items, texts):
    """Stops unless each private record gives exactly what the repository has of it:
    the id, the kinds, the rules and the hash of all that a judge is shown."""
    if len(items) != len(texts):
        raise SystemExit('not as many records as items')
    for x, t in zip(items, texts):
        if set(t) != set(draw.RECORD) or t['sentence'][t['at']:t['at'] + len(t['clause'])] != t['clause']:
            raise SystemExit(f'{x["id"]}: not a whole record')
        made = json.loads(json.dumps(draw.public(t)))
        if made != {k: x[k] for k in made}:
            raise SystemExit(f'{x["id"]}: not the record that was drawn')


def chosen(which, part, work=None):
    """(number, item, lines) in the order of the packets. Numbers count within the part."""
    if which == 'A':
        items, texts = json.load(open(f'{HERE}/items.json'))['items'], json.load(open(f'{work}/texts.json'))
        same(items, texts)
        rows = [(x['id'], x, block_a(t)) for x, t in zip(items, texts) if x['part'] == part or (part, x['part']) == ('test', 'helper')]
    else:
        rows = [(x['sentence'], x, block_b(x)) for x in json.load(open(f'{HERE}/pairs.json')) if x['part'] == part]
    rows.sort(key=lambda r: hashlib.sha256(f'packet {r[0]}'.encode()).hexdigest())
    return [(n, x, lines) for n, (_, x, lines) in enumerate(rows)]


def made(which, part, work=None):
    """{file name: bytes}"""
    return {f'{part}_{name}.txt': text.encode() for name, text in split(which, [(n, lines) for n, _, lines in chosen(which, part, work)]).items()}


def pins(work):
    return {name: hashlib.sha256(text).hexdigest() for which in 'AB' for name, text in made(which, 'practice', work).items()}


def main(which, *where):
    if which == 'pin':
        with open(f'{HERE}/packets.json', 'w') as f:
            f.write(json.dumps(pins(*where), indent=1, sort_keys=True) + '\n')
        return
    part, work, out = where if which == 'A' else (where[0], None, where[1])
    files, pinned = made(which, part, work), json.load(open(f'{HERE}/packets.json'))
    if files and {n: hashlib.sha256(t).hexdigest() for n, t in files.items()} != {n: h for n, h in pinned.items() if n.startswith(f'{part}_{which.lower()}')}:
        raise SystemExit('not the pinned packets')
    for name, text in files.items():
        with open(f'{out}/{name}', 'xb') as f:
            f.write(text)
    print(len(files), 'packets')


if __name__ == '__main__':
    main(*sys.argv[1:])
