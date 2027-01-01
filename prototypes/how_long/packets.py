#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""python packets.py items.json OUT_DIR     q000.txt ...: the whole message for one reader, and nothing else is given

Also how a reply must look, and what must be known about the session that gave it."""
import hashlib
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SIZE, ANSWERS = 70, ('yes', 'no', 'unknown', 'broken')
READERS = {'A': 'claude', 'B': 'gemini', 'C': 'claude'}
RECEIPT = {'packet', 'reader', 'program', 'version', 'model', 'session', 'started', 'try', 'setup', 'tools_offered', 'tool_calls', 'sent', 'reply', 'log', 'attest', 'first_try'}
SETUP = {'program', 'version', 'model', 'session', 'command', 'given', 'tools_offered', 'evidence', 'attest'}
BY_PROGRAM = 'reading.py read this from the whole event log that the program printed'
BY_READER_OF_LOG = 'I read the whole log of this session. It is complete, and it shows no tool call, asked for or run.'
BY_READER_OF_SETUP = 'The files named in evidence show that a new session is given this and nothing else, that nothing is searched, remembered or carried over by itself, and that the log has every tool call, asked for or run.'
ASK = '''
# How to answer

Answer every item, in order, one line each, with the item's number and one of the four words: `12 yes`. Write nothing else, before, between or after. Use no tool, open no file and look nothing up.

# The items
'''


def sha(data):
    return hashlib.sha256(data.encode() if isinstance(data, str) else data).hexdigest()


def book():
    with open(f'{HERE}/CODEBOOK.md', encoding='utf-8') as f:
        return f.read()


def packet(items):
    """items: [(number, item)]. What the draw, the rules or the models say isn't in it."""
    out = [book(), ASK]
    for n, x in items:
        said = x['sentence'], x['clause'], x['when']
        if any(not isinstance(s, str) or len(s.split()) < 2 or s.splitlines() != [s] for s in said) or f'{said[1]} {said[2]}.' != x['statement']:
            raise ValueError(f'{n}: not a statement')
        out.append('\n## {}\nsentence: {}\nevent: {}\nlength: {}\n'.format(n, *said))
    return ''.join(out)


def split(items, letter='q'):
    items = list(items)
    return {f'{letter}{k // SIZE:03}': packet(items[k:k + SIZE]) for k in range(0, len(items), SIZE)}


def blocks(text):
    """{number: an item's lines}, read back from a packet"""
    return {int(b.split('\n', 1)[0]): b for b in text[len(book()) + len(ASK):].split('\n## ')[1:]}


def differing(sent, a, b):
    """The packets for the third reader, from the packets and replies of the first two, in order. By machine: it prints and says nothing about the answers."""
    some = {}
    for text, *replies in zip(sent, a, b):
        x, y = (answers(r, asked(text)) for r in replies)
        if x is None or y is None:
            raise SystemExit('a reply is not in the right form')
        some.update({n: b for n, b in blocks(text).items() if x[n] != y[n]})
    some = [b for _, b in sorted(some.items())]
    return {f't{k // SIZE:03}': ''.join([book(), ASK, *('\n## ' + b for b in some[k:k + SIZE])]) for k in range(0, len(some), SIZE)}


def asked(text):
    """The numbers of a packet's items."""
    return [int(n) for n in re.findall(r'^## (\d+)$', text, re.M)]


def answers(reply, numbers):
    """{number: word}, or None if the reply isn't one line for each item, in order, and nothing else. It never says what an answer was."""
    lines = [x.strip() for x in reply.strip().splitlines()]
    said = [re.fullmatch(r'(\d+) (yes|no|unknown|broken)', x) for x in lines]
    if not all(said) or [int(m[1]) for m in said] != list(numbers):
        return None
    return {int(m[1]): m[2] for m in said}


def main():
    with open(sys.argv[1]) as f:
        items = json.load(f)['items']
    for name, text in split(enumerate(items)).items():
        with open(f'{sys.argv[2]}/{name}.txt', 'xb') as f:          # bytes, so that no system changes the line ends
            f.write(text.encode())
    print(len(items), 'items')


if __name__ == '__main__':
    main()
