#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""python packets.py items.json OUT_DIR     q000.txt ...: the whole message for one reader, and nothing else is given

Also how a reply must look, and what must be known about the session that gave it. ../how_long/reading.py asks for this file by its name."""
import hashlib
import json
import re
import sys

import read

HERE = read.HERE
SIZE, ANSWERS = 60, ('yes', 'no', 'unknown', 'broken')
READERS = {'A': 'claude', 'B': 'gemini', 'C': 'kimi'}
RECEIPT = {'packet', 'reader', 'program', 'version', 'model', 'session', 'started', 'try', 'setup', 'tools_offered', 'tool_calls', 'sent', 'reply', 'log', 'attest', 'first_try'}
SETUP = {'program', 'version', 'model', 'session', 'command', 'given', 'tools_offered', 'evidence', 'attest'}
BY_PROGRAM = 'reading.py read this from the whole event log that the program printed'
BY_READER_OF_LOG = 'I read the whole log of this session. It is complete, and it shows no tool call, asked for or run.'
BY_READER_OF_SETUP = 'The files named in evidence show that a new session is given this and nothing else, that nothing is searched, remembered or carried over by itself, and that the log has every tool call, asked for or run.'
SLACK_SETUP = 'The evidence is a practice thread. It shows that this reader answers in the thread in the asked form. It does not show which tools it has or what else it read.'
SLACK_SESSION = 'The log is the whole Slack thread as it was read back. It does not show whether the reader used a tool or read anything else. By its own words to John it read nothing but this thread, and used no tool but to read it and to post this reply.'
SLACK_MORE = {'address', 'told'}          # of the thread, and what the reader told John about itself, by hash
SLACK_KEYS = {'poster', 'reader', 'signed', 'dispatch'}          # the Slack ids, how a tool signs the reader's posts, and the only other message that is allowed
SELF = 'as it calls itself: '
NOT_SHOWN = -1          # how many tools, where nobody can see it
PROMPT = """Use the Slack plugin to read one thread and answer it.

The thread: ADDRESS

1. Read that whole thread: the first message and all replies under it. Read nothing else in Slack, and don't search the web or use any other tool.
2. It has rules and then {items} items, each with a number. Judge each item yourself, by those rules, from its sentence alone.
3. Post one reply inside that thread, not in the channel. It must have exactly {items} lines, in the order of the thread, each with the item's number and one word: yes, no, unknown or broken. For example: 12 yes
   Write nothing else in the reply.
4. Then tell me here, not in Slack, which model and version you are, and whether you read or used anything besides that thread."""
ASK = '''
# How to answer

Answer every item, in order, one line each, with the item's number and one of the four words: `12 yes`. Write nothing else, before, between or after. Use no tool, open no file and look nothing up.

# The items
'''
MARKS = re.compile(r'[*_`~#|<>\\]|\]\(')          # Slack may take these for type marks or links, so no item has one
SLACK, FIRST, LAST = 4500, '*Reading task.* Please wait for the message that says "That\'s all", and read nothing but this thread.\n\n', "That's all. Please answer in this thread, in one message if you can."


def sha(data):
    return hashlib.sha256(data.encode() if isinstance(data, str) else data).hexdigest()


def book():
    with open(f'{HERE}/CODEBOOK.md', encoding='utf-8') as f:
        return f.read()


def packet(items):
    """items: [(number, item)]. What the draw, the rules or the models say isn't in it."""
    out = [book(), ASK]
    for n, x in items:
        said = x['sentence'], x['statement']
        if any(not isinstance(s, str) or len(s.split()) < 3 or s.splitlines() != [s] for s in said) or any(map(MARKS.search, said)) or not re.search(r' (more|less) than [\d.,]+ [a-z ]+\.$', said[1]):
            raise ValueError(f'{n}: not a statement')
        out.append('\n## {}\nsentence: {}\nstatement: {}\n'.format(n, *said))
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


def messages(text):
    """A packet as messages that Slack takes: cut before a heading, never inside an item."""
    out = ['']
    for part in re.split(r'(?m)^(?=#+ )', text):
        if len(part) > SLACK:
            raise ValueError('a part is too long for one message')
        if len(out[-1]) + len(part) > SLACK:
            out.append('')
        out[-1] += part
    return [FIRST, *(m.strip() for m in out if m.strip()), LAST]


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
