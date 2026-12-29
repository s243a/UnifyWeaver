#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""How closely the frames mean the searched action, scored as in ../fuller_frames/meaning.py.

    python3 closer.py jobs FRAMES.json PAIRS.json TEXTS.json              # FRAMES: [[pair, sentence, more.find's], ...]. Keep these two out of the repository
    MNLI_DIR=... python3 closer.py score TEXTS.json PART.json K N
    python3 closer.py tables FRAMES.json PAIRS.json run/frames.json run/bare.json run/own.json PART.json ...

A frame that holds the searched word itself counts here too. The own words are Wikipedia's, so only a hash of them is kept.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import seek  # noqa: E402  (first of all: it notes the older actions before anything replaces them)

sys.path.insert(0, f'{HERE}/../fuller_frames')
import meaning  # noqa: E402

closeness, related, WAYS, LEVELS = meaning.closeness, meaning.related, meaning.WAYS, meaning.LEVELS


def usable(frames):
    """Every frame whose other party isn't surely wrong, with the searched word in it or not."""
    return [f for f in frames if related.level(f)]


def kept(frame):
    return [frame['frame'], frame['side'], related.level(frame), meaning.key(frame), frame['rule']]


def closest(frames, bare, own):
    """bare and fuller as they were, by the frames that ../fuller_frames uses, and more by all of them. frames: [kept(f), ...]"""
    old = [f[:4] for f in frames if f[4] is None]
    return {**meaning.closest(old, bare, own), 'more': meaning.closest([f[:4] for f in frames], bare, own)['fuller']}


def better(a, b):
    """The closer of two readings in each way, and at the same closeness the better known party."""
    out = dict(a)
    for w, x in b.items():
        if w not in out or (x[0], -LEVELS.index(x[1])) > (out[w][0], -LEVELS.index(out[w][1])):
            out[w] = x
    return out


def each(source, pairs):
    action = {p['id']: p['relation'] for p in meaning.read(pairs)}
    for p, s, some in meaning.read(source):
        yield p, s, action[p], usable(some)


def jobs(source, pairs, target):
    actions, out = seek.actions(), set()
    for _, _, a, some in each(source, pairs):
        for f in some:
            out |= {*meaning.asked(actions, a, f), *closeness.asked(actions, a, f['frame'])}
    meaning.write(target, sorted(out, key=lambda t: (len(t[0]), t)))
    print(len(out), 'pairs of texts')


def scored(parts):
    said = {}
    for part in parts:
        for a, b, s in meaning.read(part):
            if (a, b) in said:
                raise SystemExit('a pair of texts was scored twice')
            said[a, b] = s
    return said


def put_together(rows, said):
    """rows: (pair, sentence, action, frames). The frames as they are kept, and their two tables of closeness."""
    actions, out, bare, own = seek.actions(), [], {}, {}
    for p, s, a, some in rows:
        for f in some:
            bare.setdefault(a, {})[f['frame']] = meaning.mean(said, closeness.asked(actions, a, f['frame']))
            if meaning.key(f):
                own.setdefault(a, {})[meaning.key(f)] = meaning.mean(said, meaning.asked(actions, a, f))
        out.append([p, s, [kept(f) for f in some]])
    return out, bare, own


def tables(source, pairs, frames, bare, own, *parts):
    rows, old, new = put_together(each(source, pairs), scored(parts))
    meaning.lines(frames, rows)
    meaning.write(bare, old)
    meaning.write(own, new)


if __name__ == '__main__':
    {'jobs': jobs, 'score': meaning.score, 'tables': tables}[sys.argv[1]](*sys.argv[2:])
