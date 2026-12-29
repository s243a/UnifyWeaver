#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""How closely the frames mean the searched action, scored as in ../fuller_frames/meaning.py.

    python3 closer.py jobs FRAMES.json PAIRS.json TEXTS.json              # FRAMES: [[pair, sentence, more.find's], ...]. Keep these two out of the repository
    MNLI_DIR=... python3 closer.py score TEXTS.json PART.json K N
    python3 closer.py tables FRAMES.json PAIRS.json run/frames.json run/bare.json run/own.json PART.json ...

A frame that holds the searched word itself counts here too. The own words are Wikipedia's, so only a hash of them is kept.
"""
import hashlib
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import seek  # noqa: E402  (first of all: it notes the older actions before anything replaces them)

sys.path.insert(0, f'{HERE}/../fuller_frames')
import meaning  # noqa: E402

RULES = ('searched word', 'amount', 'moved', 'two_sides', 'nobodys')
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


def well_formed(found, bare, own, action, rules):
    """Stops unless every kept frame is what kept() gives and has its two scores, and no score is left over."""
    for f in (f for *_, some in found for f in some):
        if not (isinstance(f, list) and len(f) == 5 and isinstance(f[0], str) and f[1] in ('a', 'b') and f[2] in LEVELS
                and (f[3] is None or isinstance(f[3], str) and len(f[3]) == 16) and f[4] in rules):
            raise SystemExit('a frame that is none')
    for table, i in ((bare, 0), (own, 3)):
        if {(a, f) for a, t in table.items() for f in t} != {(action[p], f[i]) for p, _, some in found for f in some if f[i] is not None}:
            raise SystemExit('the closeness is not that of the frames')
        if not all(isinstance(both, list) and len(both) == 2 and all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in both)
                   for t in table.values() for both in t.values()):
            raise SystemExit('a closeness that is no pair of numbers')


def each(source, pairs):
    action = {p['id']: p['relation'] for p in meaning.read(pairs)}
    for p, s, some in meaning.read(source):
        yield p, s, action[p], usable(some)


def needed(source, pairs):
    actions = seek.actions()
    return {t for _, _, a, some in each(source, pairs) for f in some for t in (*meaning.asked(actions, a, f), *closeness.asked(actions, a, f['frame']))}


def jobs(source, pairs, target):
    out = needed(source, pairs)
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
    said, want = scored(parts), needed(source, pairs)
    if set(said) != want:
        raise SystemExit(f'{len(want - set(said))} pairs of texts without a score, and {len(set(said) - want)} scores that nobody asked for')
    rows, old, new = put_together(each(source, pairs), said)
    meaning.lines(frames, rows)
    meaning.write(bare, old)
    meaning.write(own, new)
    out = {'pairs of texts': len(want), 'their sha256': hashlib.sha256(json.dumps(sorted(want)).encode()).hexdigest(), 'with their scores': hashlib.sha256(json.dumps(sorted(map(list, said.items()))).encode()).hexdigest()}
    meaning.write(f'{os.path.dirname(frames)}/scored.json', out)
    print(out)


if __name__ == '__main__':
    {'jobs': jobs, 'score': meaning.score, 'tables': tables}[sys.argv[1]](*sys.argv[2:])
