#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""How closely a frame means the searched action: the mean of two scores of the language model.

    bare   "X took Y"                  implies  "X seized Y"                              as in ../related_words
    own    "X took part"               implies  "X seized at least one of the countries"  with the words that stand in the sentence

    python3 meaning.py jobs FRAMES.json PAIRS.json TEXTS.json              # FRAMES: [[pair, sentence, fuller.find's], ...]. Keep these two out of the repository
    MNLI_DIR=... python3 meaning.py score TEXTS.json PART.json K N
    python3 meaning.py tables FRAMES.json PAIRS.json run/frames.json run/bare.json run/own.json PART.json ...

Two pairs of stand-in names take the places of the parties, and never the searched name itself. The own words are Wikipedia's, so only a hash of
them is kept.
"""
import hashlib
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import seek  # noqa: E402  (first of all: it notes the older actions before anything replaces them)

sys.path[:0] = [f'{HERE}/../related_words', f'{HERE}/../other_wordings']
import closeness  # noqa: E402
import related  # noqa: E402

LEVELS, WAYS = related.LEVELS, related.WAYS


def key(frame):
    if frame['full'] is None:
        return None                                              # no own words: the bare frame's score stands for both
    return hashlib.sha256(f"{int(frame['named'])} {frame['full']}".encode()).hexdigest()[:16]


def asked(actions, action, frame):
    """Four pairs of texts: for each two names, what X did and what was done to X."""
    if frame['full'] is None:
        return []
    _, kind, past, before, _ = actions[action]
    out = []
    for x, y in closeness.STAND_INS[kind]:
        said = re.sub(r'\bY\b', y, re.sub(r'\bX\b', x, frame['full']))
        other = y if frame['named'] else f'at least one of the {kind}'
        out += [(said, s[0].upper() + s[1:] + '.') for s in (f'{x} {past} {before}{other}', f'{other} {past} {before}{x}')]
    return out


def mean(said, pairs):
    a, b, c, d = (said[p] for p in pairs)
    return [round((a + c) / 2, 3), round((b + d) / 2, 3)]


def closest(frames, bare, own):
    """{way: [closeness, level]} by the frame that comes closest in that way. frames: [[frame, side, level, key], ...], all of them eligible."""
    old, new = {}, {}
    for w in WAYS:
        i, some = WAYS.index(w), []
        for f, side, level, k in frames:
            same, other = bare[f]
            b = same if (side == 'a') == (w == 'by') else other
            some.append((b, b if k is None else (b + own[k][i]) / 2, -LEVELS.index(level)))
        for out, j in ((old, 0), (new, 1)):
            if any(x[j] > 0 for x in some):
                c, n = max((x[j], x[2]) for x in some)
                out[w] = [round(c, 4), LEVELS[-n]]
    return {'bare': old, 'fuller': new}


def eligible(frames):
    return [f for f in frames if related.eligible(f)]


def read(path):
    with open(path) as f:
        return json.load(f)


def write(path, thing):
    with open(path, 'w') as f:
        json.dump(thing, f, ensure_ascii=False, indent=0, sort_keys=True)


def lines(path, rows):
    with open(path, 'w') as f:
        f.write('[\n' + ',\n'.join(json.dumps(r, ensure_ascii=False) for r in rows) + '\n]\n')


def each(source, pairs):
    action = {p['id']: p['relation'] for p in read(pairs)}
    for p, s, some in read(source):
        yield p, s, action[p], eligible(some)


def jobs(source, pairs, target):
    actions, out = seek.actions(), set()
    for _, _, a, some in each(source, pairs):
        for f in some:
            out |= {*asked(actions, a, f), *closeness.asked(actions, a, f['frame'])}
    write(target, sorted(out, key=lambda t: (len(t[0]), t)))
    print(len(out), 'pairs of texts')


def score(source, target, k, n):
    import wording
    some = [tuple(t) for t in read(source)][int(k)::int(n)]
    said, model = [], wording.Entail(os.environ['MNLI_DIR'])
    for i in range(0, len(some), 320):
        said += model(some[i:i + 320])
        print(len(said), len(some), flush=True)
    write(target, [[*t, s] for t, s in zip(some, said, strict=True)])


def tables(source, pairs, frames, bare, own, *parts):
    actions, said, kept, old, new = seek.actions(), {}, [], {}, {}
    for part in parts:
        for a, b, s in read(part):
            if (a, b) in said:
                raise SystemExit('a pair of texts was scored twice')
            said[a, b] = s
    for p, s, a, some in each(source, pairs):
        for f in some:
            old.setdefault(a, {})[f['frame']] = mean(said, closeness.asked(actions, a, f['frame']))
            if key(f):
                new.setdefault(a, {})[key(f)] = mean(said, asked(actions, a, f))
        kept.append([p, s, [[f['frame'], f['side'], related.level(f), key(f)] for f in some]])
    lines(frames, kept)
    write(bare, old)
    write(own, new)


if __name__ == '__main__':
    {'jobs': jobs, 'score': score, 'tables': tables}[sys.argv[1]](*sys.argv[2:])
