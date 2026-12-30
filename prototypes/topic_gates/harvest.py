#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (s243a)
"""Sentences in which Prolog's rules for the searched word read something, for many actions. No label and no score of a model is read.

    python3 harvest.py find    RELEVER_DIR WORK_DIR                 # paragraphs with an action word near a name, drawn by a hash
    python3 harvest.py cut     RELEVER_DIR WORK_DIR practice|test   # their sentences, one of each paragraph and action
    python3 harvest.py pairs   WORK_DIR practice|test
    python3 harvest.py read    WORK_DIR practice|test K N           # what Prolog reads in them, by ../other_party/look.py
    python3 harvest.py draw    WORK_DIR practice|test               # which readings are judged, by a rule and a hash

practice: actions that were judged before, in sentences that weren't. test: actions that were never judged.
"""
import collections
import glob
import gzip
import hashlib
import heapq
import json
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import actions  # noqa: E402  (first of all: it notes the older actions before anything replaces them)

SEED, PARAGRAPHS, SENTENCES, EACH_NAME, NEAR, PART = 'topic gates 20270125', 220, 130, 6, 80, 1500
KEPT = {'practice': {'plain': 5, 'other': 7}, 'test': {'plain': 9, 'other': 12}}


def order(*key):
    return hashlib.sha256(' '.join((SEED, *key)).encode()).hexdigest()


WORD = re.compile(r"\w+")


class Look:
    """Finds an action word with a name of the right kind near it."""
    def __init__(self, some):
        self.some = some
        words = {k: re.compile(r'\b(?:' + v[0] + ')', re.I) for k, v in self.some.items()}
        self.long = {k: r for k, r in words.items() if ' ' in self.some[k][0]}               # several words, so looked up in the text itself
        self.short = {k: r for k, r in words.items() if k not in self.long}
        self.anchors, self.kind = actions.anchors(), actions.kinds()
        self.name = re.compile('|'.join(rf'\b(?:{a})' for a in self.anchors.values()), re.I)
        self.which = {x: re.compile(rf'\b(?:{a})', re.I) for x, a in self.anchors.items()}
        self.names_of, self.actions_of = {}, {}

    def names(self, text):
        for m in self.name.finditer(text):
            if m[0] not in self.names_of:
                self.names_of[m[0]] = [x for x, r in self.which.items() if (f := r.match(m[0])) and f.end() == len(m[0])]
            for x in self.names_of[m[0]]:
                yield m.start(), m.end(), x

    def __call__(self, text):
        """{action: [names near its word]}"""
        out = collections.defaultdict(set)
        for a, b, x in self.names(text):
            start, end = max(0, a - NEAR), min(len(text), b + NEAR)
            found = [(k, m.start(), m.end()) for k, r in self.long.items() for m in r.finditer(text, start, end)]
            for m in WORD.finditer(text, start, end):
                w = m[0].lower()
                if w not in self.actions_of:
                    self.actions_of[w] = [k for k, r in self.short.items() if r.match(w)]
                found += [(k, m.start(), m.end()) for k in self.actions_of[w]]
            for k, c, d in found:
                if x in self.kind[self.some[k][1]] and (d <= a or c >= b):
                    out[k].add(x)
        return {k: sorted(v) for k, v in out.items()}


def find_part(job):
    path, some = job
    look, kept = Look(some), collections.defaultdict(list)
    for line in gzip.open(path, 'rt'):
        r = json.loads(line)
        for k in look(' '.join(r['text'].split())):
            row = (-int(order(k, r['_id'])[:15], 16), r['_id'])
            (heapq.heappush if len(kept[k]) < PARAGRAPHS else heapq.heappushpop)(kept[k], row)
    return dict(kept)


def corpus(root):
    return sorted(glob.glob(f'{root}/data/corpus/*.gz'))


def find(root, work):
    kept = collections.defaultdict(list)
    with ProcessPoolExecutor(4) as pool:
        for part in pool.map(find_part, [(p, actions.everything()) for p in corpus(root)]):
            for k, rows in part.items():
                kept[k] += rows
    out = {k: [i for _, i in heapq.nlargest(PARAGRAPHS, set(rows))] for k, rows in sorted(kept.items())}
    for which in ('practice', 'test'):
        part = {k: v for k, v in out.items() if k in actions.of(which)}
        actions.write(f'{work}/{which}_paragraphs.json', part)
        print(which, len(part), 'actions,', sum(map(len, part.values())), 'paragraphs')


def cut_part(job):
    path, need, which = job
    sys.path.insert(0, f'{HERE}/../sentence_structure_test')
    import retrieve
    look, out = Look(actions.of(which)), []
    for pid, rows in retrieve.scan((path, set(need))).items():
        for sid, text in rows:
            for k, names in look(text).items():
                if k in need[pid]:
                    out.append((k, sid, text, names))
    return out


def cut(root, work, which):
    need = collections.defaultdict(list)
    for k, ids in actions.read(f'{work}/{which}_paragraphs.json').items():
        for i in ids:
            need[i].append(k)
    sentences, texts = actions.judged()
    with ProcessPoolExecutor(4) as pool:
        rows = [r for part in pool.map(cut_part, [(p, dict(need), which) for p in corpus(root)]) for r in part]
    out, gone = [], 0
    for action in sorted({r[0] for r in rows}):
        count, paragraphs, mine = collections.Counter(), set(), set()
        for k, sid, text, names in sorted((r for r in rows if r[0] == action), key=lambda r: order(action, r[1])):
            if sid in sentences or actions.digest(text) in texts:
                gone += 1
                continue
            x = min(names, key=lambda n: (count[n], order(action, sid, n)))
            if count[x] < EACH_NAME and sid.split('#')[0] not in paragraphs and text not in mine and len(mine) < SENTENCES:
                count[x] += 1
                paragraphs.add(sid.split('#')[0])
                mine.add(text)
                out.append({'relation': action, 'x': x, 'id': sid, 'text': text})
    actions.write(f'{work}/{which}_sentences.json', out)
    print(len(out), 'sentences,', len({r['relation'] for r in out}), 'actions;', gone, 'judged before and left out')


def pairs(work, which):
    """One pair of an action and a name for all its sentences, in the form that the older scripts read."""
    groups, out = collections.defaultdict(list), []
    for r in actions.read(f'{work}/{which}_sentences.json'):
        groups[r['relation'], r['x']].append(r)
    names = actions.anchors()
    os.makedirs(f'{work}/{which}', exist_ok=True)
    for i, ((k, x), rows) in enumerate(sorted(groups.items())):
        out.append({'id': f'{which[0]}{i:05}', 'relation': k, 'x': x, 'anchor': names[x]})
        actions.write(f"{work}/{which}/{out[-1]['id']}.json", {'top': [{'id': r['id'], 'text': r['text'], 'cosine': 0.} for r in rows]})
    actions.write(f'{work}/{which}_pairs.json', out)
    print(len(out), 'pairs')


def read(work, which, k, n):
    """Every Nth part from the Kth. ../other_party/look.py reads each part with one run of Prolog."""
    sys.path.insert(0, f'{HERE}/../other_party')
    import look
    import relations
    look.ACTIONS = actions.everything()
    relations.TEST, relations.PRACTICE = look.ACTIONS, {}
    rows, parts, size = actions.read(f'{work}/{which}_pairs.json'), [[]], 0
    for p in rows:
        parts[-1].append(p)
        size += len(actions.read(f"{work}/{which}/{p['id']}.json")['top'])
        if size >= PART:
            parts, size = parts + [[]], 0
    for i, part in list(enumerate(parts))[int(k)::int(n)]:
        target = f'{work}/{which}_read_{i:03}.json'
        if part and not os.path.exists(target):
            actions.write(f'{target}.pairs', part)
            look.main(f'{target}.pairs', f'{work}/{which}', f'{target}.part')
            os.replace(f'{target}.part', target)
            print(i, 'of', len(parts), flush=True)


def shape(row):
    """The rules that read a sentence: the plain clause alone, or others too."""
    return 'plain' if {q for w in ('by', 'to') for r in row[w] for q in r[:2]} == {'clause'} else 'other'


def plain(text):
    """The text without case, spaces or marks, so that the same sentence is known again under another id."""
    return hashlib.sha256(''.join(re.findall(r'\w', text.casefold())).encode()).hexdigest()


def once(rows, text, before):
    """One reading of each paragraph and each text over all actions, and none that practice has. Which one stays is drawn by a hash, before any label."""
    seen, out, gone = {k: set(v) for k, v in before.items()}, [], collections.Counter()
    for r in sorted(rows, key=lambda r: order('once', r['relation'], r['sentence'])):
        mine = {'paragraph': r['sentence'].split('#')[0], 'text': plain(text[r['sentence']])}
        why = next((f'{k} of practice' if v in before[k] else f'{k} of another action' for k, v in mine.items() if v in seen[k]), None)
        if why:
            gone[why] += 1
            continue
        for k, v in mine.items():
            seen[k].add(v)
        out.append(r)
    return out, gone


def texts(work, which, folder=HERE):
    """{(pair, sentence): text} of the declared pairs only. Stops unless each stands there once and they are exactly the ones with a reading."""
    rows = [(p['id'], r['id'], r['text']) for p in actions.read(f'{folder}/{which}_pairs.json') for r in actions.read(f"{work}/{which}_cand/{p['id']}.json")['top']]
    reading = [(r['pair'], r['sentence']) for r in actions.read(f'{folder}/run/{which}_readings.json')]
    out = {(p, s): t for p, s, t in rows}
    if len(out) != len(rows) or len(set(reading)) != len(reading) or set(out) != set(reading):
        raise SystemExit(f'the sentences of {which} are not exactly those with a reading')
    if len({s for _, s in out}) != len({(s, t) for (_, s), t in out.items()}):
        raise SystemExit(f'a sentence of {which} has two texts')
    return out


def of_practice(work):
    rows = texts(work, 'practice')
    return {'paragraph': {s.split('#')[0] for _, s in rows}, 'text': {plain(t) for t in rows.values()}}


def draw(work, which):
    """At most KEPT readings of each action and kind, so that the rarer rules and the rarer actions are seen often enough. sampled says what share was kept."""
    some, found = collections.defaultdict(list), [r for path in sorted(glob.glob(f'{work}/{which}_read_???.json')) for r in actions.read(path) if r['by'] or r['to']]
    if which == 'test':
        if os.path.exists(f'{HERE}/frozen.json'):
            raise SystemExit('the test is frozen')
        found, gone = once(found, {r['id']: r['text'] for r in actions.read(f'{work}/test_sentences.json')}, of_practice(work))
        print('taken out:', dict(gone))
    for r in found:
        some[r['relation'], shape(r)].append(r)
    out = []
    for (k, kind), rows in sorted(some.items()):
        kept = sorted(rows, key=lambda r: order('draw', k, r['sentence']))[:KEPT[which][kind]]
        out += [{**{n: r[n] for n in ('pair', 'relation', 'sentence', 'by', 'to')}, 'sampled': round(len(kept) / len(rows), 4)} for r in kept]
    actions.write(f'{HERE}/run/{which}_readings.json', sorted(out, key=lambda r: (r['pair'], r['sentence'])))
    if which == 'test':
        shared = actions.shared([r['text'] for w in ('practice', 'test') for r in actions.read(f'{work}/{w}_sentences.json')])
        actions.write(f'{HERE}/run/test_shared.json', shared)
        print(len(shared), 'actions share a word with one of practice')
    want, rows = {(r['pair'], r['sentence']) for r in out}, actions.read(f'{work}/{which}_pairs.json')
    os.makedirs(f'{work}/{which}_cand', exist_ok=True)
    mine = [p for p in rows if p['id'] in {a for a, _ in want}]
    for p in mine:
        top = [r for r in actions.read(f"{work}/{which}/{p['id']}.json")['top'] if (p['id'], r['id']) in want]
        actions.write(f"{work}/{which}_cand/{p['id']}.json", {'top': top})
    actions.write(f'{HERE}/{which}_pairs.json', mine)
    print(sum(map(len, some.values())), 'read,', len(out), 'drawn,', len({r['relation'] for r in out}), 'actions,', len(mine), 'pairs')
    print(collections.Counter(q for r in out for q in {q for w in ('by', 'to') for x in r[w] for q in x[:2]}).most_common())


if __name__ == '__main__':
    what, *rest = sys.argv[1:]
    {'find': find, 'cut': cut, 'pairs': pairs, 'read': read, 'draw': draw}[what](*rest)
