#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Which names get a new type from a pronoun that points at them strongly enough? (name_types.pl)

BERT_DIR=... WNDB=... python name_types.py PARAGRAPHS.json      # [{"title", "text"}]
Prints one line per correction. A pronoun's strength on a name is its share of ALL the attention of head 10-2 of BERT
base, summed over mentions spelled the same.
"""
import collections
import json
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, f'{HERE}/../attention_links')
import pronoun_both  # noqa: E402
import pronoun_look  # noqa: E402


def q(text):
    return "'" + text.replace('\\', '\\\\').replace("'", "\\'") + "'"


def links_in(item):
    """[(pronoun, position, name, attention)] for he, she and it, and {name: kind} from spaCy, names only."""
    import links
    doc, _, words, _, attention = links._read(item)
    say = lambda t: t.lower_.split('[')[0]  # noqa: E731
    kinds = collections.defaultdict(collections.Counter)
    for t in doc:
        if t.pos_ == 'PROPN':
            kinds[say(t)][pronoun_look.kind_of(t)] += 1
    out = []
    for t in doc:
        form = pronoun_look.FORMS.get(t.lower_)
        if form not in ('he', 'she', 'it') or not words[t.i]:
            continue
        total = collections.Counter()
        for share, noun, _ in pronoun_both.ranked(doc, words, attention, t.i, raw=True):
            total[say(noun)] += share
        for name, share in total.most_common(1):
            if name in kinds:
                out.append((form, t.i, name, share))
    return out, {n: c.most_common(1)[0][0] for n, c in kinds.items()}


def ask(rows):
    """[(paragraph, name, old, new, trust)] from [(links, kinds)]."""
    lines = [':- discontiguous points/4, parsed/3.']
    for p, (found, kinds) in enumerate(rows):
        lines += [f'points({p}, {w}, {q(n)}, {s:.4f}).' for w, _, n, s in found]
        lines += [f'parsed({p}, {q(n)}, {k}).' for n, k in kinds.items()]
    with tempfile.TemporaryDirectory() as d:
        with open(f'{d}/facts.pl', 'w', encoding='utf-8') as f:
            f.write(':- encoding(utf8).\n' + '\n'.join(lines))
        done = subprocess.run(['swipl', '-q', '-g', "forall((parsed(P, N, O), type(P, N, K, pronoun(T))), format('~w\\t~w\\t~w\\t~w\\t~4f~n', [P, N, O, K, T]))",
                               '-t', 'halt', f'{HERE}/name_types.pl', f'{d}/facts.pl'], capture_output=True, text=True,
                              stdin=subprocess.DEVNULL, timeout=60, env=os.environ | {'LANG': 'C.UTF-8'})
    if done.returncode or done.stderr:
        sys.exit(done.stderr[:2000])
    return [(int(p), n, o, k, float(s)) for p, n, o, k, s in (x.split('\t') for x in done.stdout.splitlines())]


def main():
    with open(sys.argv[1], encoding='utf-8') as f:
        items = json.load(f)
    with ProcessPoolExecutor(4) as pool:
        rows = list(pool.map(links_in, items, chunksize=8))
    for p, name, old, new, trust in ask(rows):
        print(json.dumps({'title': items[p]['title'], 'name': name, 'parser': old, 'now': new, 'trust': round(trust, 2)}, ensure_ascii=False))


if __name__ == '__main__':
    main()
