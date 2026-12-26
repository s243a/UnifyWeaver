#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Attention picks the noun and the type checks it (John).

BERT_DIR=... WNDB=... python pronoun_both.py RELEVER_DIR [LABELS]
Head 10-2 of BERT base ranks the earlier nouns.
  with type      skip the nouns whose kind can't suit the pronoun
  type if weak   the same, but only when no noun gets half of the head's attention
  by name        add up the mentions that are spelled the same
"""
import collections
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, f'{HERE}/../attention_links')
import pronoun_fill  # noqa: E402
import pronoun_look  # noqa: E402


def ranked(doc, words, attention, i, raw=False):
    """[(share of the head's attention on earlier nouns, noun, does its type fit)], best first."""
    import links
    a = links.by_word(attention[9][0].astype(float), words)[1, i]
    bad = pronoun_fill.BAD[pronoun_look.FORMS[doc[i].lower_]]
    nouns = [t for t in doc[:i] if words[t.i] and t.pos_ in ('NOUN', 'PROPN') and t.dep_ not in ('compound', 'amod', 'nmod')]
    total = 1 if raw else sum(a[t.i] for t in nouns) or 1
    return sorted(((float(a[t.i] / total), t, pronoun_look.kind_of(t) not in bad) for t in nouns), key=lambda x: -x[0])


def one(item):
    import links
    doc, _, words, _, attention = links._read(item)
    r = ranked(doc, words, attention, item['pronoun'])
    share, top, fits = r[0]
    best = next((x for x in r if x[2]), r[0])
    right = set(item['right'].split())
    say = lambda t: t.lower_.split('[')[0]  # noqa: E731
    names = collections.Counter()
    for p, t, _ in r:
        names[say(t)] += p
    name, total = names.most_common(1)[0]
    return {'title': item['title'], 'pronoun': doc[item['pronoun']].text, 'right': item['right'], 'attention': say(top),
            'share': round(share, 2), 'kind': pronoun_look.kind_of(top), 'fits': fits, 'with type': say(best[1]),
            'ok': say(top) in right, 'by name': name, 'name share': round(total, 2),
            'ok with type': say(best[1]) in right, 'ok type if weak': say(top if share >= .5 else best[1]) in right, 'ok by name': name in right}


def main():
    import links
    items = [r for r in links.sample(*sys.argv[1:]) if r.get('right')]
    with ProcessPoolExecutor(2) as pool:
        rows = list(pool.map(one, items))
    for r in rows:
        print(json.dumps(r, ensure_ascii=False))
    print(len(rows), {k: sum(r[k] for r in rows) for k in ('ok', 'ok with type', 'ok type if weak', 'ok by name')})
    for share, ok in (('share', 'ok'), ('name share', 'ok by name')):
        for low, high in ((0, .5), (.5, .8), (.8, 1.01)):
            some = [r[ok] for r in rows if low <= r[share] < high]
            print(f'{share} {low} to {min(high, 1)}: right {sum(some)} of {len(some)}')
    for fits in (True, False):
        some = [r['ok'] for r in rows if r['fits'] == fits]
        print(f"type {'fits' if fits else 'does not fit'}: right {sum(some)} of {len(some)}")


if __name__ == '__main__':
    main()
