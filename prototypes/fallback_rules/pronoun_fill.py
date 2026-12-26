#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""John's idea: a language model has already compressed which things do what, so let it judge which noun fits.

BERT_DIR=... WNDB=... python pronoun_fill.py RELEVER_DIR [LABELS]

The pronoun is hidden and BERT base says how likely each earlier noun is in its place (the mean log probability of
the noun's pieces, "its" becoming "<noun> 's"). Two views: the sentence alone, and with the paragraph before it.
"fits" keeps only the nouns whose type suits the pronoun (word_types.py).
"""
import collections
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, f'{HERE}/../attention_links')
import pronoun_look  # noqa: E402

BAD = {'he': ('org', 'place', 'time', 'thing', 'pointer'), 'it': ('person', 'time', 'pointer'), 'they': ('time', 'pointer')}
BAD['she'] = BAD['he']


def scores(before, after, names):
    """Mean log probability of each name between the two texts."""
    import bert
    import torch
    tok, out, groups = bert.tokenizer(), {}, collections.defaultdict(list)
    for n in names:
        groups[len(tok.encode(n, add_special_tokens=False).ids)].append(n)
    for k, group in groups.items():
        e = tok.encode(f"{before} {' '.join(['[MASK]'] * k)} {after}")
        spots = [i for i, t in enumerate(e.tokens) if t == '[MASK]']
        with torch.inference_mode():
            logp = bert.model()(torch.tensor([e.ids])).logits[0, spots].log_softmax(-1)
        for n in group:
            ids = tok.encode(n, add_special_tokens=False).ids
            out[n] = float(logp[range(k), ids].mean())
    return out


def one(item):
    import spacy
    import torch
    torch.set_num_threads(1)
    global NLP
    if 'NLP' not in globals():
        NLP = spacy.load('en_core_web_md')
    doc = NLP(item['text'])
    i, form = item['pronoun'], pronoun_look.FORMS[doc[item['pronoun']].lower_]
    owner = "'s " if doc[i].tag_ == 'PRP$' else ''
    nouns = [t for t in doc[:i] if t.pos_ in ('NOUN', 'PROPN') and t.dep_ not in ('compound', 'amod', 'nmod')]
    right, sent, picks = set(item['right'].split()), doc[i].sent, {}
    name = {t.i: t.lower_.split('[')[0] for t in nouns}
    after = owner + doc[i + 1:sent.end].text
    for view, before in (('sentence', doc[sent.start:i].text), ('paragraph', doc[:i].text)):
        s = scores(before, after, sorted(set(name.values())))
        fit = [t for t in nouns if pronoun_look.kind_of(t) not in BAD[form]] or nouns
        for w, group in ((view, nouns), (f'{view}, fits', fit)):
            picks[w] = name[max(group, key=lambda t: (s[name[t.i]], t.i)).i]
    return {'title': item['title'], 'pronoun': doc[i].text, 'group': 'person' if form in ('he', 'she') else form,
            'right': item['right'], 'picks': picks, 'ok': {k: v in right for k, v in picks.items()}}


def main():
    import links
    items = [r for r in links.sample(*sys.argv[1:]) if r.get('right')]
    with ProcessPoolExecutor(3) as pool:
        rows = list(pool.map(one, items))
    for r in rows:
        print(json.dumps(r, ensure_ascii=False))
    for g in ('person', 'it', 'they', None):
        some = [r for r in rows if g in (None, r['group'])]
        print(g or 'all', len(some), {k: sum(r['ok'][k] for r in some) for k in rows[0]['ok']})


if __name__ == '__main__':
    main()
