#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Whose clause is it? BERT's attention votes on the subject of a joined clause, next to the borrowing rule.

python whose.py sentences.json sentences.pt out.pt      # one pass of BERT, a minute or two
Kept for each joined clause that the rules read: the candidate nouns, the rule's pick, and for every head the
attention from the clause's verb to each candidate and back.
"""
import os
import sys

import torch

import artifacts
import check
import choose
import joined
from bert_uses import batches, pieces

JOINS = {'short_passive', 'short_ing', 'relative', 'and_verb', 'and_passive', 'and_active', 'and_base', 'to_verb', 'to_passive', 'ing', 'opening'}


def candidates(doc, g, k, v):
    """Places of the nouns, names and pronouns that end a noun phrase, but not the verb itself."""
    def noun(t):
        u = g.get((k, t.i)) or dict(check.words.uses(t.text, t.i == 0))
        if 'pron' in u:
            return 1
        return u.get('noun', 0) + u.get('name', 0) if 'det' not in u else 0
    N = [noun(t) for t in doc]
    return [i for i in range(len(doc)) if i != v and N[i] > .3 and not (i + 1 < len(doc) and i + 1 != v and N[i + 1] > .5 and doc[i + 1].lower_ not in ('he', 'she', 'it', 'they', 'who', 'that'))]


def before(acts, v):
    """The subject and the object of the action before this verb."""
    older = [a for a in acts if a[1] < v]
    if not older:
        return []
    _, _, s, o, _ = max(older, key=lambda a: a[1])
    return [x - 1 if isinstance(x, int) else None for x in (s, o)]


def uses(docs, data):
    layer = artifacts.learned(f'{check.HERE}/run/use_layer.pt', 'use_layer')
    return choose.given(docs, data, layer, guess=bool(data['guess']))


@torch.inference_mode()
def main():
    sys.path.insert(0, os.path.join(check.HERE, '..', 'attention_links'))
    import bert
    tok, net = bert.tokenizer(), bert.model()
    docs = [d for _, d in check.count.load(sys.argv[1])]
    g = uses(docs, artifacts.data(sys.argv[2]))
    acts = check.prolog(docs, given=g, rules='all')
    asks = {k: [a for a in x if a[0] in JOINS and isinstance(a[2], int)] for k, x in enumerate(acts)}
    ks = [k for k in asks if asks[k]]
    P = {k: pieces(tok, docs[k]) for k in ks}
    out = []
    for some, x, mask in batches([P[k][0] for k in ks], 16):
        A = torch.stack(net.bert(x, attention_mask=mask, output_attentions=True).attentions, 1).flatten(1, 2)     # sentence, 144 heads, from, to
        for r, i in enumerate(some):
            k = ks[i]
            spans, truth = P[k][1], joined.truth(docs[k])
            for rule, v, s, o, strength in asks[k]:
                a, b = spans[v - 1]
                c = candidates(docs[k], g, k, v - 1)
                c = c if s - 1 in c else sorted(c + [s - 1])
                there = torch.stack([A[r, :, a:b, spans[j][0]:spans[j][1]].sum(-1).mean(-1) for j in c], 1)
                back = torch.stack([A[r, :, spans[j][0]:spans[j][1], a:b].sum(-1).mean(-1) for j in c], 1)
                out.append({'k': k, 'v': v - 1, 'rule': rule, 'pick': s - 1, 'before': before(acts[k], v), 'candidates': c, 'heads': torch.cat([there, back]).half(),
                            'spaCy': truth.get(v - 1, (joined.ANY,))[0]})
    torch.save({'rows': out, 'acts': acts}, sys.argv[3])
    known = [r for r in out if isinstance(r['spaCy'], int)]
    print(len(out), 'joined clauses;', len(known), 'with a subject in spaCy;', sum(r['spaCy'] in r['candidates'] for r in known), 'of those among the candidates;',
          sum(r['spaCy'] == r['pick'] for r in known), 'picked by the rule')


if __name__ == '__main__':
    main()
