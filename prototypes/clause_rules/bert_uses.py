#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""What BERT says about each word's use, for the clause rules to choose from.

BERT_DIR=... WNDB=... python bert_uses.py sentences.json out.pt [part parts] [--states]      # --states: hide no words
Kept for each word: its state at a few layers, and for a word with several uses what BERT would put in its place
when the word is hidden, as shares of uses ("star" in "Star went to the store" is filled with he, they, Jack).
"""
import json
import os
import sys

import torch

import check
import words

sys.path.insert(0, os.path.join(check.HERE, '..', 'attention_links'))
CLASSES = ['noun', 'name', 'adj', 'adv', 'verb(past)', 'verb(part)', 'verb(pres)', 'verb(base)', 'verb(ing)', 'num']
LAYERS = [4, 8, 12]
CONTENT = {'noun', 'name', 'adj', 'adv', 'verb', 'num'}


def content(word, first):
    """The uses that need a choice, with WordNet's shares."""
    return {k: s for k, s in words.uses(word, first) if k.split('(')[0] in CONTENT}


def shares_of_vocabulary(tok):
    """A row per word piece: the uses of that word. Pieces inside a word get nothing."""
    m = torch.zeros(tok.get_vocab_size(), len(CLASSES))
    for w, i in tok.get_vocab().items():
        if w.isalpha():
            u = content(w, False)
            total = sum(u.values())
            for k, s in u.items():
                m[i, CLASSES.index(k)] = s / total
            if w in ('he', 'she', 'it', 'they', 'we', 'you', 'i', 'him', 'them', 'who', 'this', 'that'):
                m[i, 1] = 1
    return m


def pieces(tok, doc):
    """Piece ids with [CLS] and [SEP], and where each word starts and ends in them."""
    ids, spans = [tok.token_to_id('[CLS]')], []
    for t in doc:
        e = tok.encode(t.text, add_special_tokens=False).ids or [tok.token_to_id('[UNK]')]
        spans.append((len(ids), len(ids) + len(e)))
        ids += e
    return ids[:511] + [tok.token_to_id('[SEP]')], spans


def batches(seqs, size=32):
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
    for a in range(0, len(order), size):
        part = order[a:a + size]
        x = torch.zeros(len(part), max(len(seqs[i]) for i in part), dtype=torch.long)
        mask = torch.zeros_like(x)
        for r, i in enumerate(part):
            x[r, :len(seqs[i])] = torch.tensor(seqs[i])
            mask[r, :len(seqs[i])] = 1
        yield part, x, mask


@torch.inference_mode()
def main():
    import bert
    tok, net = bert.tokenizer(), bert.model()
    docs = [d for _, d in check.count.load(sys.argv[1])]
    args = [a for a in sys.argv[3:] if a != '--states']
    part, parts = map(int, args) if args else (0, 1)
    mine = list(range(len(docs)))[part::parts]
    P = {k: pieces(tok, docs[k]) for k in mine}
    states, hidden = {}, []
    for some, x, mask in batches([P[k][0] for k in mine]):
        h = net.bert(x, attention_mask=mask, output_hidden_states=True).hidden_states
        for r, i in enumerate(some):
            k = mine[i]
            states[k] = torch.stack([torch.stack([h[n][r, a:max(b, a + 1)].mean(0) for a, b in P[k][1]]) for n in LAYERS]).half()
    for k in mine:
        ids, spans = P[k]
        for t, (a, b) in zip(docs[k], spans):
            if '--states' not in sys.argv and len(content(t.text, t.i == 0)) > 1:
                hidden.append((k, t.i, ids[:a] + [tok.token_to_id('[MASK]')] + ids[b:], a))
    V, guess = shares_of_vocabulary(tok), {}
    for some, x, mask in batches([s for _, _, s, _ in hidden], 64):
        h = net.bert(x, attention_mask=mask).last_hidden_state
        at = torch.tensor([hidden[i][3] for i in some])
        votes = net.cls(h[torch.arange(len(some)), at]).softmax(-1) @ V
        for i, v in zip(some, votes):
            guess[hidden[i][0], hidden[i][1]] = v
    torch.save({'states': states, 'guess': guess}, sys.argv[2])
    print(len(mine), 'sentences,', len(hidden), 'hidden words')


if __name__ == '__main__':
    main()
