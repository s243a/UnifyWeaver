#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Which of a word's kinds does the sentence want? John: in "Star went to the store" a star is a person.

BERT_DIR=... WNDB=... python context_types.py
BERT hides the word and guesses 200 others. Their kinds (word_types.py) vote by probability, and only a kind that
WordNet gives the word itself can win, each starting level.
"""
import collections

import word_types

PEOPLE = {'he', 'she', 'i', 'we', 'you', 'they', 'who', 'him', 'her', 'me'}
EXAMPLES = [('* went to the store.', 'star', 'person'), ('The * went to the store.', 'star', 'person'),
            ('The * is four light years from earth.', 'star', 'thing'), ('The * signed autographs after the show.', 'star', 'person'),
            ('The * asked the members to vote.', 'chair', 'person'), ('He sat down on the *.', 'chair', 'thing'),
            ('The * was painted blue.', 'chair', 'thing')]


def vote(words):
    """{kind: weight} from [(word, probability)]."""
    out = collections.Counter()
    for w, p in words:
        kinds = {'person': 1} if w in PEOPLE else word_types.shares(w) or word_types.shares(w.removesuffix('s'))
        for k, share in kinds.items():
            out[k] += p * share
    return out


def kinds_here(sentence, word):
    """{kind: share} for the word standing at * in the sentence."""
    import bert
    import torch
    e = bert.tokenizer().encode(sentence.replace('*', '[MASK]'))
    with torch.inference_mode():
        top = bert.model()(torch.tensor([e.ids])).logits[0, e.tokens.index('[MASK]')].softmax(-1).topk(200)
    votes = vote([(bert.tokenizer().id_to_token(i), p) for i, p in zip(top.indices.tolist(), top.values.tolist())])
    own = {k: votes[k] for k in word_types.shares(word)}
    total = sum(own.values()) or 1
    return {k: v / total for k, v in sorted(own.items(), key=lambda x: -x[1])}


if __name__ == '__main__':
    import os
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'attention_links'))
    for s, w, want in EXAMPLES:
        got = kinds_here(s, w)
        print(s.replace('*', w), {k: round(v, 2) for k, v in got.items()}, 'right' if next(iter(got)) == want else 'WRONG')
