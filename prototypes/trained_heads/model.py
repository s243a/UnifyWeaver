#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""BERT, a trained mix of its attention heads and the parser's table, as one PyTorch model.

For a pronoun the model scores every noun that the parser found before it:

    score(noun) = sum over heads of weight[head] * log(attention of that head from the pronoun to the noun + 0.001)

It starts as head 10-2 alone (weight 1, all others 0). The softmax over the nouns is the trust in each. The parser
isn't part of the network: its answer goes in as a table of which word pieces belong to which noun.
"""
import torch
from torch import nn

LAYERS = HEADS = 12
START = 9 * HEADS + 1                                               # head 10-2, counting from 1
EPS = 1e-3


def start_weights():
    w = torch.zeros(LAYERS * HEADS, dtype=torch.float64)
    w[START] = 1
    return w


def score(weights, attention, exists):
    """attention (batch, head, noun), exists (batch, noun) -> (batch, noun)"""
    z = torch.einsum('h,bhn->bn', weights, (attention + EPS).log())
    return z.masked_fill(~exists, -1e9)


def loss_of(z, good):
    """Minus the log of the trust in the right nouns."""
    return z.logsumexp(1) - z.masked_fill(~good, -1e9).logsumexp(1)


class PronounLinks(nn.Module):
    """Word pieces and the parser's table in, a score for each noun out. Gradients reach the heads and BERT."""

    def __init__(self, bert, weights):
        super().__init__()
        self.bert, self.weights = bert, nn.Parameter(weights.clone())

    def forward(self, ids, looks, nouns):
        """ids (1, pieces). looks (pieces): the pronoun's pieces, sharing 1. nouns (noun, pieces): 1 for its pieces."""
        layers = self.bert(ids, output_attentions=True).attentions
        a = torch.cat([x[0] for x in layers]).double()               # head, from, to
        seen = torch.einsum('f,hft,nt->hn', looks, a, nouns)
        return score(self.weights, seen[None], torch.ones(1, len(nouns), dtype=torch.bool))[0]
