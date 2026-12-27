# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""python -m pytest test_whose.py      # needs torch only"""
import torch

import whose_test
import whose_train as T


def clause(rule='and_verb', pick=1, answer=3):
    heads = torch.full((288, 3), .01)
    heads[5, 1] = .9                                            # one head points at the second candidate
    return {'k': 0, 'v': 5, 'rule': rule, 'pick': pick, 'before': [1, None], 'candidates': [1, 3, 8], 'heads': heads, 'spaCy': answer}


def test_starts_as_the_rule():
    assert whose_test.vote([clause()], T.start())[0][0] == 1


def test_learns_the_head_that_points():
    w = T.fit(*T.pack([clause(), clause('ing')]), .001)
    assert whose_test.vote([clause()], w)[0][0] == 3
    assert w[5] == w[:288].max()


def test_trust_adds_to_one():
    X, group, _ = T.pack([clause(), clause('ing')])
    assert torch.allclose(torch.zeros(2).index_add(0, group, T.log_trust(T.start(), X, group).exp()), torch.ones(2))
