# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Strengths and loss on made-up readings. Needs torch only."""
import pytest

torch = pytest.importorskip('torch')
import rule_loss as R  # noqa: E402

C = ['noun', 'verb(past)', 'verb(part)', 'verb(pres)']


def reading(v, s, o, *used, strength=None):
    used = [list(u) for u in used]
    return ['rule', v, s, o, min(u[2] for u in used) if strength is None else strength, used]


def test_a_right_reading_and_a_borrowed_subject():
    a, b = reading(3, 2, 'none', (3, C[1], .5)), reading(3, 'borrowed', 5, (3, C[1], .5))
    assert R.labels([a, b], (1, None)) == [True, False]                    # places in the answer count from 0
    assert R.labels([a, b], (0, 4)) == [False, True]                       # the borrowed subject isn't checked, the object is
    assert R.labels([a], (R.ANY, None)) == [True]


def test_an_answer_that_no_reading_says_only_teaches_that_it_is_a_verb():
    some = [reading(3, 2, 'none', (3, C[1], .5)), reading(3, 1, 'none', (3, C[2], .5))]
    assert R.labels(some, (7, 8)) == [True, True]
    assert R.labels(some, None) == [False, False]


def test_split_finds_sums_fixed_words_and_discounts():
    shares = {1: None, 2: {C[0]: .8}, 3: {C[1]: .6, C[2]: .3}}
    r = reading(3, 2, 'none', (1, 'det', 1.), (2, C[0], .8), (3, C[2], .9))
    assert R.split(r, shares.get, C) == ([(2, 0, -1), (3, 2, 1)], 1.0)     # .3 + .6
    r = reading(3, 2, 'none', (2, C[0], .8), (3, C[1], .6), (3, C[1], .5))
    assert R.split(r, shares.get, C) == ([(2, 0, -1), (3, 1, -1)], .5)     # a fixed discount
    r = reading(3, 2, 'none', (2, C[0], .8), strength=.45)
    assert R.split(r, shares.get, C)[1] == .45                             # a cap


def test_a_skipped_clause_stays_a_cap():
    def shares(i):
        return {2: {C[0]: .8}, 3: {C[1]: .5, C[2]: .3}}[i]                 # never asked for place 0
    r = reading(3, 2, 'none', (0, 'skipped', .5), (2, C[0], .8), (3, C[1], .5))
    uses, low = R.split(r, shares, C)
    assert (uses, low) == ([(2, 0, -1), (3, 1, -1)], .5)                   # kept, though the verb's share ties with it
    for p, want in ((.5, .5), (.9, .5), (.2, .2)):                         # and when that share has changed
        P = torch.tensor([[.8, .2, 0, 0], [0, p, 0, 0]])
        s = R.strengths(P, torch.tensor([0, 1]), torch.tensor([0, 1]), torch.tensor([-1, -1]), torch.tensor([0, 0]), torch.tensor([low]))
        assert s.tolist() == pytest.approx([want])


def test_strengths_and_gradient():
    P = torch.tensor([[.8, .2, 0, 0], [.1, .6, .3, 0]], requires_grad=True)
    s = R.strengths(P, torch.tensor([0, 1, 1]), torch.tensor([0, 2, 1]), torch.tensor([-1, 1, -1]), torch.tensor([0, 0, 1]), torch.tensor([1., .5]))
    assert s.tolist() == pytest.approx([.8, .5])                           # min(.8, .3 + .6) and min(.6, fixed .5)
    s[0].backward()
    assert P.grad[0, 0] == 1 and P.grad[1].abs().sum() == 0                # the weakest link gets the lesson


def test_loss_falls_when_the_right_reading_grows():
    def loss(a, b, rest, none=False):
        return float(R.verb_loss(torch.tensor([a, b]), torch.tensor([not none, False]), torch.tensor([0, 0]), torch.tensor([rest]), torch.tensor([none])))
    assert loss(.9, .1, .1) < loss(.5, .5, .1) < loss(.1, .9, .1)
    assert loss(.1, .1, .9, none=True) < loss(.9, .1, .1, none=True)
