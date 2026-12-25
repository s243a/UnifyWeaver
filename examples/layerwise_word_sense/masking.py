# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""The six input conditions and the rule for which losses each row may use.

docs/proposals/LAYERWISE_WORD_SENSE_PROJECTIONS.md B4 and B5.

    C1 intact          nothing hidden                          50%
    C2 target          the target                              15%
    C3 tokens          random single context WordPieces        10%
    C4 words           random whole context words              10%
    C5 phrase          one marked phrase or idiom              10%
    C6 context         every context WordPiece                  5%

The target stays visible in C3 to C6. A row is a sentence already split into
words, with the reviewers' marks as word positions:

    clue_sets    each a set of words that is enough, together, to settle the sense
    phrases      spans that C5 may hide
    admissible   dictionary words that fit the masked target naturally, or None
                 when the reviewers disagree or almost anything fits

Word loss: on when the target is visible. In C2 it rewards the total
probability of the admissible words, and is off without them. Sense loss: on in
C1. Elsewhere it is on only while at least one whole clue set is visible.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

CONDITIONS = ("C1", "C2", "C3", "C4", "C5", "C6")
MIXTURE = {"C1": 0.50, "C2": 0.15, "C3": 0.10, "C4": 0.10, "C5": 0.10, "C6": 0.05}
INTACT = {"C1": 1.0}
TARGET_ONLY = {"C2": 1.0}   # the finished experiments' input
RATE = 0.15
TEST_RATES = (0.15, 0.30, 0.50)
TRAIN_STREAM, TEST_STREAM = 1, 2


@dataclass(frozen=True)
class Row:
    rid: str
    words: tuple            # the sentence, one string per word or punctuation mark
    target: int             # position of the target word
    word: str
    sense: str | None       # None: a plain word row, no sense to learn
    family: str
    clue_sets: tuple = ()   # tuples of word positions
    phrases: tuple = ()     # (start, end) word positions, end exclusive
    admissible: tuple | None = None

    @property
    def text(self):
        return " ".join(self.words)


def check_row(r: Row):
    n = len(r.words)
    if not 0 <= r.target < n or r.words[r.target] != r.word:
        raise ValueError(f"{r.rid}: the target is not {r.word!r}")
    if r.words.count(r.word) != 1:
        raise ValueError(f"{r.rid}: the target word appears more than once")
    for c in r.clue_sets:
        if not c or len(set(c)) != len(c) or not all(0 <= i < n for i in c):
            raise ValueError(f"{r.rid}: bad clue set {c}")
        if r.target in c:
            raise ValueError(f"{r.rid}: the target cannot be its own clue")
    for a, b in r.phrases:
        if not (0 <= a < b <= n) or b - a < 2:
            raise ValueError(f"{r.rid}: a phrase needs at least two words")
        if all(i == r.target for i in range(a, b)):
            raise ValueError(f"{r.rid}: a phrase needs a context word")
    if r.admissible is not None and r.word not in r.admissible:
        raise ValueError(f"{r.rid}: the original word must be admissible")
    return r


def n_to_mask(n_context, rate=RATE):
    """How many context WordPieces to hide: the rate, at least one."""
    return max(1, int(round(rate * n_context)))


@dataclass(frozen=True)
class Masked:
    rid: str
    condition: str
    hidden: tuple          # sorted WordPiece positions within the sentence, [CLS] and [SEP] not counted
    word_loss: bool
    sense_loss: bool
    clue_visible: bool

    @property
    def key(self):
        """One key per distinct model input: conditions that hide the same
        pieces share one forward pass."""
        return (self.rid, self.hidden)


def apply(r: Row, pieces, condition, rng, rate=RATE):
    """pieces: number of WordPieces of each word. The target must be one piece."""
    if len(pieces) != len(r.words) or min(pieces) < 1:
        raise ValueError(f"{r.rid}: one positive piece count per word is needed")
    if pieces[r.target] != 1:
        raise ValueError(f"{r.rid}: the target is not one WordPiece")
    start = np.concatenate([[0], np.cumsum(pieces)])
    of = np.repeat(np.arange(len(pieces)), pieces)
    tpos = int(start[r.target])
    context = np.array([p for p in range(int(start[-1])) if p != tpos], dtype=int)
    if len(context) == 0:
        raise ValueError(f"{r.rid}: no context")
    if condition == "C1":
        hid = []
    elif condition == "C2":
        hid = [tpos]
    elif condition == "C3":
        hid = rng.choice(context, size=n_to_mask(len(context), rate), replace=False)
    elif condition == "C4":
        want, hid = n_to_mask(len(context), rate), []
        for w in rng.permutation([i for i in range(len(pieces)) if i != r.target]):
            if len(hid) >= want:
                break
            hid += range(int(start[w]), int(start[w + 1]))
    elif condition == "C5":
        if not r.phrases:
            raise ValueError(f"{r.rid}: C5 needs a marked phrase")
        a, b = r.phrases[int(rng.integers(len(r.phrases)))]
        hid = [p for p in range(int(start[a]), int(start[b])) if p != tpos]
    elif condition == "C6":
        hid = context
    else:
        raise ValueError(f"unknown condition {condition!r}")
    hid = tuple(sorted(int(p) for p in hid))
    gone = {int(of[p]) for p in hid}     # a word with any hidden piece is not visible
    clue = any(not gone & set(c) for c in r.clue_sets)
    word_on = r.admissible is not None if condition == "C2" else True
    sense_on = r.sense is not None and (condition == "C1" or clue)
    return Masked(r.rid, condition, hid, word_on, sense_on, clue)


def draw(mixture, rng):
    names = [c for c in CONDITIONS if c in mixture]
    p = np.array([mixture[c] for c in names], dtype=float)
    if set(mixture) - set(CONDITIONS) or np.any(p < 0) or abs(p.sum() - 1) > 1e-9:
        raise ValueError("the shares must be of known conditions and add to 1")
    return names[int(rng.choice(len(names), p=p))]


def epoch(rows, pieces, mixture, seed, t):
    """One draw per sentence for epoch t. Each (seed, epoch, row) has its own
    generator, so the schedule does not depend on order or on the other rows."""
    out = []
    for i, r in enumerate(rows):
        rng = np.random.default_rng([TRAIN_STREAM, seed, t, i])
        out.append(apply(r, pieces[i], draw(mixture, rng), rng))
    return out


def fixed_tests(rows, pieces, seed, n_draws=4, rates=TEST_RATES):
    """The locked test masks, the same for every arm.
    -> {(condition, rate or None): [(row index, Masked), ...]}"""
    out = {}
    for c in CONDITIONS:
        random = c in ("C3", "C4")
        for k, rate in enumerate(rates if random else (None,)):
            got = []
            for i, r in enumerate(rows):
                if c == "C5":
                    if not r.phrases:
                        raise ValueError(f"{r.rid}: C5 needs a marked phrase")
                    for a, b in r.phrases:   # every marked phrase once
                        one = Row(**{**r.__dict__, "phrases": ((a, b),)})
                        got.append((i, apply(one, pieces[i], c, np.random.default_rng(0))))
                else:
                    for d in range(n_draws if random else 1):
                        rng = np.random.default_rng([TEST_STREAM, seed, CONDITIONS.index(c), k, i, d])
                        got.append((i, apply(r, pieces[i], c, rng, RATE if rate is None else rate)))
            out[(c, rate)] = got
    return out


def variants(masks):
    """The distinct model inputs of any number of Masked, in first-seen order."""
    return list(dict.fromkeys(m.key for m in masks))
