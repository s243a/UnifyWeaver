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

import hashlib
import json
from collections import Counter
from dataclasses import dataclass

import numpy as np

CONDITIONS = ("C1", "C2", "C3", "C4", "C5", "C6")
MIXTURE = {"C1": 0.50, "C2": 0.15, "C3": 0.10, "C4": 0.10, "C5": 0.10, "C6": 0.05}
INTACT = {"C1": 1.0}
TARGET_ONLY = {"C2": 1.0}   # the finished experiments' input
RATE = 0.15
TEST_RATES = (0.15, 0.30, 0.50)
PARTIAL = ("C3", "C4", "C5")
TRAIN_STREAM, TEST_STREAM, SELECT_STREAM, BANK_STREAM = 1, 2, 3, 4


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


def row_key(rid):
    """A stable number for a row id, so that no mask depends on where the row stands."""
    return [int(x) for x in np.frombuffer(hashlib.sha256(rid.encode()).digest()[:16], dtype=">u4")]


def check_rows(rows, pieces):
    """One piece list per row, distinct ids, each row well formed."""
    if len(rows) != len(pieces):
        raise ValueError(f"{len(rows)} rows but {len(pieces)} piece lists")
    if len({r.rid for r in rows}) != len(rows):
        raise ValueError("duplicate row id")
    for r, p in zip(rows, pieces):
        check_row(r)
        if len(p) != len(r.words):
            raise ValueError(f"{r.rid}: one piece count per word is needed")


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


def phrase_masks(r: Row, pieces):
    """The distinct sets of WordPieces that hiding a marked phrase can give, in
    order. Two marks that hide the same pieces are one mask and count once."""
    start = np.concatenate([[0], np.cumsum(pieces)])
    tpos = int(start[r.target])
    return sorted({tuple(p for p in range(int(start[a]), int(start[b])) if p != tpos) for a, b in r.phrases})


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
        kinds = phrase_masks(r, pieces)
        hid = kinds[int(rng.integers(len(kinds)))]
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


def verify(r: Row, pieces, m: Masked):
    """Recompute what a mask leaves visible from its hidden pieces alone, piece by
    piece, and refuse a record that disagrees."""
    if m.rid != r.rid:
        raise ValueError(f"mask of {m.rid} given for {r.rid}")
    owner = [w for w, k in enumerate(pieces) for _ in range(k)]
    if any(not 0 <= p < len(owner) for p in m.hidden) or list(m.hidden) != sorted(set(m.hidden)):
        raise ValueError(f"{r.rid}: bad hidden positions")
    whole = {w for w in range(len(pieces)) if all(p not in m.hidden for p, o in enumerate(owner) if o == w)}
    clue = any(set(c) <= whole for c in r.clue_sets)
    target_hidden = r.target not in whole
    if clue != m.clue_visible:
        raise ValueError(f"{r.rid} {m.condition}: the clue flag does not match the hidden pieces")
    if target_hidden != (m.condition == "C2"):
        raise ValueError(f"{r.rid} {m.condition}: only C2 may hide the target")
    if m.sense_loss != (r.sense is not None and (m.condition == "C1" or clue)):
        raise ValueError(f"{r.rid} {m.condition}: wrong sense switch")
    if m.word_loss != (r.admissible is not None if m.condition == "C2" else True):
        raise ValueError(f"{r.rid} {m.condition}: wrong word switch")
    return m


def epoch(rows, pieces, mixture, seed, t):
    """One draw per sentence for epoch t. The generator depends on the seed, the
    epoch and the row's id, never on the order of the rows or on the other rows."""
    check_rows(rows, pieces)
    out = []
    for r, p in zip(rows, pieces):
        rng = np.random.default_rng([TRAIN_STREAM, seed, t, *row_key(r.rid)])
        out.append(verify(r, p, apply(r, p, draw(mixture, rng), rng)))
    return out


@dataclass(frozen=True)
class Test:
    """One scored input. Its key names the row, the condition, the rate and the draw."""
    row: Row
    mask: Masked
    rate: float | None
    draw: int

    @property
    def key(self):
        return (self.row.rid, self.mask.condition, self.rate, self.draw)


def fixed_tests(rows, pieces, seed, n_draws=4, rates=TEST_RATES, *, stream=TEST_STREAM, by_family=False):
    """The locked masks, the same for every arm. -> {(condition, rate or None): [Test]}

    by_family: one random stream per family instead of per row. In a family matched
    for length and target position, C3 then hides the same WordPieces in every
    sentence, so the hidden positions say nothing about the sense."""
    check_rows(rows, pieces)
    out = {}
    for c in CONDITIONS:
        random = c in ("C3", "C4")
        for rate in (rates if random else (None,)):
            got = []
            for r, p in zip(rows, pieces):
                if c == "C5":
                    if not r.phrases:
                        raise ValueError(f"{r.rid}: C5 needs a marked phrase")
                    spans = {}
                    for span in r.phrases:   # every distinct mask once
                        one = Row(**{**r.__dict__, "phrases": (span,)})
                        spans.setdefault(phrase_masks(one, p)[0], one)
                    for d, k in enumerate(sorted(spans)):
                        got.append(Test(r, verify(r, p, apply(spans[k], p, c, np.random.default_rng(0))), None, d))
                    continue
                for d in range(n_draws if random else 1):
                    k = 0 if rate is None else int(round(1000 * rate))
                    rng = np.random.default_rng([stream, seed, CONDITIONS.index(c), k, d,
                                                 *row_key(r.family if by_family else r.rid)])
                    m = apply(r, p, c, rng, RATE if rate is None else rate)
                    got.append(Test(r, verify(r, p, m), rate, d))
            out[(c, rate)] = got
    return out


def bank(r, pieces, seed, size=8, *, by_family=False, tries=400):
    """The fixed training masks of one row: {condition: [Masked]}, all distinct. C3
    and C4 hold up to size masks at the training rate; a row that has fewer keeps
    what it has, and nothing is repeated to fill the bank."""
    out = {c: [verify(r, pieces, apply(r, pieces, c, np.random.default_rng(0)))] for c in ("C1", "C2", "C6")}
    if r.phrases:
        out["C5"] = []
        for a, b in r.phrases:
            m = verify(r, pieces, apply(Row(**{**r.__dict__, "phrases": ((a, b),)}), pieces, "C5", np.random.default_rng(0)))
            if m not in out["C5"]:
                out["C5"].append(m)
    for c in ("C3", "C4"):
        got = {}
        for k in range(tries):
            if len(got) == size:
                break
            rng = np.random.default_rng([BANK_STREAM, seed, CONDITIONS.index(c), k,
                                         *row_key(r.family if by_family else r.rid)])
            m = verify(r, pieces, apply(r, pieces, c, rng))
            got.setdefault(m.hidden, m)
        out[c] = list(got.values())
    return out


def bank_epoch(rows, banks, mixture, seed, t, drawn=None):
    """One mask per sentence for epoch t: the condition by the mixture, then one mask
    of that condition's bank, all equally likely. Keyed by row id, like epoch(). A
    row whose bank lacks the condition sits this epoch out. drawn: a list that gets
    every (row, condition) drawn, also of the rows that sit out."""
    out = []
    for r in rows:
        rng = np.random.default_rng([TRAIN_STREAM, seed, t, *row_key(r.rid)])
        c = draw(mixture, rng)
        if drawn is not None:
            drawn.append((r, c))
        have = banks[r.rid].get(c)
        if have:
            out.append(have[int(rng.integers(len(have)))])
    return out


def condition_weights(pool_c3_c4=False):
    """Weights of the partial conditions. If token and whole-word masking turn out
    to be the same corruption, they share one condition's weight."""
    return ({"C3": 0.25, "C4": 0.25, "C5": 0.5} if pool_c3_c4 else {c: 1 / 3 for c in PARTIAL})


def selection_blocks(rows, pieces, seed, *, n_draws=4, pool_c3_c4=False, by_family=False):
    """The one validation score that picks the epoch in every training arm: half
    intact, half partly masked with a clue still visible. -> [(weight, [Test])]"""
    t = fixed_tests(rows, pieces, seed, n_draws, (RATE,), stream=SELECT_STREAM, by_family=by_family)
    blocks = [(0.5, t[("C1", None)])]
    for c, w in condition_weights(pool_c3_c4).items():
        keep = [x for x in t[(c, None if c == "C5" else RATE)] if x.mask.clue_visible or x.row.sense is None]
        if not keep:
            raise ValueError(f"no validation row keeps a clue in {c}")
        blocks.append((0.5 * w, keep))
    return blocks


def digest(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True).encode()).hexdigest()


def h1_manifest(tests, *, delta, layers, n_layers, rate=RATE, pool_c3_c4=False):
    """Everything the primary rule may score, fixed from the masks alone, before
    any score exists. Only rows with a sense count. A family needs an intact row
    and, in each of C3, C4 and C5, a row with a visible clue; families that lack
    one are listed as ineligible here and never dropped later. delta: the loss on
    intact sentences that we accept. layers: the layer positions to average (1 to
    12 of a 13-layer export)."""
    layers = [int(l) for l in layers]
    if not 0 < delta < 1:
        raise ValueError("delta must be fixed, between 0 and 1")
    if not layers or len(set(layers)) != len(layers) or not all(0 <= l < n_layers for l in layers):
        raise ValueError(f"bad layer list {layers}")
    cells = {"C1": tests[("C1", None)], "C3": tests[("C3", rate)], "C4": tests[("C4", rate)],
             "C5": tests[("C5", None)]}
    keep = {c: [x for x in v if x.row.sense is not None and (c == "C1" or x.mask.clue_visible)]
            for c, v in cells.items()}
    every = {x.row.family for v in cells.values() for x in v if x.row.sense is not None}
    fams = sorted(set.intersection(*({x.row.family for x in v} for v in keep.values())))
    out = {"delta": delta, "layers": layers, "n_layers": n_layers, "rate": rate, "weights": condition_weights(pool_c3_c4), "families": fams,
           "ineligible": sorted(every - set(fams)),
           "cells": {c: sorted([list(x.key), x.row.family, list(x.mask.hidden)]
                               for x in v if x.row.family in set(fams)) for c, v in keep.items()}}
    out["sha256"] = digest(out)
    return out


def variants(masks):
    """The distinct (row, hidden pieces) of any number of Masked, in first-seen order."""
    return list(dict.fromkeys(m.key for m in masks))


def inventory(rows, pieces, tests, schedule=()):
    """What the masks come to, from the tokenizer and the reviewers' marks alone.
    Read before the corpus and the primary rule are locked: if C3 and C4 hide the
    same pieces, they are one corruption and share one weight. Row masks are counted
    here; export_layers.manifest counts the distinct encoded inputs."""
    check_rows(rows, pieces)
    out = {"rows": len(rows), "families": len({r.family for r in rows}),
           "context_pieces": dict(sorted(Counter(sum(p) - 1 for p in pieces).items())),
           "rows_with_a_split_context_word": sum(any(k > 1 for k in p) for p in pieces), "cells": {}}
    for (c, rate), ts in tests.items():
        sense = [x for x in ts if x.row.sense is not None]
        out["cells"][c if rate is None else f"{c}@{rate}"] = {
            "tests": len(ts), "distinct_masks": len({x.mask.key for x in ts}),
            "hidden_pieces": dict(sorted(Counter(len(x.mask.hidden) for x in ts).items())),
            "clue_kept": sum(x.mask.clue_visible for x in sense), "with_a_sense": len(sense),
            "families_with_a_clue": len({x.row.family for x in sense if x.mask.clue_visible})}
    for rate in sorted({r for _, r in tests if r is not None}):
        # A C4 mask that a C3 draw could also have made says nothing that C3 does not.
        c4 = tests[("C4", rate)]
        by = {r.rid: p for r, p in zip(rows, pieces)}
        same = sum(len(x.mask.hidden) == n_to_mask(sum(by[x.row.rid]) - 1, rate) for x in c4)
        out["cells"][f"C4@{rate}"]["could_be_c3"] = same
        out["cells"][f"C4@{rate}"]["could_be_c3_share"] = round(same / len(c4), 4)
    if ("C5", None) in tests:
        around = [any(a <= r.target < b for a, b in r.phrases) for r in rows]
        out["cells"]["C5"].update(
            phrase_marks=sum(len(r.phrases) for r in rows),
            marks_that_repeat_a_mask=sum(len(r.phrases) - len(phrase_masks(r, p)) for r, p in zip(rows, pieces)),
            phrases_around_the_target=sum(a <= r.target < b for r in rows for a, b in r.phrases),
            rows_with_a_phrase_around_the_target=sum(around))
    out["distinct_row_masks"] = {"tests": len({x.mask.key for v in tests.values() for x in v}),
                              "training": len({m.key for e in schedule for m in e})}
    return out
