# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""A made-up world for testing the pipeline. It says nothing about BERT.

Every "sentence" has a target, a clue pair, a phrase and filler. Its state at
layer l is a random linear map of

    the word's direction          if the target is visible
  + strength[l] x the sense       if a whole clue set is visible
  + noise

with strength[0] = 0, so the right answers are known: the word is readable
wherever it is visible, the sense never at layer 0 nor without a clue, and only
the projections can undo the maps.
"""

from __future__ import annotations

import numpy as np

import dictionary as D
import masking as M

SENSES = {"sick": [("ill", "illness"), ("great", "praise")],
          "cool": [("chilly", "cold_temp"), ("excellent", "praise")],
          "sweet": [("sugary", "taste"), ("great", "praise")]}
ANCHORS = {"praise": "awesome", "cold_temp": "cold", "illness": "ill"}
OTHERS = tuple(f"w{i}" for i in range(12))
DIM = 24


def lexicon(seed=0, dim=DIM, others=OTHERS):
    rng = np.random.default_rng(seed)
    shared = rng.normal(size=dim)
    names = sorted(set(SENSES) | set(ANCHORS.values()) | set(others))
    return {w: 0.8 * shared + rng.normal(size=dim) for w in names}


def dictionary(kind="halfway", seed=0, others=OTHERS):
    return D.Dictionary(D.make_entries(SENSES, ANCHORS, others), lexicon(seed, others=others), ANCHORS, kind)


def corpus(n_families, seed, prefix, per_family=2, words=None):
    """Rows with one clue pair at (1, 2), one phrase at (3, 4) and filler to 12 words."""
    rng, rows = np.random.default_rng([7, seed]), []
    items = [(w, s) for w, ss in SENSES.items() for s, _ in ss] + \
            [(w, None) for w in (words or tuple(ANCHORS.values()) + OTHERS[:8])]
    for w, s in items:
        for f in range(n_families):
            for k in range(per_family):
                n = int(rng.integers(8, 13))
                t = [f"x{int(v)}" for v in rng.integers(0, 50, size=n)]
                t[0] = w
                fam = f"{prefix}/{w}/{s}/{f}"
                rows.append(M.check_row(M.Row(f"{fam}/{k}", tuple(t), 0, w, s, fam, ((1, 2),), ((3, 5),),
                                              (w,) if s is not None else None)))
    return rows, [[1] * len(r.words) for r in rows]


class World:
    def __init__(self, dic, n_layers=4, hdim=30, seed=0, noise=0.25):
        rng = np.random.default_rng([11, seed])
        self.dic, self.noise, self.seed = dic, noise, seed
        self.strength = np.linspace(0.0, 1.2, n_layers)
        self.maps = rng.normal(size=(n_layers, dic.U.shape[1], hdim)) / np.sqrt(hdim)

    def states(self, rows, masks):
        """(V, L, hdim) for these masks, a fixed function of each variant key."""
        by_id = {r.rid: r for r in rows}
        out = []
        for m in masks:
            r = by_id[m.rid]
            word = self.dic.U[self.dic.by_word[r.word][0]] * (r.target not in m.hidden)
            sense = np.zeros_like(word)
            if r.sense is not None and m.clue_visible:
                i = self.dic.index[f"{r.word}/{r.sense}"]
                sense = self.dic.halfway[i] - self.dic.halfway[self.dic.by_word[r.word]].mean(0)
            rng = np.random.default_rng([13, self.seed, *(ord(c) for c in m.rid), 0, *m.hidden])
            eps = self.noise * rng.normal(size=(len(self.maps), len(word))) / np.sqrt(len(word))
            out.append(np.einsum("ld,ldh->lh", word + self.strength[:, None] * sense + eps, self.maps))
        return np.stack(out)
