# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""One shared word-sense dictionary for every BERT layer.

docs/proposals/LAYERWISE_WORD_SENSE_PROJECTIONS.md B1 and B3. Every entry is a
unit vector in the space of BERT's input embeddings:

    sense entries   a declared word sense, built from the word and its anchor
    anchor words    the plain direction of awesome, cold, ill
    other words     the plain direction of each other word

With u the word and v the anchor, alpha apart, the constructions are

    word              t = u
    anchor            t = v
    halfway           t = unit(u + v)
    additive          t = unit(u + lambda_c v),  lambda_c > 0
    rotation_inside   t at angle theta_c from u, 0 < theta_c < min alpha of c
    rotation_free     t at angle theta_c from u, |theta_c| < 90 degrees
    free_shared       a free unit vector per sense entry, one table for all layers
    free_per_layer    a free unit vector per sense entry and layer

A sense without an anchor keeps u under every constructed dictionary, and so do
the plain entries under all of them. The one number per concept (lambda_c,
theta_c) is shared by all layers. NumPy only.
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "masked_sense_mapping"))
import geometry as G  # noqa: E402

FIXED = ("word", "anchor", "halfway")
SHARED_SCALAR = ("additive", "rotation_inside", "rotation_free")
FREE = ("free_shared", "free_per_layer")
KINDS = FIXED + SHARED_SCALAR + FREE
COLLIDE_TOL = 1e-6  # radians between two entries


@dataclass(frozen=True)
class Entry:
    word: str
    sense: str | None      # None: a plain word entry
    concept: str | None

    @property
    def eid(self):
        return self.word if self.sense is None else f"{self.word}/{self.sense}"


def make_entries(senses, anchors, others=()):
    """senses: {word: [(sense, concept)]}; anchors: {concept: word}. A word whose
    senses have no anchor at all would give identical entries, so it becomes one
    plain entry. Order: sense entries, anchor words, other words."""
    out, seen = [], set()

    def add(e):
        if e.eid not in seen:
            seen.add(e.eid)
            out.append(e)

    plain = []
    for w, rows in senses.items():
        if w in seen:
            raise ValueError(f"duplicate word {w!r}")
        if len({s for s, _ in rows}) != len(rows):
            raise ValueError(f"duplicate sense of {w!r}")
        if sum(c not in anchors for _, c in rows) > 1:
            if all(c not in anchors for _, c in rows):
                plain.append(w)
                continue
            raise ValueError(f"{w!r} has two senses with the same plain vector")
        for s, c in rows:
            add(Entry(w, s, c))
    split = {e.word for e in out}
    for w in list(plain) + [anchors[c] for c in sorted(anchors)] + list(others):
        if w not in split:
            add(Entry(w, None, None))
    return out


def lam_to_theta(lam, alpha):
    """The angle from u of unit(u + lam v)."""
    return math.atan2(lam * math.sin(alpha), 1.0 + lam * math.cos(alpha))


def theta_to_lam(theta, alpha):
    """The weight that reaches theta, for 0 <= theta < alpha < pi."""
    if not 0.0 <= theta < alpha < math.pi:
        raise G.Refused("addition reaches only angles from 0 up to, not including, the anchor")
    return math.sin(theta) / math.sin(alpha - theta)


class Dictionary:
    """Entries, their planes, and keys(params) with its backward pass."""

    def __init__(self, entries, lex, anchors, kind="halfway"):
        if kind not in KINDS:
            raise ValueError(f"unknown dictionary {kind!r}")
        self.kind, self.entries, self.anchors = kind, list(entries), dict(anchors)
        self.index = {e.eid: i for i, e in enumerate(self.entries)}
        if len(self.index) != len(self.entries):
            raise ValueError("duplicate entry")
        self.by_word = {}
        for i, e in enumerate(self.entries):
            self.by_word.setdefault(e.word, []).append(i)
        self.words = list(self.by_word)
        self.word_of = np.array([self.words.index(e.word) for e in self.entries])
        self.n_senses = np.array([len(self.by_word[e.word]) for e in self.entries])
        self.planes = []
        for e in self.entries:
            a = self.anchors.get(e.concept) if e.concept is not None else None
            self.planes.append(G.plane(lex[e.word], None if a is None else lex[a], same_word=(a == e.word)))
        for e, pl in zip(self.entries, self.planes):
            if pl.status in ("near_parallel", "antipodal", "invalid_anchor"):
                raise G.Refused(f"{e.eid}: {pl.status}")
        self.U = np.stack([pl.u for pl in self.planes])
        self.halfway = np.stack([G.target(pl, "halfway")[0] for pl in self.planes])
        self.concepts = sorted({e.concept for e, pl in zip(self.entries, self.planes) if pl.ok})
        self.rot = [(i, self.concepts.index(e.concept))
                    for i, (e, pl) in enumerate(zip(self.entries, self.planes)) if pl.ok]
        self.sense_rows = np.array([i for i, e in enumerate(self.entries) if e.sense is not None], dtype=int)
        al = [[self.planes[i].alpha for i, c in self.rot if c == k] for k in range(len(self.concepts))]
        self.theta_max = np.array([min(a) for a in al]) if al else np.zeros(0)
        self.theta_init = np.array([0.5 * float(np.mean(a)) for a in al]) if al else np.zeros(0)

    def __len__(self):
        return len(self.entries)

    def init(self, n_layers):
        """Starting values. The angles start at half the concept's mean alpha,
        lambda at 1, the free keys at the halfway vectors."""
        if self.kind == "additive":
            return {"rho": np.zeros(len(self.concepts))}
        if self.kind == "rotation_free":
            return {"phi": np.arctanh(self.theta_init / G.THETA_MAX)}
        if self.kind == "rotation_inside":
            f = self.theta_init / self.theta_max
            if np.any(f >= 1):
                raise G.Refused("a concept's starting angle is not inside its smallest arc")
            return {"psi": np.log(f / (1 - f))}
        if self.kind == "free_shared":
            return {"R": self.halfway[self.sense_rows].copy()}
        if self.kind == "free_per_layer":
            return {"R": np.repeat(self.halfway[self.sense_rows][None], n_layers, axis=0)}
        return {}

    def scalars(self, prm):
        """The fitted number per concept: degrees for the rotations, lambda for addition."""
        if self.kind == "additive":
            return dict(zip(self.concepts, map(float, np.exp(prm["rho"]))))
        if self.kind in ("rotation_free", "rotation_inside"):
            return dict(zip(self.concepts, map(float, np.degrees(self._theta(prm)))))
        return {}

    def angles(self, prm):
        """{entry: (angle from the word, alpha, angle past the anchor)} in degrees."""
        K = self.keys(prm)
        if K.ndim == 3:
            raise ValueError("per-layer keys have no single angle")
        out = {}
        for i, _ in self.rot:
            pl = self.planes[i]
            th = math.degrees(math.atan2(float(K[i] @ pl.p), float(K[i] @ pl.u)))
            out[self.entries[i].eid] = (th, math.degrees(pl.alpha), th - math.degrees(pl.alpha))
        return out

    def _theta(self, prm):
        if self.kind == "rotation_free":
            return G.THETA_MAX * np.tanh(prm["phi"])
        return self.theta_max / (1.0 + np.exp(-prm["psi"]))

    def keys(self, prm):
        """(M, D), or (L, M, D) for free_per_layer. Every row has length 1."""
        if self.kind == "word":
            return self.U
        if self.kind == "halfway":
            return self.halfway
        K = self.U.copy()
        if self.kind == "anchor":
            for i, _ in self.rot:
                K[i] = self.planes[i].v
        elif self.kind == "additive":
            lam = np.exp(prm["rho"])
            for i, c in self.rot:
                s = self.planes[i].u + lam[c] * self.planes[i].v
                K[i] = s / np.linalg.norm(s)
        elif self.kind in ("rotation_free", "rotation_inside"):
            th = self._theta(prm)
            for i, c in self.rot:
                K[i] = G.rotate(self.planes[i], float(th[c]))
        else:
            R = prm["R"]
            n = np.linalg.norm(R, axis=-1, keepdims=True)
            if not np.all(np.isfinite(n)) or np.any(n < G.EPS):
                raise G.Refused("a free key has zero or nonfinite norm")
            if self.kind == "free_per_layer":
                K = np.repeat(K[None], len(R), axis=0)
            K[..., self.sense_rows, :] = R / n
        return K

    def back(self, prm, K, dK):
        """Gradients of the dictionary's own parameters from dLoss/dK."""
        g = {}
        if self.kind == "additive":
            lam, d = np.exp(prm["rho"]), np.zeros(len(self.concepts))
            for i, c in self.rot:
                pl = self.planes[i]
                n = np.linalg.norm(pl.u + lam[c] * pl.v)
                d[c] += dK[i] @ (pl.v - (K[i] @ pl.v) * K[i]) / n * lam[c]
            g["rho"] = d
        elif self.kind in ("rotation_free", "rotation_inside"):
            th, d = self._theta(prm), np.zeros(len(self.concepts))
            for i, c in self.rot:
                d[c] += dK[i] @ G.d_rotate(self.planes[i], float(th[c]))
            if self.kind == "rotation_free":
                g["phi"] = d * G.THETA_MAX * (1 - np.tanh(prm["phi"]) ** 2)
            else:
                g["psi"] = d * th * (1 - th / self.theta_max)
        elif self.kind in FREE:
            R, sel = prm["R"], self.sense_rows
            n = np.linalg.norm(R, axis=-1, keepdims=True)
            k, dk = K[..., sel, :], dK[..., sel, :]
            g["R"] = (dk - np.sum(dk * k, axis=-1, keepdims=True) * k) / n
        return g

    def separation(self, K, i, j):
        return G.angle(K[i], K[j])


def aliases(K):
    """For each entry, the first entry with the same vector (itself if none).
    Entries that coincide must score exactly alike, or rounding decides ties."""
    first = np.arange(len(K))
    C = np.clip(K @ K.T, -1.0, 1.0)
    for i in range(len(K)):
        for j in np.flatnonzero(C[i, :i] > 1 - 1e-9):
            if np.linalg.norm(K[i] - K[j]) < COLLIDE_TOL:
                first[i] = first[j]
                break
    return first


def sitting_probability(K, n_senses, tau, *, corrected=True):
    """For each entry e, the joint probability of e for a query exactly on it. A
    diagnostic, not a maximum: a query turned a little away from the nearest
    rivals can score e higher. corrected divides each word's total by its number
    of senses, as in training."""
    S = np.clip(K @ K.T, -1.0, 1.0) / tau
    if corrected:
        S = S - np.log(n_senses)[None, :]
    S = S - S.max(1, keepdims=True)
    P = np.exp(S)
    P /= P.sum(1, keepdims=True)
    return np.diag(P).copy()


def choose_tau(K, n_senses, grid=(0.1, 0.05, 0.025), floor=0.9):
    """The largest tau of the grid at which every entry reaches the floor, or
    None. The entries that fail are returned at every tau: nothing is dropped
    or changed to make a value fit."""
    rows, chosen = [], None
    for tau in sorted(grid, reverse=True):
        p = sitting_probability(K, n_senses, tau)
        bad = np.flatnonzero(p < floor)
        rows.append({"tau": tau, "min": float(p.min()), "n_below": int(len(bad)), "below": bad.tolist()})
        if chosen is None and len(bad) == 0:
            chosen = tau
    return chosen, rows
