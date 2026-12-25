# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""One affine projection per BERT layer into one shared word-sense dictionary.

docs/proposals/LAYERWISE_WORD_SENSE_PROJECTIONS.md B2 and B5. For layer l,

    q_l = unit(W_l h_l + b_l),   P_l(w, s | h) = softmax over all entries of q_l . t / tau

The loss of a row is the sum of the terms that its input condition allows:

    word    -log of the total probability of the row's acceptable words, with
            every word's total divided by its number of senses
    sense   cross-entropy of P_l(s | h, w), the softmax over the row's own word

With the word term off, one layer and an inventory-only dictionary, this is
exactly masked_sense_mapping/head.py, down to the starting weights and the
optimizer. The projections are separate; what the layers share is the
dictionary, whose own parameters see the sum of all layers' gradients.

One training epoch is kept for the whole model, the one with the lowest
selection loss averaged over layers: a dictionary common to all layers cannot
come from a different epoch at each. NumPy only.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

import dictionary as D
import geometry as G


@dataclass(frozen=True)
class Targets:
    """For n rows and M entries."""
    own: np.ndarray        # (n, M) bool: the entries of the row's word
    accept: np.ndarray     # (n, M) bool: the entries of every acceptable word
    sense: np.ndarray      # (n, M) target distribution over own; zero rows when unused
    word_on: np.ndarray    # (n,) bool
    sense_on: np.ndarray   # (n,) bool


def targets(dic, rows, masks, *, uniform=()):
    """Without a visible clue set there is no sense loss. uniform (a separate arm):
    the keys of inputs verified to be the same for both senses of a balanced pair;
    only these get equal probability for the word's senses. An input whose clues are
    merely unmarked is never flattened: something may still show."""
    uniform = frozenset(uniform)
    n, M = len(rows), len(dic)
    if len(masks) != n:
        raise ValueError(f"{n} rows but {len(masks)} masks")
    own, acc = np.zeros((n, M), bool), np.zeros((n, M), bool)
    Y = np.zeros((n, M))
    won, son = np.zeros(n, bool), np.zeros(n, bool)
    for i, (r, m) in enumerate(zip(rows, masks)):
        if m.rid != r.rid:
            raise ValueError(f"mask of {m.rid} given for {r.rid}")
        own[i, dic.by_word[r.word]] = True
        won[i], son[i] = m.word_loss, m.sense_loss
        for w in (r.admissible if m.condition == "C2" and m.word_loss else (r.word,)):
            acc[i, dic.by_word[w]] = True
        if m.sense_loss:
            Y[i, dic.index[f"{r.word}/{r.sense}"]] = 1.0
        if m.key in uniform:
            if m.sense_loss or r.sense is None:
                raise ValueError(f"{r.rid}: a verified pair cannot also have a sense label in use")
            Y[i, dic.by_word[r.word]] = 1.0 / len(dic.by_word[r.word])
            son[i] = True
    return Targets(own, acc, Y, won, son)


def _lse(Z, mask=None):
    Z = Z if mask is None else np.where(mask, Z, -np.inf)
    top = Z.max(-1, keepdims=True)
    return top + np.log(np.exp(Z - top).sum(-1, keepdims=True))


class Lens:
    def __init__(self, dic: D.Dictionary, n_layers, hdim, *, tau=0.1, seed=0, rank=None, dtype=np.float64):
        if not (tau > 0 and math.isfinite(tau)):
            raise G.Refused("temperature must be positive and finite")
        self.dic, self.L, self.hdim, self.tau, self.rank = dic, n_layers, hdim, tau, rank
        self.D, self.dtype = dic.U.shape[1], dtype
        rng = np.random.default_rng(seed)
        if rank is None:
            prm = {"W": rng.normal(size=(n_layers, self.D, hdim)) / math.sqrt(hdim)}
        else:
            if not 1 <= rank <= min(self.D, hdim):
                raise ValueError(f"rank {rank}")
            prm = {"A": rng.normal(size=(n_layers, self.D, rank)) / math.sqrt(rank),
                   "B": rng.normal(size=(n_layers, rank, hdim)) / math.sqrt(hdim)}
        prm["b"] = np.zeros((n_layers, self.D))
        prm.update(dic.init(n_layers))
        self.params = {k: v.astype(dtype) for k, v in prm.items()}
        self.log_n = np.log(dic.n_senses).astype(dtype)

    def project(self, prm, H):
        """H (L, n, hdim) -> unit queries (L, n, D) and their lengths."""
        H = np.asarray(H, dtype=self.dtype)
        if H.ndim != 3 or H.shape[0] != self.L or H.shape[2] != self.hdim:
            raise ValueError(f"states of shape {H.shape}, expected ({self.L}, n, {self.hdim})")
        if self.rank is None:
            R = H @ prm["W"].transpose(0, 2, 1)
        else:
            R = (H @ prm["B"].transpose(0, 2, 1)) @ prm["A"].transpose(0, 2, 1)
        R = R + prm["b"][:, None, :]
        n = np.linalg.norm(R, axis=-1, keepdims=True)
        if not np.all(np.isfinite(R)) or np.any(n < G.EPS):
            raise G.Refused("a projected query is zero or not finite")
        return R / n, n

    def loss_and_grads(self, prm, H, T: Targets, *, grads=True):
        """-> (loss per layer (L,), gradients of their sum)."""
        H = np.asarray(H, dtype=self.dtype)
        n = H.shape[1]
        Q, qn = self.project(prm, H)
        K = self.dic.keys(prm).astype(self.dtype, copy=False)
        S = Q @ np.swapaxes(K, -1, -2) / self.tau             # (L, n, M)
        if any(len(x) != n for x in (T.own, T.accept, T.sense, T.word_on, T.sense_on)):
            raise ValueError(f"{n} states but targets for {len(T.own)} rows")
        won = T.word_on[None, :, None]
        loss, dS = np.zeros(self.L), np.zeros_like(S)
        if T.word_on.any():
            Z = S - self.log_n
            allz = _lse(Z)
            good = _lse(Z, np.where(T.word_on[:, None], T.accept, True)[None])
            loss += np.sum(np.where(won, allz - good, 0.0), axis=(1, 2)) / n
            if grads:
                p = np.exp(Z - allz)
                pg = np.where(T.accept[None], np.exp(Z - good), 0.0)
                dS += np.where(won, p - pg, 0.0) / n
        if T.sense_on.any():
            on = np.flatnonzero(T.sense_on)
            So, mine, Y = S[:, on], T.own[None, on], T.sense[None, on].astype(self.dtype)
            logp = np.where(mine, So - _lse(So, mine), 0.0)
            loss += np.sum(-Y * logp, axis=(1, 2)) / n
            if grads:
                p = np.where(mine, np.exp(logp), 0.0)
                dS[:, on] += (p - Y) / n
        if not np.all(np.isfinite(loss)):
            raise G.Refused("loss is not finite")
        if not grads:
            return loss, None
        dS /= self.tau
        dQ = dS @ K
        dK = np.swapaxes(dS, -1, -2) @ Q                      # (L, M, D)
        if K.ndim == 2:
            dK = dK.sum(0)
        dR = (dQ - np.sum(dQ * Q, axis=-1, keepdims=True) * Q) / qn
        g = {"b": dR.sum(1)}
        if self.rank is None:
            g["W"] = dR.transpose(0, 2, 1) @ H
        else:
            HB = H @ prm["B"].transpose(0, 2, 1)
            g["A"] = dR.transpose(0, 2, 1) @ HB
            g["B"] = (dR @ prm["A"]).transpose(0, 2, 1) @ H
        g.update({k: v.astype(self.dtype, copy=False) for k, v in self.dic.back(prm, K, dK).items()})
        for v in g.values():
            if not np.all(np.isfinite(v)):
                raise G.Refused("a gradient is not finite")
        return loss, g

    def fit(self, batch, selection, *, epochs=300, lr=0.05, patience=None):
        """batch(t) -> (H, Targets) for epoch t = 1..epochs: full-batch Adam, the
        same settings and update as masked_sense_mapping/head.py. selection is a
        fixed list of (weight, H, Targets) blocks, the same for every training arm
        (masking.selection_blocks). One epoch is kept for all layers, under every
        dictionary. patience: stop after this many epochs without a new best."""
        w = np.array([b[0] for b in selection], dtype=float)
        if len(w) == 0 or np.any(w <= 0) or abs(w.sum() - 1) > 1e-9:
            raise ValueError("the selection weights must be positive and add to 1")
        prm = self.params
        m = {k: np.zeros_like(v) for k, v in prm.items()}
        v2 = {k: np.zeros_like(v) for k, v in prm.items()}
        best = (math.inf, None, 0)
        hist, own_best = [], np.full(self.L, math.inf)
        own_epoch = np.zeros(self.L, dtype=int)
        for t in range(1, epochs + 1):
            H, T = batch(t)
            loss, g = self.loss_and_grads(prm, H, T)
            for k in prm:
                m[k] = 0.9 * m[k] + 0.1 * g[k]
                v2[k] = 0.999 * v2[k] + 0.001 * g[k] ** 2
                prm[k] = prm[k] - lr * (m[k] / (1 - 0.9 ** t)) / (np.sqrt(v2[k] / (1 - 0.999 ** t)) + 1e-8)
            vl = sum(b[0] * self.loss_and_grads(prm, b[1], b[2], grads=False)[0] for b in selection)
            better = vl < own_best
            own_best[better], own_epoch[better] = vl[better], t
            hist.append((loss, vl))
            if float(vl.mean()) < best[0]:
                best = (float(vl.mean()), {k: v.copy() for k, v in prm.items()}, t)
            elif patience is not None and t - best[2] >= patience:
                break
        if best[1] is None:
            raise G.Refused("no epoch had a finite selection loss")
        self.params, self.best_epoch, self.last_epoch = best[1], best[2], t
        self.layer_best_epoch = own_epoch.tolist()   # a diagnostic, never used to select
        return hist

    def queries(self, H):
        return self.project(self.params, H)[0]

    def keys(self):
        return self.dic.keys(self.params)

    def scalar_gradients(self, H, T):
        """Each layer's own gradient on the shared numbers, to show whether a few
        layers dominate them. {parameter: (L, concepts)}"""
        out = {}
        for l in range(self.L):
            one = Lens.__new__(Lens)
            one.__dict__.update(self.__dict__)
            one.L = 1
            prm = {k: (v[l:l + 1] if k in ("W", "A", "B", "b") else v) for k, v in self.params.items()}
            _, g = one.loss_and_grads(prm, np.asarray(H)[l:l + 1], T)
            for k in ("rho", "phi", "psi"):
                if k in g:
                    out.setdefault(k, []).append(g[k])
        return {k: np.stack(v) for k, v in out.items()}

    def param_counts(self):
        proj = sum(v.size for k, v in self.params.items() if k in ("W", "A", "B", "b"))
        return {"projections": int(proj),
                "dictionary": int(sum(v.size for v in self.params.values()) - proj)}


def key_exposure(dic, batches):
    """How many rows give each sense entry a positive term, and how many only a
    negative one. These count which loss terms apply, not the sign of the measured
    gradient. A free key with no positive rows still moves: every row with a word loss
    pushes it down through the softmax, and so does every other sense of its word."""
    pos, neg = np.zeros(len(dic), int), np.zeros(len(dic), int)
    for T in batches:
        p = (T.accept & T.word_on[:, None] & ~(T.sense_on[:, None] & T.own)) | ((T.sense > 0) & T.sense_on[:, None])
        seen = T.word_on[:, None] | (T.own & T.sense_on[:, None])
        pos += p.sum(0)
        neg += (seen & ~p).sum(0)
    return {dic.entries[i].eid: {"toward": int(pos[i]), "away_only": int(neg[i])} for i in dic.sense_rows}


class Store:
    """States of every distinct input: (V, L, hdim), looked up by variant key."""

    def __init__(self, keys, H):
        self.index = {k: i for i, k in enumerate(keys)}
        if len(self.index) != len(keys) or len(keys) != len(H):
            raise ValueError("one state per distinct variant is needed")
        self.H = H

    def get(self, masks):
        missing = [m.key for m in masks if m.key not in self.index]
        if missing:
            raise KeyError(f"{len(missing)} variants were not exported, first {missing[0]}")
        return np.asarray(self.H[[self.index[m.key] for m in masks]], dtype=np.float64).transpose(1, 0, 2)
