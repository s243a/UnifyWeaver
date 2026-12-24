# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""The masked-context sense mapper as one attention head.

docs/proposals/MASKED_CONTEXT_SENSE_MAPPING.md §2. The query is the
projected masked-slot state, q = unit(W h + b); the keys are the known
word's candidate senses; the softmax over that word's inventory S(w) is
the gate:

    P(s | x_masked, w) = softmax_{s in S(w)} (q . k_s / tau)

Arms (the value of a sense is what the head emits when it picks it):

    word, anchor, halfway   tied, fixed keys = values (theta 0, alpha, alpha/2)
    learned                 tied, one signed theta per concept, |theta| <= pi/2
    fraction                tied, theta = f_c * alpha, f_c in [0, 1] (ablation)
    untied_sense            a learned unit key per word sense
    untied_concept          one learned unit key per concept, shared across words;
                            a sense with no concept keeps its own key

Untied arms keep the halfway targets as their values, fixed and identical,
so only routing changes between them. Keys of every arm are unit vectors,
like the query, so a key norm cannot buy confidence.

The head reads (masked state, word) and nothing else: no register, gold
sense, concept, unmasked state or grammar verdict. NumPy only; train on
cached features (export_features.py).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

import geometry as G

ARMS = ("word", "anchor", "halfway", "learned", "fraction", "untied_sense", "untied_concept")
TIED = ("word", "anchor", "halfway", "learned", "fraction")
TAU_MIN = 1e-3
COLLIDE_TOL = 1e-6   # radians between two keys of one word
TIE_TOL = 1e-12


@dataclass(frozen=True)
class Sense:
    word: str
    name: str
    concept: str | None

    @property
    def sid(self):
        return f"{self.word}/{self.name}"


class Inventory:
    """Word-specific sense ids, each with an optional shared concept, and a
    concept -> anchor word map."""

    def __init__(self, senses, anchors):
        self.senses = list(senses)
        self.anchors = dict(anchors)
        self.by_word = {}
        for i, s in enumerate(self.senses):
            self.by_word.setdefault(s.word, []).append(i)
        ids = [s.sid for s in self.senses]
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate sense id")
        self.index = {sid: i for i, sid in enumerate(ids)}

    def of(self, word):
        if word not in self.by_word:
            raise KeyError(f"{word!r} has no declared senses")
        return self.by_word[word]

    def words(self):
        return sorted(set(self.by_word) | set(self.anchors.values()))


def compat_inventory():
    """The #4578/#4579 inventory, kept as a compatibility and low-support fixture."""
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "observed_word_sense"))
    import corpus as C
    senses = [Sense(w, s, c) for w, rows in C.INVENTORY.items() for s, c in rows]
    return Inventory(senses, C.CONCEPT_ANCHOR)


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def projection(D, dk, seed):
    """The fixed compression map (dk, D) with orthonormal rows. One seed gives
    the same map to both untied arms at a key size."""
    q, _ = np.linalg.qr(np.random.default_rng(seed).normal(size=(D, dk)))
    return np.ascontiguousarray(q.T)


def _finite(what, *xs):
    for x in xs:
        if not np.all(np.isfinite(x)):
            raise G.Refused(f"{what} is not finite")


class Head:
    def __init__(self, inv: Inventory, lex: dict, arm: str, hdim: int, *, dk=None,
                 tau=0.1, learn_tau=False, seed=0, theta_init=None, proj_seed=0):
        if arm not in ARMS:
            raise ValueError(f"unknown arm {arm!r}")
        if not (tau > TAU_MIN and math.isfinite(tau)):
            raise G.Refused("temperature must be finite and above TAU_MIN")
        self.inv, self.arm, self.hdim = inv, arm, hdim
        self.learn_tau = learn_tau
        rng = np.random.default_rng(seed)
        D = len(np.asarray(next(iter(lex.values()))))
        self.D = D
        self.planes = []
        for s in inv.senses:
            a = inv.anchors.get(s.concept) if s.concept is not None else None
            self.planes.append(G.plane(lex[s.word], None if a is None else lex[a],
                                       same_word=(a == s.word)))
        self.reasons = {}
        self.U = np.stack([pl.u for pl in self.planes])
        half = [G.target(pl, "halfway") for pl in self.planes]
        self.T_half = np.stack([t for t, _ in half])
        fixed = {"word": self.U, "halfway": self.T_half,
                 "anchor": np.stack([G.target(pl, "anchor")[0] for pl in self.planes])}
        for i, pl in enumerate(self.planes):
            self.reasons[inv.senses[i].sid] = pl.status
        # Concepts whose senses can rotate (learned / fraction arms).
        self.rot_concepts = sorted({inv.senses[i].concept for i, pl in enumerate(self.planes) if pl.ok})
        self.rot = [(i, self.rot_concepts.index(inv.senses[i].concept))
                    for i, pl in enumerate(self.planes) if pl.ok]
        self.untied = arm.startswith("untied")
        if self.untied:
            dk = D if dk is None else dk
            if isinstance(dk, bool) or not isinstance(dk, (int, np.integer)) or not 1 <= dk <= D:
                raise ValueError(f"key size {dk!r} must be an integer in [1, {D}]")
            self.dk = int(dk)
        elif dk not in (None, D):
            raise ValueError("tied arms use key size D")
        else:
            self.dk = D
        self.proj_seed = proj_seed
        self.P = projection(D, self.dk, proj_seed) if self.untied and self.dk != D else None
        prm = {"W": rng.normal(size=(self.dk, hdim)) / math.sqrt(hdim),
               "b": np.zeros(self.dk)}
        if learn_tau:
            prm["s"] = np.array([math.log(tau - TAU_MIN)])
        self.tau0 = tau
        if arm in fixed:
            self.K_fixed = fixed[arm]
        if arm == "learned":
            th = self.theta_prereg() if theta_init is None else np.asarray(theta_init, float)
            if np.any(np.abs(th) >= G.THETA_MAX):
                raise G.Refused("theta init must be inside (-pi/2, pi/2)")
            prm["phi"] = np.arctanh(th / G.THETA_MAX)
        if arm == "fraction":
            prm["psi"] = np.zeros(len(self.rot_concepts))  # f = 0.5, the halfway point
        if self.untied:
            if arm == "untied_sense":
                keys = [("s", i) for i in range(len(inv.senses))]
            else:
                keys = [("c", s.concept) if s.concept is not None else ("s", i)
                        for i, s in enumerate(inv.senses)]
            self.groups = sorted(set(keys), key=str)
            self.group_of = np.array([self.groups.index(k) for k in keys])
            R = np.zeros((len(self.groups), D))
            for g in range(len(self.groups)):
                R[g] = G.unit(self.T_half[self.group_of == g].mean(0), "group mean")
            prm["R"] = R if self.P is None else R @ self.P.T
        self.params = prm
        self.threshold = None          # None: unset (answer all) or none_reached
        self.threshold_status = "unset"

    # -- the preregistered angle init: lexical geometry only, never labels --
    def theta_prereg(self):
        """Half the mean base-to-anchor separation of each concept's senses."""
        th = np.zeros(len(self.rot_concepts))
        for c in range(len(self.rot_concepts)):
            al = [self.planes[i].alpha for i, ci in self.rot if ci == c]
            th[c] = 0.5 * float(np.mean(al))
        return th

    @property
    def tau(self):
        return self._tau(self.params)

    def _tau(self, prm):
        return TAU_MIN + math.exp(float(prm["s"][0])) if self.learn_tau else self.tau0

    # -- keys and values --
    def keys(self, prm=None):
        prm = self.params if prm is None else prm
        if self.arm in ("word", "anchor", "halfway"):
            return self.K_fixed
        if self.arm == "learned":
            th = G.THETA_MAX * np.tanh(prm["phi"])
            K = self.U.copy()
            for i, c in self.rot:
                K[i] = G.rotate(self.planes[i], float(th[c]))
            return K
        if self.arm == "fraction":
            f = _sigmoid(prm["psi"])
            K = self.U.copy()
            for i, c in self.rot:
                K[i] = G.rotate(self.planes[i], float(f[c]) * self.planes[i].alpha)
            return K
        Rg = prm["R"][self.group_of]
        n = np.linalg.norm(Rg, axis=1, keepdims=True)
        if not np.all(np.isfinite(Rg)) or not np.all(np.isfinite(n)) or np.any(n < G.EPS):
            raise G.Refused("an untied key has zero or nonfinite norm")
        return Rg / n

    def values(self):
        return self.T_half if self.untied else self.keys()

    def _keys_back(self, prm, K, dK):
        g = {}
        if self.arm == "learned":
            t = np.tanh(prm["phi"])
            th = G.THETA_MAX * t
            d = np.zeros_like(prm["phi"])
            for i, c in self.rot:
                d[c] += dK[i] @ G.d_rotate(self.planes[i], float(th[c])) * G.THETA_MAX * (1 - t[c] ** 2)
            g["phi"] = d
        elif self.arm == "fraction":
            f = _sigmoid(prm["psi"])
            d = np.zeros_like(prm["psi"])
            for i, c in self.rot:
                a = self.planes[i].alpha
                d[c] += dK[i] @ G.d_rotate(self.planes[i], float(f[c]) * a) * a * f[c] * (1 - f[c])
            g["psi"] = d
        elif self.untied:
            Rg = prm["R"][self.group_of]
            n = np.linalg.norm(Rg, axis=1, keepdims=True)
            dRg = (dK - np.sum(dK * K, axis=1, keepdims=True) * K) / n
            d = np.zeros_like(prm["R"])
            np.add.at(d, self.group_of, dRg)
            g["R"] = d
        return g

    # -- batch forward / loss --
    def _cands(self, words):
        lists = [self.inv.of(w) for w in words]
        m = max(len(x) for x in lists)
        cand = np.zeros((len(words), m), dtype=int)
        mask = np.zeros((len(words), m), dtype=bool)
        for r, x in enumerate(lists):
            cand[r, :len(x)] = x
            mask[r, :len(x)] = True
        return cand, mask

    def _labels(self, words, senses):
        y = []
        for w, s in zip(words, senses):
            local = [self.inv.senses[i].name for i in self.inv.of(w)]
            if s not in local:
                raise ValueError(f"{w}/{s} is not in the declared inventory of {w!r}")
            y.append(local.index(s))
        return np.array(y)

    def _query(self, prm, H):
        r = H @ prm["W"].T + prm["b"]
        n = np.linalg.norm(r, axis=1, keepdims=True)
        if not np.all(np.isfinite(r)) or np.any(n < G.EPS):
            raise G.Refused("projected query is zero or not finite")
        return r / n, n

    def loss_and_grads(self, prm, H, words, y, cand=None, mask=None):
        """Mean cross entropy over the word-restricted softmax, and its gradients."""
        if cand is None:
            cand, mask = self._cands(words)
        H = np.asarray(H, dtype=np.float64)
        n = len(H)
        tau = self._tau(prm)
        if not (math.isfinite(tau) and tau > 0):
            raise G.Refused("temperature is not finite and positive")
        q, qn = self._query(prm, H)
        K = self.keys(prm)
        Kc = K[cand]
        s = np.einsum("nd,nmd->nm", q, Kc)
        _finite("logits", s / tau)
        z = np.where(mask, s / tau, -np.inf)
        z = z - z.max(1, keepdims=True)
        lse = np.log(np.where(mask, np.exp(z), 0.0).sum(1, keepdims=True))
        logp = np.where(mask, z - lse, -np.inf)
        p = np.where(mask, np.exp(logp), 0.0)
        loss = -float(np.mean(logp[np.arange(n), y]))
        _finite("loss", loss)
        oh = np.zeros_like(p)
        oh[np.arange(n), y] = 1.0
        dz = np.where(mask, (p - oh) / n, 0.0)
        dq = np.einsum("nm,nmd->nd", dz, Kc) / tau
        dKc = dz[..., None] * q[:, None, :] / tau
        dK = np.zeros_like(K)
        np.add.at(dK, cand[mask], dKc[mask])
        dr = (dq - np.sum(dq * q, axis=1, keepdims=True) * q) / qn
        g = {"W": dr.T @ H, "b": dr.sum(0)}
        if self.learn_tau:
            dtau = -float(np.sum(dz * np.where(mask, s, 0.0))) / tau ** 2
            g["s"] = np.array([dtau * (tau - TAU_MIN)])
        g.update(self._keys_back(prm, K, dK))
        _finite("gradient", *g.values())
        return loss, g

    # -- training: the same stopping rule for every arm --
    def fit(self, H, words, senses, Hv, wv, sv, *, epochs=400, lr=0.05):
        """Full-batch Adam; keeps the epoch with the lowest validation loss."""
        y, yv = self._labels(words, senses), self._labels(wv, sv)
        cand, mask = self._cands(words)
        cv, mv = self._cands(wv)
        m = {k: np.zeros_like(v) for k, v in self.params.items()}
        v2 = {k: np.zeros_like(v) for k, v in self.params.items()}
        best = (math.inf, {k: v.copy() for k, v in self.params.items()}, 0)
        hist = []
        for t in range(1, epochs + 1):
            loss, g = self.loss_and_grads(self.params, H, words, y, cand, mask)
            for k in self.params:
                m[k] = 0.9 * m[k] + 0.1 * g[k]
                v2[k] = 0.999 * v2[k] + 0.001 * g[k] ** 2
                self.params[k] = self.params[k] - lr * (m[k] / (1 - 0.9 ** t)) / (
                    np.sqrt(v2[k] / (1 - 0.999 ** t)) + 1e-8)
            _finite("parameters", *self.params.values())
            vl, _ = self.loss_and_grads(self.params, Hv, wv, yv, cv, mv)
            hist.append((loss, vl))
            if vl < best[0]:
                best = (vl, {k: v.copy() for k, v in self.params.items()}, t)
        self.params = best[1]
        self.best_epoch = best[2]
        return hist

    # -- inference: reads the masked state and the word, nothing else --
    def distribution(self, h, word):
        idx = self.inv.of(word)
        q, _ = self._query(self.params, np.asarray(h, dtype=np.float64)[None, :])
        K = self.keys()
        z = (K[idx] @ q[0]) / self.tau
        _finite("logits", z)
        z = z - z.max()
        logp = z - math.log(float(np.exp(z).sum()))
        return idx, np.exp(logp), logp

    def collisions(self, word):
        idx, K = self.inv.of(word), self.keys()
        out = set()
        for a in range(len(idx)):
            for b in range(a + 1, len(idx)):
                if G.angle(K[idx[a]], K[idx[b]]) < COLLIDE_TOL:
                    out |= {idx[a], idx[b]}
        return out

    def predict(self, h, word):
        """-> dict: distribution, sense (id or None), vector (selected value or
        None), soft (probability-weighted value, exploratory), confidence,
        reason, fallback (the base direction whenever no sense is selected)."""
        idx = self.inv.of(word)
        V = self.values()
        sids = [self.inv.senses[i].sid for i in idx]
        base = self.U[idx[0]]
        if len(idx) == 1:
            return {"distribution": {sids[0]: 1.0}, "sense": None, "vector": None,
                    "soft": V[idx[0]].copy(), "confidence": None,
                    "reason": "one_sense_inventory", "fallback": base}
        _, p, _ = self.distribution(h, word)
        order = np.argsort(-p)
        top = int(order[0])
        out = {"distribution": dict(zip(sids, map(float, p))), "sense": None,
               "vector": None, "soft": p @ V[idx], "confidence": float(p[top]),
               "fallback": base}
        if idx[top] in self.collisions(word):
            out["reason"] = "collision"
        elif p[top] - p[order[1]] <= TIE_TOL:
            out["reason"] = "tie"
        elif self.threshold_status == "none_reached" or (
                self.threshold is not None and p[top] < self.threshold):
            out["reason"] = "abstain"
        else:
            out.update(sense=sids[top], vector=V[idx[top]].copy(), fallback=None,
                       reason="selected")
        return out

    # -- thresholds and metrics --
    def scores(self, H, words, senses):
        """Per multi-sense item: confidence, tie-adjusted top-1 credit, log prob
        of gold, and whether the top is unresolved, with predict's semantics:
        a tie (equal top probabilities) or a key collision.

        A top shared by k senses gives 1/k credit when gold is among them:
        dictionary order is not evidence."""
        conf, corr, lp, unres = [], [], [], []
        K = self.keys()
        for h, w, s in zip(H, words, senses):
            idx, p, logp = self.distribution(h, w)
            if len(idx) < 2:
                continue
            names = [self.inv.senses[i].name for i in idx]
            tops = set(np.flatnonzero(p >= p.max() - TIE_TOL).tolist())
            tops |= {t for t in range(len(idx)) for u in list(tops)
                     if t != u and G.angle(K[idx[t]], K[idx[u]]) < COLLIDE_TOL}
            conf.append(float(p.max()))
            corr.append((names.index(s) in tops) / len(tops))
            lp.append(float(logp[names.index(s)]))
            unres.append(len(tops) > 1)
        return np.array(conf), np.array(corr, dtype=float), np.array(lp), np.array(unres, dtype=bool)

    def set_threshold(self, Hv, wv, sv, *, families=None, target_accuracy=0.95,
                      min_rows=10, min_families=3, words=None):
        """Lowest confidence threshold whose answered validation accuracy reaches
        the target with at least min_rows answered rows from min_families
        families. Validation data only. If none qualifies, threshold is None with
        status "none_reached" and the head abstains on every multi-sense word.
        words (optional): fit the threshold on validation rows of these words
        only, e.g. the primary words, so POS controls cannot set it."""
        if words is not None:
            keep = [i for i, w in enumerate(wv) if w in set(words)]
            Hv = np.asarray(Hv)[keep]
            wv = [wv[i] for i in keep]
            sv = [sv[i] for i in keep]
            families = None if families is None else [families[i] for i in keep]
        conf, corr, _, unres = self.scores(Hv, wv, sv)
        fam = None
        if families is not None:
            multi = [len(self.inv.of(w)) > 1 for w in wv]
            fam = np.array([f for f, m in zip(families, multi) if m])[~unres]
        conf, corr = conf[~unres], corr[~unres]
        self.threshold, self.threshold_status = None, "none_reached"
        for t in np.sort(np.unique(conf)):
            keep = conf >= t
            nfam = len(set(fam[keep])) if fam is not None else math.inf
            if keep.sum() < min_rows or nfam < min_families:
                break  # higher thresholds keep fewer rows
            if corr[keep].mean() >= target_accuracy:
                self.threshold, self.threshold_status = float(t), "set"
                break
        return self.threshold

    def evaluate(self, H, words, senses, coverages=(0.5, 0.8), primary_words=None):
        """Tie-adjusted unconditional top-1 beside answered accuracy and
        matched-coverage accuracy, overall, per word and per word sense.
        primary_words (e.g. the same-POS ambiguous words) get a macro average
        over their words, so POS controls cannot carry it."""
        conf, corr, lp, unres = self.scores(H, words, senses)
        if self.threshold_status == "none_reached":
            ans = np.zeros(len(conf), dtype=bool)
        else:
            th = -math.inf if self.threshold is None else self.threshold
            ans = (conf >= th) & ~unres
        out = _summary(conf, corr, lp, unres, ans, coverages)
        out.update(threshold=self.threshold, threshold_status=self.threshold_status)
        rows = [(w, s) for w, s in zip(words, senses) if len(self.inv.of(w)) > 1]
        rw = np.array([w for w, _ in rows])
        rs = np.array([f"{w}/{s}" for w, s in rows])
        out["per_word"] = {w: _summary(conf[rw == w], corr[rw == w], lp[rw == w], unres[rw == w],
                                       ans[rw == w], coverages) for w in sorted(set(rw.tolist()))}
        out["per_sense"] = {k: _summary(conf[rs == k], corr[rs == k], lp[rs == k], unres[rs == k],
                                        ans[rs == k], ()) for k in sorted(set(rs.tolist()))}
        if primary_words:
            out["primary_macro"] = self._primary_macro(out, primary_words)
        return out

    def _primary_macro(self, out, primary_words):
        """Macro over primary words. Available only when every primary word and
        every one of its declared senses is in the evaluated rows; otherwise the
        average over what is there is kept as descriptive_partial, never as the
        primary result."""
        missing_words = [w for w in primary_words if w not in out["per_word"]]
        missing_senses = [self.inv.senses[i].sid for w in primary_words if w in self.inv.by_word
                          for i in self.inv.of(w) if self.inv.senses[i].sid not in out["per_sense"]]
        got = [w for w in primary_words if w in out["per_word"]]

        def mean(key):
            vals = [out["per_word"][w][key] for w in got]
            return float(np.mean(vals)) if vals and None not in vals else None
        avg = {k: mean(k) for k in ("top1_tie_adjusted", "coverage", "answered_accuracy", "log_loss")}
        res = {"words": list(primary_words), "missing_words": missing_words,
               "missing_senses": missing_senses}
        if missing_words or missing_senses:
            res.update(available=False, descriptive_partial=dict(avg, words=got))
        else:
            res.update(available=True, **avg)
        return res

    def support(self, words, senses):
        """Training support. positives: gold rows per sense. contrastive: rows
        from a word with at least two senses whose keys differ, the only rows
        that move a shared angle or key (a one-sense word has zero gradient).
        rotatable_positives: contrastive rows whose gold sense has a real
        rotation plane (direct support for that concept's angle)."""
        K = self.keys()
        pos, con, rot = {}, {}, {}
        for w, s in zip(words, senses):
            idx = self.inv.of(w)
            sid = f"{w}/{s}"
            pos[sid] = pos.get(sid, 0) + 1
            i = self.inv.index[sid]
            c = self.inv.senses[i].concept
            if len(idx) > 1 and all(G.angle(K[i], K[j]) >= COLLIDE_TOL for j in idx if j != i):
                con[c] = con.get(c, 0) + 1
                if self.planes[i].ok:  # the gold sense itself rotates (not self-anchored, no fallback)
                    rot[c] = rot.get(c, 0) + 1
        return {"positives": pos, "contrastive_by_concept": con, "rotatable_positives_by_concept": rot}

    def gradient_support(self, H, words, senses):
        """Gradient norm per shared parameter (concept angle or key group) at the
        current parameters. A zero at one point does not prove that no signal
        exists elsewhere; read it beside the support counts."""
        multi = [len(self.inv.of(w)) > 1 for w in words]
        sel = [i for i, m in enumerate(multi) if m]
        ws, ss = [words[i] for i in sel], [senses[i] for i in sel]
        if not sel:
            names = self.rot_concepts if self.arm in ("learned", "fraction") else (
                [str(k) for k in self.groups] if self.untied else [])
            return {c: 0.0 for c in names}
        _, g = self.loss_and_grads(self.params, np.asarray(H)[sel], ws, self._labels(ws, ss))
        if "phi" in g or "psi" in g:
            v = g.get("phi", g.get("psi"))
            return {c: float(abs(x)) for c, x in zip(self.rot_concepts, v)}
        if "R" in g:
            return {str(k): float(np.linalg.norm(r)) for k, r in zip(self.groups, g["R"])}
        return {}

    def ceilings(self):
        """Per word, the pairwise confidence ceiling of its keys at this tau."""
        K, tau, out = self.keys(), self.tau, {}
        for w, idx in self.inv.by_word.items():
            rows = []
            for a in range(len(idx)):
                for b in range(a + 1, len(idx)):
                    c = G.pair_ceiling(K[idx[a]], K[idx[b]], tau)
                    rows.append({"pair": (self.inv.senses[idx[a]].sid, self.inv.senses[idx[b]].sid), **c})
            if rows:
                out[w] = rows
        return out

    def param_counts(self):
        import hashlib
        trainable = int(sum(v.size for v in self.params.values()))
        stored = trainable + self.U.size + self.T_half.size + (0 if self.P is None else self.P.size)
        out = {"trainable": trainable, "stored": stored, "key_size": self.dk}
        if self.P is not None:
            out.update(proj_seed=self.proj_seed,
                       proj_sha256=hashlib.sha256(self.P.tobytes()).hexdigest())
        return out


def _summary(conf, corr, lp, unres, ans, coverages):
    if len(conf) == 0:
        return {"n": 0}
    out = {"n": int(len(conf)), "top1_tie_adjusted": float(corr.mean()),
           "log_loss": float(-lp.mean()), "unresolved": int(unres.sum()),
           "answered": int(ans.sum()), "coverage": float(ans.mean()),
           "answered_accuracy": float(corr[ans].mean()) if ans.any() else None}
    for c in coverages:
        out[f"at_coverage_{c}"] = accuracy_at_coverage(conf, corr, c, ~unres)
    return out


def accuracy_at_coverage(conf, corr, coverage, eligible=None):
    """Accuracy over the most confident `coverage` share of all items, counting
    only eligible (resolved) items. Unavailable (None) when the eligible items
    cannot reach that coverage. A confidence tie at the cutoff contributes its
    group's mean credit for the share it fills, never input order."""
    conf, corr = np.asarray(conf, float), np.asarray(corr, float)
    n = len(conf)
    elig = np.ones(n, dtype=bool) if eligible is None else np.asarray(eligible, bool)
    k = coverage * n
    if n == 0 or k <= 0 or k > elig.sum() + 1e-9:
        return None
    c, r = conf[elig], corr[elig]
    order = np.argsort(-c, kind="stable")
    cut = c[order[int(math.ceil(k - 1e-9)) - 1]]
    above = c > cut
    tie = c == cut
    credit = r[above].sum() + (k - above.sum()) * r[tie].mean()
    return {"accuracy": float(credit / k), "coverage": float(k / n), "count": float(k)}
