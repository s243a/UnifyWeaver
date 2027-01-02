# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Word identity, sense given the word, both together, and angles, kept apart.

docs/proposals/LAYERWISE_WORD_SENSE_PROJECTIONS.md B6 and B7. One tie rule
everywhere: a top shared by k entries gives each of them 1/k. With it,

    joint credit = word credit x sense credit

for every row. Entries with the same vector always score exactly alike, so
rounding never decides between them.
"""

from __future__ import annotations

import math

import numpy as np

import dictionary as D
import geometry as G
from masking import digest

FLOOR_DEG = 5.0          # below this separation a normalised margin is undefined
BINS = tuple(range(-6, 7))  # positions around the target, for the mask pattern
TIE_DECIMALS = 12


def cosines(Q, K):
    """Q (n, D), K (M, D) -> (n, M), identical entries given identical scores."""
    S = np.round(np.clip(Q @ K.T, -1.0, 1.0), TIE_DECIMALS)
    return S[:, D.aliases(K)]


def score_rows(dic, Q, K, words, senses, tau):
    """One layer. -> {name: (n,) array}, nan where a score does not apply.

    word, sense, joint     tie-adjusted credit from the top entry
    word_total             credit from the largest word total, corrected for the
                           number of senses; word_total_raw without the correction
    sense_conf, sense_spread   largest P(s | w), and its entropy over log |S(w)|
    log_loss_sense         -log P(gold sense | w)
    margin_deg, separation_deg, margin_norm, gold_deg   the angles
    """
    if not len(Q) == len(words) == len(senses):
        raise ValueError(f"{len(Q)} queries, {len(words)} words, {len(senses)} senses")
    S = cosines(Q, K)
    n = len(S)
    names = ("word", "sense", "joint", "word_total", "word_total_raw", "sense_conf", "sense_spread",
             "log_loss_sense", "margin_deg", "separation_deg", "margin_norm", "gold_deg")
    out = {k: np.full(n, np.nan) for k in names}
    top = S == S.max(1, keepdims=True)
    Z = np.exp((S - S.max(1, keepdims=True)) / tau)
    tot = np.stack([Z[:, idx].sum(1) for idx in dic.by_word.values()], axis=1)
    per = tot / np.array([len(i) for i in dic.by_word.values()])
    wi = {w: j for j, w in enumerate(dic.words)}
    for i in range(n):
        w = words[i]
        if w not in dic.by_word:
            raise KeyError(f"{w!r} is not in the dictionary")
        idx = np.array(dic.by_word[w])
        t = np.flatnonzero(top[i])
        out["word"][i] = np.isin(t, idx).sum() / len(t)
        for name, T in (("word_total", per), ("word_total_raw", tot)):
            best = np.flatnonzero(np.isclose(T[i], T[i].max(), rtol=1e-12, atol=0))
            out[name][i] = float(wi[w] in best) / len(best)
        gold = idx[0] if senses[i] is None else dic.index[f"{w}/{senses[i]}"]
        out["joint"][i] = float(top[i, gold]) / len(t)
        out["gold_deg"][i] = math.degrees(math.acos(S[i, gold]))
        if senses[i] is None:
            continue
        s = S[i, idx]
        tw = idx[s == s.max()]
        out["sense"][i] = float(gold in tw) / len(tw)
        z = (s - s.max()) / tau
        logp = z - math.log(np.exp(z).sum())
        out["sense_conf"][i] = math.exp(logp.max())
        out["sense_spread"][i] = -float(np.sum(np.exp(logp) * logp)) / math.log(len(idx))
        out["log_loss_sense"][i] = -logp[list(idx).index(gold)]
        rival = max((j for j in idx if j != gold), key=lambda j: S[i, j])
        sep = math.degrees(G.angle(K[gold], K[rival]))
        mar = math.degrees(math.acos(S[i, rival]) - math.acos(S[i, gold]))
        if abs(mar) > sep + 1e-4:
            raise ValueError("a margin exceeds the separation: query and keys are not in one space")
        out["margin_deg"][i], out["separation_deg"][i] = mar, sep
        if sep >= FLOOR_DEG:
            out["margin_norm"][i] = mar / sep
    return out


def score_layers(model, H, words, senses):
    """-> {name: (L, n)} for a fitted Lens."""
    Q, K = model.queries(H), model.keys()
    rows = [score_rows(model.dic, Q[l], K if K.ndim == 2 else K[l], words, senses, model.tau)
            for l in range(model.L)]
    return {k: np.stack([r[k] for r in rows]) for k in rows[0]}


def set_credit(model, H, sets):
    """(L, n): the share of the top entries that belong to any word of the row's set,
    nan where a row has no set (None). For a hidden target, where another word that
    fits is not a mistake."""
    Q, K = model.queries(H), model.keys()
    out = np.full((model.L, len(sets)), np.nan)
    good = [None if s is None else np.isin(np.arange(len(model.dic)), [i for w in s for i in model.dic.by_word[w]])
            for s in sets]
    for l in range(model.L):
        S = cosines(Q[l], K if K.ndim == 2 else K[l])
        top = S == S.max(1, keepdims=True)
        for i, g in enumerate(good):
            if g is not None:
                out[l, i] = (top[i] & g).sum() / top[i].sum()
    return out


def collect(tests, values):
    """{test key: (L,)} from the scores of a list of masking.Test, refusing a
    different count or a repeated key."""
    values = np.asarray(values, dtype=float)
    if values.ndim != 2 or values.shape[1] != len(tests):
        raise ValueError(f"{len(tests)} tests but scores of shape {values.shape}")
    out = {t.key: values[:, i] for i, t in enumerate(tests)}
    if len(out) != len(tests):
        raise ValueError("a test appears twice")
    return out


def locked_family_scores(cell, scores, *, n_layers):
    """cell: one condition of masking.h1_manifest. scores: {test key: (L,)}. Every
    locked key must be there once, from 0 to 1, with every layer, and nothing else.
    Mean over a sentence's masks, then over the family's sentences."""
    want = [(tuple(k), fam) for k, fam, _ in cell]
    if len({k for k, _ in want}) != len(want):
        raise ValueError("the manifest lists a test twice")
    missing, extra = {k for k, _ in want} - set(scores), set(scores) - {k for k, _ in want}
    if missing or extra:
        raise ValueError(f"{len(missing)} locked tests have no score, {len(extra)} scores are not locked")
    by_row, fam_of = {}, {}
    for k, fam in want:
        v = np.asarray(scores[k], dtype=float)
        if v.shape != (n_layers,) or not np.all((v >= 0) & (v <= 1)):   # also refuses NaN
            raise ValueError(f"{k}: needs {n_layers} layer scores between 0 and 1")
        by_row.setdefault(k[0], []).append(v)
        if fam_of.setdefault(k[0], fam) != fam:
            raise ValueError(f"{k[0]} is in two families")
    acc = {}
    for rid, vs in by_row.items():
        acc.setdefault(fam_of[rid], []).append(np.mean(vs, axis=0))
    return {f: np.mean(v, axis=0) for f, v in acc.items()}


def paired_bootstrap(diff, *, draws=10000, seed=0):
    """diff (families,) or (families, L) -> mean, 95% interval, the bootstrap draws."""
    diff = np.asarray(diff, dtype=float)
    if len(diff) < 2 or not np.all(np.isfinite(diff)):
        raise ValueError("a paired difference needs at least two families, all finite")
    pick = np.random.default_rng(seed).integers(len(diff), size=(draws, len(diff)))
    b = np.stack([diff[p].mean(0) for p in pick])
    lo, hi = np.percentile(b, [2.5, 97.5], axis=0)
    return diff.mean(0), lo, hi, b


def h1_decision(manifest, mixed, intact, *, locked, draws=10000, seed=0):
    """The primary rule. mixed and intact: {condition: {test key: (L,) joint
    credit}} for C1, C3, C4 and C5. The manifest was fixed from the masks before
    any score, and names every test, family, weight and layer, and delta. locked: its
    digest, written down outside the manifest when it was locked."""
    if not manifest["sha256"] == locked == digest({k: v for k, v in manifest.items() if k != "sha256"}):
        raise ValueError("this is not the locked manifest")
    if set(manifest["cells"]) != {"C1", "C3", "C4", "C5"} or abs(sum(manifest["weights"].values()) - 1) > 1e-9:
        raise ValueError("the manifest needs C1, C3, C4 and C5, and weights that add to 1")
    delta, layers, n_layers = manifest["delta"], manifest["layers"], manifest["n_layers"]
    fams, per = manifest["families"], {}
    for arm, got in (("mixed", mixed), ("intact", intact)):
        if set(got) != set(manifest["cells"]):
            raise ValueError(f"{arm}: conditions {sorted(got)}")
        for c, cell in manifest["cells"].items():
            m = locked_family_scores(cell, got[c], n_layers=n_layers)
            if sorted(m) != fams:
                raise ValueError(f"{arm} {c}: families differ from the locked list")
            per[arm, c] = np.array([m[f][layers].mean() for f in fams])
    diff = {c: per["mixed", c] - per["intact", c] for c in manifest["cells"]}
    out = {"delta": delta, "families": len(fams), "layers": list(layers), "manifest_sha256": manifest["sha256"]}
    for name, d, floor in (("intact", diff["C1"], -delta),
                           ("partial", sum(w * diff[c] for c, w in manifest["weights"].items()), 0.0)):
        mean, lo, hi, _ = paired_bootstrap(d, draws=draws, seed=seed)
        out[name] = {"diff": float(mean), "ci95": [float(lo), float(hi)], "must_exceed": floor,
                     "holds": bool(lo > floor)}
    out["supported"] = out["intact"]["holds"] and out["partial"]["holds"]
    return out


def simultaneous_band(diff, *, draws=10000, seed=0):
    """Per-layer paired differences with one 95% band over all layers (max |t|)."""
    mean, _, _, b = paired_bootstrap(diff, draws=draws, seed=seed)
    se = b.std(0, ddof=1)
    se = np.where(se > 0, se, np.inf)
    c = float(np.percentile(np.max(np.abs(b - mean) / se, axis=1), 95))
    half = np.where(np.isfinite(se), c * se, 0.0)
    return {"mean": mean, "low": mean - half, "high": mean + half, "critical": c}


def shortcut_features(lengths, positions, hidden):
    """What a control row can still show without any word: the sentence's length in
    WordPieces, the target's position, how many pieces are hidden, and which
    positions around the target are hidden or outside the sentence."""
    if not len(lengths) == len(positions) == len(hidden):
        raise ValueError("lengths, positions and hidden pieces must match")
    out = []
    for n, p, h in zip(lengths, positions, hidden):
        h = set(h)
        out.append([1.0, n / 20, p / 20, p / n, len(h) / n]
                   + [float(p + o in h) for o in BINS] + [float(not 0 <= p + o < n) for o in BINS])
    return np.array(out)


def simple_baseline(X, words, senses, Xt, wt, st, *, ridge=0.01, steps=1000, lr=0.5):
    """Sense given the word from the shortcut features alone:
    one ridge logistic regression per word on standardised features. It must be
    able to find a real shortcut, or a control row would look like a leak.
    -> tie-adjusted credit (n_test,)."""
    mu, sd = X[:, 1:].mean(0), X[:, 1:].std(0)
    sd = np.where(sd > 1e-12, sd, 1.0)
    X, Xt = (np.column_stack([np.ones(len(A)), (A[:, 1:] - mu) / sd]) for A in (X, Xt))
    out = np.full(len(wt), np.nan)
    for w in sorted(set(wt)):
        tr = [i for i, x in enumerate(words) if x == w]
        te = [i for i, x in enumerate(wt) if x == w]
        names = sorted({senses[i] for i in tr})
        if None in names or not names:
            continue
        Y = np.array([[senses[i] == s for s in names] for i in tr], float)
        A, B = X[tr], np.zeros((X.shape[1], len(names)))
        for _ in range(steps):
            z = A @ B
            p = np.exp(z - z.max(1, keepdims=True))
            p /= p.sum(1, keepdims=True)
            B -= lr * (A.T @ (p - Y) / len(tr) + ridge * B * (np.arange(len(B)) > 0)[:, None])
        z = np.round(Xt[te] @ B, TIE_DECIMALS)
        top = z == z.max(1, keepdims=True)
        for j, i in enumerate(te):
            out[i] = (st[i] in names and top[j, names.index(st[i])]) / top[j].sum()
    return out
