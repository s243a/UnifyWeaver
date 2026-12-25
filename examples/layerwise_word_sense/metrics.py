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

FLOOR_DEG = 5.0          # below this separation a normalised margin is undefined
TIE_DECIMALS = 12
PARTIAL = ("C3", "C4", "C5")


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


def family_means(values, row_ids, families):
    """values (L, n) over masked variants. Mean over a sentence's masks, then over
    a family's sentences. -> {family: (L,)}"""
    by_row, fam = {}, {}
    for j, (r, f) in enumerate(zip(row_ids, families)):
        by_row.setdefault(r, []).append(j)
        if fam.setdefault(r, f) != f:
            raise ValueError(f"{r} is in two families")
    acc = {}
    for r, js in by_row.items():
        acc.setdefault(fam[r], []).append(values[:, js].mean(1))
    return {f: np.mean(v, axis=0) for f, v in acc.items()}


def partial_family_means(per_condition):
    """{condition: {family: (L,)}} for C3, C4, C5 -> ({family: (L,)}, families left
    out because a condition has no row with a visible clue). Equal weight each."""
    if set(per_condition) != set(PARTIAL):
        raise ValueError(f"need exactly {PARTIAL}")
    every = set().union(*per_condition.values())
    full = set.intersection(*(set(v) for v in per_condition.values()))
    return ({f: np.mean([per_condition[c][f] for c in PARTIAL], axis=0) for f in sorted(full)},
            sorted(every - full))


def paired_bootstrap(diff, *, draws=10000, seed=0):
    """diff (families,) or (families, L) -> mean, 95% interval, the bootstrap draws."""
    diff = np.asarray(diff, dtype=float)
    if len(diff) < 2 or not np.all(np.isfinite(diff)):
        raise ValueError("a paired difference needs at least two families, all finite")
    pick = np.random.default_rng(seed).integers(len(diff), size=(draws, len(diff)))
    b = np.stack([diff[p].mean(0) for p in pick])
    lo, hi = np.percentile(b, [2.5, 97.5], axis=0)
    return diff.mean(0), lo, hi, b


def h1_decision(mixed_c1, intact_c1, mixed_part, intact_part, *, delta, layers, expected,
                draws=10000, seed=0):
    """The primary rule. Each argument is {family: (L,)} of joint credit. layers:
    the layer positions to average (1 to 12 of a 13-layer export). expected: the
    locked families; any missing one makes the decision unavailable."""
    if not 0 < delta < 1:
        raise ValueError("delta must be fixed, between 0 and 1")
    out = {"delta": delta, "families": len(expected)}
    ok = True
    for name, a, b, floor in (("intact", mixed_c1, intact_c1, -delta), ("partial", mixed_part, intact_part, 0.0)):
        missing = sorted(f for f in expected if f not in a or f not in b)
        if missing:
            out[name] = {"available": False, "missing": missing}
            ok = None
            continue
        d = np.array([np.mean(a[f][layers]) - np.mean(b[f][layers]) for f in sorted(expected)])
        mean, lo, hi, _ = paired_bootstrap(d, draws=draws, seed=seed)
        out[name] = {"available": True, "diff": float(mean), "ci95": [float(lo), float(hi)],
                     "must_exceed": floor, "holds": bool(lo > floor)}
        if ok is not None:
            ok = ok and out[name]["holds"]
    out["supported"] = ok
    return out


def simultaneous_band(diff, *, draws=10000, seed=0):
    """Per-layer paired differences with one 95% band over all layers (max |t|)."""
    mean, _, _, b = paired_bootstrap(diff, draws=draws, seed=seed)
    se = b.std(0, ddof=1)
    se = np.where(se > 0, se, np.inf)
    c = float(np.percentile(np.max(np.abs(b - mean) / se, axis=1), 95))
    half = np.where(np.isfinite(se), c * se, 0.0)
    return {"mean": mean, "low": mean - half, "high": mean + half, "critical": c}


def simple_features(lengths, positions, hidden):
    """What a control row can still show: sentence length, target position, mask pattern."""
    n = np.asarray(lengths, float)
    p = np.asarray(positions, float)
    h = np.asarray(hidden, float)
    return np.stack([np.ones(len(n)), n / 20, p / 20, p / n, h / n], axis=1)


def simple_baseline(X, words, senses, Xt, wt, st, *, ridge=0.01, steps=1000, lr=0.5):
    """Sense given the word from priors, position, length and mask pattern alone:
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
