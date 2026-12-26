# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Scores and decision rule of the visible-word sense test (NumPy only).

docs/proposals/SUBSTITUTION_FRAMES_SENSE_TEST.md §3. Every number here comes from
states that sense_run.py exported. A state array is (row, layer, dimension).

    s(x)  = x.R_literal - x.R_praise      x and both R at length 1
    shift = s(literal) - s(praise)        per family, predicted > 0

Shifts are differences of cosines, reported signed.
"""

from __future__ import annotations

import numpy as np

ARMS = ("visible", "masked")
MIN_NORM = 1e-6


def unit(x):
    """Length 1 along the last axis. Refuses a non-finite or zero vector."""
    x = np.asarray(x, dtype=np.float64)
    if not np.all(np.isfinite(x)):
        raise ValueError("a state is not finite")
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    if np.any(n < MIN_NORM):
        raise ValueError("a state is zero, or reference states cancel")
    return x / n


def reference(states):
    """(frames, layers, dim) -> (layers, dim): each state to length 1, averaged, to
    length 1 again, so that no frame counts more for having a longer state."""
    if len(states) == 0:
        raise ValueError("no reference state")
    return unit(unit(states).mean(0))


def shifts(H, index, families, arm, direction):
    """-> (families, layers). families: {name: [(literal id, praise id), ...]}; a
    family of several pairs is their mean. direction: R_literal - R_praise, the same
    one for both arms. The states are subtracted first, so equal states give exactly 0."""
    out = []
    for prs in families.values():
        lit = unit(H[[index[a, arm] for a, _ in prs]])
        praise = unit(H[[index[b, arm] for _, b in prs]])
        out.append(((lit - praise) * direction).sum(-1).mean(0))
    return np.array(out)


def weights(n, draws, seed):
    """(draws, n) resampling weights over families. Made once per word and set, and
    used for every model, arm, layer and contrast, so all differences are paired."""
    pick = np.random.default_rng(seed).integers(n, size=(draws, n))
    return np.stack([(pick == i).sum(1) for i in range(n)], axis=1) / n


def interval(d, W):
    """Mean and percentile 95% interval per layer of the per-family numbers d."""
    if d.shape[0] != W.shape[1] or not np.all(np.isfinite(d)):
        raise ValueError("a family score is missing or not finite")
    lo, hi = np.quantile(W @ d, [0.025, 0.975], axis=0)
    return {"mean": d.mean(0).tolist(), "low": lo.tolist(), "high": hi.tolist()}


def contrasts(S, W):
    """S: {model: {arm: (families, layers)}}, one model named "trained" and the rest
    fixed random-weight controls, averaged within a family before resampling."""
    t = S["trained"]
    rand = [S[m] for m in sorted(S) if m != "trained"]
    if not rand:
        raise ValueError("no random-weight copies")
    r = {a: np.mean([x[a] for x in rand], axis=0) for a in ARMS}
    rows = {
        "visible": t["visible"],
        "masked": t["masked"],
        "added_by_word": t["visible"] - t["masked"],
        "visible_minus_random": t["visible"] - r["visible"],
        "masked_minus_random": t["masked"] - r["masked"],
        "added_minus_random": (t["visible"] - t["masked"]) - (r["visible"] - r["masked"]),
    }
    return {k: interval(v, W) for k, v in rows.items()}


def decide(c, n, layer, min_groups):
    """The frozen rule for one word, at one layer. Nothing else decides anything."""
    if n < min_groups:
        return {"status": "untestable", "added_by_word": "not read"}
    ok = c["visible"]["low"][layer] > 0 and c["visible_minus_random"]["low"][layer] > 0
    added = c["added_by_word"]
    side = "above 0" if added["low"][layer] > 0 else "below 0" if added["high"][layer] < 0 else None
    if side is None:
        word = "not separated from 0"
    elif not ok:
        word = f"{side}, descriptive because the primary failed"
    else:
        word = "confirmed" if side == "above 0" else "pulls against context"
    return {"status": "supported" if ok else "not supported", "added_by_word": word}


def score(study, models, index, *, layer, draws, seed, min_groups, decision):
    """study: see sense_run.py. models: {name: {"token": H, "pooled": H}}.
    decision: apply the frozen rule to the main set. Off for anything exploratory."""
    out = {}
    for word, w in study["words"].items():
        refs = w["references"]     # {role: {side: (reference word, [ids])}}

        def direction(H, role):
            R = {s: reference(H[[index[i, "visible"] for i in ids]]) for s, (_, ids) in refs[role].items()}
            return R["literal"] - R["praise"]

        def run(fams, readout, role):
            S = {}
            for m, arrays in models.items():
                d = direction(arrays[readout], role)
                S[m] = {a: shifts(arrays[readout], index, fams, a, d) for a in ARMS}
            return S

        res = {"sets": {}}
        for name, fams in w["sets"].items():
            if not fams:
                raise ValueError(f"{word}/{name}: no families")
            W = weights(len(fams), draws, seed)
            S = run(fams, "token", "main")
            one = {"families": len(fams), "layers": contrasts(S, W),
                   "by_model": {m: {"visible": interval(x["visible"], W), "masked": interval(x["masked"], W),
                                    "added_by_word": interval(x["visible"] - x["masked"], W)}
                                for m, x in sorted(S.items())},
                   "by_family": {f: {a: float(S["trained"][a][i, layer]) for a in ARMS}
                                 for i, f in enumerate(fams)},
                   "check_references": contrasts(run(fams, "token", "check"), W),
                   "pooled_sentence": contrasts(run(fams, "pooled", "main"), W),
                   "cosine_to_reference": cosines(models["trained"]["token"], index, fams, refs, layer)}
            res["sets"][name] = one
        if decision:
            main = res["sets"]["main"]
            res["decision"] = decide(main["layers"], main["families"], layer, min_groups)
        out[word] = res
    return out


def cosines(H, index, families, refs, layer):
    """Mean cosine of the target to each reference word on its own, per side and arm."""
    out = {}
    for role in refs.values():
        for name, ids in role.values():
            R = reference(H[[index[i, "visible"] for i in ids]])[layer]
            out[name] = {a: {side: float(np.mean([np.mean([unit(H[index[p[k], a], layer]) @ R for p in prs])
                                                  for prs in families.values()]))
                             for k, side in enumerate(("literal", "praise"))} for a in ARMS}
    return out
