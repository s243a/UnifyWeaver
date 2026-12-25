# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Post-hoc angular diagnostics for locked run v1 (not preregistered).

John's idea, refined by dot (Dec 24): at a classification ceiling, angles to a
sense centroid keep information that accuracy throws away. These readouts are
computed after the fact on the finished run. They never change the v1 result
or its decision, and nothing (theta, thresholds, checkpoints) is tuned on them.

Every head is refitted with the locked settings and must reproduce the v1
receipt exactly (selected epoch, threshold, every emitted triplet outcome)
before anything is read from it; otherwise the readout refuses.

Sense rows (test, and the report-only rare validation rows):
  q = unit(W h + b), the continuous query before any sense is picked (the
  picked vector sits on its centroid, so its distance is zero by construction).
  For each multi-sense row: angle(q, c_gold), the signed margin
  angle(q, c_rival) - angle(q, c_gold) against the nearest rival, the centroid
  separation angle(c_gold, c_rival), and margin / separation where that is
  nonzero. Centroids, reported apart:
    apriori          the declared sense value t_{w,s} (halfway, learned, ...)
    empirical_query  unit mean of q over that stage's training rows of the sense
  and, once per condition and head-independent,
    empirical_state  unit masked state vs unit mean training masked state.
  An empirical centroid with no training rows (the rare target at k = 0) is
  unavailable, never estimated from evaluation data.

Ranking triplets: margin = angle(v_q, v_d) - angle(v_q, v_p) in degrees, with v
the continuous query, the unthresholded top-sense value, the oracle gold value,
or the two unfitted baselines. Learned - halfway mean margin is bootstrapped by
scene group with the same draws for both arms, over triplets available to both.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import geometry as G  # noqa: E402
import locked_run as L  # noqa: E402
import ranking_v1 as R  # noqa: E402

COLLIDE_TOL = 1e-6
TRI_TOL_DEG = 1e-6


def deg(a, b):
    return math.degrees(G.angle(a, b))


def unit(x):
    return G.unit(np.asarray(x, float))


def query(h, state):
    q, _ = h._query(h.params, np.asarray(state, float)[None, :])
    return q[0]


def sense_margin(v, word, gold, cents, inv):
    """-> dict for one row, or None when the gold centroid is unavailable."""
    sids = [s.sid for s in (inv.senses[i] for i in inv.of(word))]
    g = f"{word}/{gold}"
    if cents.get(g) is None:
        return None
    rivals = [(deg(v, cents[s]), s) for s in sids if s != g and cents.get(s) is not None]
    if not rivals:
        return None
    a_r, r = min(rivals)
    a_g = deg(v, cents[g])
    sep = deg(cents[g], cents[r])
    m = a_r - a_g
    for x in (v, cents[g], cents[r]):
        if len(x) != len(v):
            raise ValueError("query and centroids are not in the same space")
    # spherical triangle inequality: |margin| <= separation <= 180 degrees
    if abs(m) > sep + TRI_TOL_DEG or sep > 180.0 + TRI_TOL_DEG:
        raise ValueError(f"angle margin {m} exceeds centroid separation {sep} for {g}")
    return {"angle_gold_deg": a_g, "angle_rival_deg": a_r, "rival": r, "margin_deg": m,
            "separation_deg": sep,
            "normalized_margin": m / sep if math.radians(sep) > COLLIDE_TOL else None}


def summarize_rows(rows, target):
    out = {}
    for name, sel in (("all", lambda r: True), ("rare_target", lambda r: r["sid"] == target),
                      ("other", lambda r: r["sid"] != target)):
        rr = [r for r in rows if sel(r) and r["m"] is not None]
        ms = [r["m"]["margin_deg"] for r in rr]
        nm = [r["m"]["normalized_margin"] for r in rr if r["m"]["normalized_margin"] is not None]
        out[name] = {"n": len(rr), "mean_margin_deg": float(np.mean(ms)) if ms else None,
                     "median_margin_deg": float(np.median(ms)) if ms else None,
                     "positive_share": float(np.mean([m > 0 for m in ms])) if ms else None,
                     "mean_angle_gold_deg": float(np.mean([r["m"]["angle_gold_deg"] for r in rr])) if rr else None,
                     "mean_normalized_margin": float(np.mean(nm)) if nm else None}
    return out


def sense_readout(h, rows, train, states, target, kind):
    inv = h.inv
    V = h.values()
    if kind == "apriori":
        cents = {s.sid: V[i] for i, s in enumerate(inv.senses)}
    elif kind == "empirical_query":
        cents = {}
        for s in inv.senses:
            qs = [query(h, states[(r["text"], r["word"])]) for r in train
                  if f"{r['word']}/{r['sense']}" == s.sid]
            cents[s.sid] = unit(np.mean(qs, 0)) if qs else None
    else:
        raise ValueError(kind)
    out = []
    for r in rows:
        if len(inv.of(r["word"])) < 2:
            continue
        sid = f"{r['word']}/{r['sense']}"
        out.append({"text": r["text"], "sid": sid,
                    "m": sense_margin(query(h, states[(r["text"], r["word"])]), r["word"], r["sense"],
                                      cents, inv)})
    return {"rows": out, "summary": summarize_rows(out, target),
            "unavailable_centroids": sorted(k for k, v in cents.items() if v is None)}


def state_readout(rows, train, states, inv, target):
    cents = {}
    for s in inv.senses:
        hs = [unit(states[(r["text"], r["word"])]) for r in train if f"{r['word']}/{r['sense']}" == s.sid]
        cents[s.sid] = unit(np.mean(hs, 0)) if hs else None
    out = []
    for r in rows:
        if len(inv.of(r["word"])) < 2:
            continue
        out.append({"text": r["text"], "sid": f"{r['word']}/{r['sense']}",
                    "m": sense_margin(states[(r["text"], r["word"])], r["word"], r["sense"], cents, inv)})
    return {"rows": out, "summary": summarize_rows(out, target),
            "unavailable_centroids": sorted(k for k, v in cents.items() if v is None)}


def triplet_margin(vs):
    if any(v is None for v in vs):
        return None
    q, p, d = vs
    return deg(q, d) - deg(q, p)


def triplet_vectors(h, t, states, lex, mode):
    sents = (t.query, t.positive, t.distractor)
    if mode == "query":
        return [query(h, states[(s.text, s.word)]) for s in sents]
    if mode in ("emitted_unthresholded", "oracle", "lexical_cosine", "masked_state_cosine"):
        return L.triplet_vectors(h, t, states, lex, mode)[0]
    raise ValueError(mode)


def paired_mean_bootstrap(a, b, tids, groups, *, draws, seed):
    """Mean of a - b over triplets available to both; scene groups resampled
    with replacement, one draw shared by both arms, all of a group carried."""
    ok = [t for t in tids if a.get(t) is not None and b.get(t) is not None]
    if not ok:
        return {"n": 0, "available": False}
    gids = sorted({groups[t] for t in ok})
    size = np.array([sum(groups[t] == g for t in ok) for g in gids], float)
    tot = np.array([sum(a[t] - b[t] for t in ok if groups[t] == g) for g in gids], float)
    rng = np.random.default_rng(seed)
    d = []
    for i in range(0, draws, 1000):
        pick = rng.integers(len(gids), size=(min(1000, draws - i), len(gids)))
        d.append(tot[pick].sum(1) / size[pick].sum(1))
    d = np.concatenate(d)
    return {"n": len(ok), "groups": len(gids), "mean_diff_deg": float(tot.sum() / size.sum()),
            "ci95": [float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))],
            "draws": draws, "seed": seed}


def _canon(x):
    return json.loads(json.dumps(x, sort_keys=True))


def check_reproduced(h, v1_arm, triplets, states, lex):
    """The refit must reproduce the v1 receipt exactly."""
    got = {"best_epoch": h.best_epoch, "threshold": h.threshold, "threshold_status": h.threshold_status}
    want = {k: v1_arm[k] for k in got}
    o, _ = L.score_triplets(h, triplets, states, lex, mode="emitted")
    if _canon(got) != _canon(want) or o != v1_arm["ranking"]["emitted"]["triplets"]:
        raise L.LockRefused(f"refit of {h.arm} does not reproduce the v1 receipt: {got} vs {want}")
    return True


def run(states, lex, v1, *, fz=None, rk=None):
    fz, rk = (fz, rk) if fz is not None else L.load_locked()
    if _canon(v1["settings"]) != _canon(L.LOCKED) or v1["locked_sha256"] != {
            "freeze": fz["locked_sha256"], "ranking": rk["locked_sha256"]}:
        raise L.LockRefused("v1 report is not the locked run on these payloads")
    cfg = dict(L.LOCKED)
    inv = L.inventory()
    T = {t.tid: t for t in R.build()}
    kept = [T[t] for t in rk["kept"]]
    groups = rk["groups"]
    bs = cfg["bootstrap"]
    report = {"post_hoc": True, "not_preregistered": True,
              "note": "diagnostics after locked run v1; the v1 result and decision are unchanged",
              "v1_primary": v1["primary"], "locked_sha256": v1["locked_sha256"], "conditions": {}}
    modes = ("query", "emitted_unthresholded", "oracle")
    for cond_name, v1c in v1["conditions"].items():
        target, k = cond_name.split("@k=")
        k = int(k)
        st = L.stages(fz, target, k)
        rare_val = [r for r in fz["rows"] if r["part"] == "val" and r["text"] not in
                    set(fz["stages"]["selection_validation"]["texts"])]
        sets = {"rank": [t for t in kept if t.target == target and t.kind == "rank"],
                "control": [t for t in kept if t.target == target and t.kind == "control"]}
        allt = sets["rank"] + sets["control"]
        cond = {"empirical_state": {"test": state_readout(st["test"], st["train"], states, inv, target),
                                    "rare_validation": state_readout(rare_val, st["train"], states, inv,
                                                                     target)},
                "arms": {}, "baselines": {}}
        margins = {}
        for arm in v1["arms"]:
            h = L.fit_arm(arm, st, states, lex, inv, cfg)
            check_reproduced(h, v1c["arms"][arm], allt, states, lex)
            rec = {"reproduced": True, "sense": {}, "ranking": {}}
            for kind in ("apriori", "empirical_query"):
                rec["sense"][kind] = {"test": sense_readout(h, st["test"], st["train"], states, target, kind),
                                      "rare_validation": sense_readout(h, rare_val, st["train"], states,
                                                                       target, kind)}
            for mode in modes:
                m = {t.tid: triplet_margin(triplet_vectors(h, t, states, lex, mode)) for t in allt}
                margins[(arm, mode)] = m
                rec["ranking"][mode] = {
                    name: {"n_available": sum(m[t.tid] is not None for t in ts),
                           "mean_margin_deg": float(np.mean([m[t.tid] for t in ts if m[t.tid] is not None]))
                           if any(m[t.tid] is not None for t in ts) else None}
                    for name, ts in sets.items()}
                rec["ranking"][mode]["triplets"] = m
            cond["arms"][arm] = rec
        for b in L.BASELINES:
            m = {t.tid: triplet_margin(L.triplet_vectors(None, t, states, lex, b)[0]) for t in allt}
            margins[(b, "baseline")] = m
            cond["baselines"][b] = {name: {"mean_margin_deg": float(np.mean([m[t.tid] for t in ts]))}
                                    for name, ts in sets.items()}
            cond["baselines"][b]["triplets"] = m
        comp = {}
        if "learned" in v1["arms"] and "halfway" in v1["arms"]:
            for mode in modes:
                comp[mode] = {name: paired_mean_bootstrap(margins[("learned", mode)], margins[("halfway", mode)],
                                                          [t.tid for t in ts], groups, **bs)
                              for name, ts in sets.items() if ts}
        cond["learned_minus_halfway_margin"] = comp
        report["conditions"][cond_name] = cond
    return report


def main(argv=None):
    import export_features as X
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--features", required=True)
    ap.add_argument("--v1", default=str(HERE / "results" / "locked_run_v1.json"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    fz, rk = L.load_locked()
    v1 = json.loads(Path(a.v1).read_text())
    items = L.feature_items(fz, rk)
    H, lex, meta = X.load(a.features, texts=[t for t, _ in items], words=[w for _, w in items],
                          inv=L.inventory(), revision=L.PINNED["revision"])
    L.check_pinned(meta, fz, rk)
    L.check_feature_isolation(fz, rk, items, meta["masked_seq_sha256"])
    L.check_geometry(lex)
    for k in ("H_sha256", "E_sha256"):
        if meta.get(k) != v1.get("features", {}).get(k):
            raise L.LockRefused(f"features {k} differ from the v1 run")
    states = {it: H[i] for i, it in enumerate(items)}
    rep = run(states, lex, v1, fz=fz, rk=rk)
    rep["features"] = v1["features"]
    Path(a.out).write_text(json.dumps(rep, indent=1, sort_keys=True, allow_nan=False) + "\n")
    p = rep["conditions"][v1["primary"]["condition"]]
    print(json.dumps({"v1_primary_supported": v1["primary"]["supported"],
                      "post_hoc_learned_minus_halfway": p["learned_minus_halfway_margin"]}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
