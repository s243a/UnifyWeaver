# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Version 2 runner: the frozen crossed-context sets (proposal §6).

Heads are fitted exactly as in locked run v1 (corpus_v2 training rows, the 105
selection rows, locked settings) and must reproduce the v1 receipt before
anything is read. Only the evaluation is new: the frozen crossed_v4 families.

Decisions locked with dot (§6):
  * sick/great: register-controlled primary untestable (15 matched families
    < 16). learned - halfway at k = 2 is reported descriptively on the 23
    reading-pass families, and on the 15 matched families apart. No decision.
  * cool/chilly k = 2 on its 17 matched families: the predeclared secondary,
    same metric and interval, reported with its own supported flag.
  * Everything else (k = 0 and 6, mirrors, quads) is descriptive.

Sense metric, per crossed sentence: the continuous query q = unit(Wh+b), its
normalised margin (angle(q, c_rival) - angle(q, c_gold)) / angle(c_gold,
c_rival) against centroids in the query's own space: the a priori values for
tied arms, the actual keys for untied arms (a priori values as exploratory
alignment), and the unit mean training query (empirical) for every arm. Rows
of the target's rare sense are the contrast rows; learned - halfway is the
mean over a family's rare rows, paired by family, bootstrapped over families.
A centroid separation below 5 degrees in either compared arm makes the
comparison unavailable, never divided through.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import crossed_freeze as CF  # noqa: E402
import crossed_v4 as X  # noqa: E402
import geometry as G  # noqa: E402
import locked_run as L  # noqa: E402
import posthoc_angles as P  # noqa: E402

SEP_FLOOR_DEG = 5.0
CONDITIONS = {"sick/great": "sick", "cool/chilly": "cool"}
SECONDARY = ("cool/chilly", 2, "matched")


def load_crossed(path=HERE / "results" / "crossed_freeze_v4.json"):
    stored = json.loads(Path(path).read_text())
    if CF.freeze() != stored:
        raise L.LockRefused("crossed freeze differs from a fresh recomputation from source")
    return stored


def feature_items():
    return [(s.text, s.word) for s in X.sentences()]


def check_crossed_isolation(v1_seq_keys, crossed_seq_keys):
    """No tokenized crossed context equals any context of the v1 export."""
    if set(v1_seq_keys) & set(crossed_seq_keys):
        raise ValueError("a crossed masked context repeats a corpus_v2 or ranking context")
    if len(set(crossed_seq_keys)) != len(crossed_seq_keys):
        raise ValueError("two crossed sentences share a tokenized masked context")
    return True


def family_sets(cf):
    out = {}
    for cond, w in CONDITIONS.items():
        fs = {f: st for f, st in cf["status"].items() if f.startswith(w + "/")}
        out[cond] = {"reading_pass": sorted(f for f, st in fs.items() if st != "reading_fail"),
                     "matched": sorted(f for f, st in fs.items() if st == "matched")}
    return out


def centroids(h, kind, train, states):
    inv = h.inv
    if kind == "apriori":
        V = h.values()
        return {s.sid: V[i] for i, s in enumerate(inv.senses)}
    if kind == "keys":
        K = h.keys()
        return {s.sid: K[i] for i, s in enumerate(inv.senses)}
    if kind == "empirical_query":
        out = {}
        for s in inv.senses:
            qs = [P.query(h, states[(r["text"], r["word"])]) for r in train
                  if f"{r['word']}/{r['sense']}" == s.sid]
            out[s.sid] = G.unit(np.mean(qs, 0)) if qs else None
        return out
    raise ValueError(kind)


def row_readout(h, sents, cents, cstates):
    """Per crossed sentence: margin dict (or None), top-1 and selection."""
    out = {}
    for s in sents:
        st = cstates[(s.text, s.word)]
        m = P.sense_margin(P.query(h, st), s.word, s.sense, cents, h.inv)
        p = h.predict(st, s.word)
        out[s.text] = {"m": m, "top1": top1_credit(h, st, s.word, s.sense), "selected": p["sense"],
                       "reason": p["reason"]}
    return out


def top1_credit(h, state, word, sense):
    """v1's tie-adjusted top-1: a top shared by k senses (equal probability or
    colliding keys) gives 1/k credit when gold is among them."""
    _, corr, _, _ = h.scores(np.asarray(state, float)[None, :], [word], [sense])
    return float(corr[0])


def reversal(rows, sents, families=None):
    """Fraction of crossed pairs where both members sit closer to their own
    sense (margin > 0 on both), over the given families."""
    by = {}
    for s in sents:
        if families is not None and s.family not in families:
            continue
        by.setdefault((s.family, s.topic), []).append(s)
    ok = n = 0
    for ss in by.values():
        ms = [rows[s.text]["m"] for s in ss]
        if any(m is None for m in ms):
            continue
        n += 1
        ok += all(m["margin_deg"] > 0 for m in ms)
    return {"eligible_pairs": len(by), "unavailable_pairs": len(by) - n, "pairs": n, "reversed": ok,
            "share": ok / n if n else None}


def family_scores(rows, sents, families, rare_sense):
    """Family -> mean normalised margin over its rare-sense rows."""
    out = {}
    for f in families:
        ms = [rows[s.text]["m"] for s in sents if s.family == f and s.sense == rare_sense]
        if not ms or any(m is None or m["normalized_margin"] is None for m in ms):
            out[f] = None
        else:
            out[f] = float(np.mean([m["normalized_margin"] for m in ms]))
    return out


def min_separation(rows, sents, families):
    seps = [rows[s.text]["m"]["separation_deg"] for s in sents if s.family in families
            and rows[s.text]["m"] is not None]
    return min(seps) if seps else None


def paired_family_bootstrap(a, b, families, *, draws, seed, require_all=True):
    """Mean of a - b over families, family bootstrap. With require_all (the
    locked contrasts) every eligible family must have both scores, or the
    contrast is unavailable; otherwise an available-case summary, labelled."""
    ok = [f for f in families if a.get(f) is not None and b.get(f) is not None]
    missing = len(families) - len(ok)
    if not ok or (require_all and missing):
        return {"available": False, "n_families": len(ok), "eligible": len(families), "missing": missing}
    d = np.array([a[f] - b[f] for f in ok])
    rng = np.random.default_rng(seed)
    bs = []
    for i in range(0, draws, 1000):
        pick = rng.integers(len(ok), size=(min(1000, draws - i), len(ok)))
        bs.append(d[pick].mean(1))
    bs = np.concatenate(bs)
    return {"available": True, "available_case": not require_all, "n_families": len(ok),
            "eligible": len(families), "missing": missing, "mean_diff": float(d.mean()),
            "ci95": [float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))],
            "draws": draws, "seed": seed}


def summarize(rows, sents):
    ms = [rows[s.text]["m"] for s in sents if rows[s.text]["m"] is not None]
    return {"n": len(sents), "n_margin": len(ms),
            "mean_margin_deg": float(np.mean([m["margin_deg"] for m in ms])) if ms else None,
            "mean_normalized_margin": _mean([m["normalized_margin"] for m in ms]),
            "n_normalized": sum(m["normalized_margin"] is not None for m in ms),
            "mean_separation_deg": float(np.mean([m["separation_deg"] for m in ms])) if ms else None,
            "top1": float(np.mean([rows[s.text]["top1"] for s in sents])),
            "coverage": float(np.mean([rows[s.text]["selected"] is not None for s in sents]))}


def quad_readout(h, quads, cstates, lex):
    vec = {}

    def v(s, mode):
        st = cstates[(s.text, s.word)]
        if mode == "query":
            return P.query(h, st)
        if mode == "oracle":
            return h.values()[h.inv.index[f"{s.word}/{s.sense}"]]
        if mode == "unthresholded":
            p = h.predict(st, s.word)
            if p["reason"] in ("tie", "collision", "one_sense_inventory"):
                return None
            return h.values()[h.inv.index[max(p["distribution"], key=p["distribution"].get)]]
        raise ValueError(mode)
    for mode in ("query", "unthresholded", "oracle"):
        vec[mode] = {q.qid: P.triplet_margin([v(q.query, mode), v(q.positive, mode), v(q.distractor, mode)])
                     for q in quads}
    return vec


def quad_summary(m, quads, families):
    out = {}
    for kind in ("main", "mirror"):
        qs = [q for q in quads if q.kind == kind and q.family in families]
        vals = [m[q.qid] for q in qs]
        ok = [x for x in vals if x is not None]
        out[kind] = {"n": len(qs), "missing": len(qs) - len(ok),
                     "wins": sum(x > L.TIE for x in ok), "ties": sum(abs(x) <= L.TIE for x in ok),
                     "losses": sum(x < -L.TIE for x in ok),
                     "strict_win_rate": sum(x > L.TIE for x in ok) / len(qs) if qs else None,
                     "coverage": len(ok) / len(qs) if qs else None, "mean_margin_deg": _mean(ok)}
    return out


def state_sense(sents, train, states, cstates, inv, fsets_t, rare):
    """Head-free baseline: raw masked state vs unit mean training masked state."""
    cents = {}
    for s in inv.senses:
        hs = [G.unit(states[(r["text"], r["word"])]) for r in train if f"{r['word']}/{r['sense']}" == s.sid]
        cents[s.sid] = G.unit(np.mean(hs, 0)) if hs else None
    rows = {}
    for s in sents:
        m = P.sense_margin(cstates[(s.text, s.word)], s.word, s.sense, cents, inv)
        rows[s.text] = {"m": m}
    out = {"rows": rows}
    for setname, fams in fsets_t.items():
        sel = [s for s in sents if s.family in fams]
        out[setname] = {"rare": _msum(rows, [s for s in sel if s.sense == rare]),
                        "common": _msum(rows, [s for s in sel if s.sense != rare]),
                        "reversal": reversal(rows, sents, set(fams))}
    return out


def _msum(rows, sents):
    ms = [rows[s.text]["m"] for s in sents if rows[s.text]["m"] is not None]
    return {"n": len(sents), "n_margin": len(ms), "mean_margin_deg": _mean([m["margin_deg"] for m in ms]),
            "mean_normalized_margin": _mean([m["normalized_margin"] for m in ms])}


def baseline_quads(quads, cstates, lex):
    st = {q.qid: P.triplet_margin([cstates[(s.text, s.word)] for s in (q.query, q.positive, q.distractor)])
          for q in quads}
    lx = {q.qid: P.triplet_margin([lex[s.word] for s in (q.query, q.positive, q.distractor)]) for q in quads}
    return {"masked_state": st, "lexical": lx}


EXPECTED_CONDITIONS = sorted(f"{t}@k={k}" for t in CONDITIONS for k in (0, 2, 6))


def run(states, cstates, lex, v1, *, fz=None, rk=None, cf=None, evidence=False, require_v1_evidence=True):
    """states: v1 feature rows (fitting); cstates: crossed rows (evaluation).
    require_v1_evidence (default) demands the v1 evidence receipt with the full
    locked arm and condition inventory; synthetic tests switch it off."""
    fz, rk = (fz, rk) if fz is not None else L.load_locked()
    cf = load_crossed() if cf is None else cf
    if P._canon(v1["settings"]) != P._canon(L.LOCKED) or v1["locked_sha256"] != {
            "freeze": fz["locked_sha256"], "ranking": rk["locked_sha256"]}:
        raise L.LockRefused("v1 report is not the locked run on these payloads")
    if require_v1_evidence and (not v1.get("primary", {}).get("evidence") or not v1.get("locked_settings")
                                or v1.get("arms") != list(L.ARMS)
                                or sorted(v1.get("conditions", {})) != EXPECTED_CONDITIONS):
        raise L.LockRefused("v1 report is not the evidence receipt with the full locked inventory")
    need = feature_items()
    missing = [x for x in need if x not in cstates]
    if missing:
        raise L.LockRefused(f"{len(missing)} crossed feature rows missing")
    L.check_vectors({k: cstates[k] for k in need}, {})
    cfg = dict(L.LOCKED)
    inv = L.inventory()
    T = {t.tid: t for t in L.R.build()}
    v1_trip = [T[t] for t in rk["kept"]]
    sents = X.sentences()
    quads = X.quads()
    fsets = family_sets(cf)
    bs = cfg["bootstrap"]
    report = {"format": "crossed_run_v1", "crossed_locked_sha256": cf["locked_sha256"],
              "v1_locked_sha256": v1["locked_sha256"], "sep_floor_deg": SEP_FLOOR_DEG,
              "family_sets": {c: {k: len(v) for k, v in d.items()} for c, d in fsets.items()},
              "conditions": {}}
    for cond_name, v1c in v1["conditions"].items():
        target, k = cond_name.split("@k=")
        k = int(k)
        w = CONDITIONS[target]
        rare = X.TARGETS[w][0]
        st = L.stages(fz, target, k)
        ws = [s for s in sents if s.word == w]
        wq = [q for q in quads if q.word == w]
        cond = {"arms": {}, "baselines": {}}
        fam_scores = {}
        for arm in v1["arms"]:
            h = L.fit_arm(arm, st, states, lex, inv, cfg)
            v1t = [t for t in v1_trip if t.target == target]
            P.check_reproduced(h, v1c["arms"][arm], v1t, states, lex)
            primary_kind = "keys" if arm.startswith("untied") else "apriori"
            rec = {"reproduced": True, "primary_centroid": primary_kind, "sense": {}, "quads": {}}
            for kind in sorted({primary_kind, "apriori", "empirical_query"}):
                cents = centroids(h, kind, st["train"], states)
                rows = row_readout(h, ws, cents, cstates)
                r = {"rows": {t: v for t, v in rows.items()}}
                for setname, fams in fsets[target].items():
                    sel = [s for s in ws if s.family in fams]
                    r[setname] = {"rare": summarize(rows, [s for s in sel if s.sense == rare]),
                                  "common": summarize(rows, [s for s in sel if s.sense != rare]),
                                  "reversal": reversal(rows, ws, set(fams)),
                                  "min_separation_deg": min_separation(rows, ws, fams)}
                    fam_scores[(arm, kind, setname)] = family_scores(rows, ws, fams, rare)
                rec["sense"][kind] = r
            qd = quad_readout(h, wq, cstates, lex)
            rec["quads"] = {mode: {**{setname: quad_summary(m, wq, set(fams))
                                      for setname, fams in fsets[target].items()}, "quads": m}
                            for mode, m in qd.items()}
            rec["quads"]["oracle"]["note"] = "identical word and sense: oracle margin is the sense separation"
            cond["arms"][arm] = rec
        bq = baseline_quads(wq, cstates, lex)
        cond["baselines"]["quads"] = {b: {setname: quad_summary(m, wq, set(fams))
                                          for setname, fams in fsets[target].items()} for b, m in bq.items()}
        cond["baselines"]["sense_masked_state"] = state_sense(ws, st["train"], states, cstates, inv,
                                                              fsets[target], rare)
        comp = {}
        for setname, fams in fsets[target].items():
            seps = [cond["arms"][a]["sense"]["apriori"][setname]["min_separation_deg"] for a in ("learned", "halfway")
                    if a in cond["arms"]]
            if any(s is None or s < SEP_FLOOR_DEG for s in seps):
                comp[setname] = {"available": False, "reason": "centroid separation below floor",
                                 "min_separation_deg": seps}
                continue
            comp[setname] = {kind: paired_family_bootstrap(fam_scores[("learned", kind, setname)],
                                                           fam_scores[("halfway", kind, setname)], fams, **bs)
                             for kind in ("apriori", "empirical_query")}
            comp[setname]["apriori_available_case"] = paired_family_bootstrap(
                fam_scores[("learned", "apriori", setname)], fam_scores[("halfway", "apriori", setname)],
                fams, require_all=False, **bs)
        cond["learned_minus_halfway"] = comp
        report["conditions"][cond_name] = cond
    t, kk, setname = SECONDARY
    sec = report["conditions"].get(f"{t}@k={kk}", {}).get("learned_minus_halfway", {}).get(setname, {})
    res = sec.get("apriori") if isinstance(sec, dict) else None
    report["secondary"] = {"condition": f"{t}@k={kk}", "set": setname, "metric": "normalized query margin, apriori",
                           "rule": "supported if the 95% family-bootstrap lower bound of learned - halfway is > 0",
                           "result": res,
                           "supported": None if not res or not res.get("available") else bool(res["ci95"][0] > 0),
                           "evidence": bool(evidence)}
    report["sick_primary"] = {"status": "untestable (register-controlled; 15 matched families < 16)",
                              "descriptive": report["conditions"].get("sick/great@k=2", {}).get(
                                  "learned_minus_halfway")}
    return report


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return float(np.mean(xs)) if xs else None


def main(argv=None):
    import export_features as XF
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--features", required=True, help="v1 locked export")
    ap.add_argument("--crossed-features", required=True, help="crossed_v4 export")
    ap.add_argument("--v1", default=str(HERE / "results" / "locked_run_v1.json"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    fz, rk = L.load_locked()
    cf = load_crossed()
    v1 = json.loads(Path(a.v1).read_text())
    inv = L.inventory()
    items = L.feature_items(fz, rk)
    H, lex, meta = XF.load(a.features, texts=[t for t, _ in items], words=[w for _, w in items],
                           inv=inv, revision=L.PINNED["revision"])
    L.check_pinned(meta, fz, rk)
    L.check_feature_isolation(fz, rk, items, meta["masked_seq_sha256"])
    L.check_geometry(lex)
    for key in ("H_sha256", "E_sha256"):
        if meta.get(key) != v1.get("features", {}).get(key):
            raise L.LockRefused(f"v1 features {key} differ from the v1 run")
    citems = feature_items()
    CH, clex, cmeta = XF.load(a.crossed_features, texts=[t for t, _ in citems], words=[w for _, w in citems],
                              inv=inv, revision=L.PINNED["revision"])
    want = {"model": L.PINNED["model"], "revision": L.PINNED["revision"], "resolved_commit": L.PINNED["revision"],
            "layer": L.PINNED["layer"], "vocab_sha256": meta["vocab_sha256"], "E_sha256": meta["E_sha256"],
            "crossed_locked_sha256": cf["locked_sha256"]}
    got = {k: cmeta.get(k) for k in want}
    if got != want:
        raise L.LockRefused(f"crossed features are not from the pinned model and frozen set: {got}")
    check_crossed_isolation(meta["masked_seq_sha256"], cmeta["masked_seq_sha256"])
    states = {it: H[i] for i, it in enumerate(items)}
    cstates = {it: CH[i] for i, it in enumerate(citems)}
    rep = run(states, cstates, lex, v1, fz=fz, rk=rk, cf=cf, evidence=True)
    rep["features"] = {"v1": v1["features"], "crossed": {k: cmeta.get(k) for k in (
        "model", "revision", "resolved_commit", "layer", "vocab_sha256", "H_sha256", "E_sha256", "items_sha256")}}
    Path(a.out).write_text(json.dumps(rep, indent=1, sort_keys=True, allow_nan=False) + "\n")
    print(json.dumps({"secondary": rep["secondary"], "sick_primary": rep["sick_primary"]}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
