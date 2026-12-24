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
        top = max(p["distribution"], key=p["distribution"].get)
        out[s.text] = {"m": m, "top1": top == f"{s.word}/{s.sense}", "selected": p["sense"],
                       "reason": p["reason"]}
    return out


def reversal(rows, sents):
    """Fraction of crossed pairs where both members sit closer to their own
    sense (margin > 0 on both)."""
    by = {}
    for s in sents:
        by.setdefault((s.family, s.topic), []).append(s)
    ok = n = 0
    for ss in by.values():
        ms = [rows[s.text]["m"] for s in ss]
        if any(m is None for m in ms):
            continue
        n += 1
        ok += all(m["margin_deg"] > 0 for m in ms)
    return {"pairs": n, "reversed": ok, "share": ok / n if n else None}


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


def paired_family_bootstrap(a, b, families, *, draws, seed):
    ok = [f for f in families if a.get(f) is not None and b.get(f) is not None]
    if not ok:
        return {"available": False, "n_families": 0}
    d = np.array([a[f] - b[f] for f in ok])
    rng = np.random.default_rng(seed)
    bs = []
    for i in range(0, draws, 1000):
        pick = rng.integers(len(ok), size=(min(1000, draws - i), len(ok)))
        bs.append(d[pick].mean(1))
    bs = np.concatenate(bs)
    return {"available": True, "n_families": len(ok), "mean_diff": float(d.mean()),
            "ci95": [float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))],
            "draws": draws, "seed": seed}


def summarize(rows, sents):
    ms = [rows[s.text]["m"] for s in sents if rows[s.text]["m"] is not None]
    return {"n": len(sents), "n_margin": len(ms),
            "mean_margin_deg": float(np.mean([m["margin_deg"] for m in ms])) if ms else None,
            "mean_normalized_margin": float(np.mean([m["normalized_margin"] for m in ms
                                                     if m["normalized_margin"] is not None])) if ms else None,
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


def baseline_quads(quads, cstates, lex):
    st = {q.qid: P.triplet_margin([cstates[(s.text, s.word)] for s in (q.query, q.positive, q.distractor)])
          for q in quads}
    lx = {q.qid: P.triplet_margin([lex[s.word] for s in (q.query, q.positive, q.distractor)]) for q in quads}
    return {"masked_state": st, "lexical": lx}


def run(states, cstates, lex, v1, *, fz=None, rk=None, cf=None, evidence=False):
    """states: v1 feature rows (fitting); cstates: crossed rows (evaluation)."""
    fz, rk = (fz, rk) if fz is not None else L.load_locked()
    cf = load_crossed() if cf is None else cf
    if P._canon(v1["settings"]) != P._canon(L.LOCKED) or v1["locked_sha256"] != {
            "freeze": fz["locked_sha256"], "ranking": rk["locked_sha256"]}:
        raise L.LockRefused("v1 report is not the locked run on these payloads")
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
                r = {"rows": {t: v for t, v in rows.items()}, "reversal": reversal(rows, ws)}
                for setname, fams in fsets[target].items():
                    sel = [s for s in ws if s.family in fams]
                    r[setname] = {"rare": summarize(rows, [s for s in sel if s.sense == rare]),
                                  "common": summarize(rows, [s for s in sel if s.sense != rare]),
                                  "min_separation_deg": min_separation(rows, ws, fams)}
                    fam_scores[(arm, kind, setname)] = family_scores(rows, ws, fams, rare)
                rec["sense"][kind] = r
            qd = quad_readout(h, wq, cstates, lex)
            rec["quads"] = {mode: {"main_mean_deg": _mean([m[q.qid] for q in wq if q.kind == "main"]),
                                   "mirror_mean_deg": _mean([m[q.qid] for q in wq if q.kind == "mirror"]),
                                   "quads": m} for mode, m in qd.items()}
            cond["arms"][arm] = rec
        bq = baseline_quads(wq, cstates, lex)
        cond["baselines"]["quads"] = {b: {"main_mean_deg": _mean([m[q.qid] for q in wq if q.kind == "main"]),
                                          "mirror_mean_deg": _mean([m[q.qid] for q in wq if q.kind == "mirror"])}
                                      for b, m in bq.items()}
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
