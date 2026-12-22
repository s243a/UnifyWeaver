#!/usr/bin/env python3
"""Held-out calibration of the title-cloud filing gate (counts only).

Question: the gating rule says "the recorded folder is likely in the top k" when
the Beta(1,1) posterior puts more than 95% of its mass above 75% (PyroLogi
``soft_verdict/2``). On the whole Dec 19 export that held for the top-50 claim in
the upper top-1-score deciles, but the decile edges, the folder clouds and the
verdicts all came from the same placements. This script fits everything on one
side of a split and checks the claim on the other.

Split: by bookmark. Placements are grouped by normalised URL, so every copy of a
link lands on the same side (a placement without a URL is its own group). A group
goes to the held-out side when sha256(seed:key) falls below --test-frac. The
export carries no filing dates, so the split is random, not temporal.

Fit side (training placements only):
  * folder clouds: the mean ``passage:`` embedding of the titles filed in each
    folder, from training placements only;
  * a mixing weight w, picked on a grid to maximise the top-k hit rate
    (default k = 50) for training queries, each ranked with every placement of
    its own URL left out of every cloud;
  * top-1-score band edges (quantiles of the training top-1 score) and the
    soft verdict of "in the top k" in each band.

Held-out side: each held-out placement is ranked against all folders using the
training clouds as they are (no held-out bookmark is in any cloud), binned with
the training edges, and its hits counted. For every band the training side calls
"likely in top k", the held-out hit rate is checked against 75%.

Folder score, for weight w: (1 - w) * cos(query, folder title)
+ w * cos(query, folder cloud), and the title cosine alone where the folder has
no cloud. So w = 0 is the title ranker and w = 1 is the cloud with a title
fallback. Ranks are 1 + the folders scoring strictly higher + the folders that
tie and sort first by folder id (the same order as topk_coverage.py).

PRIVACY: the output holds aggregate counts only. No title, URL, id, account
field, or per-bookmark row is written or printed. The export must stay off GitHub.

  HF_HUB_OFFLINE=1 python3 calibrate_heldout.py EXPORT.rdf --out heldout.json \
      --model intfloat/e5-base-v2 --revision f52bf8ec8c7124536f0efb74aca902b2995e5bcd
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from topk_coverage import KS, load_encoder, parse_export  # noqa: E402

WEIGHTS = tuple(round(0.1 * i, 1) for i in range(11))
CUTOFF = 0.75   # "likely" means p above this
MASS = 0.95     # with more than this much posterior mass
BINS = 10


# ---- soft verdict (Beta(1,1) prior), exact for integer counts -------------

def _binom_cdf(k: int, n: int, p: float) -> float:
    """P(Binomial(n, p) <= k), summed in log space."""
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    lp, lq = math.log(p), math.log1p(-p)
    terms = [math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1)
             + i * lp + (n - i) * lq for i in range(k + 1)]
    m = max(terms)
    return min(1.0, math.exp(m) * sum(math.exp(t - m) for t in terms))


def mass_above(hits: int, n: int, x: float = CUTOFF) -> float:
    """Posterior Pr(p > x) under Beta(1 + hits, 1 + misses).

    For integer a, b: I_x(a, b) = P(Bin(a + b - 1, x) >= a), so
    Pr(p > x) = P(Bin(n + 1, x) <= hits).
    """
    return _binom_cdf(hits, n + 1, x)


def soft_verdict(hits: int, n: int, cutoff: float = CUTOFF, mass: float = MASS):
    """'likely', 'unlikely' or 'unknown', as PyroLogi soft_verdict/2 with Beta(1,1)."""
    above = mass_above(hits, n, cutoff)
    below = 1.0 - mass_above(hits, n, 1.0 - cutoff)
    if above > mass:
        return "likely", above
    if below > mass:
        return "unlikely", below
    return "unknown", max(above, below)


# ---- split ----------------------------------------------------------------

def split_groups(titled, seed: int, test_frac: float):
    """Boolean held-out mask over titled placements, grouped by normalised URL."""
    held = np.zeros(len(titled), dtype=bool)
    for i, (_, _, u) in enumerate(titled):
        key = f"url:{u}" if u else f"row:{i}"
        h = hashlib.sha256(f"{seed}:{key}".encode()).digest()
        held[i] = int.from_bytes(h[:8], "big") / 2.0**64 < test_frac
    return held


# ---- scoring --------------------------------------------------------------

def _unit(M):
    nrm = np.linalg.norm(M, axis=-1, keepdims=True)
    return np.where(nrm > 0, M / np.where(nrm > 0, nrm, 1.0), 0.0)


def _true_rank(sc, t):
    """Rank of column t per row: strictly higher, plus ties with a lower index."""
    st = sc[np.arange(sc.shape[0]), t][:, None]
    cols = np.arange(sc.shape[1])[None, :]
    return 1 + (sc > st).sum(1) + ((sc == st) & (cols < t[:, None])).sum(1)


def score_queries(Q, P, D, true_idx, members_mask, query_idx, mask_by_url, chunk=512):
    """True-folder ranks and top-1 scores for every weight in WEIGHTS.

    Clouds are built from the placements in ``members_mask``. With
    ``mask_by_url``, a query's own URL group is removed from every cloud first
    (only matters when the query is itself a cloud member).

    Returns (ranks [n, W] int64, top1 [n, W] float64, alone [n] bool), where
    ``alone`` marks queries whose true folder has no cloud left.
    """
    nf = P.shape[0]
    Df = D.astype(np.float64)
    S = np.zeros((nf, D.shape[1]), dtype=np.float64)
    np.add.at(S, true_idx[members_mask], Df[members_mask])
    members = np.bincount(true_idx[members_mask], minlength=nf)
    C = _unit(S)

    n = len(query_idx)
    W = len(WEIGHTS)
    ranks = np.empty((n, W), dtype=np.int64)
    top1 = np.empty((n, W), dtype=np.float64)
    alone = np.zeros(n, dtype=bool)

    for s0 in range(0, n, chunk):
        idx = query_idx[s0:s0 + chunk]
        Qb = Q[idx].astype(np.float64)
        st = (Q[idx] @ P.T).astype(np.float64)
        sc = Qb @ C.T
        ok = np.broadcast_to(members > 0, sc.shape).copy()
        for j, i in enumerate(idx):
            for f, v, c in mask_by_url(i):
                left = members[f] - c
                if left > 0:
                    sc[j, f] = Qb[j] @ _unit(S[f] - v)
                else:
                    ok[j, f] = False
        t = true_idx[idx]
        alone[s0:s0 + len(idx)] = ~ok[np.arange(len(idx)), t]
        for w_i, w in enumerate(WEIGHTS):
            mix = np.where(ok, (1.0 - w) * st + w * sc, st)
            ranks[s0:s0 + len(idx), w_i] = _true_rank(mix, t)
            top1[s0:s0 + len(idx), w_i] = mix.max(1)
    return ranks, top1, alone


def _hits(ranks):
    return {str(k): int((ranks <= k).sum()) for k in KS}


def _band_of(scores, edges):
    """Band index per score, edges from the fit side (outside values clamp)."""
    return np.clip(np.searchsorted(edges[1:-1], scores, side="right"), 0, len(edges) - 2)


def calibrate(fit_ranks, fit_top1, held_ranks, held_top1, k, bins):
    """Bands from the fit side, soft verdicts there, and the held-out check."""
    edges = np.quantile(fit_top1, np.linspace(0, 1, bins + 1))
    fb, hb = _band_of(fit_top1, edges), _band_of(held_top1, edges)
    bands = []
    likely_h = likely_n = 0
    for b in range(bins):
        fm, hm = fb == b, hb == b
        fh, fn = int((fit_ranks[fm] <= k).sum()), int(fm.sum())
        hh, hn = int((held_ranks[hm] <= k).sum()), int(hm.sum())
        v_fit, m_fit = soft_verdict(fh, fn)
        v_held, m_held = soft_verdict(hh, hn)
        row = {
            "top1_lo": round(float(edges[b]), 4), "top1_hi": round(float(edges[b + 1]), 4),
            "fit_n": fn, "fit_hits": fh, "fit_verdict": v_fit, "fit_mass": round(m_fit, 4),
            "heldout_n": hn, "heldout_hits": hh, "heldout_verdict": v_held,
            "heldout_mass": round(m_held, 4),
            "heldout_rate": round(hh / hn, 4) if hn else None,
        }
        if v_fit == "likely":
            # descriptive: does the held-out rate reach the cutoff? None when
            # the band has no held-out rows (not evaluated, not a miss)
            row["claim_holds_on_heldout"] = (hh / hn >= CUTOFF) if hn else None
            likely_h += hh
            likely_n += hn
        bands.append(row)
    likely_bands = [r for r in bands if r["fit_verdict"] == "likely"]
    return {
        "k": k,
        "bands": bands,
        "likely_bands": len(likely_bands),
        "likely_bands_holding_on_heldout": sum(r["claim_holds_on_heldout"] is True
                                               for r in likely_bands),
        "likely_bands_not_evaluated": sum(r["claim_holds_on_heldout"] is None
                                          for r in likely_bands),
        "heldout_in_likely_bands": likely_n,
        "heldout_hits_in_likely_bands": likely_h,
        "heldout_rate_in_likely_bands": round(likely_h / likely_n, 4) if likely_n else None,
        "heldout_mass_above_cutoff_in_likely_bands": round(mass_above(likely_h, likely_n), 4)
        if likely_n else None,
    }


def run_split(Q, P, D, true_idx, titled, held, tune_k, bins, ks_claim):
    n = len(titled)
    train = ~held
    tr_idx, ho_idx = np.flatnonzero(train), np.flatnonzero(held)

    by_url: dict[str, list[int]] = {}
    for i, (_, _, u) in enumerate(titled):
        if u and train[i]:
            by_url.setdefault(u, []).append(i)
    Df = D.astype(np.float64)

    def train_mask(i):
        u = titled[i][2]
        same = by_url.get(u, [i]) if u else [i]
        drop: dict[int, list] = {}
        for q in same:
            f = int(true_idx[q])
            v, c = drop.get(f, (0.0, 0))
            drop[f] = (v + Df[q], c + 1)
        return [(f, v, c) for f, (v, c) in drop.items()]

    def no_mask(_i):
        return []

    tr_r, tr_t, tr_alone = score_queries(Q, P, D, true_idx, train, tr_idx, train_mask)
    ho_r, ho_t, ho_alone = score_queries(Q, P, D, true_idx, train, ho_idx, no_mask)

    tune = [int((tr_r[:, w_i] <= tune_k).sum()) for w_i in range(len(WEIGHTS))]
    best = int(np.argmax(tune))  # first maximum: the smallest such weight
    reps = {"title": 0, "cloud": len(WEIGHTS) - 1, "tuned": best}

    out = {
        "train_placements": int(train.sum()),
        "heldout_placements": int(held.sum()),
        "train_url_groups": len({titled[i][2] or f"row:{i}" for i in tr_idx}),
        "heldout_url_groups": len({titled[i][2] or f"row:{i}" for i in ho_idx}),
        "train_queries_whose_folder_has_no_cloud_after_url_mask": int(tr_alone.sum()),
        "heldout_queries_whose_folder_has_no_training_cloud": int(ho_alone.sum()),
        "tuned_on": f"train hit@{tune_k}, own URL out of every cloud",
        "train_hits_by_weight": {str(w): h for w, h in zip(WEIGHTS, tune)},
        "tuned_weight": WEIGHTS[best],
        "reps": {},
    }
    for name, w_i in reps.items():
        out["reps"][name] = {
            "weight": WEIGHTS[w_i],
            "train_hit_at": _hits(tr_r[:, w_i]),
            "heldout_hit_at": _hits(ho_r[:, w_i]),
            "heldout_median_rank": float(np.median(ho_r[:, w_i])) if len(ho_idx) else None,
            "calibration": [calibrate(tr_r[:, w_i], tr_t[:, w_i], ho_r[:, w_i],
                                      ho_t[:, w_i], k, bins) for k in ks_claim],
        }
    return out


def measure_heldout(folders, bookmarks, model_name, seeds=(0,), test_frac=0.2,
                    tune_k=50, bins=BINS, ks_claim=(10, 50), batch_size=256,
                    revision=None):
    f_ids = sorted(folders)
    f_index = {f: i for i, f in enumerate(f_ids)}
    titled = [(t, f, u) for t, f, u in bookmarks if t.strip()]
    true_idx = np.array([f_index[f] for _, f, _ in titled], dtype=np.int64)

    encode, sha = load_encoder(model_name, revision)
    P = encode(["passage: " + folders[f] for f in f_ids], batch_size)
    Q = encode(["query: " + t for t, _, _ in titled], batch_size)
    D = encode(["passage: " + t for t, _, _ in titled], batch_size)

    runs = []
    for seed in seeds:
        held = split_groups(titled, seed, test_frac)
        r = run_split(Q, P, D, true_idx, titled, held, tune_k, bins, ks_claim)
        runs.append({"seed": seed, **r})
    return {
        "model": model_name, "revision": sha,
        "placements": len(titled),
        "untitled_placements_skipped": len(bookmarks) - len(titled),
        "folders": len(f_ids),
        "test_frac": test_frac, "bins": bins,
        "rule": f"likely: Beta(1,1) posterior mass above {CUTOFF} exceeds {MASS}",
        "splits": runs,
    }


def summarize(report):
    """Pool the training side's "likely" bands over seeds, per model, rep and k.

    Descriptive only. The 95% in the rule is a training posterior cutoff; a
    band check here says whether the held-out observed rate in that band
    reaches CUTOFF. Seeds share most of their data, and bands, reps and models
    overlap, so the checks are not independent trials and their count is not a
    calibration test. Built from the per-band counts alone, so it needs no
    rerun. A band with no held-out rows is not evaluated, not a miss.
    """
    out = []
    for res in report["results"]:
        for rep in ("title", "cloud", "tuned"):
            ks = [c["k"] for c in res["splits"][0]["reps"][rep]["calibration"]]
            for k in ks:
                checks = at_cutoff = not_eval = n = hits = 0
                called, per_seed = [], []
                for s in res["splits"]:
                    cal = next(c for c in s["reps"][rep]["calibration"] if c["k"] == k)
                    sn = sh = 0
                    for b in cal["bands"]:
                        if b["fit_verdict"] != "likely":
                            continue
                        if not b["heldout_n"]:
                            not_eval += 1
                            continue
                        checks += 1
                        at_cutoff += b["heldout_hits"] / b["heldout_n"] >= CUTOFF
                        sn += b["heldout_n"]
                        sh += b["heldout_hits"]
                    n += sn
                    hits += sh
                    if s["heldout_placements"]:
                        called.append(sn / s["heldout_placements"])
                    if sn:
                        per_seed.append(sh / sn)
                hit_rates = [s["reps"][rep]["heldout_hit_at"][str(k)] / s["heldout_placements"]
                             for s in res["splits"] if s["heldout_placements"]]

                def rng(xs):
                    return [round(min(xs), 4), round(max(xs), 4)] if xs else None

                out.append({
                    "model": res["model"], "rep": rep, "k": k,
                    "weights": sorted({s["reps"][rep]["weight"] for s in res["splits"]}),
                    "heldout_hit_rate_mean": round(float(np.mean(hit_rates)), 4)
                    if hit_rates else None,
                    "heldout_share_called_likely_mean": round(float(np.mean(called)), 4)
                    if called else None,
                    "heldout_in_likely_bands": n,
                    "heldout_hits_in_likely_bands": hits,
                    "heldout_rate_in_likely_bands": round(hits / n, 4) if n else None,
                    "heldout_rate_in_likely_bands_by_seed_range": rng(per_seed),
                    "likely_band_checks": checks,
                    "band_checks_at_or_above_cutoff": at_cutoff,
                    "likely_bands_not_evaluated": not_eval,
                })
    return {"note": "descriptive; overlapping splits, not independent trials",
            "cutoff": CUTOFF, "rows": out}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("export", help="Pearltrees RDF export (stays local)")
    ap.add_argument("--model", action="append", default=None,
                    help="encoder id, repeatable; 'fake:DIM' for a weightless test encoder")
    ap.add_argument("--revision", action="append", default=None,
                    help="pin a Hub commit per --model, in the same order")
    ap.add_argument("--seed", action="append", type=int, default=None,
                    help="split seed, repeatable (default 0 to 4)")
    ap.add_argument("--test-frac", type=float, default=0.2)
    ap.add_argument("--tune-k", type=int, default=50)
    ap.add_argument("--bins", type=int, default=BINS)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--out", default=None, help="write the counts JSON here")
    ap.add_argument("--summarize", action="store_true",
                    help="read EXPORT as an earlier results JSON and print its pooled summary")
    args = ap.parse_args(argv)
    if args.summarize:
        with open(args.export) as fh:
            print(json.dumps(summarize(json.load(fh)), indent=2))
        return
    models = args.model or ["intfloat/e5-base-v2"]
    revisions = args.revision or [None] * len(models)
    if len(revisions) != len(models):
        ap.error("give one --revision per --model, or none")
    seeds = args.seed if args.seed is not None else [0, 1, 2, 3, 4]

    folders, bookmarks, _parent, _audit = parse_export(args.export)
    report = {"unit": "PagePearl placement (one bookmark in one folder)",
              "split": "grouped by normalised URL; random, not temporal",
              "ks": list(KS), "results": []}
    for m, rev in zip(models, revisions):
        print(f"[calibrate_heldout] {m} ...", file=sys.stderr)
        report["results"].append(measure_heldout(
            folders, bookmarks, m, seeds=seeds, test_frac=args.test_frac,
            tune_k=args.tune_k, bins=args.bins, batch_size=args.batch_size,
            revision=rev))
    report["summary"] = summarize(report)
    text = json.dumps(report, indent=2)
    if args.out:
        with open(args.out, "w") as fh:
            fh.write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
