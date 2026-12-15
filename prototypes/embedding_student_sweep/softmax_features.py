#!/usr/bin/env python3
"""Hop-kernel and leaky-network scores as features of one softmax re-ranker.

See the README's "Hop and Laplacian scores as features of one softmax"
plan. Logits are linear in standardized features with no intercept,
z_ij = x_ij . w; the loss is cross-entropy to a target uniform over the
item's parent folders plus (lam/2)||w||^2. Weights are fitted on
held-out items; the test split is scored once.
"""
import argparse
import glob
import json
import os

import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize

import model
from build_data import load_nouns
from fresh_split_eval import NAMES, paired, rank_of
from learn_edges import Graph
from sweep import split_indices
from teacher_spread import gloss_similarity
from tree_two_pass import tree_sum

HITS = (10, 50, 120)
LAM = 0.01
VARIANTS = {"student + hop": ("student", "hop"),
            "student + laplace": ("student", "laplace"),
            "student + hop + laplace": ("student", "hop", "laplace")}


def fit(x, q, lam=LAM):
    """x: [n, m, k] standardized float32, q: [n, m]. Returns w."""
    n = len(x)

    def f(w):
        z = x @ w
        zmax = z.max(1, keepdims=True)
        lse = zmax[:, 0] + np.log(np.exp(z - zmax).sum(1))
        p = np.exp(z - lse[:, None])
        val = float((lse - (q * z).sum(1)).sum() / n + 0.5 * lam * (w @ w))
        return val, np.einsum("imk,im->k", x, p - q) / n + lam * w

    r = minimize(f, np.zeros(x.shape[2]), jac=True, method="L-BFGS-B",
                 options=dict(maxiter=500, gtol=1e-7, ftol=0.0))
    return r.x, float(np.abs(f(r.x)[1]).max())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--ckpt-dir", required=True)
    ap.add_argument("--split-seed", type=int, required=True)
    ap.add_argument("--wordnet-noun", required=True)
    ap.add_argument("--two-leak", required=True, help="results_two_leak.json, for the comparators")
    ap.add_argument("--out", required=True)
    ap.add_argument("--leaks", type=float, nargs="+", default=[0.03, 0.1, 0.3, 1, 3, 10, 30, 100])
    ap.add_argument("--resamples", type=int, default=1000)
    a = ap.parse_args()

    z = np.load(a.data)
    parent, depth = z["parent"], z["depth"]
    n_f = len(parent)
    tr, ho, te = split_indices(len(z["q_vec"]), a.split_seed)
    title = jnp.asarray(z["title_vec"])
    syn = load_nouns(a.wordnet_noun)
    row = {str(f): i for i, f in enumerate(z["folder_id"])}
    extra = np.array([(row[f], row[h]) for f in row for h in syn[f][2][1:]
                      if h in row and row[h] != parent[row[f]]]).reshape(-1, 2)
    child = np.arange(1, n_f)
    tree_sim = gloss_similarity(syn, z["folder_id"], child, parent[1:])
    graphs = {"tree": Graph(n_f, child, parent[1:], tree_sim, 0.1),
              "all hypernyms": Graph(
                  n_f, np.concatenate([child, extra[:, 0]]), np.concatenate([parent[1:], extra[:, 1]]),
                  np.concatenate([tree_sim, gloss_similarity(syn, z["folder_id"], extra[:, 0],
                                                             extra[:, 1])]), 0.1)}
    zero = {g: np.zeros(len(gr.ei)) for g, gr in graphs.items()}
    lap = lambda gname, leak, p: graphs[gname].spread(np.array([1.0, 1.0, np.log(leak)]),
                                                      zero[gname], p)
    r_hop = float(np.exp(-2.0))
    levels = [np.flatnonzero(depth == d) for d in range(depth.max() + 1)]
    z_hop = tree_sum(np.ones((1, n_f)), parent, levels, r_hop)[0]
    hop = lambda q: tree_sum(np.asarray(q, float) / z_hop, parent, levels, r_hop)
    lg = lambda s: np.log(np.maximum(s, 1e-30)).astype(np.float32)

    def probs(params, k, items):
        s = np.concatenate([np.asarray(model.logits(params, z["q_vec"][items][i:i + 512], title, k))
                            for i in range(0, len(items), 512)]).astype(np.float64)
        p = np.exp(s - s.max(1, keepdims=True))
        return p / p.sum(1, keepdims=True)

    def parents(items):
        return [[row[h] for h in syn[str(x)][2] if h in row] for x in z["query_id"][items]]

    def target(par):
        q = np.zeros((len(par), n_f), np.float32)
        for i, p in enumerate(par):
            q[i, p] = 1.0 / len(p)
        return q

    par_ho, par_te = parents(ho), parents(te)
    g_ho, g_te = z["true_folder"][ho], z["true_folder"][te]
    assert all(p[0] == g for p, g in zip(par_te, g_te))
    q_ho = target(par_ho)
    half = len(ho) // 2
    multi = np.flatnonzero([len(p) > 1 for p in par_te])
    idx = np.random.default_rng(0).integers(0, len(te), (a.resamples, len(te)))
    m_idx = np.random.default_rng(0).integers(0, len(multi), (a.resamples, len(multi)))
    two = {m["label"]: m for m in json.load(open(a.two_leak))["models"]}
    settings = [(g, leak) for g in graphs for leak in sorted(a.leaks, reverse=True)]
    out = dict(split_seed=a.split_seed, lam=LAM, held_out_items=len(ho), first_half=half,
               two_parent_test_items=len(multi), models=[])

    def stack(feats, names):
        return np.stack([feats[n] for n in names], -1)

    def standardize(x, mu=None, sd=None):
        if mu is None:
            mu, sd = x.mean((0, 1)), x.std((0, 1))
        return (x - mu) / sd, mu, sd

    for label, name in NAMES.items():
        paths = sorted(glob.glob(os.path.join(a.ckpt_dir, f"{label}_lam*_s*.npz")))
        p_ho, p_te = [], []
        for path in paths:
            d = np.load(path)
            params = {k: jnp.asarray(v) for k, v in d.items() if not k.startswith("meta_")}
            p_ho.append(probs(params, int(d["meta_k"]), ho))
            p_te.append(probs(params, int(d["meta_k"]), te))
        ns = len(paths)
        base = dict(student=[lg(p) for p in p_ho], hop=[lg(hop(p)) for p in p_ho])
        cat = lambda seeds, sl: np.concatenate([s[sl] for s in seeds])
        q_a = np.concatenate([q_ho[:half]] * ns)
        q_all = np.concatenate([q_ho] * ns)

        def held_fit(names, feats):
            """Fit on the first half, hit@50 on the second half."""
            xa, mu, sd = standardize(stack({n: cat(feats[n], slice(0, half)) for n in names}, names))
            w, gi = fit(xa, q_a)
            hits = [(rank_of(standardize(stack({n: feats[n][s][half:] for n in names}, names),
                                         mu, sd)[0] @ w, g_ho[half:]) <= 50).mean()
                    for s in range(ns)]
            return float(np.mean(hits)), w, gi

        entry = dict(label=label, name=name, seeds=ns, variants={})
        search = {v: {} for v in VARIANTS}
        search["student + hop"]["-"] = held_fit(VARIANTS["student + hop"], base)[0]
        for gname, leak in settings:
            feats = dict(base, laplace=[lg(lap(gname, leak, p)) for p in p_ho])
            for v in ("student + laplace", "student + hop + laplace"):
                search[v][(gname, leak)] = held_fit(VARIANTS[v], feats)[0]
            print(f"  {label} {gname} leak {leak:g}: "
                  + ", ".join(f"{search[v][(gname, leak)]:.4f}" for v in list(VARIANTS)[1:]),
                  flush=True)

        # comparators on test
        t = two[label]
        s_leak = t["best_single"]["leak"]
        bm = t["best_mix"]
        fns = {"none": lambda p: p, "hop kernel": hop,
               "single leak": lambda p: lap("tree", s_leak, p),
               "two-leak mix": lambda p: ((1 - bm["w"]) * lap("tree", bm["short"], p)
                                          + bm["w"] * lap("tree", bm["long"], p))}
        scores = {n: [fn(p) for p in p_te] for n, fn in fns.items()}

        te_base = dict(student=[lg(p) for p in p_te], hop=[lg(s) for s in scores["hop kernel"]])
        for v, names in VARIANTS.items():
            # first setting in `settings` order with the top score: tree, then larger leak
            best = max(search[v], key=search[v].get) if v == "student + hop" else \
                next(k for k in settings if search[v][k] == max(search[v].values()))
            feats, tfeats = dict(base), dict(te_base)
            if best != "-":
                feats["laplace"] = [lg(lap(best[0], best[1], p)) for p in p_ho]
                tfeats["laplace"] = [lg(lap(best[0], best[1], p)) for p in p_te]
            x, mu, sd = standardize(stack({n: cat(feats[n], slice(None)) for n in names}, names))
            w, gi = fit(x, q_all)
            del x
            scores[v] = [standardize(stack({n: tfeats[n][s] for n in names}, names), mu, sd)[0] @ w
                         for s in range(ns)]
            entry["variants"][v] = dict(
                setting=None if best == "-" else dict(graph=best[0], leak=best[1]),
                second_half_hit50=search[v][best],
                weights=dict(zip(names, w.tolist())),
                weights_per_unit_log=dict(zip(names, (w / sd).tolist())), grad_inf=gi,
                search={("-" if k == "-" else f"{k[0]}, {k[1]:g}"): h
                        for k, h in search[v].items()})

        ranks = {n: [rank_of(s, g_te) for s in sc] for n, sc in scores.items()}
        hit = {n: {c: np.mean([r <= c for r in rs], 0) for c in HITS} for n, rs in ranks.items()}
        full = "student + hop + laplace"
        entry["test"] = {n: {f"hit@{c}": dict(
            value=float(hit[n][c].mean()),
            minus_none=paired(hit[n][c], hit["none"][c], idx),
            combined_minus_this=paired(hit[full][c], hit[n][c], idx)) for c in HITS}
            for n in scores}

        rows = {}
        for n, sc in scores.items():
            des = [np.array([rank_of(s[m:m + 1], np.array([par_te[m][0]]))[0] for m in multi])
                   for s in sc]
            anyp = [np.array([min(rank_of(s[m:m + 1], np.array([alt]))[0] for alt in par_te[m])
                              for m in multi]) for s in sc]
            rows[n] = {kind: {f"hit@{c}": float(np.mean([r <= c for r in rs])) for c in HITS}
                       for kind, rs in (("designated", des), ("any", anyp))}
            cur = {kind: np.mean([r <= 10 for r in rs], 0) for kind, rs in
                   (("designated", des), ("any", anyp))}
            if n == "none":
                ref = cur
            rows[n]["hit@10_minus_none"] = {kind: paired(cur[kind], ref[kind], m_idx)
                                            for kind in cur}
        entry["two_parent_test_items"] = rows
        out["models"].append(entry)
        print(f"done: {name}", flush=True)
        json.dump(out, open(a.out, "w"), indent=1)

    dd = lambda d: (f"{100 * d['minus_ref']:+.1f} [{100 * d['minus_ref_ci95'][0]:+.1f}, "
                    f"{100 * d['minus_ref_ci95'][1]:+.1f}]")
    print("\n| Model | Variant | Setting | Second-half hit@50 | Weights per standardized unit | "
          "Weights per unit of log score |")
    print("| --- |" + " --- |" * 5)
    for m in out["models"]:
        for v, e in m["variants"].items():
            st = "-" if e["setting"] is None else f"{e['setting']['graph']}, leak {e['setting']['leak']:g}"
            print(f"| {m['name']} | {v} | {st} | {100 * e['second_half_hit50']:.2f} | "
                  + ", ".join(f"{k} {x:.2f}" for k, x in e["weights"].items()) + " | "
                  + ", ".join(f"{k} {x:.2f}" for k, x in e["weights_per_unit_log"].items()) + " |")
    print("\n| Model | Re-ranker | " + " | ".join(
        f"hit@{c} | minus none | combined minus this" for c in HITS) + " |")
    print("| --- | --- |" + " --- |" * (3 * len(HITS)))
    for m in out["models"]:
        for n, t in m["test"].items():
            print(f"| {m['name']} | {n} | " + " | ".join(
                f"{100 * t[f'hit@{c}']['value']:.1f} | {dd(t[f'hit@{c}']['minus_none'])} | "
                f"{dd(t[f'hit@{c}']['combined_minus_this'])}" for c in HITS) + " |")
    print(f"\nTwo-parent test items ({len(multi)}), hit@10 / 50 / 120, %:\n")
    print("| Model | Re-ranker | Designated parent | Any parent | hit@10 minus none: designated | any |")
    print("| --- |" + " --- |" * 5)
    for m in out["models"]:
        for n, r in m["two_parent_test_items"].items():
            print(f"| {m['name']} | {n} | "
                  + " / ".join(f"{100 * r['designated'][f'hit@{c}']:.1f}" for c in HITS) + " | "
                  + " / ".join(f"{100 * r['any'][f'hit@{c}']:.1f}" for c in HITS)
                  + f" | {dd(r['hit@10_minus_none']['designated'])} | {dd(r['hit@10_minus_none']['any'])} |")


if __name__ == "__main__":
    main()
