#!/usr/bin/env python3
"""Is the degree prior n^0.25 correcting a base rate, or a tuning knob?

See the README's "Is the degree prior correcting a base rate" plan.
"""
import argparse
import glob
import json
import os

import jax.numpy as jnp
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

import model
from degree_exponent_check import slope
from fresh_split_eval import NAMES
from sweep import split_indices
from teacher_spread import laplacian

GAMMAS = np.round(np.arange(0, 1.5001, 0.05), 2)
CHOSEN = 0.25


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--ckpt-dir", required=True)
    ap.add_argument("--split-seed", type=int, required=True)
    ap.add_argument("--degree-leak", required=True, help="results_degree_leak.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--bins", type=int, default=8)
    ap.add_argument("--resamples", type=int, default=1000)
    a = ap.parse_args()

    z = np.load(a.data)
    parent = z["parent"]
    n_f = len(parent)
    tr, ho, te = split_indices(len(z["q_vec"]), a.split_seed)
    title = jnp.asarray(z["title_vec"])
    child = np.arange(1, n_f)
    degree = (np.bincount(parent[1:], minlength=n_f) + (parent >= 0)).astype(float)
    form = (degree[child] ** 2 + degree[parent[1:]] ** 2) / np.mean(degree ** 2)
    edges = np.unique(np.round(np.logspace(0, np.log10(degree.max() + 1), a.bins + 1)).astype(int))
    nb = len(edges) - 1
    fbin = np.clip(np.searchsorted(edges, degree, side="right") - 1, 0, nb - 1)
    count = np.bincount(fbin, minlength=nb).astype(float)
    mid = np.array([degree[fbin == k].mean() for k in range(nb)])
    onehot = np.zeros((n_f, nb))
    onehot[np.arange(n_f), fbin] = 1.0
    ln_deg = np.log(degree)

    def probs(params, k, items):
        s = np.concatenate([np.asarray(model.logits(params, z["q_vec"][items][i:i + 512], title, k))
                            for i in range(0, len(items), 512)]).astype(np.float64)
        p = np.exp(s - s.max(1, keepdims=True))
        return p / p.sum(1, keepdims=True)

    prev = {m["label"]: m for m in json.load(open(a.degree_leak))["models"]}
    out = dict(split_seed=a.split_seed, gammas=GAMMAS.tolist(), chosen_gamma=CHOSEN,
               bin_mean_degree=mid.tolist(), folders_per_bin=count.tolist(), models=[])
    rng = np.random.default_rng(0)

    for label, name in NAMES.items():
        u = prev[label]["uniform_leak"]
        c = form ** (-u["alpha"] / 2)
        lu = spla.splu((laplacian(parent, c / c.mean()) + u["lam"] * sp.identity(n_f)).tocsc())
        leak = lambda p: u["lam"] * lu.solve(np.asarray(p, float).T).T
        paths = sorted(glob.glob(os.path.join(a.ckpt_dir, f"{label}_lam*_s*.npz")))
        entry = dict(label=label, name=name, seeds=len(paths),
                     uniform_setting=dict(alpha=u["alpha"], lam=u["lam"]), sets={})
        for set_name, items in (("held-out", ho), ("test", te)):
            truth = z["true_folder"][items]
            n_i = len(items)
            true_bin = onehot[truth]                                    # [items, bins]
            w_true = true_bin.sum(0)
            boot = rng.integers(0, n_i, (a.resamples, n_i))
            # per item: weight per bin and log-likelihood, for every gamma, mean over seeds
            acc = {k: dict(land=np.zeros((len(GAMMAS), n_i, nb)), ll=np.zeros((len(GAMMAS), n_i)))
                   for k in ("student", "uniform leak")}
            for path in paths:
                d = np.load(path)
                params = {k: jnp.asarray(v) for k, v in d.items() if not k.startswith("meta_")}
                p = probs(params, int(d["meta_k"]), items)
                for key, sc in (("student", p), ("uniform leak", leak(p))):
                    ls = np.log(np.maximum(sc, 1e-300))
                    for gi, ga in enumerate(GAMMAS):
                        x = ls + ga * ln_deg
                        x -= x.max(1, keepdims=True)
                        x -= np.log(np.exp(x).sum(1, keepdims=True))
                        acc[key]["land"][gi] += np.exp(x) @ onehot / len(paths)
                        acc[key]["ll"][gi] += x[np.arange(n_i), truth] / len(paths)
            per_folder = lambda m, ix: m[ix].mean(0) / count
            sl = lambda m, ix: slope(mid, per_folder(m, ix), w_true)
            full = np.arange(n_i)

            def ci(fn):
                bs = np.array([fn(ix) for ix in boot])
                return dict(value=float(fn(full)), ci95=np.nanpercentile(bs, [2.5, 97.5]).tolist())
            res = dict(items=n_i, b=ci(lambda ix: sl(true_bin, ix)), scores={})
            g_chosen = int(np.argmin(np.abs(GAMMAS - CHOSEN)))
            for key, v in acc.items():
                land, ll = v["land"], v["ll"]

                def matching(ix):
                    diff = np.array([sl(land[gi], ix) for gi in range(len(GAMMAS))]) - sl(true_bin, ix)
                    cross = np.flatnonzero(np.diff(np.sign(diff)) != 0)
                    if len(cross) == 0:                       # never matches on the grid
                        return float(GAMMAS[np.argmin(np.abs(diff))])
                    k = cross[0]
                    return float(GAMMAS[k] + (GAMMAS[k + 1] - GAMMAS[k]) * diff[k] / (diff[k] - diff[k + 1]))
                res["scores"][key] = dict(
                    a=ci(lambda ix: sl(land[0], ix)),
                    naive_gap=ci(lambda ix: sl(true_bin, ix) - sl(land[0], ix)),
                    a_after_chosen_gamma=ci(lambda ix: sl(land[g_chosen], ix)),
                    matching_gamma=ci(matching),
                    likelihood_gamma=ci(lambda ix: float(GAMMAS[np.argmax(ll[:, ix].mean(1))])),
                    slope_by_gamma=[sl(land[gi], full) for gi in range(len(GAMMAS))],
                    log_likelihood_by_gamma=ll.mean(1).tolist(),
                    weight_per_folder=per_folder(land[0], full).tolist())
            res["true_share_per_folder"] = per_folder(true_bin, full).tolist()
            entry["sets"][set_name] = res
        out["models"].append(entry)
        print(f"done: {name}", flush=True)
        json.dump(out, open(a.out, "w"), indent=1)

    f = lambda r: f"{r['value']:+.2f} [{r['ci95'][0]:+.2f}, {r['ci95'][1]:+.2f}]"
    print("\n| Model | Items | Scores | b: truth | a: scores | Naive gap b - a | a after γ = 0.25 | "
          "Matching γ | Likelihood γ |")
    print("| --- |" + " --- |" * 8)
    for m in out["models"]:
        for sn, r in m["sets"].items():
            for key, e in r["scores"].items():
                print(f"| {m['name']} | {sn} | {key} | {f(r['b'])} | {f(e['a'])} | {f(e['naive_gap'])} | "
                      f"{f(e['a_after_chosen_gamma'])} | {f(e['matching_gamma'])} | "
                      f"{f(e['likelihood_gamma'])} |")


if __name__ == "__main__":
    main()
