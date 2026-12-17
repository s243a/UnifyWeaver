#!/usr/bin/env python3
"""Degree leak against a degree prior with no diffusion.

See the README's "Degree leak against a degree prior with no diffusion" plan.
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
from fresh_split_eval import NAMES, paired, rank_of
from sweep import split_indices
from teacher_spread import laplacian

HITS = (10, 50, 120)
GAMMAS = (-1.0, 0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0)
N_MAX = 512


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--ckpt-dir", required=True)
    ap.add_argument("--split-seed", type=int, required=True)
    ap.add_argument("--degree-leak", required=True, help="results_degree_leak.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--resamples", type=int, default=1000)
    a = ap.parse_args()

    z = np.load(a.data)
    parent = z["parent"]
    n_f = len(parent)
    tr, ho, te = split_indices(len(z["q_vec"]), a.split_seed)
    g_ho, g_te = z["true_folder"][ho], z["true_folder"][te]
    title = jnp.asarray(z["title_vec"])
    idx = np.random.default_rng(0).integers(0, len(te), (a.resamples, len(te)))
    child = np.arange(1, n_f)
    degree = (np.bincount(parent[1:], minlength=n_f) + (parent >= 0)).astype(float)
    form = (degree[child] ** 2 + degree[parent[1:]] ** 2) / np.mean(degree ** 2)

    def network(alpha, gamma, lam):
        c = form ** (-alpha / 2)
        leak = degree ** gamma
        leak = lam * leak / leak.mean()
        lu = spla.splu((laplacian(parent, c / c.mean()) + sp.diags(leak)).tocsc())
        return lambda p: leak * lu.solve(np.asarray(p, float).T).T

    def probs(params, k, items):
        s = np.concatenate([np.asarray(model.logits(params, z["q_vec"][items][i:i + 512], title, k))
                            for i in range(0, len(items), 512)]).astype(np.float64)
        p = np.exp(s - s.max(1, keepdims=True))
        return p / p.sum(1, keepdims=True)

    def reliable(ranks):
        """Smallest N whose lower 95% bound on recall (mean over seeds) is >= 90%."""
        clipped = np.minimum(np.stack(ranks), N_MAX + 1)                 # [seeds, items]
        hit = (clipped[:, :, None] <= np.arange(1, N_MAX + 1)).mean(0)   # [items, N]
        low = np.percentile(np.stack([hit[ix].mean(0) for ix in idx]), 2.5, axis=0)
        ok = np.flatnonzero(low >= 0.9)
        return int(ok[0] + 1) if len(ok) else None

    prev = {m["label"]: m for m in json.load(open(a.degree_leak))["models"]}
    out = dict(split_seed=a.split_seed, gammas=GAMMAS, models=[])
    for label, name in NAMES.items():
        paths = sorted(glob.glob(os.path.join(a.ckpt_dir, f"{label}_lam*_s*.npz")))
        p_ho, p_te = [], []
        for path in paths:
            d = np.load(path)
            params = {k: jnp.asarray(v) for k, v in d.items() if not k.startswith("meta_")}
            p_ho.append(probs(params, int(d["meta_k"]), ho))
            p_te.append(probs(params, int(d["meta_k"]), te))
        u, c = prev[label]["uniform_leak"], prev[label]["chosen"]
        uni = network(u["alpha"], 0.0, u["lam"])
        deg = network(c["alpha"], c["gamma"], c["lam"])
        u_ho, u_te = [uni(p) for p in p_ho], [uni(p) for p in p_te]
        d_ho, d_te = [deg(p) for p in p_ho], [deg(p) for p in p_te]
        held = lambda sc: float(np.mean([(rank_of(s, g_ho) <= 50).mean() for s in sc]))

        def best_gamma(base):
            grid = {ga: held([s * degree ** ga for s in base]) for ga in GAMMAS}
            order = sorted(GAMMAS, key=lambda g: (g != 0, abs(g)))       # ties: 0, then the smaller
            return next(g for g in order if grid[g] == max(grid.values())), grid

        g_prior, grid_prior = best_gamma(p_ho)
        g_after, grid_after = best_gamma(u_ho)
        arms = {"none": (p_ho, p_te, None),
                "prior only": ([p * degree ** g_prior for p in p_ho],
                               [p * degree ** g_prior for p in p_te], g_prior),
                "uniform leak": (u_ho, u_te, None),
                "uniform leak, then prior": ([s * degree ** g_after for s in u_ho],
                                             [s * degree ** g_after for s in u_te], g_after),
                "degree leak": (d_ho, d_te, None)}
        ranks = {n: [rank_of(s, g_te) for s in te_s] for n, (_, te_s, _) in arms.items()}
        hit = {n: {c_: np.mean([r <= c_ for r in rs], 0) for c_ in HITS} for n, rs in ranks.items()}
        entry = dict(label=label, name=name, seeds=len(paths),
                     uniform_setting=dict(alpha=u["alpha"], lam=u["lam"]),
                     degree_setting=dict(alpha=c["alpha"], gamma=c["gamma"], lam=c["lam"]),
                     held_out_hit50_by_gamma={"prior only": {f"{g:g}": v for g, v in grid_prior.items()},
                                              "uniform leak, then prior":
                                                  {f"{g:g}": v for g, v in grid_after.items()}},
                     arms={})
        for n, (ho_s, _, gamma) in arms.items():
            entry["arms"][n] = dict(
                gamma=gamma, held_out_hit50=held(ho_s),
                test={f"hit@{c_}": float(hit[n][c_].mean()) for c_ in HITS},
                reliable_n90=reliable(ranks[n]),
                minus_degree_leak={f"hit@{c_}": paired(hit[n][c_], hit["degree leak"][c_], idx)
                                   for c_ in HITS},
                minus_uniform_leak={f"hit@{c_}": paired(hit[n][c_], hit["uniform leak"][c_], idx)
                                    for c_ in HITS})
        gain = lambda n: (entry["arms"][n]["test"]["hit@10"]
                          - entry["arms"]["uniform leak"]["test"]["hit@10"])
        entry["share_of_hit10_gain"] = {n: (gain(n) / gain("degree leak") if gain("degree leak") else None)
                                        for n in ("prior only", "uniform leak, then prior")}
        out["models"].append(entry)
        print(f"done: {name}", flush=True)
    json.dump(out, open(a.out, "w"), indent=1)

    dd = lambda d: (f"{100 * d['minus_ref']:+.1f} [{100 * d['minus_ref_ci95'][0]:+.1f}, "
                    f"{100 * d['minus_ref_ci95'][1]:+.1f}]")
    print("\n| Model | Arm | γ | Held-out hit@50 | Test hit@10 / 50 / 120 | Reliable 90% list | "
          "Minus degree leak: @10 | @50 | @120 |")
    print("| --- |" + " --- |" * 8)
    for m in out["models"]:
        for n, e in m["arms"].items():
            print(f"| {m['name']} | {n} | {'' if e['gamma'] is None else format(e['gamma'], 'g')} | "
                  f"{100 * e['held_out_hit50']:.2f} | "
                  + " / ".join(f"{100 * e['test'][f'hit@{c_}']:.1f}" for c_ in HITS)
                  + f" | {e['reliable_n90']} | "
                  + " | ".join(dd(e["minus_degree_leak"][f"hit@{c_}"]) for c_ in HITS) + " |")
        print(f"| {m['name']} | share of the hit@10 gain over the uniform leak | | | "
              + ", ".join(f"{k}: {v:.2f}" for k, v in m["share_of_hit10_gain"].items()) + " | | | | |")
    for m in out["models"]:
        for k, g in m["held_out_hit50_by_gamma"].items():
            print(f"{m['name']}, {k}: " + ", ".join(f"{x}: {100 * v:.2f}" for x, v in g.items()))


if __name__ == "__main__":
    main()
