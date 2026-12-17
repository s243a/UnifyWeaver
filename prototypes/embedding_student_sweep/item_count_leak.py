#!/usr/bin/env python3
"""A leak proportional to a folder's item count, against the degree forms.

See the README's "A leak from item counts" plan.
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
GAMMAS = (0.1, 0.25, 0.5, 0.75, 1.0)
LAMS = (30.0, 10.0, 3.0, 1.0, 0.3)
ALPHAS = (0.0, 0.6, 1.3, 2.0)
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

    items_at = 1.0 + np.bincount(z["true_folder"][tr], minlength=n_f)

    def network(alpha, gamma, lam, base=None):
        c = form ** (-alpha / 2)
        leak = (degree if base is None else base) ** gamma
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
        u_ho = [uni(p) for p in p_ho]
        held = lambda sc: float(np.mean([(rank_of(s, g_ho) <= 50).mean() for s in sc]))

        def best_gamma(base):
            grid = {ga: held([s * items_at ** ga for s in base]) for ga in GAMMAS}
            return max(GAMMAS, key=lambda g: (grid[g], -g)), grid      # ties: the smaller

        def best_item_leak(alphas):
            grid = {(al, lam): held([network(al, 1.0, lam, items_at)(p) for p in p_ho])
                    for al in alphas for lam in LAMS}
            return max(grid, key=lambda k: (grid[k], -k[0], k[1])), grid

        (al_u, lam_u), grid_unit = best_item_leak((0.0,))
        (al_f, lam_f), grid_free = best_item_leak(ALPHAS)
        unit, free = network(al_u, 1.0, lam_u, items_at), network(al_f, 1.0, lam_f, items_at)
        g_after, grid_after = best_gamma(u_ho)
        del u_ho
        # each arm is a function of the student's scores; scored one at a time to bound memory
        arms = {"none": (lambda p: p, None),
                "uniform leak": (uni, None),
                "uniform leak, then degree prior": (lambda p: uni(p) * degree ** 0.25, "n^0.25"),
                "degree leak": (deg, None),
                "item-count leak, unit edges": (unit, f"leak scale {lam_u:g}"),
                "item-count leak, edge exponent free": (free, f"alpha {al_f:g}, leak scale {lam_f:g}"),
                "uniform leak, then item-count prior (1)": (lambda p: uni(p) * items_at, "1"),
                "uniform leak, then item-count prior (free)": (
                    lambda p: uni(p) * items_at ** g_after, f"{g_after:g}")}
        REF = "uniform leak, then degree prior"
        ranks = {n: [rank_of(fn(p), g_te) for p in p_te] for n, (fn, _) in arms.items()}
        held_arm = {n: held(fn(p) for p in p_ho) for n, (fn, _) in arms.items()}
        hit = {n: {c_: np.mean([r <= c_ for r in rs], 0) for c_ in HITS} for n, rs in ranks.items()}
        entry = dict(label=label, name=name, seeds=len(paths),
                     uniform_setting=dict(alpha=u["alpha"], lam=u["lam"]),
                     degree_setting=dict(alpha=c["alpha"], gamma=c["gamma"], lam=c["lam"]),
                     held_out_hit50_by_gamma={f"{g:g}": v for g, v in grid_after.items()},
                     held_out_hit50_item_leak={f"{al:g}, {lam:g}": v
                                               for (al, lam), v in grid_free.items()},
                     arms={})
        for n, (_, gamma) in arms.items():
            entry["arms"][n] = dict(
                gamma=gamma, held_out_hit50=held_arm[n],
                test={f"hit@{c_}": float(hit[n][c_].mean()) for c_ in HITS},
                reliable_n90=reliable(ranks[n]),
                minus_degree_prior={f"hit@{c_}": paired(hit[n][c_], hit[REF][c_], idx)
                                    for c_ in HITS},
                minus_uniform_leak={f"hit@{c_}": paired(hit[n][c_], hit["uniform leak"][c_], idx)
                                    for c_ in HITS})
        out["models"].append(entry)
        json.dump(out, open(a.out, "w"), indent=1)
        print(f"done: {name}", flush=True)
    json.dump(out, open(a.out, "w"), indent=1)

    dd = lambda d: (f"{100 * d['minus_ref']:+.1f} [{100 * d['minus_ref_ci95'][0]:+.1f}, "
                    f"{100 * d['minus_ref_ci95'][1]:+.1f}]")
    print("\n| Model | Arm | Setting | Held-out hit@50 | Test hit@10 / 50 / 120 | Reliable 90% list | "
          "Minus uniform leak + degree prior: @10 | @50 | @120 |")
    print("| --- |" + " --- |" * 8)
    for m in out["models"]:
        for n, e in m["arms"].items():
            print(f"| {m['name']} | {n} | {e['gamma'] or ''} | {100 * e['held_out_hit50']:.2f} | "
                  + " / ".join(f"{100 * e['test'][f'hit@{c_}']:.1f}" for c_ in HITS)
                  + f" | {e['reliable_n90']} | "
                  + " | ".join(dd(e["minus_degree_prior"][f"hit@{c_}"]) for c_ in HITS) + " |")
    for m in out["models"]:
        print(f"{m['name']}, item-count prior by exponent: "
              + ", ".join(f"{x}: {100 * v:.2f}" for x, v in m["held_out_hit50_by_gamma"].items()))
        print(f"{m['name']}, item-count leak by (alpha, scale): "
              + ", ".join(f"{x}: {100 * v:.2f}" for x, v in m["held_out_hit50_item_leak"].items()))


if __name__ == "__main__":
    main()
