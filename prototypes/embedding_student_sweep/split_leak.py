#!/usr/bin/env python3
"""Item shunts that are scored, plus a loss to ground that is not.

See the README's "Item shunts and a separate loss" plan.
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
ITEM = (0.3, 1.0, 3.0, 10.0, 30.0)
LOSS = (0.0, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0)
ALPHAS = (0.0, 0.6)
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
    shunt = items_at / items_at.mean()

    def split(alpha, lam_item, lam_loss):
        c = form ** (-alpha / 2)
        lu = spla.splu((laplacian(parent, c / c.mean())
                        + sp.diags(lam_item * shunt + lam_loss)).tocsc())
        return lambda p: shunt * lu.solve(np.asarray(p, float).T).T

    def uniform(alpha, lam):
        c = form ** (-alpha / 2)
        lu = spla.splu((laplacian(parent, c / c.mean()) + lam * sp.identity(n_f)).tocsc())
        return lambda p: lam * lu.solve(np.asarray(p, float).T).T

    def probs(params, k, items):
        s = np.concatenate([np.asarray(model.logits(params, z["q_vec"][items][i:i + 512], title, k))
                            for i in range(0, len(items), 512)]).astype(np.float64)
        p = np.exp(s - s.max(1, keepdims=True))
        return p / p.sum(1, keepdims=True)

    def reliable(ranks):
        clipped = np.minimum(np.stack(ranks), N_MAX + 1)
        hit = (clipped[:, :, None] <= np.arange(1, N_MAX + 1)).mean(0)
        low = np.percentile(np.stack([hit[ix].mean(0) for ix in idx]), 2.5, axis=0)
        ok = np.flatnonzero(low >= 0.9)
        return int(ok[0] + 1) if len(ok) else None

    prev = {m["label"]: m for m in json.load(open(a.degree_leak))["models"]}
    out = dict(split_seed=a.split_seed, item=ITEM, loss=LOSS, alphas=ALPHAS, models=[])
    for label, name in NAMES.items():
        paths = sorted(glob.glob(os.path.join(a.ckpt_dir, f"{label}_lam*_s*.npz")))
        p_ho, p_te = [], []
        for path in paths:
            d = np.load(path)
            params = {k: jnp.asarray(v) for k, v in d.items() if not k.startswith("meta_")}
            p_ho.append(probs(params, int(d["meta_k"]), ho))
            p_te.append(probs(params, int(d["meta_k"]), te))
        held = lambda fn: float(np.mean([(rank_of(fn(p), g_ho) <= 50).mean() for p in p_ho]))
        grid = {}
        for al in ALPHAS:
            for li in ITEM:
                for ll in LOSS:
                    grid[(al, li, ll)] = held(split(al, li, ll))
            print(f"  {label} alpha {al:g}: best {max(v for k, v in grid.items() if k[0] == al):.4f}",
                  flush=True)
        pick = lambda keys: max(keys, key=lambda k: (grid[k], k[2] == 0, -k[2], -k[1], -k[0]))
        unit = [k for k in grid if k[0] == 0]
        best_unit = pick(unit)
        best_single = pick([k for k in unit if k[2] == 0])
        best_free = pick(list(grid))
        u = prev[label]["uniform_leak"]
        uni = uniform(u["alpha"], u["lam"])
        arms = {"none": (lambda p: p, None),
                "default: uniform leak, then degree prior": (lambda p: uni(p) * degree ** 0.25, None),
                "item-count leak, single scale": (split(*best_single), best_single),
                "split, unit edges": (split(*best_unit), best_unit),
                "split, edge exponent free": (split(*best_free), best_free)}
        ranks = {n: [rank_of(fn(p), g_te) for p in p_te] for n, (fn, _) in arms.items()}
        hit = {n: {c: np.mean([r <= c for r in rs], 0) for c in HITS} for n, rs in ranks.items()}
        entry = dict(label=label, name=name, seeds=len(paths), arms={},
                     held_out_hit50_unit_edges={f"{li:g}": {f"{ll:g}": grid[(0.0, li, ll)]
                                                            for ll in LOSS} for li in ITEM},
                     grid={f"{k[0]:g}, {k[1]:g}, {k[2]:g}": v for k, v in grid.items()})
        for n, (fn, key) in arms.items():
            entry["arms"][n] = dict(
                setting=None if key is None else dict(alpha=key[0], item=key[1], loss=key[2]),
                held_out_hit50=held(fn),
                test={f"hit@{c}": float(hit[n][c].mean()) for c in HITS},
                reliable_n90=reliable(ranks[n]),
                minus_single={f"hit@{c}": paired(hit[n][c], hit["item-count leak, single scale"][c], idx)
                              for c in HITS},
                minus_default={f"hit@{c}": paired(
                    hit[n][c], hit["default: uniform leak, then degree prior"][c], idx) for c in HITS})
        out["models"].append(entry)
        json.dump(out, open(a.out, "w"), indent=1)
        print(f"done: {name}", flush=True)

    dd = lambda d: (f"{100 * d['minus_ref']:+.1f} [{100 * d['minus_ref_ci95'][0]:+.1f}, "
                    f"{100 * d['minus_ref_ci95'][1]:+.1f}]")
    for m in out["models"]:
        print(f"\n**{m['name']}**: held-out hit@50, %, unit edges\n")
        print("| item \\ loss | " + " | ".join(f"{x:g}" for x in LOSS) + " |")
        print("| --- |" + " --- |" * len(LOSS))
        for li in ITEM:
            print(f"| {li:g} | " + " | ".join(
                f"{100 * m['held_out_hit50_unit_edges'][f'{li:g}'][f'{ll:g}']:.2f}" for ll in LOSS) + " |")
    print("\n| Model | Arm | α, item, loss | Held-out hit@50 | Test hit@10 / 50 / 120 | Reliable 90% list | "
          "Minus single scale: @10 | @50 | @120 | Minus default: @10 | @50 | @120 |")
    print("| --- |" + " --- |" * 11)
    for m in out["models"]:
        for n, e in m["arms"].items():
            st = e["setting"]
            print(f"| {m['name']} | {n} | "
                  + ("" if st is None else f"{st['alpha']:g}, {st['item']:g}, {st['loss']:g}")
                  + f" | {100 * e['held_out_hit50']:.2f} | "
                  + " / ".join(f"{100 * e['test'][f'hit@{c}']:.1f}" for c in HITS)
                  + f" | {e['reliable_n90']} | "
                  + " | ".join(dd(e["minus_single"][f"hit@{c}"]) for c in HITS) + " | "
                  + " | ".join(dd(e["minus_default"][f"hit@{c}"]) for c in HITS) + " |")


if __name__ == "__main__":
    main()
