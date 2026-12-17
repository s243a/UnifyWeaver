#!/usr/bin/env python3
"""Second check of the degree exponent: do busy folders collect too much weight?

See the README's "Degree exponent, second check" plan.
  a: slope of the mean weight landing on a folder of degree n (unit conductances)
  b: slope of the share of items whose true folder is a given folder of degree n
  b - a: the penalty needed.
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--ckpt-dir", required=True)
    ap.add_argument("--split-seed", type=int, required=True)
    ap.add_argument("--reserve", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--leaks", type=float, nargs="+", default=[5.0, 1.0, 0.1])
    ap.add_argument("--bins", type=int, default=8)
    ap.add_argument("--resamples", type=int, default=1000)
    a = ap.parse_args()

    z = np.load(a.data)
    parent = z["parent"]
    n_f = len(parent)
    tr, ho, te = split_indices(len(z["q_vec"]), a.split_seed)
    fit = tr[:a.reserve]
    true_fit = z["true_folder"][fit]
    title = jnp.asarray(z["title_vec"])
    degree = np.bincount(parent[1:], minlength=n_f) + (parent >= 0)
    edges = np.unique(np.round(np.logspace(0, np.log10(degree.max() + 1), a.bins + 1)).astype(int))
    nb = len(edges) - 1
    fbin = np.clip(np.searchsorted(edges, degree, side="right") - 1, 0, nb - 1)
    count = np.bincount(fbin, minlength=nb).astype(float)
    mid = np.array([degree[fbin == k].mean() for k in range(nb)])
    onehot = np.zeros((n_f, nb))
    onehot[np.arange(n_f), fbin] = 1.0
    lap = laplacian(parent, np.ones(n_f - 1))
    lus = {g: spla.splu((lap + g * sp.identity(n_f)).tocsc()) for g in a.leaks}

    def probs(params, k, items):
        s = np.concatenate([np.asarray(model.logits(params, z["q_vec"][items][i:i + 512], title, k))
                            for i in range(0, len(items), 512)]).astype(np.float64)
        p = np.exp(s - s.max(1, keepdims=True))
        return p / p.sum(1, keepdims=True)

    true_bin = np.zeros((len(fit), nb))
    true_bin[np.arange(len(fit)), fbin[true_fit]] = 1.0
    w_true = true_bin.sum(0)                                   # slope weights
    boot = np.random.default_rng(0).integers(0, len(fit), (a.resamples, len(fit)))
    per_folder = lambda item_bin, ix: item_bin[ix].mean(0) / count

    def with_ci(fn):
        v = fn(np.arange(len(fit)))
        bs = np.array([fn(ix) for ix in boot])
        return dict(value=float(v), ci95=np.nanpercentile(bs, [2.5, 97.5]).tolist())

    tf = z["true_folder"][tr]
    y_train = np.bincount(fbin[tf], minlength=nb) / len(tf) / count
    out = dict(split_seed=a.split_seed, fit_items=len(fit), bin_edges=edges.tolist(),
               bin_mean_degree=mid.tolist(), folders_per_bin=count.tolist(),
               true_share_per_folder=per_folder(true_bin, np.arange(len(fit))).tolist(),
               b=with_ci(lambda ix: slope(mid, per_folder(true_bin, ix), w_true)),
               training_items=dict(items=len(tf), true_share_per_folder=y_train.tolist(),
                                   b=slope(mid, y_train, w_true)),
               models=[])

    # the operator alone: a uniform source
    uni = np.full((1, n_f), 1.0 / n_f)
    out["uniform_source"] = {f"{g:g}": slope(mid, ((g * lus[g].solve(uni.T).T) @ onehot)[0] / count,
                                             w_true) for g in a.leaks}

    for label, name in NAMES.items():
        paths = sorted(glob.glob(os.path.join(a.ckpt_dir, f"{label}_lam*_s*.npz")))
        land = {"student": 0.0, **{f"{g:g}": 0.0 for g in a.leaks}}
        for path in paths:
            d = np.load(path)
            params = {k: jnp.asarray(v) for k, v in d.items() if not k.startswith("meta_")}
            p = probs(params, int(d["meta_k"]), fit)
            land["student"] = land["student"] + p @ onehot / len(paths)
            for g in a.leaks:
                land[f"{g:g}"] = land[f"{g:g}"] + (g * lus[g].solve(p.T).T) @ onehot / len(paths)
        entry = dict(label=label, name=name, seeds=len(paths), settings={})
        for key, w in land.items():
            entry["settings"][key] = dict(
                weight_per_folder=per_folder(w, np.arange(len(fit))).tolist(),
                ratio_true_to_weight=(true_bin.mean(0) / w.mean(0)).tolist(),
                a=with_ci(lambda ix: slope(mid, per_folder(w, ix), w_true)),
                b_minus_a=with_ci(lambda ix: slope(mid, per_folder(true_bin, ix), w_true)
                                  - slope(mid, per_folder(w, ix), w_true)))
        out["models"].append(entry)
        print(f"done: {name}", flush=True)
    json.dump(out, open(a.out, "w"), indent=1)

    ci = lambda r: f"{r['value']:+.2f} [{r['ci95'][0]:+.2f}, {r['ci95'][1]:+.2f}]"
    hdr = " | ".join(f"{edges[k]}-{edges[k + 1] - 1}" for k in range(nb))
    print(f"\n| Degree n | {hdr} |")
    print("| --- |" + " --- |" * nb)
    print("| folders | " + " | ".join(f"{int(c)}" for c in count) + " |")
    print("| mean degree | " + " | ".join(f"{m:.1f}" for m in mid) + " |")
    print("| true folder, % of items per folder (fit items) | "
          + " | ".join(f"{100 * v:.4f}" for v in out["true_share_per_folder"]) + " |")
    print("| same, training items | "
          + " | ".join(f"{100 * v:.4f}" for v in out["training_items"]["true_share_per_folder"]) + " |")
    for m in out["models"]:
        for key, e in m["settings"].items():
            lab = "student scores" if key == "student" else f"unit network, leak {key}"
            print(f"| {m['name']}, {lab}: weight per folder, % | "
                  + " | ".join(f"{100 * v:.4f}" for v in e["weight_per_folder"]) + " |")
            print(f"| {m['name']}, {lab}: true / weight | "
                  + " | ".join(f"{v:.2f}" for v in e["ratio_true_to_weight"]) + " |")
    print(f"\nb (fit items): {ci(out['b'])}; b (training items): {out['training_items']['b']:+.2f}")
    print("uniform source through the unit network, slope: "
          + ", ".join(f"leak {k}: {v:+.3f}" for k, v in out["uniform_source"].items()))
    print("\n| Model | Setting | a (landed weight) | b - a (penalty needed) |")
    print("| --- | --- | --- | --- |")
    for m in out["models"]:
        for key, e in m["settings"].items():
            lab = "student scores" if key == "student" else f"unit network, leak {key}"
            print(f"| {m['name']} | {lab} | {ci(e['a'])} | {ci(e['b_minus_a'])} |")


if __name__ == "__main__":
    main()
