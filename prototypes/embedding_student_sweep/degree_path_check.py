#!/usr/bin/env python3
"""Third check of the degree exponent: how often are busy folders crossed?

See the README's "Degree exponent, third check: counted per path" plan.
d = slope of the per-folder pass-through rate against ln n; the
path-counting account gives a per-edge exponent of 2 - d.
"""
import argparse
import glob
import json
import os

import jax.numpy as jnp
import numpy as np

import model
from degree_exponent_check import slope
from fresh_split_eval import NAMES
from sweep import split_indices


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--ckpt-dir", required=True)
    ap.add_argument("--split-seed", type=int, required=True)
    ap.add_argument("--reserve", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--bins", type=int, default=7)
    ap.add_argument("--resamples", type=int, default=1000)
    a = ap.parse_args()

    z = np.load(a.data)
    parent, depth = z["parent"], z["depth"]
    n_f = len(parent)
    tr, ho, te = split_indices(len(z["q_vec"]), a.split_seed)
    fit = tr[:a.reserve]
    true_fit = z["true_folder"][fit]
    title = jnp.asarray(z["title_vec"])
    degree = np.bincount(parent[1:], minlength=n_f) + (parent >= 0)

    # pieces the tree falls into when a folder is removed: child subtrees and the rest
    size = np.ones(n_f)
    for f in np.argsort(-depth):
        if parent[f] >= 0:
            size[parent[f]] += size[f]
    sq = np.bincount(parent[1:], weights=size[1:] ** 2, minlength=n_f) + (n_f - size) ** 2
    all_routes = ((n_f - 1) ** 2 - sq) / 2
    pairs = degree * (degree - 1) / 2

    edges = np.unique(np.round(np.logspace(np.log10(2), np.log10(degree.max() + 1),
                                           a.bins + 1)).astype(int))
    nb = len(edges) - 1
    fbin = np.where(degree >= 2,
                    np.clip(np.searchsorted(edges, degree, side="right") - 1, 0, nb - 1), -1)
    count = np.array([(fbin == k).sum() for k in range(nb)], float)
    mid = np.array([degree[fbin == k].mean() for k in range(nb)])
    mean_pairs = np.array([pairs[fbin == k].mean() for k in range(nb)])
    mean_routes = np.array([all_routes[fbin == k].mean() for k in range(nb)])

    def between(u, t):
        """Folders strictly between u and t on the tree route."""
        if u == t:
            return []
        up, down = [], []
        x, y = u, t
        while x != y:
            if depth[x] >= depth[y]:
                up.append(x)
                x = parent[x]
            else:
                down.append(y)
                y = parent[y]
        route = up + [x] + down[::-1]
        return route[1:-1]

    def per_item(starts, weights, targets):
        """[items, bins] pass-through weight. starts, weights: [items, top]."""
        out = np.zeros((len(targets), nb))
        for i in range(len(targets)):
            for u, w in zip(starts[i], weights[i]):
                for f in between(int(u), int(targets[i])):
                    if fbin[f] >= 0:
                        out[i, fbin[f]] += w
        return out

    def probs(params, k, items):
        s = np.concatenate([np.asarray(model.logits(params, z["q_vec"][items][i:i + 512], title, k))
                            for i in range(0, len(items), 512)]).astype(np.float64)
        p = np.exp(s - s.max(1, keepdims=True))
        return p / p.sum(1, keepdims=True)

    rng = np.random.default_rng(0)
    boot = rng.integers(0, len(fit), (a.resamples, len(fit)))
    shuffled = true_fit[rng.permutation(len(fit))]
    rate = lambda m, ix: m[ix].mean(0) / count                 # per item and per folder

    def summarize(m, m_null):
        w = m.sum(0)
        full = np.arange(len(fit))

        def slopes(ix):
            r, r0 = rate(m, ix), rate(m_null, ix)
            return (slope(mid, r, w), slope(mid, r / mean_pairs, w), slope(mid, r / mean_routes, w),
                    slope(mid, r / np.maximum(r0, 1e-30), w))
        v = slopes(full)
        bs = np.array([slopes(ix) for ix in boot])
        ci = np.nanpercentile(bs, [2.5, 97.5], axis=0)
        names = ("d_raw", "per_neighbour_pair", "per_tree_route", "against_shuffled")
        return dict(rate_per_folder=rate(m, full).tolist(),
                    shuffled_rate_per_folder=rate(m_null, full).tolist(),
                    crossings=w.tolist(),
                    **{n: dict(value=float(v[k]), ci95=ci[:, k].tolist())
                       for k, n in enumerate(names)})

    out = dict(split_seed=a.split_seed, fit_items=len(fit), bin_edges=edges.tolist(),
               bin_mean_degree=mid.tolist(), folders_per_bin=count.tolist(),
               mean_neighbour_pairs=mean_pairs.tolist(), mean_tree_routes=mean_routes.tolist(),
               slope_of_neighbour_pairs=slope(mid, mean_pairs, count),
               slope_of_tree_routes=slope(mid, mean_routes, count), models=[])

    # conductance through a folder, summed over its neighbour pairs (arithmetic, no data)
    child = np.arange(1, n_f)
    form = (degree[child] ** 2 + degree[parent[1:]] ** 2) / np.mean(degree ** 2)
    nbrs = [[] for _ in range(n_f)]
    for e, (c, p) in enumerate(zip(child, parent[1:])):
        nbrs[c].append(e)
        nbrs[p].append(e)
    through = {}
    for alpha in (0.0, 1.0, 2.0, 2.2):
        c = form ** (-alpha / 2)
        c = c / c.mean()
        tot = np.zeros(n_f)
        for f in np.flatnonzero(degree >= 2):
            ce = c[nbrs[f]]
            s = ce[:, None] + ce[None, :]
            tot[f] = ((ce[:, None] * ce[None, :] / s).sum() - (ce / 2).sum()) / 2
        per_bin = np.array([tot[fbin == k].mean() for k in range(nb)])
        through[f"{alpha:g}"] = dict(mean_per_bin=per_bin.tolist(), slope=slope(mid, per_bin, count))
    out["through_conductance"] = through

    for label, name in NAMES.items():
        paths = sorted(glob.glob(os.path.join(a.ckpt_dir, f"{label}_lam*_s*.npz")))
        acc = {k: 0.0 for k in ("top1", "top1_null", "topk", "topk_null")}
        moved = []
        for path in paths:
            d = np.load(path)
            params = {k: jnp.asarray(v) for k, v in d.items() if not k.startswith("meta_")}
            p = probs(params, int(d["meta_k"]), fit)
            top = np.argsort(-p, 1)[:, :a.top]
            w = np.take_along_axis(p, top, 1)
            w = w / w.sum(1, keepdims=True)
            one = np.ones((len(fit), 1))
            acc["top1"] = acc["top1"] + per_item(top[:, :1], one, true_fit) / len(paths)
            acc["top1_null"] = acc["top1_null"] + per_item(top[:, :1], one, shuffled) / len(paths)
            acc["topk"] = acc["topk"] + per_item(top, w, true_fit) / len(paths)
            acc["topk_null"] = acc["topk_null"] + per_item(top, w, shuffled) / len(paths)
            moved.append(float((top[:, 0] != true_fit).mean()))
        out["models"].append(dict(label=label, name=name, seeds=len(paths),
                                  top_folder_wrong=float(np.mean(moved)),
                                  top1=summarize(acc["top1"], acc["top1_null"]),
                                  topk=summarize(acc["topk"], acc["topk_null"])))
        print(f"done: {name}", flush=True)
    json.dump(out, open(a.out, "w"), indent=1)

    ci = lambda r: f"{r['value']:+.2f} [{r['ci95'][0]:+.2f}, {r['ci95'][1]:+.2f}]"
    hdr = " | ".join(f"{edges[k]}-{edges[k + 1] - 1}" for k in range(nb))
    print(f"\n| Degree n | {hdr} |")
    print("| --- |" + " --- |" * nb)
    print("| folders | " + " | ".join(f"{int(c)}" for c in count) + " |")
    print("| mean degree | " + " | ".join(f"{m:.1f}" for m in mid) + " |")
    print("| neighbour pairs, mean | " + " | ".join(f"{m:.0f}" for m in mean_pairs) + " |")
    print("| all tree routes through, mean | " + " | ".join(f"{m:.3g}" for m in mean_routes) + " |")
    for m in out["models"]:
        for key in ("top1", "topk"):
            e = m[key]
            print(f"| {m['name']}, {key}: crossings per folder per 1,000 items | "
                  + " | ".join(f"{1000 * v:.3f}" for v in e["rate_per_folder"]) + " |")
            print(f"| {m['name']}, {key}: shuffled | "
                  + " | ".join(f"{1000 * v:.3f}" for v in e["shuffled_rate_per_folder"]) + " |")
    print(f"\nslope of neighbour pairs {out['slope_of_neighbour_pairs']:+.2f}, of all tree routes "
          f"{out['slope_of_tree_routes']:+.2f}")
    print("\n| Model | Routes from | d: raw rate per folder | Per neighbour pair | Per tree route | "
          "Against shuffled | Implied exponent 2 - d |")
    print("| --- |" + " --- |" * 6)
    for m in out["models"]:
        for key in ("top1", "topk"):
            e = m[key]
            print(f"| {m['name']} | {key} | {ci(e['d_raw'])} | {ci(e['per_neighbour_pair'])} | "
                  f"{ci(e['per_tree_route'])} | {ci(e['against_shuffled'])} | "
                  f"{2 - e['d_raw']['value']:.2f} |")
    print("\nConductance through a folder summed over neighbour pairs, slope against ln n: "
          + ", ".join(f"alpha {k}: {v['slope']:+.2f}" for k, v in through.items()))


if __name__ == "__main__":
    main()
