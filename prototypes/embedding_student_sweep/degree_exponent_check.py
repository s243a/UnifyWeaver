#!/usr/bin/env python3
"""Is the degree exponent near 2 because of splitting times specificity?

See the README's "Why the degree exponent is near 2" plan.

  T(u -> v) = sum_i p_i(u) [true_i = v] / sum_i p_i(u)
  S(p)      = sum over children v of p of T(p -> v)

S against the number of child folders n: slope 0 means splitting alone
(per child n^-1), slope -1 means a second factor (per child n^-2).
"""
import argparse
import glob
import json
import os

import jax.numpy as jnp
import numpy as np

import model
from fresh_split_eval import NAMES
from sweep import split_indices


def slope(x, y, w):
    """Weighted least-squares slope of ln y on ln x; bins with y = 0 are dropped."""
    ok = (y > 0) & (w > 0)
    if ok.sum() < 3:
        return float("nan")
    lx, ly, w = np.log(x[ok]), np.log(y[ok]), w[ok]
    mx, my = np.average(lx, weights=w), np.average(ly, weights=w)
    return float((w * (lx - mx) * (ly - my)).sum() / (w * (lx - mx) ** 2).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--ckpt-dir", required=True)
    ap.add_argument("--split-seed", type=int, required=True)
    ap.add_argument("--reserve", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--bins", type=int, default=8)
    ap.add_argument("--resamples", type=int, default=1000)
    a = ap.parse_args()

    z = np.load(a.data)
    parent = z["parent"]
    n_f = len(parent)
    tr, ho, te = split_indices(len(z["q_vec"]), a.split_seed)
    fit = tr[:a.reserve]
    title = jnp.asarray(z["title_vec"])
    true_fit = z["true_folder"][fit]
    n_child = np.bincount(parent[1:], minlength=n_f)
    degree = n_child + (parent >= 0)
    has_parent = parent >= 0
    par_safe = np.where(has_parent, parent, 0)
    child = np.arange(1, n_f)

    parents = np.flatnonzero(n_child >= 2)
    edges_n = np.unique(np.round(np.logspace(np.log10(2), np.log10(n_child.max() + 1),
                                             a.bins + 1)).astype(int))
    p_bin = np.clip(np.searchsorted(edges_n, n_child[parents], side="right") - 1, 0,
                    len(edges_n) - 2)
    c_ok = np.flatnonzero(n_child[par_safe[child]] >= 2)          # children whose parent has >= 2
    c_bin = np.clip(np.searchsorted(edges_n, n_child[parent[child[c_ok]]], side="right") - 1, 0,
                    len(edges_n) - 2)
    nb = len(edges_n) - 1
    form = np.sqrt((degree[child] ** 2 + degree[parent[1:]] ** 2) / 2)
    edges_f = np.unique(np.round(np.logspace(np.log10(form.min()), np.log10(form.max() + 1),
                                             a.bins + 1), 2))
    f_bin = np.clip(np.searchsorted(edges_f, form, side="right") - 1, 0, len(edges_f) - 2)
    nfb = len(edges_f) - 1

    def probs(params, k, items):
        s = np.concatenate([np.asarray(model.logits(params, z["q_vec"][items][i:i + 512], title, k))
                            for i in range(0, len(items), 512)]).astype(np.float64)
        p = np.exp(s - s.max(1, keepdims=True))
        return p / p.sum(1, keepdims=True)

    rows = np.arange(len(fit))
    true_par = par_safe[true_fit]

    def per_item(p):
        """Per item and bin: numerators and denominators of S, U and the per-edge T."""
        # S: weight at the true folder's parent counts (true is a child of that parent)
        s_num = np.zeros((len(fit), nb))
        ok = has_parent[true_fit] & (n_child[true_par] >= 2)
        b = np.clip(np.searchsorted(edges_n, n_child[true_par], side="right") - 1, 0, nb - 1)
        s_num[rows[ok], b[ok]] = p[rows[ok], true_par[ok]]
        s_den = np.stack([p[:, parents[p_bin == k]].sum(1) for k in range(nb)], 1)
        # U: weight at the true folder's children (true is their parent), binned by the true folder's n
        u_num = np.zeros((len(fit), nb))
        kids = p * (par_safe[None, :] == true_fit[:, None]) * has_parent[None, :]
        ok = n_child[true_fit] >= 2
        b = np.clip(np.searchsorted(edges_n, n_child[true_fit], side="right") - 1, 0, nb - 1)
        u_num[rows[ok], b[ok]] = kids.sum(1)[ok]
        u_den = np.stack([p[:, child[c_ok][c_bin == k]].sum(1) for k in range(nb)], 1)
        # per edge, both directions: numerator from the edge(s) touching the true folder
        e_num = np.zeros((len(fit), nfb))
        ok = has_parent[true_fit]                                   # down: weight at parent -> true
        np.add.at(e_num, (rows[ok], f_bin[true_fit[ok] - 1]), p[rows[ok], true_par[ok]])
        for k in range(nfb):                                        # up: weight at children -> true
            e_num[:, k] += (kids[:, child[f_bin == k]]).sum(1)
        # denominator: each edge contributes the weight at both of its ends
        e_den = np.stack([p[:, child[f_bin == k]].sum(1) + p[:, parent[child[f_bin == k]]].sum(1)
                          for k in range(nfb)], 1)
        return s_num, s_den, u_num, u_den, e_num, e_den

    mid_n = np.array([np.average(n_child[parents[p_bin == k]]) if (p_bin == k).any() else np.nan
                      for k in range(nb)])
    cnt_n = np.array([(p_bin == k).sum() for k in range(nb)])
    cnt_c = np.array([(c_bin == k).sum() for k in range(nb)])
    mid_f = np.array([form[f_bin == k].mean() if (f_bin == k).any() else np.nan for k in range(nfb)])
    cnt_f = np.array([(f_bin == k).sum() for k in range(nfb)])
    rng = np.random.default_rng(0)
    boot = rng.integers(0, len(fit), (a.resamples, len(fit)))

    out = dict(split_seed=a.split_seed, fit_items=len(fit), bin_edges_n=edges_n.tolist(),
               bin_mean_n=mid_n.tolist(), parents_per_bin=cnt_n.tolist(),
               bin_edges_form=edges_f.tolist(), bin_mean_form=mid_f.tolist(), models=[])

    # structure only: share of the items at p or its children that sit in the children
    tf = z["true_folder"][tr]
    at = np.bincount(tf, minlength=n_f).astype(float)
    kids_items = np.bincount(parent[1:], weights=at[1:], minlength=n_f)
    num = np.array([kids_items[parents[p_bin == k]].sum() for k in range(nb)])
    den = np.array([(kids_items + at)[parents[p_bin == k]].sum() for k in range(nb)])
    share = num / np.maximum(den, 1e-30)
    out["structure_only"] = dict(items=len(tr), share_in_children=share.tolist(),
                                 items_in_neighbourhood=den.tolist(),
                                 slope=slope(mid_n, share, den))

    for label, name in NAMES.items():
        paths = sorted(glob.glob(os.path.join(a.ckpt_dir, f"{label}_lam*_s*.npz")))
        acc = None
        for path in paths:
            d = np.load(path)
            params = {k: jnp.asarray(v) for k, v in d.items() if not k.startswith("meta_")}
            parts = per_item(probs(params, int(d["meta_k"]), fit))
            acc = parts if acc is None else [x + y for x, y in zip(acc, parts)]
        s_num, s_den, u_num, u_den, e_num, e_den = acc

        def summary(num, den, mid, per_child_div=None):
            y = num.sum(0) / np.maximum(den.sum(0), 1e-30)
            w = den.sum(0)
            bs = np.array([slope(mid, num[ix].sum(0) / np.maximum(den[ix].sum(0), 1e-30),
                                 den[ix].sum(0)) for ix in boot])
            res = dict(share=y.tolist(), weight=w.tolist(), slope=slope(mid, y, w),
                       slope_ci95=np.nanpercentile(bs, [2.5, 97.5]).tolist())
            if per_child_div is not None:
                yc = y / per_child_div
                res["per_child"] = yc.tolist()
                res["per_child_slope"] = slope(mid, yc, w)
            return res
        entry = dict(label=label, name=name, seeds=len(paths),
                     to_children=summary(s_num, s_den, mid_n, mid_n),
                     to_parent=summary(u_num, u_den, mid_n),
                     per_edge=summary(e_num, e_den, mid_f))
        out["models"].append(entry)
        print(f"done: {name}", flush=True)
    json.dump(out, open(a.out, "w"), indent=1)

    ci = lambda r: f"{r['slope']:+.2f} [{r['slope_ci95'][0]:+.2f}, {r['slope_ci95'][1]:+.2f}]"
    print(f"\nStructure only ({len(tr)} training items): share of the items at a parent or its "
          f"children that sit in the children, by n; slope {out['structure_only']['slope']:+.2f}\n")
    hdr = " | ".join(f"{edges_n[k]}-{edges_n[k + 1] - 1}" for k in range(nb))
    print(f"| | {hdr} |")
    print("| --- |" + " --- |" * nb)
    print("| parents | " + " | ".join(str(c) for c in cnt_n) + " |")
    print("| mean n | " + " | ".join(f"{m:.1f}" for m in mid_n) + " |")
    print("| structure only, share in children, % | "
          + " | ".join(f"{100 * s:.1f}" for s in out["structure_only"]["share_in_children"]) + " |")
    for m in out["models"]:
        print(f"| {m['name']}: S, % | " + " | ".join(f"{100 * s:.2f}" for s in m["to_children"]["share"]) + " |")
        print(f"| {m['name']}: per child, % | "
              + " | ".join(f"{100 * s:.3f}" for s in m["to_children"]["per_child"]) + " |")
        print(f"| {m['name']}: U (to parent), % | "
              + " | ".join(f"{100 * s:.2f}" for s in m["to_parent"]["share"]) + " |")
    print("\n| Model | Slope of S (to children, total) | Per child (S/n) | Slope of U (to parent) | "
          "Per edge against sqrt((n_u² + n_v²)/2) |")
    print("| --- | --- | --- | --- | --- |")
    for m in out["models"]:
        print(f"| {m['name']} | {ci(m['to_children'])} | {m['to_children']['per_child_slope']:+.2f} | "
              f"{ci(m['to_parent'])} | {ci(m['per_edge'])} |")
    print("\nPer edge, by degree form (edges per bin: " + ", ".join(str(c) for c in cnt_f) + "):\n")
    print("| | " + " | ".join(f"{m:.1f}" for m in mid_f) + " |")
    print("| --- |" + " --- |" * nfb)
    for m in out["models"]:
        print(f"| {m['name']}, T, % | " + " | ".join(f"{100 * s:.3f}" for s in m["per_edge"]["share"]) + " |")


if __name__ == "__main__":
    main()
