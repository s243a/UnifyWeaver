#!/usr/bin/env python3
"""Two checks on the hop re-ranker's kernel, softmax(-hops / T), on the tree.

1. Degrees. With unit edges and a leak of (1 - r)(1/r - (d - 1)) at a
   node with d neighbours, r = exp(-1/T), the solution of
   (L + diag(leak)) v = e_s is proportional to r^hops(s, .) for every
   source s: each other node has one neighbour a hop closer and d - 1 a
   hop farther. The leak is negative when d > 1 + 1/r. This counts those
   nodes per temperature and checks the identity numerically.

2. Two passes. The re-ranked score is
       score'(f) = sum_f' q(f') r^hops(f', f) / Z(f'),
       Z(f')     = sum_f r^hops(f', f).
   On a tree a sum of w(x) r^hops(x, f) over all x needs one pass up
   (each node's subtree) and one pass down (the rest, through the
   parent), with no all-pairs table. Run once with w = 1 for Z and once
   with w = q / Z. The result is compared with the dense kernel the
   re-ranker has used so far, and timed against it and against a sparse
   direct solve of the exact-leak system.
"""
import argparse
import glob
import json
import os
import time

import jax.numpy as jnp
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

import model
from sweep import hop_table, split_indices
from teacher_spread import laplacian, teacher_rows


def tree_sum(w, parent, levels, r):
    """out[b, f] = sum_x w[b, x] r^hops(x, f). w is [batch, folders]."""
    down = w.T.copy()                                  # [folders, batch]
    for idx in levels[:0:-1]:                          # deepest level first
        np.add.at(down, parent[idx], r * down[idx])
    total = down.copy()
    for idx in levels[1:]:                             # root's children first
        p = parent[idx]
        total[idx] = down[idx] + r * (total[p] - r * down[idx])
    return total.T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--ckpt", required=True, help="one checkpoint, for real student scores")
    ap.add_argument("--split-seed", type=int, default=1)
    ap.add_argument("--temperatures", type=float, nargs="+", default=[0.25, 0.35, 0.5, 0.7, 1.0])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    z = np.load(a.data)
    parent, depth = z["parent"], z["depth"]
    n_f = len(parent)
    degree = np.bincount(parent[1:], minlength=n_f) + (parent >= 0)
    levels = [np.flatnonzero(depth == d) for d in range(depth.max() + 1)]
    lap = laplacian(parent)

    te = split_indices(len(z["q_vec"]), a.split_seed)[2]
    d = np.load(a.ckpt)
    params = {k: jnp.asarray(v) for k, v in d.items() if not k.startswith("meta_")}
    title = jnp.asarray(z["title_vec"])
    s = np.concatenate([np.asarray(model.logits(params, z["q_vec"][te][i:i + 512], title,
                                                int(d["meta_k"])))
                        for i in range(0, len(te), 512)]).astype(np.float64)
    q = np.exp(s - s.max(1, keepdims=True))
    q /= q.sum(1, keepdims=True)

    t0 = time.perf_counter()
    hops = hop_table(parent, depth)
    hop_secs = time.perf_counter() - t0
    out = dict(folders=n_f, test_items=len(te), max_degree=int(degree.max()),
               degree_percentiles=dict(zip(["50", "90", "99"],
                                           np.percentile(degree, [50, 90, 99]).tolist())),
               hop_table_secs=hop_secs, rows=[])
    for t in a.temperatures:
        r = float(np.exp(-1.0 / t))
        limit = int(np.floor(1 + 1 / r))
        leak = (1 - r) * (1 / r - (degree - 1))
        over = degree > 1 + 1 / r

        # the identity, with the leak as given (negative where over the limit)
        lu = spla.splu((lap + sp.diags(leak)).tocsc())
        src = np.random.default_rng(0).choice(n_f, 20, replace=False)
        rhs = np.zeros((n_f, len(src)))
        rhs[src, np.arange(len(src))] = 1.0
        v = lu.solve(rhs).T
        want = r ** hops[src].astype(np.float64)
        identity_err = float(np.abs(v / v[np.arange(len(src)), src][:, None] - want).max())

        # dense kernel, as used so far
        t0 = time.perf_counter()
        kern = teacher_rows(hops.astype(np.int64), t)
        kern_secs = time.perf_counter() - t0
        t0 = time.perf_counter()
        dense = q @ kern
        dense_secs = time.perf_counter() - t0

        # two passes
        t0 = time.perf_counter()
        zsum = tree_sum(np.ones((1, n_f)), parent, levels, r)[0]
        two = tree_sum(q / zsum, parent, levels, r)
        two_secs = time.perf_counter() - t0

        # Sparse direct solve of the exact-leak system. v_s = c r^hops(s, .) with
        # c = 1 / ((1 - r)(1/r + 1)) for every source, so one solve with the
        # right-hand side q / Z gives the re-ranked scores times c.
        t0 = time.perf_counter()
        lu = spla.splu((lap + sp.diags(leak)).tocsc())
        x = lu.solve((q / zsum).T).T * ((1 - r) * (1 / r + 1))
        solve_secs = time.perf_counter() - t0

        g = z["true_folder"][te]
        rank = lambda sc: 1 + (sc > sc[np.arange(len(g)), g][:, None]).sum(1)
        out["rows"].append(dict(
            temperature=t, kept_per_hop=r, largest_degree_with_nonnegative_leak=limit,
            nodes_over_limit=int(over.sum()), share_over_limit=float(over.mean()),
            exact_leak_identity_max_error=identity_err,
            sparse_solve_max_abs_difference=float(np.abs(x - dense).max()),
            two_pass_max_abs_difference=float(np.abs(two - dense).max()),
            two_pass_same_true_rank=bool((rank(two) == rank(dense)).all()),
            dense_kernel_build_secs=kern_secs, dense_apply_secs=dense_secs,
            two_pass_secs=two_secs, sparse_direct_solve_secs=solve_secs))
    json.dump(out, open(a.out, "w"), indent=1)

    print(f"{n_f} folders, {len(te)} test items. Largest degree {out['max_degree']}; "
          f"degree percentiles 50/90/99: "
          + " / ".join(f"{v:g}" for v in out["degree_percentiles"].values())
          + f". All-pairs hop table: {hop_secs:.1f} s.\n")
    print("| Temperature | Kept per hop | Largest degree with a nonnegative leak | "
          "Nodes over it | Share | Exact-leak solve vs r^hops, max error | "
          "Two-pass vs dense kernel, max difference | Same rank for every item | "
          "Sparse solve vs dense, max difference | "
          "Dense: build kernel, s | Dense: apply, s | Two passes, s | Sparse direct solve, s |")
    print("| --- |" + " --- |" * 12)
    for r in out["rows"]:
        print(f"| {r['temperature']:g} | {r['kept_per_hop']:.3f} | "
              f"{r['largest_degree_with_nonnegative_leak']} | {r['nodes_over_limit']} | "
              f"{100 * r['share_over_limit']:.1f}% | {r['exact_leak_identity_max_error']:.1e} | "
              f"{r['two_pass_max_abs_difference']:.1e} | "
              f"{'yes' if r['two_pass_same_true_rank'] else 'no'} | "
              f"{r['sparse_solve_max_abs_difference']:.1e} | "
              f"{r['dense_kernel_build_secs']:.2f} | {r['dense_apply_secs']:.2f} | "
              f"{r['two_pass_secs']:.2f} | {r['sparse_direct_solve_secs']:.2f} |")


if __name__ == "__main__":
    main()
