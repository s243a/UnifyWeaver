#!/usr/bin/env python3
"""How often each soft target ranks the true folder first or in its top 10.

No training and no encoder: a target depends only on the true folder and
the tree. This checks, before any training run, whether a target is one
that a student should be asked to match (dot's review of the unfreezing
plan, Dec 19). Targets, each a distribution over folders for true folder
s:

  hop            softmax(-hops(s, f) / T), the sweeps' teacher (T = 1)
  absorption     g (L + G)^-1 e_s: the leaky solve on the folder tree with
                 the re-ranker's uniform-leak setting (edge conductance
                 form^(-alpha/2), alpha = 2; uniform leak, mean lam = 3)
  absorption x degree^0.25
                 the same times the degree prior the re-ranker found
                 (gamma 0.25 on split seed 1), renormalized
  absorption x (1 + items)^0.25
                 the same with a prior on training items per folder
                 instead of degree

For each test item of the split it reports: whether the true folder is
the target's top folder, whether it is in the top 10, the target's mass
on the true folder, its rank, and, where the true folder is not on top,
how much bigger (in degree or items) the folder that beat it is.
"""
import argparse
import json

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from build_data import load_nouns, subtree
from sweep import hop_table, split_indices
from teacher_spread import laplacian


def tree_from_wordnet(path, root):
    syn = load_nouns(path)
    nodes, kids = subtree(syn, root)
    folders = [n for n in nodes if n in kids]
    leaves = [n for n in nodes if n not in kids]
    row = {f: i for i, f in enumerate(folders)}
    parent = np.full(len(folders), -1, dtype=np.int32)
    depth = np.zeros(len(folders), dtype=np.int32)
    for f in folders[1:]:
        parent[row[f]] = row[syn[f][2][0]]
        depth[row[f]] = depth[parent[row[f]]] + 1
    true_folder = np.array([row[syn[q][2][0]] for q in leaves], dtype=np.int32)
    return parent, depth, true_folder


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", help="a fixture .npz (tree arrays only are used)")
    ap.add_argument("--wordnet-noun", help="or build the tree from data.noun")
    ap.add_argument("--root", default="00003553")
    ap.add_argument("--split-seed", type=int, default=2)
    ap.add_argument("--tau", type=float, default=1.0)
    ap.add_argument("--alpha", type=float, default=2.0)
    ap.add_argument("--lam", type=float, default=3.0)
    ap.add_argument("--prior-gamma", type=float, default=0.25)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    if a.data:
        z = np.load(a.data)
        parent, depth, true_folder = z["parent"], z["depth"], z["true_folder"]
    else:
        parent, depth, true_folder = tree_from_wordnet(a.wordnet_noun, a.root)
    n_f = len(parent)
    tr, _, te = split_indices(len(true_folder), a.split_seed)
    g_te = true_folder[te]

    degree = (np.bincount(parent[1:], minlength=n_f) + (parent >= 0)).astype(float)
    items = np.bincount(true_folder[tr], minlength=n_f).astype(float)   # training items only
    child = np.arange(1, n_f)
    form = (degree[child] ** 2 + degree[parent[1:]] ** 2) / np.mean(degree ** 2)
    c = form ** (-a.alpha / 2)
    leak = np.full(n_f, a.lam)
    lu = spla.splu((laplacian(parent, c / c.mean()) + sp.diags(leak)).tocsc())

    sources = np.unique(g_te)
    hops = np.asarray(hop_table(parent, depth))[sources].astype(np.float64)
    hop_t = np.exp(-(hops - hops.min(1, keepdims=True)) / a.tau)
    hop_t /= hop_t.sum(1, keepdims=True)
    e = np.zeros((n_f, len(sources)))
    e[sources, np.arange(len(sources))] = 1.0
    absorb = (leak[:, None] * lu.solve(e)).T            # rows: P(f | source s); the matrix is symmetric

    def reweight(p, w):
        q = p * w[None, :]
        return q / q.sum(1, keepdims=True)

    targets = {
        "hop": hop_t,
        "absorption": absorb,
        f"absorption x degree^{a.prior_gamma:g}": reweight(absorb, degree ** a.prior_gamma),
        f"absorption x (1 + items)^{a.prior_gamma:g}": reweight(absorb, (1 + items) ** a.prior_gamma),
    }
    pos = {s: i for i, s in enumerate(sources)}
    rows = np.array([pos[s] for s in g_te])
    out = dict(split_seed=a.split_seed, test_items=len(te), distinct_true_folders=len(sources),
               tau=a.tau, alpha=a.alpha, lam=a.lam, prior_gamma=a.prior_gamma,
               row_sums_min=float(absorb.sum(1).min()), row_sums_max=float(absorb.sum(1).max()),
               targets={})
    for name, t in targets.items():
        p = t[rows]                                      # [items, folders]
        own = p[np.arange(len(te)), g_te]
        rank = 1 + (p > own[:, None]).sum(1)
        top = p.argmax(1)
        beat = top != g_te
        out["targets"][name] = dict(
            top1=float((rank == 1).mean()), top10=float((rank <= 10).mean()),
            mass_on_true_mean=float(own.mean()), mass_on_true_median=float(np.median(own)),
            rank_median=float(np.median(rank)), rank_max=int(rank.max()),
            beaten_items=int(beat.sum()),
            winner_degree_ratio_median=(float(np.median(degree[top[beat]] / degree[g_te[beat]]))
                                        if beat.any() else None),
            winner_items_ratio_median=(float(np.median((1 + items[top[beat]]) / (1 + items[g_te[beat]])))
                                       if beat.any() else None),
            winner_hops_median=(float(np.median(np.asarray(hop_table(parent, depth))[g_te[beat], top[beat]]))
                                if beat.any() else None))
        print(f"{name:32s} top1 {out['targets'][name]['top1']:.3f}  "
              f"top10 {out['targets'][name]['top10']:.3f}  "
              f"mass on true {own.mean():.3f} (median {np.median(own):.3f})  "
              f"median rank {np.median(rank):.0f}  beaten {beat.sum()}", flush=True)
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
