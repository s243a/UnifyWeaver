#!/usr/bin/env python3
"""Is the degree exponent of 2 special, and does a folder prior replace it?

See the README's "Is 2 special, and does a folder prior replace the
penalty" plan. Test 1 sweeps a fixed exponent in the leaky re-ranker.
Test 2 fits the softmax model with and without a per-folder prior.
"""
import argparse
import glob
import json
import os

import jax.numpy as jnp
import numpy as np

import model
from build_data import load_nouns
from fresh_split_eval import NAMES, paired, rank_of
from learn_edges import Graph
from softmax_features import fit
from sweep import split_indices
from teacher_spread import gloss_similarity
from tree_two_pass import tree_sum

HITS = (10, 50, 120)
ALPHAS = (0.0, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--ckpt-dir", required=True)
    ap.add_argument("--split-seed", type=int, required=True)
    ap.add_argument("--wordnet-noun", required=True)
    ap.add_argument("--softmax", required=True, help="results_softmax_features.json")
    ap.add_argument("--only-label", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--leaks", type=float, nargs="+", default=[100, 30, 10, 3, 1, 0.3])
    ap.add_argument("--softmax-leaks", type=float, nargs="+", default=[10, 3, 1])
    ap.add_argument("--resamples", type=int, default=1000)
    ap.add_argument("--resume", help="an earlier --out file and its log: reuse test 1 and the "
                                     "test 2 search values (two paths)", nargs=2)
    a = ap.parse_args()
    label, name = a.only_label, NAMES[a.only_label]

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
    lap = lambda p, alpha, beta, leak, g="tree": graphs[g].spread(
        np.array([alpha, beta, np.log(leak)]), zero[g], p)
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

    parents = lambda items: [[row[h] for h in syn[str(x)][2] if h in row]
                             for x in z["query_id"][items]]
    g_ho, g_te = z["true_folder"][ho], z["true_folder"][te]
    q_ho = np.zeros((len(ho), n_f), np.float32)
    for i, p in enumerate(parents(ho)):
        q_ho[i, p] = 1.0 / len(p)
    half = len(ho) // 2
    idx = np.random.default_rng(0).integers(0, len(te), (a.resamples, len(te)))
    prior = np.log1p(np.bincount(z["true_folder"][tr], minlength=n_f)).astype(np.float32)

    paths = sorted(glob.glob(os.path.join(a.ckpt_dir, f"{label}_lam*_s*.npz")))
    p_ho, p_te = [], []
    for path in paths:
        d = np.load(path)
        params = {k: jnp.asarray(v) for k, v in d.items() if not k.startswith("meta_")}
        p_ho.append(probs(params, int(d["meta_k"]), ho))
        p_te.append(probs(params, int(d["meta_k"]), te))
    ns = len(paths)
    hits = lambda scores, g: {c: np.mean([rank_of(s, g) <= c for s in scores], 0) for c in HITS}
    mean3 = lambda h: {f"hit@{c}": float(h[c].mean()) for c in HITS}
    none_te = hits(p_te, g_te)
    out = dict(label=label, name=name, seeds=ns, alphas=list(ALPHAS),
               none=dict(held_out=mean3(hits(p_ho, g_ho)), test=mean3(none_te)))

    # ---- test 1: the exponent fixed ----
    t1 = json.load(open(a.resume[0]))["fixed_exponent"] if a.resume else []
    for alpha in ([] if a.resume else ALPHAS):
        grid = {(beta, leak): float(np.mean([(rank_of(lap(p, alpha, beta, leak), g_ho) <= 50).mean()
                                             for p in p_ho]))
                for beta in (0.0, 1.0) for leak in a.leaks}
        beta, leak = max(grid, key=grid.get)
        h_ho = hits([lap(p, alpha, beta, leak) for p in p_ho], g_ho)
        h_te = hits([lap(p, alpha, beta, leak) for p in p_te], g_te)
        t1.append(dict(alpha=alpha, beta=beta, leak=leak, held_out=mean3(h_ho), test=mean3(h_te),
                       test_minus_none={f"hit@{c}": paired(h_te[c], none_te[c], idx) for c in HITS},
                       grid={f"{b:g}, {l:g}": v for (b, l), v in grid.items()}))
        print(f"  test 1 alpha {alpha:g}: beta {beta:g} leak {leak:g} "
              f"held-out {t1[-1]['held_out']}", flush=True)
    out["fixed_exponent"] = t1
    json.dump(out, open(a.out, "w"), indent=1)

    # ---- test 2: the softmax model with and without a prior ----
    stud_ho, stud_te = [lg(p) for p in p_ho], [lg(p) for p in p_te]
    prior_rows = lambda n: np.broadcast_to(prior, (n, n_f))
    q_a, q_all = np.concatenate([q_ho[:half]] * ns), np.concatenate([q_ho] * ns)

    def design(per_seed, sl):
        """per_seed: list over features of list over seeds of [items, F]; rows sl of each seed."""
        return np.stack([np.concatenate([s[sl] for s in f]) for f in per_seed], -1)

    def std(x, mu=None, sd=None):
        if mu is None:
            mu, sd = x.mean((0, 1)), x.std((0, 1))
        x -= mu.astype(x.dtype)                     # in place: the full design is about 1 GB
        x /= sd.astype(x.dtype)
        return x, mu, sd

    def second_half(feats):
        xa, mu, sd = std(design(feats, slice(0, half)))
        w, _ = fit(xa, q_a)
        del xa
        return float(np.mean([(rank_of(std(np.stack([f[s][half:] for f in feats], -1), mu, sd)[0] @ w,
                                       g_ho[half:]) <= 50).mean() for s in range(ns)]))

    def final(feats, tfeats, names):
        x, mu, sd = std(design(feats, slice(None)))
        w, gi = fit(x, q_all)
        del x
        sc = [std(np.stack([f[s] for f in tfeats], -1), mu, sd)[0] @ w for s in range(ns)]
        return sc, dict(weights_per_unit_log=dict(zip(names, (w / sd).tolist())), grad_inf=gi)

    pr_ho = [prior_rows(len(ho))] * ns
    pr_te = [prior_rows(len(te))] * ns
    search = {"student + laplace": {}, "student + laplace + prior": {}}
    if a.resume:
        import re
        for line in open(a.resume[1]):
            m = re.match(r"\s*test 2 alpha (\S+) leak (\S+): (\S+) (\S+)", line)
            if m:
                key = (float(m[1]), float(m[2]))
                search["student + laplace"][key] = float(m[3])
                search["student + laplace + prior"][key] = float(m[4])
        assert len(search["student + laplace"]) == len(ALPHAS) * len(a.softmax_leaks)
    for alpha in ([] if a.resume else ALPHAS):
        for leak in a.softmax_leaks:
            l_ho = [lg(lap(p, alpha, 0.0, leak)) for p in p_ho]
            search["student + laplace"][(alpha, leak)] = second_half([stud_ho, l_ho])
            search["student + laplace + prior"][(alpha, leak)] = second_half([stud_ho, l_ho, pr_ho])
            print(f"  test 2 alpha {alpha:g} leak {leak:g}: "
                  f"{search['student + laplace'][(alpha, leak)]:.4f} "
                  f"{search['student + laplace + prior'][(alpha, leak)]:.4f}", flush=True)
    order = [(al, lk) for al in ALPHAS for lk in a.softmax_leaks]     # smaller alpha, larger leak first
    scores, t2 = {}, {}
    for arm, grid in search.items():
        best = next(k for k in order if grid[k] == max(grid.values()))
        l_ho = [lg(lap(p, best[0], 0.0, best[1])) for p in p_ho]
        l_te = [lg(lap(p, best[0], 0.0, best[1])) for p in p_te]
        with_prior = arm.endswith("prior")
        names = ["student", "laplace"] + (["prior"] if with_prior else [])
        scores[arm], info = final([stud_ho, l_ho] + ([pr_ho] if with_prior else []),
                                  [stud_te, l_te] + ([pr_te] if with_prior else []), names)
        t2[arm] = dict(alpha=best[0], leak=best[1], second_half_hit50=grid[best], **info,
                       best_per_alpha={f"{al:g}": max(grid[(al, lk)] for lk in a.softmax_leaks)
                                       for al in ALPHAS},
                       search={f"{al:g}, {lk:g}": v for (al, lk), v in grid.items()})

    # the combined softmax as chosen before, and the same with the prior added
    comb = next(m for m in json.load(open(a.softmax))["models"] if m["label"] == label)
    st = comb["variants"]["student + hop + laplace"]["setting"]
    h_ho, h_te = [lg(hop(p)) for p in p_ho], [lg(hop(p)) for p in p_te]
    c_ho = [lg(lap(p, 1.0, 1.0, st["leak"], st["graph"])) for p in p_ho]
    c_te = [lg(lap(p, 1.0, 1.0, st["leak"], st["graph"])) for p in p_te]
    scores["combined"], info = final([stud_ho, h_ho, c_ho], [stud_te, h_te, c_te],
                                     ["student", "hop", "laplace"])
    t2["combined"] = dict(setting=st, **info)
    scores["combined + prior"], info = final([stud_ho, h_ho, c_ho, pr_ho],
                                             [stud_te, h_te, c_te, pr_te],
                                             ["student", "hop", "laplace", "prior"])
    t2["combined + prior"] = dict(setting=st, **info)
    scores["student + prior"], info = final([stud_ho, pr_ho], [stud_te, pr_te], ["student", "prior"])
    t2["student + prior"] = info

    h = {n: hits(sc, g_te) for n, sc in scores.items()}
    for n in scores:
        t2[n]["test"] = mean3(h[n])
        t2[n]["minus_none"] = {f"hit@{c}": paired(h[n][c], none_te[c], idx) for c in HITS}
        t2[n]["minus_combined"] = {f"hit@{c}": paired(h[n][c], h["combined"][c], idx) for c in HITS}
    out["softmax"] = t2
    json.dump(out, open(a.out, "w"), indent=1)
    print(f"done: {name}", flush=True)


if __name__ == "__main__":
    main()
