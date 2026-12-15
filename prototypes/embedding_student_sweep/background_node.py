#!/usr/bin/env python3
"""Two checks of a "fat tail": the recall curve's shape, and a background node.

See the README's "A fat tail and a background node" plan.

Check 1 fits the miss rate 1 - hit@k, k = 1..2048, with
  (a) A exp(-k/kappa)
  (b) A exp(-k/kappa) + B (1 - k/F)        B: items ranked no better than chance
  (c) 1 / (1 + exp(a + b ln k))            log-logistic
  (d) two exponentials + B (1 - k/F)

Check 2 adds a background node to the leaky re-ranker. Folder f gets an
edge of conductance b w_f to it; it has no leak. Eliminating the node
leaves A = L + diag(g + b w) - b w w^T / sum(w), solved with the sparse
factor of the first two terms and one rank-one correction. Scores are
g v as before and still sum to 1.
"""
import argparse
import glob
import json
import os

import jax.numpy as jnp
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.optimize import least_squares

import model
from build_data import load_nouns
from fresh_split_eval import NAMES, paired, rank_of
from sweep import split_indices
from teacher_spread import gloss_similarity, laplacian
from tree_two_pass import tree_sum

HITS = (10, 50, 120)
K_MAX = 2048
FIXED_LEAK = {"h64_k12_sel10": 10.0, "h64_k12_m10only_sel10": 3.0, "h64_k12_m10kl_sel10": 3.0}


def fit_curves(k, miss, n_f):
    """Least-squares fits of miss(k); returns {name: (params, predicted)}."""
    lk = np.log(k)
    forms = {
        "exponential": (lambda p: p[0] * np.exp(-k / p[1]), [0.5, 20.0], ([0, 1e-3], [1, 1e5])),
        "exponential + uniform": (
            lambda p: p[0] * np.exp(-k / p[1]) + p[2] * (1 - k / n_f),
            [0.4, 10.0, 0.1], ([0, 1e-3, 0], [1, 1e5, 1])),
        "log-logistic": (lambda p: 1 / (1 + np.exp(p[0] + p[1] * lk)), [-0.5, 0.6],
                         ([-20, 0], [20, 10])),
        "two exponentials + uniform": (
            lambda p: p[0] * np.exp(-k / p[1]) + p[2] * np.exp(-k / p[3]) + p[4] * (1 - k / n_f),
            [0.3, 3.0, 0.2, 60.0, 0.05], ([0, 1e-3, 0, 1e-3, 0], [1, 1e5, 1, 1e5, 1])),
    }
    out = {}
    for name, (f, x0, bounds) in forms.items():
        r = least_squares(lambda p: f(p) - miss, x0, bounds=bounds)
        out[name] = (r.x, f(r.x))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--ckpt-dir", required=True)
    ap.add_argument("--split-seed", type=int, required=True)
    ap.add_argument("--wordnet-noun", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--leaks", type=float, nargs="+", default=[1, 3, 10, 30])
    ap.add_argument("--background", type=float, nargs="+",
                    default=[0, 0.003, 0.01, 0.03, 0.1, 0.3, 1])
    ap.add_argument("--resamples", type=int, default=1000)
    ap.add_argument("--fit-resamples", type=int, default=300)
    a = ap.parse_args()

    z = np.load(a.data)
    parent, depth = z["parent"], z["depth"]
    n_f = len(parent)
    tr, ho, te = split_indices(len(z["q_vec"]), a.split_seed)
    g_ho, g_te = z["true_folder"][ho], z["true_folder"][te]
    title = jnp.asarray(z["title_vec"])
    idx = np.random.default_rng(0).integers(0, len(te), (a.resamples, len(te)))

    child = np.arange(1, n_f)
    degree = np.bincount(parent[1:], minlength=n_f) + (parent >= 0)
    sim = gloss_similarity(load_nouns(a.wordnet_noun), z["folder_id"], child, parent[1:])
    cond = 1 / (np.sqrt((degree[child] ** 2 + degree[parent[1:]] ** 2) / np.mean(degree ** 2))
                / (0.1 + sim))
    lap = laplacian(parent, cond / cond.mean())
    size = 1.0 + np.bincount(z["true_folder"][tr], minlength=n_f)
    weights = {"even": np.ones(n_f), "by folder size": size / size.mean()}

    def make_spread(g, b, w):
        lu = spla.splu((lap + sp.diags(g + b * w)).tocsc())
        if b == 0:
            return lambda q: g * lu.solve(np.asarray(q, float).T).T
        u = np.sqrt(b / w.sum()) * w
        z0 = lu.solve(u)
        denom = 1.0 - u @ z0
        def spread(q):
            y = lu.solve(np.asarray(q, float).T)                  # [F, B]
            return g * (y + np.outer(z0, (u @ y) / denom)).T
        return spread

    r_hop = float(np.exp(-2.0))
    levels = [np.flatnonzero(depth == d) for d in range(depth.max() + 1)]
    z_hop = tree_sum(np.ones((1, n_f)), parent, levels, r_hop)[0]
    hop = lambda q: tree_sum(np.asarray(q, float) / z_hop, parent, levels, r_hop)

    def probs(params, k, items):
        s = np.concatenate([np.asarray(model.logits(params, z["q_vec"][items][i:i + 512], title, k))
                            for i in range(0, len(items), 512)]).astype(np.float64)
        p = np.exp(s - s.max(1, keepdims=True))
        return p / p.sum(1, keepdims=True)

    k_grid = np.unique(np.concatenate([np.round(np.logspace(0, np.log10(K_MAX), 40)).astype(int),
                                       [10, 50, 120]]))
    out = dict(split_seed=a.split_seed, folders=n_f, k_grid=k_grid.tolist(), models=[])
    spreads = {(g, b): make_spread(g, b, weights["by folder size"])
               for g in a.leaks for b in a.background}

    for label, name in NAMES.items():
        paths = sorted(glob.glob(os.path.join(a.ckpt_dir, f"{label}_lam*_s*.npz")))
        p_ho, p_te = [], []
        for path in paths:
            d = np.load(path)
            params = {k: jnp.asarray(v) for k, v in d.items() if not k.startswith("meta_")}
            p_ho.append(probs(params, int(d["meta_k"]), ho))
            p_te.append(probs(params, int(d["meta_k"]), te))
        entry = dict(label=label, name=name, seeds=len(paths))

        # the even background node against a larger leak, on one seed's test scores
        g0, b0 = 3.0, 0.3
        even = rank_of(make_spread(g0, b0, weights["even"])(p_te[0]), g_te)
        same = rank_of(make_spread(g0 + b0, 0, weights["even"])(p_te[0]), g_te)
        entry["even_variant_ranks_equal_leak_plus_b"] = bool((even == same).all())
        entry["even_variant_rank_differences"] = int((even != same).sum())

        # ---- check 1: the curve ----
        fixed = make_spread(FIXED_LEAK[label], 0, weights["even"])
        curves = {}
        for rname, fn in (("none", lambda p: p), ("hop kernel, T = 0.5", hop),
                          ("fixed degree x gloss", fixed)):
            ranks = np.stack([rank_of(fn(p), g_te) for p in p_te])          # [seeds, items]
            miss_of = lambda ix: np.array([(ranks[:, ix] > k).mean() for k in k_grid])
            miss = miss_of(np.arange(len(g_te)))
            fits = fit_curves(k_grid.astype(float), miss, n_f)
            rng = np.random.default_rng(0)
            floors = []
            for _ in range(a.fit_resamples):
                m = miss_of(rng.integers(0, len(g_te), len(g_te)))
                floors.append(fit_curves(k_grid.astype(float), m, n_f)["exponential + uniform"][0][2])
            at = lambda arr, k: float(arr[list(k_grid).index(k)])
            curves[rname] = dict(
                miss={str(k): at(miss, k) for k in (1, 10, 50, 120, 2048)},
                beyond_2048=float((ranks > K_MAX).mean()),
                fits={f: dict(params=p.tolist(),
                              rms_error_points=float(100 * np.sqrt(np.mean((pred - miss) ** 2))),
                              error_at_50_points=100 * (at(pred, 50) - at(miss, 50)),
                              error_at_120_points=100 * (at(pred, 120) - at(miss, 120)))
                      for f, (p, pred) in fits.items()},
                uniform_share=dict(value=float(fits["exponential + uniform"][0][2]),
                                   ci95=np.percentile(floors, [2.5, 97.5]).tolist()))
        entry["curves"] = curves

        # ---- check 2: the background node, by folder size ----
        held = {key: float(np.mean([(rank_of(fn(p), g_ho) <= 50).mean() for p in p_ho]))
                for key, fn in spreads.items()}
        best = max(held, key=held.get)
        grounded = max((k for k in held if k[1] == 0), key=held.get)
        hit = lambda key, c: np.mean([rank_of(spreads[key](p), g_te) <= c for p in p_te], 0)
        none_hit = {c: np.mean([rank_of(p, g_te) <= c for p in p_te], 0) for c in HITS}
        b_hit = {c: hit(best, c) for c in HITS}
        g_hit = {c: hit(grounded, c) for c in HITS}
        entry["background"] = dict(
            held_out_hit50={f"{g:g}": {f"{b:g}": held[(g, b)] for b in a.background}
                            for g in a.leaks},
            chosen=dict(leak=best[0], background=best[1]),
            grounded=dict(leak=grounded[0]),
            test={f"hit@{c}": dict(none=float(none_hit[c].mean()),
                                   grounded=paired(g_hit[c], none_hit[c], idx),
                                   chosen=paired(b_hit[c], none_hit[c], idx),
                                   chosen_minus_grounded=paired(b_hit[c], g_hit[c], idx))
                  for c in HITS})
        out["models"].append(entry)
        print(f"done: {name}", flush=True)
    json.dump(out, open(a.out, "w"), indent=1)

    # ---- Markdown ----
    print("\n| Model | Re-ranker | Miss at 10 / 50 / 120 / 2048, % | "
          "RMS error, points: exponential | + uniform | log-logistic | two exp. + uniform | "
          "Uniform share B, % | Error at 50 / 120, exp. + uniform |")
    print("| --- |" + " --- |" * 8)
    for m in out["models"]:
        for rname, c in m["curves"].items():
            f = c["fits"]
            u = c["uniform_share"]
            print(f"| {m['name']} | {rname} | "
                  + " / ".join(f"{100 * c['miss'][k]:.1f}" for k in ("10", "50", "120", "2048"))
                  + " | " + " | ".join(f"{f[n]['rms_error_points']:.2f}" for n in f)
                  + f" | {100 * u['value']:.1f} [{100 * u['ci95'][0]:.1f}, {100 * u['ci95'][1]:.1f}]"
                  + f" | {f['exponential + uniform']['error_at_50_points']:+.1f} / "
                  f"{f['exponential + uniform']['error_at_120_points']:+.1f} |")
    dd = lambda d: f"{100 * d['minus_ref']:+.1f} [{100 * d['minus_ref_ci95'][0]:+.1f}, {100 * d['minus_ref_ci95'][1]:+.1f}]"
    print("\nBackground node, by folder size. Held-out hit@50, %:\n")
    for m in out["models"]:
        b = m["background"]
        print(f"**{m['name']}** (even variant ranks equal to leak g + b: "
              f"{m['even_variant_ranks_equal_leak_plus_b']}, "
              f"{m['even_variant_rank_differences']} items differ)\n")
        print("| Leak | " + " | ".join(f"b = {x:g}" for x in a.background) + " |")
        print("| --- |" + " --- |" * len(a.background))
        for g in a.leaks:
            print(f"| {g:g} | " + " | ".join(f"{100 * b['held_out_hit50'][f'{g:g}'][f'{x:g}']:.1f}"
                                            for x in a.background) + " |")
        print()
    print("| Model | Grounded: leak | With background: leak, b | "
          + " | ".join(f"hit@{c}: grounded minus none | with background minus none | "
                       f"with background minus grounded" for c in HITS) + " |")
    print("| --- | --- | --- |" + " --- |" * (3 * len(HITS)))
    for m in out["models"]:
        b = m["background"]
        print(f"| {m['name']} | {b['grounded']['leak']:g} | {b['chosen']['leak']:g}, "
              f"{b['chosen']['background']:g} | " + " | ".join(
                  f"{dd(b['test'][f'hit@{c}']['grounded'])} | {dd(b['test'][f'hit@{c}']['chosen'])} | "
                  f"{dd(b['test'][f'hit@{c}']['chosen_minus_grounded'])}" for c in HITS) + " |")


if __name__ == "__main__":
    main()
