#!/usr/bin/env python3
"""A leak that grows with a folder's degree: leak(f) = lam n_f^gamma / mean(n^gamma).

See the README's "A leak that grows with degree" plan.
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
ALPHAS = (0.0, 0.6, 1.0, 1.3, 2.0)
GAMMAS = (-1.0, 0.0, 0.5, 1.0, 1.5, 2.0)
LAMS = (30.0, 10.0, 3.0, 1.0, 0.3)


def slope(x, y):
    xc = x - x.mean()
    return float((xc * (y - y.mean())).sum() / (xc ** 2).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--ckpt-dir", required=True)
    ap.add_argument("--split-seed", type=int, required=True)
    ap.add_argument("--softmax", required=True, help="results_softmax_features.json")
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
        c = c / c.mean()
        leak = degree ** gamma
        leak = lam * leak / leak.mean()
        return c, leak, spla.splu((laplacian(parent, c) + sp.diags(leak)).tocsc())

    def spread(net, p):
        return net[1] * net[2].solve(np.asarray(p, float).T).T

    def hop_slope(net):
        c, leak, lu = net
        v = np.concatenate([lu.solve(np.eye(n_f)[:, i:i + 512]) for i in range(0, n_f, 512)], 1)
        u = np.concatenate([child, parent[1:]])
        w = np.concatenate([parent[1:], child])
        factor = v[w, u] / np.diag(v)[u]
        ln_edge = 0.5 * np.log(degree[u] ** 2 + degree[w] ** 2)
        csum = np.bincount(child, c, n_f) + np.bincount(parent[1:], c, n_f)
        est = np.concatenate([c, c]) / (leak[w] + csum[w])
        return dict(per_hop_factor=slope(ln_edge, np.log(factor)),
                    conductance_alone=slope(ln_edge, np.log(np.concatenate([c, c]))),
                    estimate=slope(ln_edge, np.log(est)),
                    against_entered_degree=slope(np.log(degree[w]), np.log(factor)))

    def probs(params, k, items):
        s = np.concatenate([np.asarray(model.logits(params, z["q_vec"][items][i:i + 512], title, k))
                            for i in range(0, len(items), 512)]).astype(np.float64)
        p = np.exp(s - s.max(1, keepdims=True))
        return p / p.sum(1, keepdims=True)

    comb = {m["label"]: m for m in json.load(open(a.softmax))["models"]}
    out = dict(split_seed=a.split_seed, alphas=ALPHAS, gammas=GAMMAS, lams=LAMS, models=[])
    for label, name in NAMES.items():
        paths = sorted(glob.glob(os.path.join(a.ckpt_dir, f"{label}_lam*_s*.npz")))
        p_ho, p_te = [], []
        for path in paths:
            d = np.load(path)
            params = {k: jnp.asarray(v) for k, v in d.items() if not k.startswith("meta_")}
            p_ho.append(probs(params, int(d["meta_k"]), ho))
            p_te.append(probs(params, int(d["meta_k"]), te))
        held = {}
        for al in ALPHAS:
            for ga in GAMMAS:
                for lam in LAMS:
                    net = network(al, ga, lam)
                    held[(al, ga, lam)] = float(np.mean(
                        [(rank_of(spread(net, p), g_ho) <= 50).mean() for p in p_ho]))
            print(f"  {label} alpha {al:g}: " + ", ".join(
                f"{ga:g}: {max(held[(al, ga, lam)] for lam in LAMS):.4f}" for ga in GAMMAS),
                flush=True)
        # ties: gamma 0 first, then smaller alpha, then larger leak
        order = sorted(held, key=lambda k: (k[1] != 0, k[0], -k[2]))
        best = next(k for k in order if held[k] == max(held.values()))
        uniform = {k: v for k, v in held.items() if k[1] == 0}
        best0 = next(k for k in order if k in uniform and held[k] == max(uniform.values()))
        hits = lambda sc, g: {c: np.mean([rank_of(s, g) <= c for s in sc], 0) for c in HITS}
        mean3 = lambda h: {f"hit@{c}": float(h[c].mean()) for c in HITS}
        none_te = hits(p_te, g_te)

        def evaluate(key):
            net = network(*key)
            h = hits([spread(net, p) for p in p_te], g_te)
            return h, dict(alpha=key[0], gamma=key[1], lam=key[2], held_out_hit50=held[key],
                           held_out=mean3(hits([spread(net, p) for p in p_ho], g_ho)),
                           test=mean3(h), slopes=hop_slope(net),
                           minus_none={f"hit@{c}": paired(h[c], none_te[c], idx) for c in HITS})
        h0, e0 = evaluate(best0)
        hb, eb = evaluate(best)
        eb["minus_uniform_leak"] = {f"hit@{c}": paired(hb[c], h0[c], idx) for c in HITS}
        fixed = {}
        for al in (0.6, 1.3):
            sub = {k: v for k, v in held.items() if k[0] == al}
            kb = next(k for k in order if k in sub and held[k] == max(sub.values()))
            k0 = next(k for k in order if k in sub and k[1] == 0
                      and held[k] == max(v for kk, v in sub.items() if kk[1] == 0))
            hk, ek = evaluate(kb)
            hk0, ek0 = evaluate(k0)
            ek["minus_uniform_leak_same_alpha"] = {f"hit@{c}": paired(hk[c], hk0[c], idx)
                                                   for c in HITS}
            fixed[f"{al:g}"] = dict(best=ek, uniform=ek0)
        out["models"].append(dict(
            label=label, name=name, seeds=len(paths), none_test=mean3(none_te),
            combined_softmax_test={k: v["value"] for k, v in
                                   comb[label]["test"]["student + hop + laplace"].items()},
            chosen=eb, uniform_leak=e0, alpha_fixed=fixed,
            held_out_hit50={f"{al:g}": {f"{ga:g}": max(held[(al, ga, lam)] for lam in LAMS)
                                        for ga in GAMMAS} for al in ALPHAS},
            grid={f"{k[0]:g}, {k[1]:g}, {k[2]:g}": v for k, v in held.items()}))
        json.dump(out, open(a.out, "w"), indent=1)
        print(f"done: {name}", flush=True)

    dd = lambda d: (f"{100 * d['minus_ref']:+.1f} [{100 * d['minus_ref_ci95'][0]:+.1f}, "
                    f"{100 * d['minus_ref_ci95'][1]:+.1f}]")
    h3 = lambda d: " / ".join(f"{100 * d[f'hit@{c}']:.1f}" for c in HITS)
    for m in out["models"]:
        print(f"\n**{m['name']}**: held-out hit@50, %, best mean leak per cell\n")
        print("| α \\ γ | " + " | ".join(f"{g:g}" for g in GAMMAS) + " |")
        print("| --- |" + " --- |" * len(GAMMAS))
        for al in ALPHAS:
            print(f"| {al:g} | " + " | ".join(
                f"{100 * m['held_out_hit50'][f'{al:g}'][f'{g:g}']:.2f}" for g in GAMMAS) + " |")
    print("\n| Model | Setting | α, γ, mean leak | Held-out hit@50 | Per-hop slope | Test hit@10 / 50 / 120 | "
          "Minus none @10 | @50 | @120 | Minus uniform leak @10 | @50 | @120 |")
    print("| --- |" + " --- |" * 11)
    for m in out["models"]:
        rows = [("best with uniform leak", m["uniform_leak"], None),
                ("chosen", m["chosen"], m["chosen"]["minus_uniform_leak"])]
        for al, e in m["alpha_fixed"].items():
            rows.append((f"α = {al}, uniform leak", e["uniform"], None))
            rows.append((f"α = {al}, γ free", e["best"], e["best"]["minus_uniform_leak_same_alpha"]))
        for lab, e, ref in rows:
            print(f"| {m['name']} | {lab} | {e['alpha']:g}, {e['gamma']:g}, {e['lam']:g} | "
                  f"{100 * e['held_out_hit50']:.2f} | {e['slopes']['per_hop_factor']:+.2f} | "
                  f"{h3(e['test'])} | " + " | ".join(dd(e["minus_none"][f"hit@{c}"]) for c in HITS)
                  + " | " + (" | ".join(dd(ref[f"hit@{c}"]) for c in HITS) if ref else " | | ") + " |")
        print(f"| {m['name']} | combined softmax (its own run) | | | | {h3(m['combined_softmax_test'])} "
              "| | | | | | |")


if __name__ == "__main__":
    main()
