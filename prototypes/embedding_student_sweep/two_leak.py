#!/usr/bin/env python3
"""A re-ranker that mixes two leaky solves on the degree x gloss network.

See the README's "A two-leak mix" plan. score = (1 - w) short + w long,
each term g (L + g I)^-1 q on the same network with its own leak g.
Leaks and w are chosen on held-out hit@50; test is scored once.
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
from background_node import K_MAX, fit_curves
from build_data import load_nouns
from fresh_split_eval import NAMES, paired, rank_of
from sweep import split_indices
from teacher_spread import gloss_similarity, laplacian
from tree_two_pass import tree_sum

HITS = (10, 50, 120)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--ckpt-dir", required=True)
    ap.add_argument("--split-seed", type=int, required=True)
    ap.add_argument("--wordnet-noun", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--leaks", type=float, nargs="+",
                    default=[0.03, 0.1, 0.3, 1, 3, 10, 30, 100])
    ap.add_argument("--mix", type=float, nargs="+", default=[0.1, 0.2, 0.3, 0.5, 0.7, 0.9])
    ap.add_argument("--resamples", type=int, default=1000)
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
    lus = {g: spla.splu((lap + sp.diags(np.full(n_f, g))).tocsc()) for g in a.leaks}
    solve = lambda g, q: g * lus[g].solve(np.asarray(q, float).T).T

    r_hop = float(np.exp(-2.0))
    levels = [np.flatnonzero(depth == d) for d in range(depth.max() + 1)]
    z_hop = tree_sum(np.ones((1, n_f)), parent, levels, r_hop)[0]
    hop = lambda q: tree_sum(np.asarray(q, float) / z_hop, parent, levels, r_hop)

    def probs(params, k, items):
        s = np.concatenate([np.asarray(model.logits(params, z["q_vec"][items][i:i + 512], title, k))
                            for i in range(0, len(items), 512)]).astype(np.float64)
        p = np.exp(s - s.max(1, keepdims=True))
        return p / p.sum(1, keepdims=True)

    singles = [(g, g, 0.0) for g in a.leaks]
    mixes = [(s, l, w) for s in a.leaks for l in a.leaks if s > l for w in a.mix]
    score = lambda key, q: ((1 - key[2]) * solve(key[0], q) + key[2] * solve(key[1], q)
                            if key[2] else solve(key[0], q))
    k_grid = np.unique(np.concatenate([np.round(np.logspace(0, np.log10(K_MAX), 40)).astype(int),
                                       [10, 50, 120]]))
    out = dict(split_seed=a.split_seed, folders=n_f, leaks=a.leaks, mix=a.mix, models=[])

    for label, name in NAMES.items():
        paths = sorted(glob.glob(os.path.join(a.ckpt_dir, f"{label}_lam*_s*.npz")))
        held = {key: [] for key in singles + mixes}
        p_te = []
        for path in paths:
            d = np.load(path)
            params = {k: jnp.asarray(v) for k, v in d.items() if not k.startswith("meta_")}
            p_ho = probs(params, int(d["meta_k"]), ho)
            p_te.append(probs(params, int(d["meta_k"]), te))
            s_ho = {g: solve(g, p_ho) for g in a.leaks}
            for (s, l, w) in held:
                x = s_ho[s] if not w else (1 - w) * s_ho[s] + w * s_ho[l]
                held[(s, l, w)].append((rank_of(x, g_ho) <= 50).mean())
            del s_ho
        held = {key: float(np.mean(v)) for key, v in held.items()}
        best_single = max(singles, key=held.get)
        best_mix = max(mixes, key=held.get)
        chosen = best_mix if held[best_mix] > held[best_single] else best_single

        fns = {"none": lambda p: p, "hop kernel, T = 0.5": hop,
               "single leak": lambda p: score(best_single, p),
               "best mix": lambda p: score(best_mix, p)}
        ranks = {n: np.stack([rank_of(fn(p), g_te) for p in p_te]) for n, fn in fns.items()}
        ranks["chosen"] = ranks["best mix"] if chosen == best_mix else ranks["single leak"]
        hit = {n: {c: (r <= c).mean(0) for c in HITS} for n, r in ranks.items()}
        test = {f"hit@{c}": dict(
            none=float(hit["none"][c].mean()),
            hop=float(hit["hop kernel, T = 0.5"][c].mean()),
            single=float(hit["single leak"][c].mean()),
            chosen=float(hit["chosen"][c].mean()),
            best_mix=float(hit["best mix"][c].mean()),
            chosen_minus_none=paired(hit["chosen"][c], hit["none"][c], idx),
            chosen_minus_single=paired(hit["chosen"][c], hit["single leak"][c], idx),
            chosen_minus_hop=paired(hit["chosen"][c], hit["hop kernel, T = 0.5"][c], idx),
            best_mix_minus_single=paired(hit["best mix"][c], hit["single leak"][c], idx),
            best_mix_minus_hop=paired(hit["best mix"][c], hit["hop kernel, T = 0.5"][c], idx))
            for c in HITS}

        curves = {}
        for n in ("none", "hop kernel, T = 0.5", "single leak", "best mix"):
            miss = np.array([(ranks[n] > k).mean() for k in k_grid])
            fits = fit_curves(k_grid.astype(float), miss, n_f)
            at = lambda arr, k: float(arr[list(k_grid).index(k)])
            curves[n] = dict(
                miss={str(k): at(miss, k) for k in (1, 10, 50, 120, 2048)},
                fits={f: dict(params=p.tolist(),
                              rms_error_points=float(100 * np.sqrt(np.mean((pred - miss) ** 2))))
                      for f, (p, pred) in fits.items()})

        top = sorted(mixes, key=held.get, reverse=True)[:5]
        out["models"].append(dict(
            label=label, name=name, seeds=len(paths),
            held_out_hit50=dict(
                single={f"{g:g}": held[(g, g, 0.0)] for g in a.leaks},
                top_mixes=[dict(short=s, long=l, w=w, hit50=held[(s, l, w)]) for s, l, w in top],
                best_mix_per_w={f"{w:g}": max(held[k] for k in mixes if k[2] == w)
                                for w in a.mix}),
            best_single=dict(leak=best_single[0], held_out=held[best_single]),
            best_mix=dict(short=best_mix[0], long=best_mix[1], w=best_mix[2],
                          held_out=held[best_mix]),
            mix_chosen=bool(chosen == best_mix), test=test, curves=curves))
        print(f"done: {name}", flush=True)
    json.dump(out, open(a.out, "w"), indent=1)

    dd = lambda d: (f"{100 * d['minus_ref']:+.1f} [{100 * d['minus_ref_ci95'][0]:+.1f}, "
                    f"{100 * d['minus_ref_ci95'][1]:+.1f}]")
    print("\nHeld-out hit@50, %, single leak:\n")
    print("| Model | " + " | ".join(f"{g:g}" for g in a.leaks) + " |")
    print("| --- |" + " --- |" * len(a.leaks))
    for m in out["models"]:
        print(f"| {m['name']} | " + " | ".join(
            f"{100 * v:.2f}" for v in m["held_out_hit50"]["single"].values()) + " |")
    print("\n| Model | Best single leak (held-out hit@50) | Best mix: short, long, w (held-out) | "
          "Mix chosen |")
    print("| --- | --- | --- | --- |")
    for m in out["models"]:
        s, b = m["best_single"], m["best_mix"]
        print(f"| {m['name']} | {s['leak']:g} ({100 * s['held_out']:.2f}) | {b['short']:g}, "
              f"{b['long']:g}, {b['w']:g} ({100 * b['held_out']:.2f}) | "
              f"{'yes' if m['mix_chosen'] else 'no'} |")
    print("\n| Model | Hit | None | Hop | Single | Best mix | Best mix minus single | "
          "Best mix minus hop | Chosen minus none |")
    print("| --- |" + " --- |" * 8)
    for m in out["models"]:
        for c in HITS:
            t = m["test"][f"hit@{c}"]
            print(f"| {m['name']} | @{c} | {100 * t['none']:.1f} | {100 * t['hop']:.1f} | "
                  f"{100 * t['single']:.1f} | {100 * t['best_mix']:.1f} | "
                  f"{dd(t['best_mix_minus_single'])} | {dd(t['best_mix_minus_hop'])} | "
                  f"{dd(t['chosen_minus_none'])} |")
    print("\n| Model | Re-ranker | Miss at 10 / 50 / 120 / 2048, % | RMS: exponential | "
          "+ uniform | log-logistic | two exp. + uniform | Two-exp. ranges | Log-logistic a, b |")
    print("| --- |" + " --- |" * 8)
    for m in out["models"]:
        for n, c in m["curves"].items():
            f = c["fits"]
            p2 = f["two exponentials + uniform"]["params"]
            ll = f["log-logistic"]["params"]
            print(f"| {m['name']} | {n} | "
                  + " / ".join(f"{100 * c['miss'][k]:.1f}" for k in ("10", "50", "120", "2048"))
                  + " | " + " | ".join(f"{f[x]['rms_error_points']:.2f}" for x in f)
                  + f" | {min(p2[1], p2[3]):.1f}, {max(p2[1], p2[3]):.0f} | "
                  f"{ll[0]:.2f}, {ll[1]:.2f} |")


if __name__ == "__main__":
    main()
