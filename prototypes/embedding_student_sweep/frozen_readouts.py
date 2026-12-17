#!/usr/bin/env python3
"""Voltage against collected current from the same leaky solve.

See the README's "Voltage against collected current, network frozen" plan.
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
LAMS = (30.0, 10.0, 3.0, 1.0, 0.3)
N_MAX = 512


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--ckpt-dir", required=True)
    ap.add_argument("--split-seed", type=int, required=True)
    ap.add_argument("--degree-leak", required=True, help="results_degree_leak.json")
    ap.add_argument("--split-leak", required=True, help="results_split_leak.json")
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

    def network(alpha, scored, loss=0.0):
        """scored: [F] scored shunt; loss: unscored. Returns p -> (voltage, collected current)."""
        c = form ** (-alpha / 2)
        lu = spla.splu((laplacian(parent, c / c.mean()) + sp.diags(scored + loss)).tocsc())

        def solve(p):
            v = lu.solve(np.asarray(p, float).T).T
            return v, scored * v
        return solve

    shape = lambda base, gamma, lam: lam * base ** gamma / np.mean(base ** gamma)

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

    top10 = lambda s: np.sort(np.argpartition(-s, 10, axis=1)[:, :10], 1)
    deg_prev = {m["label"]: m for m in json.load(open(a.degree_leak))["models"]}
    spl_prev = {m["label"]: m for m in json.load(open(a.split_leak))["models"]}
    out = dict(split_seed=a.split_seed, models=[])

    for label, name in NAMES.items():
        paths = sorted(glob.glob(os.path.join(a.ckpt_dir, f"{label}_lam*_s*.npz")))
        p_ho, p_te = [], []
        for path in paths:
            d = np.load(path)
            params = {k: jnp.asarray(v) for k, v in d.items() if not k.startswith("meta_")}
            p_ho.append(probs(params, int(d["meta_k"]), ho))
            p_te.append(probs(params, int(d["meta_k"]), te))

        def test(net):
            """Both readouts on test from the same solves."""
            ranks, differ, shared = {"voltage": [], "current": []}, [], []
            for p in p_te:
                v, cur = net(p)
                ranks["voltage"].append(rank_of(v, g_te))
                ranks["current"].append(rank_of(cur, g_te))
                a_, b_ = top10(v), top10(cur)
                same = np.array([len(np.intersect1d(x, y)) for x, y in zip(a_, b_)])
                differ.append((same < 10).mean())
                shared.append(same.mean())
            hit = {r: {c: np.mean([x <= c for x in rs], 0) for c in HITS} for r, rs in ranks.items()}
            return dict(
                **{r: dict(test={f"hit@{c}": float(hit[r][c].mean()) for c in HITS},
                           reliable_n90=reliable(ranks[r])) for r in ranks},
                voltage_minus_current={f"hit@{c}": paired(hit["voltage"][c], hit["current"][c], idx)
                                       for c in HITS},
                top10_sets_differ=float(np.mean(differ)), top10_shared_mean=float(np.mean(shared)))

        def held(net):
            hv, hc = [], []
            for p in p_ho:
                v, cur = net(p)
                hv.append((rank_of(v, g_ho) <= 50).mean())
                hc.append((rank_of(cur, g_ho) <= 50).mean())
            return float(np.mean(hv)), float(np.mean(hc))

        u, dg = deg_prev[label]["uniform_leak"], deg_prev[label]["chosen"]
        it = spl_prev[label]["arms"]["item-count leak, single scale"]["setting"]
        frozen = {
            "uniform leak": (dict(alpha=u["alpha"], leak=u["lam"]),
                             network(u["alpha"], np.full(n_f, u["lam"]))),
            "degree leak": (dict(alpha=dg["alpha"], gamma=dg["gamma"], leak=dg["lam"]),
                            network(dg["alpha"], shape(degree, dg["gamma"], dg["lam"]))),
            "item-count leak": (dict(alpha=it["alpha"], scale=it["item"]),
                                network(it["alpha"], shape(items_at, 1.0, it["item"]))),
            "split, item 10, loss 3 (not chosen)": (
                dict(alpha=0.0, item=10.0, loss=3.0),
                network(0.0, shape(items_at, 1.0, 10.0), 3.0))}
        entry = dict(label=label, name=name, seeds=len(paths), frozen={}, tuned={})
        for n, (st, net) in frozen.items():
            hv, hc = held(net)
            entry["frozen"][n] = dict(setting=st, held_out_hit50=dict(voltage=hv, current=hc), **test(net))

        families = {
            "degree-leak family": [(dict(alpha=al, gamma=ga, leak=lam), al, shape(degree, ga, lam))
                                   for al in (0.0, 0.6, 2.0) for ga in (-1.0, -0.5, 0.0, 0.5, 1.0)
                                   for lam in LAMS],
            "item-count family": [(dict(alpha=al, scale=lam), al, shape(items_at, 1.0, lam))
                                  for al in (0.0, 0.6, 1.3, 2.0) for lam in LAMS]}
        for fam, settings in families.items():
            vals = [held(network(al, sc)) for _, al, sc in settings]
            fam_out = {}
            for ri, readout in enumerate(("voltage", "current")):
                k = int(np.argmax([v[ri] for v in vals]))          # first best: earlier in the grid
                st, al, sc = settings[k]
                t = test(network(al, sc))
                fam_out[readout] = dict(setting=st, held_out_hit50=vals[k][ri], **t[readout])
            entry["tuned"][fam] = fam_out
            print(f"  {label} {fam}: " + "; ".join(
                f"{r} {fam_out[r]['setting']} {fam_out[r]['held_out_hit50']:.4f}" for r in fam_out),
                flush=True)
        out["models"].append(entry)
        json.dump(out, open(a.out, "w"), indent=1)
        print(f"done: {name}", flush=True)

    dd = lambda d: (f"{100 * d['minus_ref']:+.1f} [{100 * d['minus_ref_ci95'][0]:+.1f}, "
                    f"{100 * d['minus_ref_ci95'][1]:+.1f}]")
    h3 = lambda e: " / ".join(f"{100 * e['test'][f'hit@{c}']:.1f}" for c in HITS)
    print("\n| Model | Frozen network | Voltage: hit@10 / 50 / 120 | list | Current: hit@10 / 50 / 120 | "
          "list | Voltage minus current: @10 | @50 | @120 | Top-10 sets differ | Shared of 10 |")
    print("| --- |" + " --- |" * 10)
    for m in out["models"]:
        for n, e in m["frozen"].items():
            print(f"| {m['name']} | {n} | {h3(e['voltage'])} | {e['voltage']['reliable_n90']} | "
                  f"{h3(e['current'])} | {e['current']['reliable_n90']} | "
                  + " | ".join(dd(e["voltage_minus_current"][f"hit@{c}"]) for c in HITS)
                  + f" | {100 * e['top10_sets_differ']:.1f}% | {e['top10_shared_mean']:.2f} |")
    print("\n| Model | Family | Readout | Chosen setting | Held-out hit@50 | Test hit@10 / 50 / 120 | list |")
    print("| --- |" + " --- |" * 6)
    for m in out["models"]:
        for fam, fo in m["tuned"].items():
            for r, e in fo.items():
                print(f"| {m['name']} | {fam} | {r} | "
                      + ", ".join(f"{k} {v:g}" for k, v in e["setting"].items())
                      + f" | {100 * e['held_out_hit50']:.2f} | {h3(e)} | {e['reliable_n90']} |")


if __name__ == "__main__":
    main()
