#!/usr/bin/env python3
"""A family of edge weights for the leaky re-ranker, on the fresh split.

score' = g (L + g I)^-1 q, with L the tree's Laplacian under one of four
edge resistances (see the README's "Edge-weight family" plan): unit,
degree, gloss, and degree x gloss. Conductances are 1/R, scaled to a
mean of 1 per form. One sparse solve per checkpoint and setting; no
dense kernel is built.

Selection, per model: the (form, leak) with the highest held-out hit@50,
mean over seeds. It is scored once on the test split, against no
re-ranking and the hop kernel at T = 0.5 (two passes on the tree).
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
from build_data import load_nouns
from fresh_split_eval import NAMES, paired, rank_of
from sweep import split_indices
from teacher_spread import gloss_similarity, laplacian
from tree_two_pass import tree_sum

HITS = (10, 50, 120)
FORMS = ("unit", "degree", "gloss", "degree x gloss")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--ckpt-dir", required=True)
    ap.add_argument("--split-seed", type=int, required=True)
    ap.add_argument("--wordnet-noun", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--leaks", type=float, nargs="+", default=[0.3, 1, 3, 10, 30])
    ap.add_argument("--hop-temperature", type=float, default=0.5)
    ap.add_argument("--gloss-floor", type=float, default=0.1)
    ap.add_argument("--resamples", type=int, default=1000)
    a = ap.parse_args()

    z = np.load(a.data)
    parent, depth = z["parent"], z["depth"]
    n_f = len(parent)
    _, ho, te = split_indices(len(z["q_vec"]), a.split_seed)
    g_ho, g_te = z["true_folder"][ho], z["true_folder"][te]
    title = jnp.asarray(z["title_vec"])
    idx = np.random.default_rng(0).integers(0, len(te), (a.resamples, len(te)))

    child = np.arange(1, n_f)
    degree = np.bincount(parent[1:], minlength=n_f) + (parent >= 0)
    r_degree = np.sqrt((degree[child] ** 2 + degree[parent[1:]] ** 2) / np.mean(degree ** 2))
    sim = gloss_similarity(load_nouns(a.wordnet_noun), z["folder_id"], child, parent[1:])
    r_gloss = 1.0 / (a.gloss_floor + sim)
    resist = {"unit": np.ones(n_f - 1), "degree": r_degree, "gloss": r_gloss,
              "degree x gloss": r_degree * r_gloss}
    cond = {f: (1 / r) / (1 / r).mean() for f, r in resist.items()}
    laps = {f: laplacian(parent, c) for f, c in cond.items()}
    solver = {(f, g): spla.splu((laps[f] + g * sp.identity(n_f)).tocsc())
              for f in FORMS for g in a.leaks}
    spread = lambda key, q: solver[key].solve(key[1] * q.T).T

    r_hop = float(np.exp(-1.0 / a.hop_temperature))
    levels = [np.flatnonzero(depth == d) for d in range(depth.max() + 1)]
    z_hop = tree_sum(np.ones((1, n_f)), parent, levels, r_hop)[0]
    hop = lambda q: tree_sum(q / z_hop, parent, levels, r_hop)

    def probs(params, k, q):
        s = np.concatenate([np.asarray(model.logits(params, q[i:i + 512], title, k))
                            for i in range(0, len(q), 512)]).astype(np.float64)
        p = np.exp(s - s.max(1, keepdims=True))
        return p / p.sum(1, keepdims=True)

    out = dict(split_seed=a.split_seed, leaks=a.leaks, forms=FORMS,
               conductance_percentiles={f: np.percentile(c, [5, 50, 95, 100]).tolist()
                                        for f, c in cond.items()}, models=[])
    for label, name in NAMES.items():
        paths = sorted(glob.glob(os.path.join(a.ckpt_dir, f"{label}_lam*_s*.npz")))
        held = {k: [] for k in solver}
        held_none, held_hop = [], []
        test = {k: [] for k in list(solver) + ["none", "hop"]}
        for path in paths:
            d = np.load(path)
            params = {k: jnp.asarray(v) for k, v in d.items() if not k.startswith("meta_")}
            p_ho = probs(params, int(d["meta_k"]), z["q_vec"][ho])
            p_te = probs(params, int(d["meta_k"]), z["q_vec"][te])
            held_none.append((rank_of(p_ho, g_ho) <= 50).mean())
            held_hop.append((rank_of(hop(p_ho), g_ho) <= 50).mean())
            test["none"].append(rank_of(p_te, g_te))
            test["hop"].append(rank_of(hop(p_te), g_te))
            for key in solver:
                held[key].append((rank_of(spread(key, p_ho), g_ho) <= 50).mean())
                test[key].append(rank_of(spread(key, p_te), g_te))
        held_mean = {k: float(np.mean(v)) for k, v in held.items()}
        best = max(held_mean, key=held_mean.get)
        per_form = {f: max((k for k in held_mean if k[0] == f), key=held_mean.get) for f in FORMS}
        hit = lambda key, c: np.mean([r <= c for r in test[key]], 0)

        def score(key):
            return {f"hit@{c}": dict(
                value=float(hit(key, c).mean()),
                minus_none=paired(hit(key, c), hit("none", c), idx),
                minus_hop=paired(hit(key, c), hit("hop", c), idx)) for c in HITS}
        out["models"].append(dict(
            label=label, name=name, seeds=len(paths),
            held_out_hit50=dict(none=float(np.mean(held_none)), hop=float(np.mean(held_hop)),
                                grid={f: {f"{g:g}": held_mean[(f, g)] for g in a.leaks}
                                      for f in FORMS}),
            chosen=dict(form=best[0], leak=best[1], test=score(best)),
            best_leak_per_form={f: dict(leak=k[1], test=score(k)) for f, k in per_form.items()},
            test_none={f"hit@{c}": float(hit("none", c).mean()) for c in HITS},
            test_hop={f"hit@{c}": paired(hit("hop", c), hit("none", c), idx) for c in HITS}))

    # ---- the busiest folder ----
    hub = int(degree.argmax())
    kids = np.flatnonzero(parent == hub)
    nbrs = np.concatenate([kids, [parent[hub]]]) if parent[hub] >= 0 else kids
    e = np.zeros((1 + len(kids), n_f))
    e[0, hub] = 1.0
    e[np.arange(1, 1 + len(kids)), kids] = 1.0

    def describe(rows):
        from_hub, from_kids = rows[0], rows[1:]
        self_kid = from_kids[np.arange(len(kids)), kids]
        sib = from_kids[:, kids].sum(1) - self_kid
        return dict(hub_keeps=float(from_hub[hub]), hub_to_neighbours=float(from_hub[nbrs].sum()),
                    hub_to_each_neighbour=float(from_hub[nbrs].mean()),
                    child_keeps=float(self_kid.mean()), child_to_hub=float(from_kids[:, hub].mean()),
                    child_to_siblings=float(sib.mean()),
                    child_elsewhere=float((1 - self_kid - from_kids[:, hub] - sib).mean()))
    hub_rows = {"hop kernel, T = 0.5": describe(hop(e))}
    leaks_shown = sorted({m["best_leak_per_form"][f]["leak"] for m in out["models"] for f in FORMS})
    for f in FORMS:
        for g in leaks_shown:
            hub_rows[f"{f}, leak {g:g}"] = describe(spread((f, g), e))
    edge_c = {f: dict(hub_edges_median=float(np.median(cond[f][kids - 1])),
                      all_edges_median=float(np.median(cond[f]))) for f in FORMS}
    out["hub"] = dict(folder=int(hub), neighbours=int(degree[hub]), children=len(kids),
                      mean_n_squared=float(np.mean(degree ** 2)), rows=hub_rows,
                      conductance=edge_c)
    json.dump(out, open(a.out, "w"), indent=1)

    # ---- Markdown ----
    pc = lambda v: f"{100 * v:.1f}"
    dd = lambda d: f"{100 * d['minus_ref']:+.1f} [{100 * d['minus_ref_ci95'][0]:+.1f}, {100 * d['minus_ref_ci95'][1]:+.1f}]"
    for m in out["models"]:
        h = m["held_out_hit50"]
        print(f"\n**{m['name']}** — held-out hit@50, %: none {pc(h['none'])}, hop kernel {pc(h['hop'])}\n")
        print("| Form | " + " | ".join(f"leak {g:g}" for g in a.leaks) + " |")
        print("| --- |" + " --- |" * len(a.leaks))
        for f in FORMS:
            print(f"| {f} | " + " | ".join(pc(h["grid"][f][f"{g:g}"]) for g in a.leaks) + " |")
    print("\nTest split. Differences in points with 95% intervals.\n")
    print("| Model | Re-ranker | " + " | ".join(
        f"hit@{c} | minus none | minus hop kernel" for c in HITS) + " |")
    print("| --- | --- |" + " --- |" * (3 * len(HITS)))
    for m in out["models"]:
        print(f"| {m['name']} | none | " + " | ".join(f"{pc(m['test_none'][f'hit@{c}'])} | – | –"
                                                      for c in HITS) + " |")
        print(f"| {m['name']} | hop kernel, T = 0.5 | " + " | ".join(
            f"{pc(m['test_hop'][f'hit@{c}']['value'])} | {dd(m['test_hop'][f'hit@{c}'])} | –"
            for c in HITS) + " |")
        rows = [(f"**chosen: {m['chosen']['form']}, leak {m['chosen']['leak']:g}**",
                 m["chosen"]["test"])]
        rows += [(f"{f}, leak {v['leak']:g}", v["test"]) for f, v in m["best_leak_per_form"].items()
                 if (f, v["leak"]) != (m["chosen"]["form"], m["chosen"]["leak"])]
        for nm, t in rows:
            print(f"| {m['name']} | {nm} | " + " | ".join(
                f"{pc(t[f'hit@{c}']['value'])} | {dd(t[f'hit@{c}']['minus_none'])} | "
                f"{dd(t[f'hit@{c}']['minus_hop'])}" for c in HITS) + " |")
    hb = out["hub"]
    print(f"\nBusiest folder: {hb['neighbours']} neighbours ({hb['children']} child folders). "
          f"E[n²] = {hb['mean_n_squared']:.1f}. Median conductance of its child edges / of all "
          "edges: " + "; ".join(f"{f} {v['hub_edges_median']:.3f} / {v['all_edges_median']:.3f}"
                                for f, v in hb["conductance"].items()) + "\n")
    print("| Spread | From the busy folder: stays | to all neighbours | to each neighbour | "
          "From one of its children: stays | to the busy folder | to all siblings | elsewhere |")
    print("| --- |" + " --- |" * 7)
    for nm, r in hb["rows"].items():
        print(f"| {nm} | {pc(r['hub_keeps'])} | {pc(r['hub_to_neighbours'])} | "
              f"{100 * r['hub_to_each_neighbour']:.2f} | {pc(r['child_keeps'])} | "
              f"{pc(r['child_to_hub'])} | {pc(r['child_to_siblings'])} | {pc(r['child_elsewhere'])} |")


if __name__ == "__main__":
    main()
