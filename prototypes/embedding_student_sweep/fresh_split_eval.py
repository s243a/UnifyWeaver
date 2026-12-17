#!/usr/bin/env python3
"""The parts of the fresh-split test that need no training.

For checkpoints trained with sweep.py --split-seed S --select-hits 10
(the README's "Fresh-split test" plan), on that split:

  re-ranker   spread the student's probabilities with softmax(-hops / T)
              and re-rank. T is chosen per model as the one with the
              highest held-out hit@50, mean over seeds, and scored once
              on the test split against no re-ranking.
  routes      for test items with more than one parent folder, recall
              against the designated parent (the first hypernym) and
              against any valid parent (best rank over the parents), for
              no kernel and for the leaky spread on the tree and on the
              all-hypernyms graph.
  misses      items still missed at 120 folders: how many, the hops from
              the top pick to the true folder, and the share with a
              top-10 pick within 2 and within 4 hops.
"""
import argparse
import glob
import json
import os

import jax.numpy as jnp
import numpy as np

import model
from build_data import load_nouns
from sweep import hop_table, split_indices
from teacher_spread import laplacian, leaky_rows, teacher_rows

HITS = (10, 50, 120)
NAMES = {"h64_k12_sel10": "KL only", "h64_k12_m10only_sel10": "margin at 10 only",
         "h64_k12_m10kl_sel10": "KL + margin at 10"}


def rank_of(score, target):
    """Rank of folder target[i] in row i; ties broken by folder index."""
    own = score[np.arange(len(target)), target][:, None]
    ahead = (score > own) | ((score == own) & (np.arange(score.shape[1])[None, :] < target[:, None]))
    return 1 + ahead.sum(1)


def paired(x, ref, idx):
    """Mean of per-item x, and of x - ref, with 95% intervals over items."""
    ci = lambda v: [float(c) for c in np.percentile(v[idx].mean(1), [2.5, 97.5])]
    return dict(value=float(x.mean()), ci95=ci(x), minus_ref=float((x - ref).mean()),
                minus_ref_ci95=ci(x - ref))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--ckpt-dir", required=True)
    ap.add_argument("--split-seed", type=int, required=True)
    ap.add_argument("--wordnet-noun", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--temperatures", type=float, nargs="+", default=[0.25, 0.35, 0.5, 0.7, 1.0])
    ap.add_argument("--leaks", type=float, nargs="+", default=[1.58, 0.063])
    ap.add_argument("--resamples", type=int, default=1000)
    a = ap.parse_args()

    z = np.load(a.data)
    _, ho, te = split_indices(len(z["q_vec"]), a.split_seed)
    title = jnp.asarray(z["title_vec"])
    hops = hop_table(z["parent"], z["depth"])
    n_f = len(z["parent"])
    g_ho, g_te = z["true_folder"][ho], z["true_folder"][te]
    idx = np.random.default_rng(0).integers(0, len(te), (a.resamples, len(te)))

    # Parent folders of each test item, the designated one first.
    syn = load_nouns(a.wordnet_noun)
    row = {str(f): i for i, f in enumerate(z["folder_id"])}
    parents = [[row[h] for h in syn[str(x)][2] if h in row] for x in z["query_id"][te]]
    assert all(p[0] == g for p, g in zip(parents, g_te))
    multi = np.array([len(p) > 1 for p in parents])
    extra = np.array([(row[f], row[h]) for f in row for h in syn[f][2][1:]
                      if h in row and row[h] != z["parent"][row[f]]]).reshape(-1, 2)

    hop_kernels = {t: teacher_rows(hops.astype(np.int64), t) for t in a.temperatures}
    lap, lap_dag = laplacian(z["parent"]), laplacian(z["parent"], extra=extra)
    route_kernels = {"none": None}
    for g in a.leaks:
        route_kernels[f"leaky, tree, g={g:g}"] = leaky_rows(lap, g, np.arange(n_f))
        route_kernels[f"leaky, all hypernyms, g={g:g}"] = leaky_rows(lap_dag, g, np.arange(n_f))

    def probs(params, k, q):
        s = np.concatenate([np.asarray(model.logits(params, q[i:i + 512], title, k))
                            for i in range(0, len(q), 512)]).astype(np.float64)
        p = np.exp(s - s.max(1, keepdims=True))
        return p / p.sum(1, keepdims=True)

    out = dict(split_seed=a.split_seed, test_items=len(te), held_out_items=len(ho),
               test_items_with_two_parent_folders=int(multi.sum()), models=[])
    for label, name in NAMES.items():
        paths = sorted(glob.glob(os.path.join(a.ckpt_dir, f"{label}_lam*_s*.npz")))
        if not paths:
            continue
        held50 = {t: [] for t in a.temperatures}
        held50_none, test_rank = [], {t: [] for t in [None] + a.temperatures}
        routes = {k: dict(designated=[], any=[]) for k in route_kernels}
        misses = []
        for path in paths:
            d = np.load(path)
            params = {k: jnp.asarray(v) for k, v in d.items() if not k.startswith("meta_")}
            k = int(d["meta_k"])
            p_ho, p_te = probs(params, k, z["q_vec"][ho]), probs(params, k, z["q_vec"][te])
            held50_none.append(float((rank_of(p_ho, g_ho) <= 50).mean()))
            base = rank_of(p_te, g_te)
            test_rank[None].append(base)
            for t, kern in hop_kernels.items():
                held50[t].append(float((rank_of(p_ho @ kern, g_ho) <= 50).mean()))
                test_rank[t].append(rank_of(p_te @ kern, g_te))
            for kname, kern in route_kernels.items():
                sc = p_te if kern is None else p_te @ kern
                des = base if kern is None else rank_of(sc, g_te)
                best = des[multi].copy()
                for j, i in enumerate(np.flatnonzero(multi)):
                    for alt in parents[i][1:]:
                        best[j] = min(best[j], rank_of(sc[i:i + 1], np.array([alt]))[0])
                routes[kname]["designated"].append(des[multi])
                routes[kname]["any"].append(best)
            miss = np.flatnonzero(base > 120)
            top10 = np.argsort(-p_te[miss], axis=1)[:, :10]
            h10 = hops[g_te[miss][:, None], top10]
            misses.append(dict(
                seed=int(d["meta_seed"]), missed=len(miss),
                top_pick_hops_percentiles=np.percentile(h10[:, 0], [25, 50, 75]).tolist(),
                top10_within_2_hops=float((h10.min(1) <= 2).mean()),
                top10_within_4_hops=float((h10.min(1) <= 4).mean())))

        best_t = max(a.temperatures, key=lambda t: np.mean(held50[t]))
        hit = lambda ranks, c: np.mean([r <= c for r in ranks], 0)       # per item, over seeds
        rerank = dict(
            held_out_hit50={"none": float(np.mean(held50_none)),
                            **{f"{t:g}": float(np.mean(held50[t])) for t in a.temperatures}},
            chosen_temperature=best_t,
            test={f"hit@{c}": dict(none=float(hit(test_rank[None], c).mean()),
                                   **paired(hit(test_rank[best_t], c), hit(test_rank[None], c), idx))
                  for c in HITS},
            test_all_temperatures={f"{t:g}": {f"hit@{c}": float(hit(test_rank[t], c).mean())
                                              for c in HITS} for t in a.temperatures})
        m_idx = np.random.default_rng(0).integers(0, multi.sum(), (a.resamples, multi.sum()))
        ref = {s: {c: hit(routes["none"][s], c) for c in HITS} for s in ("designated", "any")}
        route_rows = []
        for kname in route_kernels:
            route_rows.append(dict(kernel=kname, **{
                s: {f"hit@{c}": paired(hit(routes[kname][s], c), ref[s][c], m_idx) for c in HITS}
                for s in ("designated", "any")}))
        out["models"].append(dict(label=label, name=name, seeds=len(paths), reranker=rerank,
                                  routes=route_rows, misses=misses))
    json.dump(out, open(a.out, "w"), indent=1)

    # ---- Markdown ----
    pc = lambda v: f"{100 * v:.1f}"
    dd = lambda d: (f"{pc(d['value'])} ({100 * d['minus_ref']:+.1f} "
                    f"[{100 * d['minus_ref_ci95'][0]:+.1f}, {100 * d['minus_ref_ci95'][1]:+.1f}])")
    print("Hop re-ranker: held-out hit@50 by temperature, then the chosen one on test.\n")
    print("| Model | Held-out hit@50: none | " + " | ".join(f"T = {t:g}" for t in a.temperatures)
          + " | Chosen T | " + " | ".join(f"Test hit@{c}: none | re-ranked (difference)" for c in HITS) + " |")
    print("| --- |" + " --- |" * (len(a.temperatures) + 2 + 2 * len(HITS)))
    for m in out["models"]:
        r = m["reranker"]
        print(f"| {m['name']} | {pc(r['held_out_hit50']['none'])} | "
              + " | ".join(pc(r["held_out_hit50"][f"{t:g}"]) for t in a.temperatures)
              + f" | {r['chosen_temperature']:g} | "
              + " | ".join(f"{pc(r['test'][f'hit@{c}']['none'])} | {dd(r['test'][f'hit@{c}'])}"
                           for c in HITS) + " |")
    print(f"\nItems with more than one parent folder: {int(multi.sum())} of {len(te)} test items. "
          "In brackets: difference from no kernel under the same scoring.\n")
    print("| Model | Kernel | " + " | ".join(f"Designated parent hit@{c}" for c in HITS) + " | "
          + " | ".join(f"Any valid parent hit@{c}" for c in HITS) + " |")
    print("| --- | --- |" + " --- |" * (2 * len(HITS)))
    for m in out["models"]:
        for r in m["routes"]:
            cell = (lambda d: pc(d["value"])) if r["kernel"] == "none" else dd
            print(f"| {m['name']} | {r['kernel']} | "
                  + " | ".join(cell(r[s][f"hit@{c}"]) for s in ("designated", "any") for c in HITS)
                  + " |")
    print("\nMissed at 120 folders, per seed:\n")
    print("| Model | Missed items, by seed | Top pick's hops to the true folder, median by seed | "
          "Top-10 pick within 2 hops | Within 4 hops |")
    print("| --- | --- | --- | --- | --- |")
    for m in out["models"]:
        ms = m["misses"]
        rng = lambda v, f: f"{f(np.mean(v))} ({f(min(v))}–{f(max(v))})"
        print(f"| {m['name']} | " + ", ".join(str(x["missed"]) for x in ms) + " | "
              + ", ".join(f"{x['top_pick_hops_percentiles'][1]:g}" for x in ms) + " | "
              + rng([x["top10_within_2_hops"] for x in ms], lambda v: f"{100 * v:.0f}%") + " | "
              + rng([x["top10_within_4_hops"] for x in ms], lambda v: f"{100 * v:.0f}%") + " |")


if __name__ == "__main__":
    main()
