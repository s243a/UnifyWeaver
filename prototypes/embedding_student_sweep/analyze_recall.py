#!/usr/bin/env python3
"""Recall-at-N, a log-logistic summary, and the KL check, with intervals.

Input: the per-item file from eval_checkpoints.py (rank of the true
folder, -ln q(true folder) and KL for every test item, row and seed).

Two kinds of spread are reported and kept apart:
  seed range   lowest and highest of the three training seeds
  95% interval bootstrap over test items (the same resampled items for
               every row, seed and cutoff), of the mean over seeds

The cutoffs of one curve reuse the same items, so the fit's uncertainty
comes from resampling items, not from treating cutoffs as independent.
"""
import argparse
import json
import re

import numpy as np

CUTOFFS = (1, 5, 10, 25, 50, 100)
ROW_ORDER = [(0, 0), (64, 1), (64, 2), (64, 4), (64, 8), (64, 12), (64, 16),
             (32, 8), (128, 8)]


def logit(p):
    return np.log(p / (1.0 - p))


def fit(recall):
    """recall [..., len(CUTOFFS)] -> a, b, N50, N90 of logit(r) = a + b ln N."""
    x = np.log(np.array(CUTOFFS, dtype=float))
    y = logit(np.clip(recall, 1e-9, 1 - 1e-9))
    xc = x - x.mean()
    b = (y * xc).sum(-1) / (xc ** 2).sum()
    a = y.mean(-1) - b * x.mean()
    n50 = np.exp(-a / b)
    n90 = np.exp((logit(0.9) - a) / b)
    return a, b, n50, n90


def interval(samples):
    lo, hi = np.percentile(samples, [2.5, 97.5], axis=0)
    return lo, hi


def corr(x, y):
    x = x - x.mean(-1, keepdims=True)
    y = y - y.mean(-1, keepdims=True)
    return (x * y).sum(-1) / np.sqrt((x ** 2).sum(-1) * (y ** 2).sum(-1))


def slope(x, y):
    xc = x - x.mean(-1, keepdims=True)
    return (xc * (y - y.mean(-1, keepdims=True))).sum(-1) / (xc ** 2).sum(-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--resamples", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    z = np.load(a.items)
    seeds = sorted({int(re.search(r"_s(\d+)_", k).group(1)) for k in z.files})
    rows = [r for r in ROW_ORDER
            if all(f"h{r[0]}_k{r[1]}_s{s}_rank" in z.files for s in seeds)]
    get = lambda what: np.stack([np.stack([z[f"h{h}_k{k}_s{s}_{what}"] for s in seeds])
                                 for h, k in rows]).astype(float)
    rank, nlq, kl = get("rank"), get("nlq"), get("kl")       # [rows, seeds, items]
    n_items = rank.shape[-1]
    hit = np.stack([rank <= c for c in CUTOFFS], -1).astype(float)   # [R, S, I, C]
    ln_rank = np.log(rank)

    def stats(idx):
        """All statistics on the items idx; idx [..., n] of item indices."""
        h = hit[:, :, idx].mean(-2)                 # [R, S, ..., C]
        recall = h.mean(1)                          # mean over seeds [R, ..., C]
        fa, fb, n50, n90 = fit(recall)
        m_kl = kl[:, :, idx].mean(-1).mean(1)       # [R, ...]
        m_nlq = nlq[:, :, idx].mean(-1).mean(1)
        m_lr = ln_rank[:, :, idx].mean(-1).mean(1)
        centre = -fa / fb
        mv = lambda v: np.moveaxis(v, 0, -1)        # rows last, for corr/slope
        return dict(recall=recall, seed_recall=h, a=fa, b=fb, n50=n50, n90=n90,
                    kl=m_kl, nlq=m_nlq, ln_rank=m_lr, centre=centre,
                    corr_kl_nlq=corr(mv(m_kl), mv(m_nlq)),
                    corr_kl_centre=corr(mv(m_kl), mv(centre)),
                    corr_kl_lnrank=corr(mv(m_kl), mv(m_lr)),
                    corr_kl_top1=corr(mv(m_kl), mv(recall[..., 0])),
                    slope_nlq_lnrank=slope(mv(m_lr), mv(m_nlq)))

    point = stats(np.arange(n_items))
    rng = np.random.default_rng(a.seed)
    boots = [stats(rng.integers(0, n_items, n_items)) for _ in range(a.resamples)]
    ci = {k: interval(np.stack([b[k] for b in boots])) for k in point if k != "seed_recall"}
    median_ln_rank = np.median(ln_rank, -1)                      # [R, S]

    out_rows = []
    for i, (h, k) in enumerate(rows):
        r = dict(heads=h, k=k)
        for j, c in enumerate(CUTOFFS):
            r[f"hit@{c}"] = dict(mean=point["recall"][i, j],
                                 seed_range=[point["seed_recall"][i, :, j].min(),
                                             point["seed_recall"][i, :, j].max()],
                                 ci95=[ci["recall"][0][i, j], ci["recall"][1][i, j]])
        for key in ("a", "b", "n50", "n90", "kl", "nlq", "ln_rank", "centre"):
            r[key] = dict(value=point[key][i], ci95=[ci[key][0][i], ci[key][1][i]])
        pred = 1 / (1 + np.exp(-(point["a"][i] + point["b"][i] * np.log(CUTOFFS))))
        r["max_residual_points"] = float(np.abs(pred - point["recall"][i]).max() * 100)
        r["median_ln_rank"] = float(median_ln_rank[i].mean())
        r["median_rank"] = float(np.exp(median_ln_rank[i]).mean())
        out_rows.append(r)
    across = {key: dict(value=float(point[key]), ci95=[float(ci[key][0]), float(ci[key][1])])
              for key in ("corr_kl_nlq", "corr_kl_centre", "corr_kl_lnrank",
                          "corr_kl_top1", "slope_nlq_lnrank")}
    json.dump(dict(test_items=n_items, seeds=seeds, resamples=a.resamples,
                   cutoffs=CUTOFFS, rows=out_rows, across_rows=across),
              open(a.out, "w"), indent=1, default=float)

    name = lambda h, k: ("none (frozen baseline) | –" if h == 0 else f"{h} | {k}")
    pc = lambda d: f"{100 * d['mean']:.1f} [{100 * d['ci95'][0]:.1f}, {100 * d['ci95'][1]:.1f}]"
    print(f"{n_items} test items, seeds {seeds}, {a.resamples} resamples\n")
    print("| Heads | k | hit@50 | hit@10 | hit@1 | hit@5 | hit@25 | hit@100 |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- |")
    for r in out_rows:
        print(f"| {name(r['heads'], r['k'])} | " + " | ".join(
            pc(r[f"hit@{c}"]) for c in (50, 10, 1, 5, 25, 100)) + " |")
    print("\nSeed ranges, hit@50 and hit@10:")
    for r in out_rows:
        s50, s10 = r["hit@50"]["seed_range"], r["hit@10"]["seed_range"]
        print(f"  {name(r['heads'], r['k'])}: {100*s50[0]:.1f}–{100*s50[1]:.1f}, "
              f"{100*s10[0]:.1f}–{100*s10[1]:.1f}")
    v = lambda d, f: f"{d['value']:{f}} [{d['ci95'][0]:{f}}, {d['ci95'][1]:{f}}]"
    print("\n| Heads | k | a | b | Max residual, points | N for 50% | N for 90% |")
    print("| --- | --- | --- | --- | --- | --- | --- |")
    for r in out_rows:
        print(f"| {name(r['heads'], r['k'])} | {v(r['a'], '.2f')} | {v(r['b'], '.3f')} | "
              f"{r['max_residual_points']:.2f} | {v(r['n50'], '.1f')} | {v(r['n90'], '.0f')} |")
    print("\n| Heads | k | Test KL | Mean −ln q(true) | Mean ln rank | Median rank | Fitted centre −a/b |")
    print("| --- | --- | --- | --- | --- | --- | --- |")
    for r in out_rows:
        print(f"| {name(r['heads'], r['k'])} | {v(r['kl'], '.3f')} | {v(r['nlq'], '.3f')} | "
              f"{v(r['ln_rank'], '.3f')} | {r['median_rank']:.1f} | {v(r['centre'], '.3f')} |")
    print()
    for key, d in across.items():
        print(f"{key}: {v(d, '.3f')}")


if __name__ == "__main__":
    main()
