#!/usr/bin/env python3
"""Recall of the true folder by list size, with intervals from resampling.

Input: the per-item file from eval_checkpoints.py (rank of the true
folder, -ln q(true folder) and KL for every test item, row and seed).
Because the rank of every item is kept, recall is measured at every
list size N, not only at a few cutoffs.

Reported per sweep row:
  reliability   the smallest N whose lower 95% bound on recall is >= 90%
  first page    the smallest N with recall >= 50% (the median rank)
  recovery      (hit@2N - hit@N) / (1 - hit@N): the share of the misses
                at N that a list twice as long recovers
  curve points  hit@1, 5, 10, 25, 50, 100
  summary fit   logit(recall) = a + b ln N over those six points
  KL check      test KL, mean -ln q(true), mean ln rank, fitted centre
  paired        for every pair of rows, the difference in hit@N at a
                fixed N on the same items, with an interval on the
                difference

Two kinds of spread are kept apart:
  seed range    lowest and highest of the three training seeds
  95% interval  bootstrap over test items, of the mean over seeds. One
                resample uses the same items for every row, seed and N,
                so list sizes are never treated as independent.
"""
import argparse
import json
import re

import numpy as np

CUTOFFS = (1, 5, 10, 25, 50, 100)
DOUBLING = (1, 2, 4, 8, 16, 32, 64)        # N -> 2N; 50 -> 100 is added
N_MAX = 2048                               # recall is tabulated for N = 1..N_MAX
PAIRED_AT = (120, 50)                      # list sizes for the paired comparison
ROW_ORDER = ["h0_k0", "h64_k1", "h64_k2", "h64_k4", "h64_k8", "h64_k12", "h64_k16",
             "h32_k8", "h128_k8"]            # the k sweep; other labels follow, sorted
REFS = ("h0_k0", "h64_k12")


def pretty(label):
    """h64_k16_t0.3_m10kl_sel10 -> '64 heads, k = 16, T = 0.3, KL + margin at 10, ...'."""
    m = re.fullmatch(r"h(\d+)_k(\d+)(?:_t([\d.]+|learned))?(?:_m(\d+)(kl|only))?"
                     r"(?:_sel(\d+))?", label)
    heads, k, t, mn, mk, sel = m.groups()
    if heads == "0":
        return "frozen baseline"
    out = [f"{heads} heads", f"k = {k}"]
    if t:
        out.append("learned T" if t == "learned" else f"T = {t}")
    if mn:
        out.append(f"margin at {mn} only" if mk == "only" else f"KL + margin at {mn}")
    if sel:
        out.append(f"epoch picked by held-out hit@{sel}")
    return ", ".join(out)


def logit(p):
    return np.log(p / (1.0 - p))


def fit(recall):
    """recall [R, len(CUTOFFS)] -> a, b of logit(recall) = a + b ln N."""
    x = np.log(np.array(CUTOFFS, dtype=float))
    y = logit(np.clip(recall, 1e-9, 1 - 1e-9))
    xc = x - x.mean()
    b = (y * xc).sum(-1) / (xc ** 2).sum()
    return y.mean(-1) - b * x.mean(), b


def first_n(curve, level):
    """Smallest N with curve[N-1] >= level, or N_MAX + 1 if never. curve [..., N_MAX]."""
    ok = curve >= level
    return np.where(ok.any(-1), ok.argmax(-1) + 1, N_MAX + 1)


def corr(x, y):
    x, y = x - x.mean(), y - y.mean()
    return float((x * y).sum() / np.sqrt((x ** 2).sum() * (y ** 2).sum()))


def slope(x, y):
    xc = x - x.mean()
    return float((xc * (y - y.mean())).sum() / (xc ** 2).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", required=True, nargs="+")
    ap.add_argument("--rows", nargs="*", help="labels to report, in order (default: all)")
    ap.add_argument("--refs", nargs="*", default=list(REFS),
                    help="labels every other row is compared against")
    ap.add_argument("--paired-at", type=int, nargs="+", default=list(PAIRED_AT),
                    help="list sizes for the paired comparison")
    ap.add_argument("--no-matrix", action="store_true",
                    help="skip the full row-by-row paired tables")
    ap.add_argument("--out", required=True)
    ap.add_argument("--resamples", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    z = {}
    for path in a.items:                       # later files win on a shared key
        z.update(np.load(path).items())
    parsed = [re.fullmatch(r"(.+)_s(\d+)_(rank|nlq|kl)", k) for k in z]
    seeds = sorted({int(m.group(2)) for m in parsed})
    labels = {m.group(1) for m in parsed}
    order = a.rows or (ROW_ORDER + sorted(labels - set(ROW_ORDER)))
    rows = [r for r in order if all(f"{r}_s{s}_rank" in z for s in seeds)]
    get = lambda what, t: np.stack([np.stack([z[f"{r}_s{s}_{what}"] for s in seeds])
                                    for r in rows]).astype(t)
    rank, nlq, kl = get("rank", int), get("nlq", float), get("kl", float)   # [R, S, I]
    n_rows, n_seeds, n_items = rank.shape
    ln_rank = np.log(rank)
    clipped = np.minimum(rank, N_MAX + 1)
    pairs = [(n, 2 * n) for n in DOUBLING] + [(50, 100)]

    def seed_curves(idx):
        """Recall at N = 1..N_MAX for every row and seed, on the items idx."""
        c = np.zeros((n_rows, n_seeds, N_MAX + 2))
        for r in range(n_rows):
            for s in range(n_seeds):
                c[r, s] = np.bincount(clipped[r, s, idx], minlength=N_MAX + 2)
        return np.cumsum(c[:, :, 1:N_MAX + 1], -1) / len(idx)

    def stats(idx):
        sc = seed_curves(idx)
        curve = sc.mean(1)                                        # [R, N_MAX]
        at = lambda n: curve[:, n - 1]
        fa, fb = fit(np.stack([at(c) for c in CUTOFFS], -1))
        m_kl = kl[:, :, idx].mean((1, 2))
        m_nlq = nlq[:, :, idx].mean((1, 2))
        m_lr = ln_rank[:, :, idx].mean((1, 2))
        centre = -fa / fb
        return dict(
            curve=curve, seed_curve=sc, a=fa, b=fb, centre=centre,
            fit_n50=np.exp(centre), fit_n90=np.exp((logit(0.9) - fa) / fb),
            n50=first_n(curve, 0.5), n90=first_n(curve, 0.9),
            recovery=np.stack([(at(m) - at(n)) / (1 - at(n)) for n, m in pairs], -1),
            kl=m_kl, nlq=m_nlq, ln_rank=m_lr,
            corr_kl_nlq=corr(m_kl, m_nlq), corr_kl_centre=corr(m_kl, centre),
            corr_kl_ln_rank=corr(m_kl, m_lr), corr_kl_top1=corr(m_kl, at(1)),
            slope_nlq_on_ln_rank=slope(m_lr, m_nlq))

    point = stats(np.arange(n_items))
    rng = np.random.default_rng(a.seed)
    keys = [k for k in point if k != "seed_curve"]
    boots = {k: [] for k in keys}
    for _ in range(a.resamples):
        b = stats(rng.integers(0, n_items, n_items))
        for k in keys:
            boots[k].append(b[k])
    ci = {k: np.percentile(np.stack(v), [2.5, 97.5], axis=0) for k, v in boots.items()}
    reliable_n = first_n(ci["curve"][0], 0.9)      # lower bound clears 90%
    median_rank = np.median(rank, -1)              # [R, S]

    # Paired differences: both rows are scored on the same resampled items.
    boot_curve = np.stack(boots["curve"])              # [B, R, N_MAX]
    paired = {}
    for n in a.paired_at:
        cells = []
        for i in range(n_rows):
            for j in range(n_rows):
                if i == j:
                    continue
                d = boot_curve[:, i, n - 1] - boot_curve[:, j, n - 1]
                lo, hi = np.percentile(d, [2.5, 97.5])
                cells.append(dict(row=rows[i], minus=rows[j],
                                  value=point["curve"][i, n - 1] - point["curve"][j, n - 1],
                                  ci95=[lo, hi], excludes_zero=bool(lo > 0 or hi < 0)))
        paired[str(n)] = cells

    cap = lambda n: None if n > N_MAX else int(n)
    out_rows = []
    for i, label in enumerate(rows):
        h, k = (int(x) for x in re.match(r"h(\d+)_k(\d+)", label).groups())
        r = dict(label=label, heads=h, k=k, reliable_n90=cap(reliable_n[i]),
                 n90=dict(value=cap(point["n90"][i]),
                          ci95=[cap(ci["n90"][0][i]), cap(ci["n90"][1][i])]),
                 n50=dict(value=cap(point["n50"][i]),
                          ci95=[cap(ci["n50"][0][i]), cap(ci["n50"][1][i])]),
                 median_rank_by_seed=median_rank[i].tolist())
        for c in CUTOFFS:
            sc = point["seed_curve"][i, :, c - 1]
            r[f"hit@{c}"] = dict(value=point["curve"][i, c - 1],
                                 seed_range=[sc.min(), sc.max()],
                                 ci95=[ci["curve"][0][i, c - 1], ci["curve"][1][i, c - 1]])
        r["recovery"] = {f"{n}->{m}": dict(value=point["recovery"][i, j],
                                           ci95=[ci["recovery"][0][i, j], ci["recovery"][1][i, j]])
                         for j, (n, m) in enumerate(pairs)}
        for key in ("a", "b", "centre", "fit_n50", "fit_n90", "kl", "nlq", "ln_rank"):
            r[key] = dict(value=point[key][i], ci95=[ci[key][0][i], ci[key][1][i]])
        pred = 1 / (1 + np.exp(-(point["a"][i] + point["b"][i] * np.log(CUTOFFS))))
        r["fit_max_residual_points"] = float(
            np.abs(pred - point["curve"][i, np.array(CUTOFFS) - 1]).max() * 100)
        out_rows.append(r)
    across = {key: dict(value=point[key], ci95=[ci[key][0], ci[key][1]])
              for key in ("corr_kl_nlq", "corr_kl_centre", "corr_kl_ln_rank",
                          "corr_kl_top1", "slope_nlq_on_ln_rank")}
    json.dump(dict(test_items=n_items, seeds=seeds, resamples=a.resamples,
                   n_max=N_MAX, rows=out_rows, across_rows=across,
                   paired_hit_difference=paired),
              open(a.out, "w"), indent=1, default=float)

    # ---- Markdown ----
    name = lambda r: pretty(r["label"])
    num = lambda n: f">{N_MAX}" if n is None else str(n)
    nci = lambda d: f"{num(d['value'])} [{num(d['ci95'][0])}, {num(d['ci95'][1])}]"
    pc = lambda d: f"{100 * d['value']:.1f} [{100 * d['ci95'][0]:.1f}, {100 * d['ci95'][1]:.1f}]"
    v = lambda d, f: f"{d['value']:{f}} [{d['ci95'][0]:{f}}, {d['ci95'][1]:{f}}]"
    print(f"{n_items} test items, seeds {seeds}, {a.resamples} resamples\n")
    print("| Setting | List size for reliable 90% | List size where recall reaches 90% | "
          "First page: list size for 50% |")
    print("| --- | --- | --- | --- |")
    for r in out_rows:
        print(f"| {name(r)} | {num(r['reliable_n90'])} | {nci(r['n90'])} | {nci(r['n50'])} |")
    print("\n| Setting | " + " | ".join(f"hit@{c}" for c in CUTOFFS) + " |")
    print("| --- |" + " --- |" * len(CUTOFFS))
    for r in out_rows:
        print(f"| {name(r)} | " + " | ".join(pc(r[f"hit@{c}"]) for c in CUTOFFS) + " |")
    print("\nSeed ranges of hit@10 and hit@50, in points:")
    for r in out_rows:
        s10, s50 = r["hit@10"]["seed_range"], r["hit@50"]["seed_range"]
        print(f"  {name(r)}: {100*s10[0]:.1f}–{100*s10[1]:.1f}; {100*s50[0]:.1f}–{100*s50[1]:.1f}")
    labels = [f"{n}→{m}" for n, m in pairs]
    print("\n| Setting | " + " | ".join(labels) + " |")
    print("| --- |" + " --- |" * len(labels))
    for r in out_rows:
        print(f"| {name(r)} | " + " | ".join(
            f"{100 * d['value']:.0f} [{100 * d['ci95'][0]:.0f}, {100 * d['ci95'][1]:.0f}]"
            for d in r["recovery"].values()) + " |")
    print("\n| Setting | a | b | Max residual, points | Fitted N for 50% | Fitted N for 90% |")
    print("| --- | --- | --- | --- | --- | --- |")
    for r in out_rows:
        print(f"| {name(r)} | {v(r['a'], '.2f')} | {v(r['b'], '.3f')} | "
              f"{r['fit_max_residual_points']:.2f} | {v(r['fit_n50'], '.1f')} | {v(r['fit_n90'], '.0f')} |")
    print("\n| Setting | Test KL | Mean −ln q(true) | Mean ln rank | Fitted centre −a/b |")
    print("| --- | --- | --- | --- | --- |")
    for r in out_rows:
        print(f"| {name(r)} | {v(r['kl'], '.3f')} | {v(r['nlq'], '.3f')} | "
              f"{v(r['ln_rank'], '.3f')} | {v(r['centre'], '.3f')} |")
    print()
    for key, d in across.items():
        print(f"{key}: {d['value']:.3f} [{d['ci95'][0]:.3f}, {d['ci95'][1]:.3f}]")

    # Paired differences, in points of hit@N: row minus column.
    short = lambda lab: "base" if lab == "h0_k0" else lab
    for n in a.paired_at:
        cell = {(c["row"], c["minus"]): c for c in paired[str(n)]}
        if not a.no_matrix:
            print(f"\nDifference in hit@{n}, row minus column, in points. "
                  "Bold: the 95% interval excludes zero.\n")
            print("| | " + " | ".join(short(c) for c in rows) + " |")
            print("| --- |" + " --- |" * len(rows))
            for ri in rows:
                out = []
                for rj in rows:
                    if ri == rj:
                        out.append("–")
                        continue
                    c = cell[(ri, rj)]
                    t = f"{100 * c['value']:+.1f}"
                    out.append(f"**{t}**" if c["excludes_zero"] else t)
                print(f"| {short(ri)} | " + " | ".join(out) + " |")
        for ref in a.refs:
            if ref not in rows:
                continue
            print(f"\nhit@{n} minus {pretty(ref)}, points [95% interval]:")
            for ri in rows:
                if ri != ref:
                    c = cell[(ri, ref)]
                    print(f"  {pretty(ri)}: {100 * c['value']:+.1f} "
                          f"[{100 * c['ci95'][0]:+.1f}, {100 * c['ci95'][1]:+.1f}]")


if __name__ == "__main__":
    main()
