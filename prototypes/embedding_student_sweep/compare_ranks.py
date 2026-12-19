#!/usr/bin/env python3
"""Paired hit@N difference between two encoders from saved test ranks.

Reads two files written by sweep.py --save-ranks. Both must hold the
same test items in the same order (checked; run compare_fixtures.py on
the fixtures first). For each seed, an item scores 1 if the true folder
is within the top N. The difference is averaged over seeds per item,
and a 95% interval comes from resampling items. That interval is the
uncertainty on this split with these seeds, not across splits.
"""
import argparse
import re

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--select", default="hit10",
                    help="which saved selection: kl, hit10, hit50, ...")
    ap.add_argument("--n", type=int, nargs="+", default=[10, 50])
    ap.add_argument("--boot", type=int, default=2000)
    a = ap.parse_args()

    x, y = np.load(a.a), np.load(a.b)
    if not np.array_equal(x["test_items"], y["test_items"]):
        raise SystemExit("test items differ: not a paired comparison")
    pat = re.compile(rf"(.*)_s(\d+)_{a.select}$")
    runs = sorted(k for k in x.files if pat.match(k) and k in y.files)
    if not runs:
        raise SystemExit(f"no runs with selection {a.select} in both files")
    rng = np.random.default_rng(0)
    for n in a.n:
        per = [((x[k] <= n).astype(float) - (y[k] <= n)) for k in runs]
        d = np.mean(per, axis=0)
        boots = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(a.boot)]
        lo, hi = np.percentile(boots, [2.5, 97.5])
        print(f"hit@{n}: {100 * d.mean():+.2f} points "
              f"(95% {100 * lo:+.2f} to {100 * hi:+.2f}); per run "
              + ", ".join(f"{100 * p.mean():+.2f}" for p in per)
              + f"  [{len(runs)} runs, {len(d)} items]")


if __name__ == "__main__":
    main()
