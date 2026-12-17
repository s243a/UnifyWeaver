#!/usr/bin/env python3
"""Print the sweep results as a Markdown table: mean and range over seeds."""
import collections
import json
import sys


def stat(values, digits=3):
    if any(v is None for v in values):
        return "–"
    mean = sum(values) / len(values)
    if len(values) == 1:
        return f"{mean:.{digits}f}"
    return f"{mean:.{digits}f} ({min(values):.{digits}f}–{max(values):.{digits}f})"


def main(path):
    z = json.load(open(path))
    groups = collections.OrderedDict()
    for r in z["rows"]:
        groups.setdefault((r["heads"], r["lam"]), []).append(r)
    print("| Heads | Key penalty | Held-out KL | Test KL | Held-out top-1 | "
          "Held-out hops of pick | Key pairs > 0.9, start → end | Best epoch | "
          "Train time, s |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for (heads, lam), rows in groups.items():
        col = lambda k: [r[k] for r in rows]
        name = "none (frozen baseline)" if heads == 0 else str(heads)
        pen = "–" if heads == 0 else ("margin, weight %g" % lam if lam else "off")
        if heads:
            pairs = (f"{stat(col('pairs_start'), 0)} → {stat(col('pairs_end'), 0)} "
                     f"of {rows[0]['head_pairs']}")
        else:
            pairs = "–"
        print(f"| {name} | {pen} | {stat(col('held_kl'))} | {stat(col('test_kl'))} | "
              f"{stat(col('held_top1'))} | {stat(col('held_hops'), 2)} | {pairs} | "
              f"{stat(col('best_epoch'), 0)} | {stat(col('train_secs'), 0)} |")
    print(f"\n{len(z['rows'])} runs; seeds {z['args']['seeds']}; "
          f"epochs {z['args']['epochs']}.")


if __name__ == "__main__":
    main(sys.argv[1])
