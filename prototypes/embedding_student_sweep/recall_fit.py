#!/usr/bin/env python3
"""Recall-at-N per sweep row, with a log-logistic fit.

A hit at N means the true folder is within the student's top N folders.
The fit is logit(recall) = a + b * ln(N), by least squares on the logit
over the measured N. Prints Markdown tables and writes the fits back
into the results file under "recall_fit".
"""
import collections
import json
import math
import sys

SPLIT = "test_recall"


def logit(p):
    return math.log(p / (1.0 - p))


def fit(ns, recalls):
    xs = [math.log(n) for n in ns]
    ys = [logit(r) for r in recalls]
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
    a = my - b * mx
    pred = [1.0 / (1.0 + math.exp(-(a + b * x))) for x in xs]
    resid = max(abs(p - r) for p, r in zip(pred, recalls)) * 100.0
    at = lambda p: math.exp((logit(p) - a) / b)
    return dict(a=a, b=b, max_residual_points=resid, n50=at(0.5), n90=at(0.9))


def span(values, fmt):
    mean = sum(values) / len(values)
    return f"{fmt(mean)} ({fmt(min(values))}–{fmt(max(values))})"


def main(path):
    z = json.load(open(path))
    groups = collections.OrderedDict()
    for r in z["rows"]:
        groups.setdefault((r["heads"], r["k"]), []).append(r)
    ns = sorted(int(n) for n in z["rows"][0][SPLIT])
    pct = lambda v: f"{100 * v:.1f}"

    print("| Heads | k | " + " | ".join(f"hit@{n}" for n in ns) + " |")
    print("| --- | --- |" + " --- |" * len(ns))
    for (heads, k), rows in groups.items():
        name = heads or "none (frozen baseline)"
        cells = [span([r[SPLIT][str(n)] for r in rows], pct) for n in ns]
        print(f"| {name} | {k or '–'} | " + " | ".join(cells) + " |")

    print("\n| Heads | k | a | b | Max residual, points | N for 50% | N for 90% |")
    print("| --- | --- | --- | --- | --- | --- | --- |")
    fits = []
    for (heads, k), rows in groups.items():
        mean = [sum(r[SPLIT][str(n)] for r in rows) / len(rows) for n in ns]
        f = fit(ns, mean)
        per_seed = [fit(ns, [r[SPLIT][str(n)] for n in ns]) for r in rows]
        f["n50_range"] = [min(s["n50"] for s in per_seed), max(s["n50"] for s in per_seed)]
        f["n90_range"] = [min(s["n90"] for s in per_seed), max(s["n90"] for s in per_seed)]
        fits.append(dict(heads=heads, k=k, **f))
        name = heads or "none (frozen baseline)"
        print(f"| {name} | {k or '–'} | {f['a']:.3f} | {f['b']:.3f} | "
              f"{f['max_residual_points']:.2f} | "
              f"{f['n50']:.1f} ({f['n50_range'][0]:.1f}–{f['n50_range'][1]:.1f}) | "
              f"{f['n90']:.0f} ({f['n90_range'][0]:.0f}–{f['n90_range'][1]:.0f}) |")
    z["recall_fit"] = dict(split=SPLIT, form="logit(recall) = a + b * ln(N)",
                           measured_n=ns, rows=fits)
    json.dump(z, open(path, "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1])
