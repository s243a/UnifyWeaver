#!/usr/bin/env python3
"""How fast does the learned leaky network thin out weight at busy folders?

The learned step-1 network of learn_edges.py (tree graph) has
conductance c_e ∝ ((n1^2 + n2^2) / E[n^2])^(-alpha/2) (floor + s_e)^beta
and a leak g at every folder. This measures the actual per-hop transfer
factor on it and how that factor scales with degree.

For a source at u, the potential ratio v(w) / v(u) at a neighbour w is
the factor for the hop u -> w. On a tree it does not depend on where
the weight came from, as long as it came from u's side. A simple
estimate is c_e / (g + sum of conductances at w): if the leak dominates
the denominator the factor scales like c_e, with exponent alpha; if the
edges dominate it scales like c_e over their sum.
"""
import argparse
import json

import numpy as np

from build_data import load_nouns
from learn_edges import Graph
from teacher_spread import gloss_similarity

BINS = ((1, 2), (3, 5), (6, 15), (16, 10 ** 6))


def slope(x, y):
    xc = x - x.mean()
    return float((xc * (y - y.mean())).sum() / (xc ** 2).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--wordnet-noun", required=True)
    ap.add_argument("--learned", required=True, help="results_learn_edges.json")
    ap.add_argument("--model", default="h64_k12_sel10")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    z = np.load(a.data)
    parent = z["parent"]
    n_f = len(parent)
    child = np.arange(1, n_f)
    sim = gloss_similarity(load_nouns(a.wordnet_noun), z["folder_id"], child, parent[1:])
    gr = Graph(n_f, child, parent[1:], sim, 0.1)
    step = next(m for m in json.load(open(a.learned))["models"]
                if m["label"] == a.model)["graphs"]["tree"]["step1"]
    alpha, beta, g = step["alpha"], step["beta"], step["leak"]
    theta = np.array([alpha, beta, np.log(g)])
    c = np.asarray(gr.conductance(theta, np.zeros(len(child))))
    lu = gr.factor(c, g)
    v = np.concatenate([lu.solve(np.eye(n_f)[:, i:i + 512]) for i in range(0, n_f, 512)], 1)
    diag = np.diag(v)
    deg = gr.degree
    csum = np.bincount(child, c, n_f) + np.bincount(parent[1:], c, n_f)

    # directed hops u -> w: child -> parent and parent -> child
    u = np.concatenate([child, parent[1:]])
    w = np.concatenate([parent[1:], child])
    ce = np.concatenate([c, c])
    factor = v[w, u] / diag[u]                      # column u is the solve for a source at u
    estimate = ce / (g + csum[w])
    lf, ln_w, ln_u = np.log(factor), np.log(deg[w]), np.log(deg[u])
    ln_edge = 0.5 * np.log(deg[u] ** 2 + deg[w] ** 2)

    rows = []
    for lo, hi in BINS:
        m = (deg[w] >= lo) & (deg[w] <= hi)
        nodes = (deg >= lo) & (deg <= hi)
        rows.append(dict(
            degree_of_entered_folder=[lo, hi if hi < 10 ** 6 else None], hops=int(m.sum()),
            folders=int(nodes.sum()), median_factor=float(np.median(factor[m])),
            median_conductance_sum=float(np.median(csum[nodes])),
            leak_share_of_denominator=float(np.median(g / (g + csum[nodes]))),
            slope_vs_edge_degree_term=slope(ln_edge[m], lf[m]) if m.sum() > 2 else None,
            slope_of_edge_conductance=slope(ln_edge[m], np.log(ce[m])) if m.sum() > 2 else None))
    multi = np.linalg.lstsq(np.stack([np.ones_like(lf), ln_u, ln_w], 1), lf, rcond=None)[0]
    out = dict(model=a.model, alpha=alpha, beta=beta, leak=g, hops=len(factor),
               mean_conductance=float(c.mean()),
               slope_vs_edge_degree_term=slope(ln_edge, lf),
               slope_of_edge_conductance_vs_edge_degree_term=slope(ln_edge, np.log(ce)),
               slope_vs_entered_degree=slope(ln_w, lf), slope_vs_left_degree=slope(ln_u, lf),
               joint_fit=dict(left_degree=float(multi[1]), entered_degree=float(multi[2])),
               estimate_log_error_rms=float(np.sqrt(np.mean((np.log(estimate) - lf) ** 2))),
               estimate_slope_vs_edge_degree_term=slope(ln_edge, np.log(estimate)),
               bins=rows)
    json.dump(out, open(a.out, "w"), indent=1)

    print(f"alpha {alpha:.2f}, beta {beta:.2f}, leak {g:.2f}; {len(factor)} directed hops\n")
    print(f"slope of log factor against log sqrt(n_u² + n_w²): {out['slope_vs_edge_degree_term']:.2f}"
          f" (the edge conductance alone: {out['slope_of_edge_conductance_vs_edge_degree_term']:.2f})")
    print(f"against log n of the folder entered: {out['slope_vs_entered_degree']:.2f}; "
          f"of the folder left: {out['slope_vs_left_degree']:.2f}; jointly: "
          f"left {multi[1]:.2f}, entered {multi[2]:.2f}")
    print(f"simple estimate c/(g + Σc): rms log error {out['estimate_log_error_rms']:.3f}, "
          f"slope {out['estimate_slope_vs_edge_degree_term']:.2f}\n")
    print("| Degree of the folder entered | Hops | Median factor | Median Σc at such folders | "
          "Leak's share of g + Σc | Slope of the factor | Slope of the conductance alone |")
    print("| --- | --- | --- | --- | --- | --- | --- |")
    for r in rows:
        lo, hi = r["degree_of_entered_folder"]
        f = lambda x: "–" if x is None else f"{x:.2f}"
        print(f"| {lo}{'+' if hi is None else '–' + str(hi)} | {r['hops']} | {r['median_factor']:.4f} | "
              f"{r['median_conductance_sum']:.2f} | {100 * r['leak_share_of_denominator']:.0f}% | "
              f"{f(r['slope_vs_edge_degree_term'])} | {f(r['slope_of_edge_conductance'])} |")


if __name__ == "__main__":
    main()
