#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Which count says best which end of a link is the parent: children, descendants or
both? For docs/proposals/CATEGORY_PARENT_MEANING_DESIGN.md. CPU, a few seconds, needs
numpy. From the repo root:

    python3 examples/ptx_category_neighbours/direction_counts.py

Every link outside a cycle is a free example: the parent is known. The link is taken out
before counting, or the parent would have everything the child has. A link whose child can
still be reached another way is left out, for the same reason. Weights are fitted on one
graph and scored on the other. "Right" counts a tie as half. The interval resamples
parents, since links of one parent are not independent. The two graphs share titles, so
they are not independent either.
"""

import collections
import json
import math

import categories as C
import cycle_cuts as K
import descendants as D
import numpy as np

GRAPHS = ("wide_simplewiki", "wide_enwiki")
MODELS = {"descendants": [0], "children": [1], "both": [0, 1]}


def differences(g):
    """For each usable link: log(1 + count) of the parent less that of the child, for
    descendants and for children; and the parent."""
    arcs = [(p, c) for c, p in g.links]
    inside = {k for _, own in K.cyclic_parts(g.n, arcs) for k in own}
    down = collections.defaultdict(list)
    for k, (p, c) in enumerate(arcs):
        if k not in inside:
            down[p].append(c)
    whole = [0] * (g.n + 1)
    for (v,) in D.components(g.n, down):
        whole[v] = 1 << v
        for c in down.get(v, ()):
            whole[v] |= whole[c]
    rows, parents = [], []
    for k, (p, c) in enumerate(arcs):
        if k in inside:
            continue
        rest = 0
        for q in down[p]:
            if q != c:
                rest |= whole[q]
        if rest >> c & 1:
            continue
        rows.append((math.log1p(rest.bit_count()) - math.log1p(whole[c].bit_count() - 1),
                     math.log1p(len(down[p]) - 1) - math.log1p(len(down.get(c, ())))))
        parents.append(p)
    return np.array(rows), np.array(parents)


def fit(x):
    """Logistic regression with no constant: swapping the ends must swap the answer."""
    w = np.zeros(x.shape[1])
    for _ in range(50):
        q = 1 / (1 + np.exp(np.clip(x @ w, -30, 30)))
        w += np.linalg.solve((x * (q * (1 - q))[:, None]).T @ x, x.T @ q)
    return w


def main():
    data = {name: differences(C.load(name)) for name in GRAPHS}
    for train, test in (GRAPHS, GRAPHS[::-1]):
        (x, _), (y, parents) = data[train], data[test]
        out, right = {"fitted_on": train, "scored_on": test, "links": len(y)}, {}
        for name, cols in MODELS.items():
            w = fit(x[:, cols])
            s = y[:, cols] @ w
            right[name] = (s > 1e-12) + 0.5 * (abs(s) <= 1e-12)
            out[name] = {"weights": [round(float(v), 2) for v in w], "right": round(100 * float(right[name].mean()), 1),
                         "log_loss": round(float(np.logaddexp(0, -s).mean()), 4)}
        _, at = np.unique(parents, return_inverse=True)
        n, rng = np.bincount(at), np.random.default_rng(0)
        draws = [rng.integers(0, len(n), len(n)) for _ in range(1000)]
        for name in ("children", "both"):
            d = np.bincount(at, right[name] - right["descendants"])
            ends = np.percentile([d[i].sum() / n[i].sum() for i in draws], [2.5, 97.5])
            out[f"{name}_minus_descendants"] = [round(100 * float(v), 1) for v in (d.sum() / n.sum(), *ends)]
        apart = y[:, 0] * y[:, 1] < 0
        out["disagree"] = {"links": int(apart.sum()),
                           "descendants_right": round(100 * float((y[apart, 0] > 0).mean()), 1)}
        print(json.dumps(out))


if __name__ == "__main__":
    main()
