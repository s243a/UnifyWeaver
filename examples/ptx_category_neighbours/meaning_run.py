#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Does breadth in topics add to counts, and what changes with it? The steps of
docs/proposals/CATEGORY_PARENT_MEANING_DESIGN.md that need no judge. CPU, development
only: it says nothing about which cuts or parents are better. From the repo root:

    M=examples/ptx_category_neighbours/meaning_run.py
    python3 $M gate titles.npz          # section 7, step 3: fit on Simple English, score on English
    python3 $M changes titles.npz       # cuts and picks of each arm beside the baseline's
    python3 $M check titles.npz         # every category: descendants.pl with the costs, in SWI and simulated

`titles.npz` comes from encode_titles.py. Output is one line of JSON for each graph or gate.
"""

import argparse
import json
from typing import Dict, List, Optional, Sequence

import categories as C
import compare as Q
import cycle_cuts as K
import encode_titles as E
import meaning as M
import numpy as np

FIT, SCORE, CAP = "wide_simplewiki", "wide_enwiki", 32


class Titles:
    def __init__(self, path: str, topics: int) -> None:
        with np.load(path) as z:
            self.names, self.vectors = z["titles"].tolist(), z["vectors"].astype(np.float64)
            self.about = json.loads(str(z["about"]))
        # Anything else tries the code, and is no result.
        self.planned = (self.about["encoder"], self.about["revision"]) == (E.MODEL, E.REVISION) and topics == M.TOPICS
        self.at = {t: i for i, t in enumerate(self.names)}
        self.centres = M.fit_topics(self.names, self.vectors, topics)
        self.topic = M.topic_of(self.vectors, self.centres)

    def of(self, g: C.Graph):
        """The vectors and topics of a graph's categories, in their order."""
        at = [self.at[t] for t in g.names]             # a title without a vector is an error
        return self.vectors[at], [self.topic[i] for i in at]


def gate(fit: M.Free, score: M.Free, use: np.ndarray, resamples: int = 1000) -> Dict:
    """Counts alone against counts and topics, for the links of ``use``; the interval
    resamples parents. Topics pass if their weight is above 0 and so is the interval.
    A fit that can't be trusted raises M.NoFit."""
    parents = score.parents[use]
    _, at = np.unique(parents, return_inverse=True)
    n, rng = np.bincount(at), np.random.default_rng(0)
    draws = [rng.integers(0, len(n), len(n)) for _ in range(resamples)]
    models = {"counts": ("size",), "counts and topics": ("size", "topics"),
              "topics": ("topics",), "counts and topics at equal size": ("size", "equal")}
    out, good = {"links": int(use.sum()), "parents": len(n), "fitted_on_links": len(fit.links)}, {}
    for name, cols in models.items():
        try:
            w = M.fit(np.stack([getattr(fit, c) for c in cols], axis=1))
        except M.NoFit as why:
            if name in ("counts", "counts and topics"):        # the gate itself; the others only describe
                raise
            out[name] = {"refused": str(why)}
            continue
        s = np.stack([getattr(score, c)[use] for c in cols], axis=1) @ w
        good[name] = M.right(s)
        out[name] = {"weights": [round(float(v), 4) for v in w],
                     "right": round(100 * float(good[name].mean()), 2),
                     "ties": int((abs(s) <= 1e-12).sum()),
                     "log_loss": round(float(np.logaddexp(0, -s).mean()), 4)}
        if name != "counts":
            d = np.bincount(at, good[name] - good["counts"])
            ends = np.percentile([d[i].sum() / n[i].sum() for i in draws], [2.5, 97.5])
            out[name]["over_counts"] = [round(100 * float(v), 2) for v in (d.sum() / n.sum(), *ends)]
    both = out["counts and topics"]
    out["topics_pass"] = both["weights"][1] > 0 and both["over_counts"][1] > 0
    return out


def run_gate(t: Titles) -> Dict:
    free, graphs = {}, {name: C.load(name) for name in (FIT, SCORE)}
    for name, g in graphs.items():
        free[name] = M.free_links(M.Below(g, t.of(g)[1]))
    g, f, other = graphs[SCORE], free[SCORE], set(graphs[FIT].names)
    known = np.array([[g.names[v - 1] in other for v in g.links[k]] for k in f.links])
    both, either = known.all(axis=1), known.any(axis=1)
    out = gate(free[FIT], f, ~both)
    return {"kind": "gate", "titles": t.about, "k": len(t.centres), "fitted_on": FIT, "scored_on": SCORE,
            "left_out": {"another way down": f.another_way, "both titles in the other graph": int(both.sum())},
            "the_plans_encoder": t.planned, **out,
            "sensitivity: no title in the other graph": gate(free[FIT], f, ~either),
            "size_and_topics_correlation": round(float(np.corrcoef(f.size, f.topics)[0, 1]), 3)}


def arms(w: M.Weights) -> Dict[str, Optional[M.Weights]]:
    return {"baseline": None, "counts": M.Weights(1, 0, 0), "meaning": w,
            "without topics": M.Weights(1, 0, w.distance), "without counts": M.Weights(0, 1, w.distance),
            "distance alone": M.Weights(1, 0, 1)}


def run_changes(t: Titles, name: str, w: M.Weights) -> Dict:
    g = C.load(name)
    m = M.Meaning(g, *t.of(g))
    arcs, first = m.below.arcs, m.cut(None).links
    named = lambda ks: [f"{g.names[arcs[k][0] - 1]} > {g.names[arcs[k][1] - 1]}" for k in ks]  # noqa: E731
    p1 = Q.chosen(g, CAP, K.spans_without(g.n, arcs, first))
    cuts = {}
    for arm, weights in arms(w).items():
        c = m.cut(weights)
        cuts[arm] = {"links": len(c.links), "acyclic": K.acyclic(g.n, arcs, c.links), "undecided_groups": len(c.tied),
                     "groups_differ": sum(not set(one.links) <= set(c.links) for one in m.cuts),
                     "picks_moved": Q.moved(p1, Q.chosen(g, CAP, K.spans_without(g.n, arcs, c.links))),
                     "cut": named(c.links)}
    picks = {}
    for arm, shares in (("meaning", M.Shares()), ("without entropy", M.Shares(0.5, 0.5, 0)),
                        ("distance alone", M.Shares(1, 0, 0))):
        ref = M.with_costs(g, m.costs(first, CAP, shares)).reference(CAP).by_span
        p = {x: ref.closest(x)[0] for x in p1}
        picks[arm] = {"moved_from_fewest_descendants": Q.moved(p1, p), "of": len(p)}
    return {"kind": "changes", "data": name, "titles": t.about, "k": len(t.centres), "cap": CAP,
            "the_plans_encoder": t.planned,
            "weights": vars(w), "cuts": cuts, "picks": picks}


def run_check(t: Titles, name: str) -> Dict:
    """The pick in descendants.pl as it stands, against Python: every category in plain
    SWI, and the rows picked for their edges on the simulator of the GPU kernel."""
    import run
    g = C.load(name)
    m = M.Meaning(g, *t.of(g))
    h = M.with_costs(g, m.costs(m.cut(None).links, CAP))
    ref, rows, preds = h.reference(CAP), [[x] for x in range(1, g.n + 1)], ("closest_span/3", "near_span/4")
    low, out = run.lower(h, CAP, preds), {}
    for p in preds:
        swi = run.swi_all(h, CAP, p, rows)["answers"]
        picked = run.picked_rows(h, ref, p)
        got = low[p]["rp"].run_cpu(picked)
        out[p] = {"rows": len(rows), "wrong": sum(a != ref.want(p, r) for a, r in zip(swi, rows, strict=True)),
                  "simulated": len(picked), "simulated_wrong": sum(
                      not run.T.same(a, run.expect(h, ref, p, r)) for a, r in zip(got, picked, strict=True))}
    return {"kind": "check", "data": name, "titles": t.about, "cap": CAP, "predicates": out}


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=("gate", "changes", "check"))
    ap.add_argument("titles")
    ap.add_argument("--topics", type=int, default=M.TOPICS, help="development only; the plan fixes 64")
    args = ap.parse_args(argv)
    t = Titles(args.titles, args.topics)
    if args.stage == "gate":
        print(json.dumps(run_gate(t)))
        return 0
    if args.stage == "check":
        checks = [run_check(t, name) for name in (FIT, SCORE)]
        for line in checks:
            print(json.dumps(line))
        return int(any(p["wrong"] or p["simulated_wrong"] for c in checks for p in c["predicates"].values()))
    g = C.load(FIT)
    f = M.free_links(M.Below(g, t.of(g)[1]))
    size, topics = M.fit(np.stack([f.size, f.topics], axis=1))
    lines: List[Dict] = [run_changes(t, name, M.Weights(float(size), float(topics))) for name in (FIT, SCORE)]
    for line in lines:
        print(json.dumps(line))
    return 0 if all(c["acyclic"] for line in lines for c in line["cuts"].values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
