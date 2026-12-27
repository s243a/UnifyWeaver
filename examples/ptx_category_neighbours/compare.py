#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""What changes when a parent is ranked by what is below it (see DESCENDANTS.md).
CPU, no Prolog. From the repo root:

    C=examples/ptx_category_neighbours/compare.py
    python3 $C --out compare.jsonl                   # both slices, about a minute
    python3 $C report compare.jsonl                  # Markdown tables

Four orders of the same parents, smallest first, are compared:

    children   how many children (the control, near/4)
    spans      distinct descendants, a cycle's members tied (near_span/4)
    cut        distinct descendants once the fewest links are out that leave no cycle
    dfs        the same once a depth-first search's back links are out

Which parents may be picked is the same for all: 2 to CAP children in the graph
as it is.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import resource
import statistics
import subprocess
import sys
import time
import tracemalloc
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import categories as C
import cycle_cuts as K
import descendants as D

ORDERS = (("children", "spans"), ("spans", "cut"), ("spans", "dfs"), ("cut", "dfs"))


def pairs(a: Sequence[int], b: Sequence[int], groups: Sequence[Sequence[int]]) -> Dict[str, int]:
    """How often two orders agree on which of two parents of one group is the
    smaller. A pair tied in either is counted apart."""
    out = {"same": 0, "opposite": 0, "tied": 0}
    for ps in groups:
        for i, p in enumerate(ps):
            ap, bp = a[p], b[p]
            for q in ps[:i]:
                sign = (ap > a[q] or -(ap < a[q])) * (bp > b[q] or -(bp < b[q]))
                out["same" if sign > 0 else "opposite" if sign else "tied"] += 1
    return out


def chosen(g: C.Graph, cap: int, order: Sequence[int]) -> Dict[int, int]:
    """The parent each category gets, where it has an eligible one."""
    return {x: min(ps, key=lambda p: order[p]) for x in range(1, g.n + 1) if (ps := D.eligible(g, cap, x))}


def moved(a: Dict[int, int], b: Dict[int, int]) -> int:
    return sum(a[x] != b[x] for x in a)


def orders_of(g: C.Graph) -> Tuple[Dict[str, List[int]], List[K.Cut], List[int]]:
    arcs = [(p, c) for c, p in g.links]
    cuts, dfs = K.cuts(g.n, arcs), K.dfs_cut(g.n, arcs)
    cut = sorted(k for one in cuts for k in one.links)
    return {"children": [g.size.get(v, 0) for v in range(g.n + 1)], "spans": D.spans(g.n, g.down),
            "cut": K.spans_without(g.n, arcs, cut), "dfs": K.spans_without(g.n, arcs, dfs)}, cuts, dfs


def compare(name: str, cap: int) -> Dict[str, Any]:
    g = C.load(name)
    arcs = [(p, c) for c, p in g.links]
    orders, cuts, dfs = orders_of(g)
    cut = sorted(k for one in cuts for k in one.links)
    spans = orders["spans"]
    own = {x: D.eligible(g, cap, x) for x in range(1, g.n + 1)}
    parents = sorted({p for ps in own.values() for p in ps})
    several = [ps for ps in own.values() if len(ps) > 1]
    picks = {k: chosen(g, cap, order) for k, order in orders.items()}
    named = lambda ks: [[g.names[p - 1], g.names[c - 1]] for p, c in (arcs[k] for k in ks)]  # noqa: E731
    # Which of the smallest sets is taken is a convention, so try each of the others,
    # one component at a time.
    others = []
    for one in cuts:
        for ks in (one.optimal or [])[1:]:
            order = K.spans_without(g.n, arcs, sorted((set(cut) - set(one.links)) | set(ks)))
            others.append(moved(picks["cut"], chosen(g, cap, order)))
    tsv = C.REPO / "data" / "benchmark" / name / "category_parent.tsv"
    on_cycle = {v for one in cuts for v in one.nodes}
    return {
        "kind": "compare", "data": name, "cap": cap, "categories": g.n, "links": len(g.links),
        "sha256": {"file": hashlib.sha256(tsv.read_bytes()).hexdigest(),
                   "links": hashlib.sha256(json.dumps(g.links).encode()).hexdigest(),
                   "spans": hashlib.sha256(json.dumps(spans[1:]).encode()).hexdigest()},
        "spans_equal_walked": spans == D.walked_spans(g.n, g.down),
        "coverage": C.coverage(g, cap),
        "eligible_parents": len(parents), "eligible": len(picks["spans"]), "several": len(several),
        "cycles": {"components": sorted(len(one.nodes) for one in cuts), "nodes": len(on_cycle),
                   "eligible_parents": len(on_cycle & set(parents))},
        "cut": {"removed": len(cut), "links": named(cut), "acyclic": K.acyclic(g.n, arcs, cut),
                "acyclic_before": K.acyclic(g.n, arcs), "gap": sum(one.gap for one in cuts),
                "unfinished": sum(one.optimal is None for one in cuts),
                "parts": [{"nodes": len(one.nodes), "links": one.arcs, "removed": len(one.links), "lower": one.lower,
                           "disjoint_cycles": one.disjoint_cycles, "steps": one.steps,
                           "smallest_sets": one.optimal and len(one.optimal)} for one in cuts],
                "other_sets_tried": len(others), "other_sets_move": [min(others, default=0), max(others, default=0)]},
        "dfs": {"removed": len(dfs), "links": named(dfs), "acyclic": K.acyclic(g.n, arcs, dfs)},
        "orders": {f"{a} / {b}": {
            "moved": moved(picks[a], picks[b]),
            "counts_differ": sum(orders[a][p] != orders[b][p] for p in parents),
            "same_child": pairs(orders[a], orders[b], several),
            "all_parents": pairs(orders[a], orders[b], [parents])} for a, b in ORDERS},
        "span_over_half": sum(2 * spans[p] > g.n for p in parents),
        "largest": [[g.names[p - 1], g.size[p], spans[p]]
                    for p in sorted(parents, key=lambda p: -spans[p])[:8]],
    }


def cost(name: str, repeats: int = 7) -> Dict[str, Any]:
    """Time and memory of the preparation, in a process of its own: the median
    time without tracing, then the peak that Python allocated for it. The peak of
    the process, links and Python included, is after the spans."""
    g = C.load(name)
    arcs = [(p, c) for c, p in g.links]
    out: Dict[str, Any] = {"kind": "cost", "data": name, "python": sys.version.split()[0], "repeats": repeats}
    for what, work in (("spans", lambda: D.spans(g.n, g.down)), ("walked", lambda: D.walked_spans(g.n, g.down)),
                       ("cut", lambda: K.cuts(g.n, arcs)), ("dfs", lambda: K.dfs_cut(g.n, arcs))):
        times = []
        for _ in range(repeats):
            t = time.perf_counter()
            work()
            times.append(time.perf_counter() - t)
        if what == "spans":
            out["process_peak_mb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)
        tracemalloc.start()
        work()
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        out[what] = {"ms": round(1e3 * statistics.median(times), 1), "peak_mb": round(peak / 2 ** 20, 2)}
    return out


def share(one: Dict[str, int]) -> str:
    n = one["same"] + one["opposite"]
    if not n:
        return f"- ({one['tied']:,} tied)"
    agree = f"{100 * one['same'] / n:.1f}%"
    if agree == "100.0%" and one["opposite"]:
        agree = "over 99.9%"
    return f"{agree}, {one['opposite']:,} opposite ({one['tied']:,} tied)"


def report(paths: Sequence[str]) -> None:
    recs = [json.loads(l) for p in paths for l in Path(p).read_text().splitlines()]
    print("| data | orders | picks another parent | same winner, several eligible | pairs in the same order: "
          "parents of one category | all eligible parents |\n|---|---|---:|---:|---|---|")
    for r in recs:
        if r["kind"] == "compare":
            for names, o in r["orders"].items():
                print(f"| {r['data']} | {names} | {o['moved']:,} of {r['eligible']:,} | "
                      f"{100 * (1 - o['moved'] / r['several']):.1f}% of {r['several']:,} | "
                      f"{share(o['same_child'])} | {share(o['all_parents'])} |")
    print("\n| data | component: categories / links | taken out: fewest | proved by disjoint cycles | "
          "sets as small | search steps |\n|---|---|---:|---:|---:|---:|")
    for r in recs:
        if r["kind"] == "compare":
            for p in r["cut"]["parts"]:
                print(f"| {r['data']} | {p['nodes']} / {p['links']} | {p['removed']} | {p['disjoint_cycles']} | "
                      f"{p['smallest_sets'] or 'not finished'} | {p['steps']} |")
    print("\n| data | step | median ms | peak MB allocated |\n|---|---|---:|---:|")
    for r in recs:
        if r["kind"] == "cost":
            for what in ("spans", "walked", "cut", "dfs"):
                print(f"| {r['data']} | {what} | {r[what]['ms']} | {r[what]['peak_mb']} |")


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", nargs="?", choices=("compare", "cost", "report"), default="compare")
    ap.add_argument("files", nargs="*", help="report: JSON-lines files")
    ap.add_argument("--data", default="wide_enwiki,wide_simplewiki")
    ap.add_argument("--cap", type=int, default=32)
    ap.add_argument("--out", help="append JSON lines here")
    args = ap.parse_args(argv)
    if args.stage == "report":
        report(args.files)
        return 0
    fine = True
    for name in args.data.split(","):
        if args.stage == "cost":
            print(json.dumps(cost(name)))
            continue
        rec = compare(name, args.cap)
        fine &= rec["spans_equal_walked"] and rec["cut"]["acyclic"] and rec["dfs"]["acyclic"]
        for line in (json.dumps(rec), subprocess.run([sys.executable, __file__, "cost", "--data", name],
                                                     capture_output=True, text=True, check=True).stdout.strip()):
            print(line, flush=True)
            if args.out:
                with open(args.out, "a") as fh:
                    fh.write(line + "\n")
    return 0 if fine else 1


if __name__ == "__main__":
    raise SystemExit(main())
