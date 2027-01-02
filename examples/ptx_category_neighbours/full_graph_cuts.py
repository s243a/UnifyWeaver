#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""In how many cycles of the full English category graph do counts (arm A3 of
docs/proposals/CATEGORY_PARENT_MEANING_DESIGN.md) cut other links than file order does (A2)?
Links and counts only: no embedding, no entropy, no judging. CPU, numpy. From the repo root:

    python3 examples/ptx_category_neighbours/full_graph_cuts.py GRAPH LOOPS --commit HASH \\
        --out cuts.json --groups cuts.jsonl

GRAPH and LOOPS are the graph and the ``loops.jsonl`` of the one run of full_graph_loops.py;
both have to have the hashes in results/full_graph_loops.json. Every usable group is looked at.

* A2 takes the smallest cut that comes first in the file.
* A3 takes the one whose links have the lowest total of ``g``, the first in the file on a tie.
  ``g`` is the percentile of log(1 + n(parent)) - log(1 + n(child)), with n the categories below
  and the links inside each one's *own* group out, as the design says. The percentiles come from
  20,000 of the links outside every group, drawn with seed 0. Each is taken out first, and those
  whose child has another way down are then left out.

Set before the run, for the test of A3 against A2: a group where both cut the same links can't be
decided, nor one where the counts tie, so with fewer than 40 left the test is infeasible. With 40 to 69 it can reach the
design's floor but not the 70 it was planned for. That a group differs doesn't say who is right.
"""

import argparse
import collections
import hashlib
import json
import math
import resource
import sys
import time
from pathlib import Path

import cycle_cuts as K
import full_graph_loops as F
import meaning as M
import numpy as np

DRAWN, SEED = 20_000, 0                                 # the design's size limit for percentiles
FLOOR, PLANNED = 40, 70                                 # decided groups the design needs, and plans for


class Below(F.Below):
    """``F.Below`` for many walks. What lies below the largest group is found once: a walk that
    enters that group from outside has all of it, so it is added and not walked again."""

    def __init__(self, n, p, c, at):
        super().__init__(n, p, c, at)
        size = np.bincount(at[at >= 0])
        self.place = np.zeros(n, np.int64)
        self.big = int(size.argmax()) if len(size) else -2
        self.all_of_it = None
        if self.big >= 0:
            self.all_of_it = self.reach(np.flatnonzero(at == self.big))

    def new(self, now):
        """Those not seen yet, each once: the last to write its place stays. No sorting."""
        now = now[self.seen[now] != self.turn]
        places = np.arange(len(now))
        self.place[now] = places
        return now[self.place[now] == places]

    def reach(self, now):
        self.turn += 1
        while len(now):
            self.seen[now] = self.turn
            now = self.new(self.children(now))
        return np.flatnonzero(self.seen == self.turn)

    def count(self, v, but=-1):
        """(how many lie below ``v``, whether ``but`` is one of them). The links inside v's own group
        are out, and so is the link from ``v`` to ``but``."""
        self.turn += 1
        now = self.children(np.array([v]))
        now = self.new(now[(now != but) & (now != v) & ((self.at[now] != self.at[v]) | (self.at[now] < 0))])
        n, whole = 0, False
        while len(now):
            self.seen[now] = self.turn
            n += len(now)
            if not whole and (self.at[now] == self.big).any():
                whole = True
                n += np.count_nonzero(self.seen[self.all_of_it] != self.turn)
                self.seen[self.all_of_it] = self.turn
            now = self.new(self.children(now))
        return n, but >= 0 and bool(self.seen[but] == self.turn)


def wider(a, b):
    return math.log1p(a) - math.log1p(b)


def draw(p, c, at, below):
    """(``wider`` for each link drawn that says which end is broader, notes)."""
    outside = np.flatnonzero((at[p] < 0) | (at[p] != at[c]))
    if len(outside) > DRAWN:
        outside = outside[np.sort(np.random.default_rng(SEED).choice(len(outside), DRAWN, replace=False))]
    own, out = {}, []
    for u, v in zip(p[outside].tolist(), c[outside].tolist()):
        n, again = below.count(u, but=v)
        if not again:
            if v not in own:
                own[v] = below.count(v)[0]
            out.append(wider(n, own[v]))
    x = np.array(out)
    return x, {"drawn": len(outside), "used": len(x), "child_has_another_way": len(outside) - len(x),
               "places_sha256": hashlib.sha256(outside.astype("<i8").tobytes()).hexdigest(),
               "parent_has_more": int((x > 1e-12).sum()), "same": int((abs(x) <= 1e-12).sum())}


def choose(sets, raw, rank):
    """(A3's cut, the sets with the lowest total, whether their totals only tie as percentiles)."""
    total = [round(math.fsum(rank[k] for k in s), M.DIGITS) for s in sets]
    best = [s for s, t in zip(sets, total) if t == min(total)]
    return best[0], best, len({round(math.fsum(raw[k] for k in s), M.DIGITS) for s in best}) > 1


def compare(path, groups, sha256=None):
    clock, times = time.perf_counter(), {}

    def lap(name):
        nonlocal clock
        times[name], clock = round(time.perf_counter() - clock, 1), time.perf_counter()
        print(f"  {name}: {times[name]} s", file=sys.stderr, flush=True)

    titles, p, c, notes = F.read(path)
    n = len(titles)
    if sha256 not in (None, notes["sha256"]):
        raise SystemExit(f"{path} is not the graph of the census")
    lap("read")
    members, links, at = F.find_groups(n, p, c)
    below = Below(n, p, c, at)
    lap("groups")
    x, drawn = draw(p, c, at, below)
    rank_of = M.Rank(x)
    lap("links drawn")
    by_title = {titles[vs[0]]: g for g, vs in enumerate(members)}
    rows = []
    for old in groups:
        vs, own = members[by_title[old["titles"][0]]], links[by_title[old["titles"][0]]]
        arcs = {j: (int(p[j]), int(c[j])) for j in own}
        names = [f"{titles[u]} > {titles[v]}" for u, v in arcs.values()]
        size = {v: below.count(v)[0] for v in vs}
        sets, _, done, _ = K.smallest_sets(arcs, F.MOST_STEPS, K.back_arcs(arcs))
        if ([titles[v] for v in vs], names, list(size.values()), len(sets), len(sets[0]), done) != \
                (old["titles"], old["arcs"], old["below"], old["choices"], old["cut"], True):
            raise RuntimeError(f"the group of {old['titles'][0]} isn't as it was counted")
        raw = {j: wider(size[u], size[v]) for j, (u, v) in arcs.items()}
        rank = {j: float(rank_of(d)) for j, d in raw.items()}
        name = dict(zip(arcs, names))
        cut, best, collapsed = choose(sets, raw, rank)
        rows.append({"titles": old["titles"], "size": len(vs), "admin": old["admin"], "below": old["below"],
                     "choices": len(sets), "file_order_cuts": [name[j] for j in sets[0]],
                     "counts_cut": [name[j] for j in cut], "differ": cut != sets[0],
                     "tied": len(best), "tied_only_as_percentiles": collapsed})
    lap("cuts")
    out = {"graph": {**notes, "categories": n, "links": len(p)}, "links_drawn": drawn,
           "groups": tally(rows), "without_admin_titles": tally([r for r in rows if not r["admin"]])}
    out["the_test_of_counts_against_file_order"] = verdict(out["groups"]["all"]["counts_decide_and_differ"])
    return out, rows, times


def verdict(differ):
    """``differ`` leaves out the groups where the counts tie: there the file decides for A3 too."""
    return ("infeasible" if differ < FLOOR else "can reach the floor, not the number planned" if differ < PLANNED
            else "can reach the number planned, if few of them are undecided")


def tally(rows):
    def one(some):
        tied = [r for r in some if r["tied"] > 1]
        return {"groups": len(some), "differ": sum(r["differ"] for r in some),
                "counts_tie": len(tied), "counts_decide_and_differ": sum(r["differ"] and r["tied"] == 1 for r in some),
                "tie_only_as_percentiles": sum(r["tied_only_as_percentiles"] for r in some)}
    two = [r for r in rows if r["size"] == 2]
    # For John's question about loops. Entropy can go against the count only if the side with fewer
    # below has at least two; where the counts tie it can only settle the tie.
    apart = [r for r in two if r["below"][0] != r["below"][1]]
    turn = [r for r in apart if min(r["below"]) >= 2]
    ties = collections.Counter(max(r["below"]) >= 2 for r in two if r["below"][0] == r["below"][1])
    return {"all": one(rows), "two_categories": one(two), "larger": one([r for r in rows if r["size"] > 2]),
            "entropy_in_a_pair": {"could_go_against_counts": len(turn), "could_settle_a_tie": ties[True],
                                  "neither": len(two) - len(turn) - ties[True],
                                  "titles_below_at_most": sum(min(b, F.SAMPLE) for r in turn for b in r["below"])}}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("graph", type=Path)
    ap.add_argument("loops", type=Path, help="loops.jsonl of full_graph_loops.py")
    ap.add_argument("--commit", required=True, help="the full hash this has to run at, with no tracked file changed")
    ap.add_argument("--census", type=Path, default=Path(__file__).with_name("results") / "full_graph_loops.json")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--groups", type=Path, required=True, help="one line for each group")
    a = ap.parse_args(argv)
    if F.git("rev-parse", "HEAD") != a.commit or F.git("status", "--porcelain", "-uno"):
        raise SystemExit(f"not a clean checkout of {a.commit}")
    for f in (a.out, a.groups):
        if f.exists():
            raise SystemExit(f"{f} is there already")
    census, data = json.loads(a.census.read_text(encoding="utf-8")), a.loops.read_bytes()
    if hashlib.sha256(data).hexdigest() != census["groups_sha256"]:
        raise SystemExit(f"{a.loops} is not the file of the census")
    out, rows, times = compare(a.graph, [json.loads(line) for line in data.decode("utf-8").splitlines()],
                               census["graph"]["sha256"])
    lines = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows)
    a.groups.write_text(lines, encoding="utf-8")
    out.update(kind="full_graph_cuts", commit=a.commit, census_commit=census["commit"],
               loops_sha256=census["groups_sha256"], seed=SEED, numpy=np.__version__,
               groups_sha256=hashlib.sha256(lines.encode()).hexdigest())
    a.out.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=1), flush=True)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024
    print(f"seconds: {times}, peak memory: {peak} MB", file=sys.stderr)


if __name__ == "__main__":
    main()
