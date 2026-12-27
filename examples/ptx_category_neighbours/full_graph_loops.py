#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""How many cycles does the full English category graph have, and could Part 1 of
docs/proposals/CATEGORY_PARENT_MEANING_DESIGN.md be tested on them? Links and titles
only: no embedding, no entropy, no judging. CPU, numpy. From the repo root:

    python3 examples/ptx_category_neighbours/full_graph_loops.py \\
        data/benchmark/enwiki_named/category_parent.tsv --commit HASH --out loops.json --groups loops.jsonl

A *group* is a strongly connected component with a cycle, as in cycle_cuts.py. It is
*fresh* if none of its categories is in a ``wide_*`` slice, and *usable* if it is fresh,
all its smallest cuts were found, and there is more than one. The limits here are far
tighter than the design's 200,000 steps, so *usable* is a lower bound. Fresh groups that ran
into a limit are counted apart. Every limit is on steps or sizes and not on time, so a run
can be repeated. A bad line, a title that isn't UTF-8, a slice that isn't the pinned one,
another commit or a changed file stops the run.

What lies below a category is counted in two ways: with the links inside its *own* group
out, as the design says, and with those inside *every* group out, as meaning.py does. The
design's way is the one to use here; the other shows how much hangs on it.
"""

import argparse
import collections
import hashlib
import json
import re
import resource
import subprocess
import sys
import time
from pathlib import Path

import categories as C
import cycle_cuts as K
import descendants as D
import numpy as np

CAP = 32                                                # a parent is eligible with 2 to CAP children
MOST_ARCS, MOST_STEPS, MOST_SETS = 60, 1000, 10_000     # beyond these a group's cuts are not looked for
SAMPLE = 10_000                                         # the design takes H from at most so many categories
# The slices whose cycles have been looked at. A group that shares a title with one isn't fresh.
SLICES = {
    "wide_enwiki": "9be8d6b1fd6ccbee8c05f688d567bfc14b21b1db5d8d119189301fd9bdf1e526",
    "wide_enwiki_cyber": "0798b4483bfccae553bec1ff0ab954c27d1ca3ec97c2e9ad6ac5bd09efd8509e",
    "wide_enwiki_math": "b6b135061db5db1410ffcc3f961cf76501d48742f61e7971489c442793af6d6e",
    "wide_enwiki_stats": "f83528847f88a3112505a5a236c69414d3ad41eb27c05a9ef237b76579a0addf",
    "wide_enwiki_sysinfo": "b27b04f6d812834e5440dbf1a53f2256edf0bbb65225ecb65655ff3eb41d408d",
    "wide_enwiki_systheory": "53b10e4218e1766ef614c6ab64f44508b35a5e18cf5f7d740519c820e2cca717",
    "wide_simplewiki": "30cf1b04cf8a98d9f30f04be17abf44aa1049a84c37f267ef9af53c479be6e6a",
}
# Housekeeping and list-like titles, as in prototypes/mu_cosine/find_data_gaps.py. Counted apart, not left out.
ADMIN = re.compile(r"(Wikipedia|Articles?_|All_|Hidden_|CS1|Pages_|Webarchive|Commons|_stubs?$|Stub|"
                   r"Redirects|Short_desc|Use_|Templates?|Track|_by_|_in_\d|established_in|introductions|"
                   r"disambiguation|_people$|_journals$|_awards$|Wikipedians)")


def read(path):
    """(titles, parents, children, notes): 0-based ids by first appearance, each link once, in file order."""
    ids, parent, child, sha = {}, [], [], hashlib.sha256()
    with open(path, "rb") as fh:
        head = fh.readline()
        if head.rstrip(b"\r\n") != b"child\tparent":
            raise SystemExit(f"{path}: the first line is not 'child<TAB>parent'")
        sha.update(head)
        for place, line in enumerate(fh, 2):
            sha.update(line)
            two = line.rstrip(b"\r\n").split(b"\t")
            if len(two) != 2 or not two[0] or not two[1]:
                raise SystemExit(f"{path}: line {place} is not two titles")
            child.append(ids.setdefault(two[0], len(ids)))
            parent.append(ids.setdefault(two[1], len(ids)))
    try:
        titles = [t.decode("utf-8") for t in ids]
    except UnicodeDecodeError as e:
        raise SystemExit(f"{path}: a title is not UTF-8: {e}") from None
    p, c = np.array(parent, np.int64), np.array(child, np.int64)
    _, first = np.unique(p * max(len(ids), 1) + c, return_index=True)
    first.sort()
    notes = {"sha256": sha.hexdigest(), "lines": len(p), "repeated_links": len(p) - len(first)}
    return titles, p[first], c[first], notes


def core(n, p, c, keep):
    """The places of the links left when categories with nothing above or nothing below are taken off
    again and again. None is left exactly when there is no cycle."""
    keep = np.flatnonzero(keep)
    while len(keep):
        above, below = np.zeros(n, bool), np.zeros(n, bool)
        above[c[keep]] = below[p[keep]] = True
        both = above & below
        left = keep[both[p[keep]] & both[c[keep]]]
        if len(left) == len(keep):
            break
        keep = left
    return keep


def find_groups(n, p, c):
    """Every group: its categories, and its links by place. Links from a category to itself count."""
    own = p == c
    k = core(n, p, c, ~own)
    nodes = np.unique(np.concatenate([p[k], c[k]]))
    down = collections.defaultdict(list)
    for a, b in zip((np.searchsorted(nodes, p[k]) + 1).tolist(), (np.searchsorted(nodes, c[k]) + 1).tolist()):
        down[a].append(b)
    at, members = np.full(n, -1, np.int64), []
    comps = [m for m in D.components(len(nodes), down) if len(m) > 1]
    for m in sorted([nodes[v - 1] for v in m] for m in comps):
        at[m] = len(members)
        members.append([int(v) for v in m])
    alone = [int(v) for v in np.unique(p[own]) if at[v] < 0]
    for v in alone:
        at[v] = len(members)
        members.append([v])
    inside = np.flatnonzero((at[p] >= 0) & (at[p] == at[c]))
    links = [[] for _ in members]
    for j in inside.tolist():
        links[at[p[j]]].append(j)
    rest = np.ones(len(p), bool)
    rest[inside] = False
    if len(core(n, p, c, rest)):                        # a check that shares nothing with Tarjan
        raise RuntimeError("a cycle runs outside the groups")
    return members, links, at


class Below:
    """The distinct categories below one, with every link inside its own group taken out."""

    def __init__(self, n, p, c, at):
        order = np.argsort(p, kind="stable")
        self.child, self.start = c[order].astype(np.int32), np.zeros(n + 1, np.int64)
        np.cumsum(np.bincount(p, minlength=n), out=self.start[1:])
        self.at, self.seen, self.turn = at, np.zeros(n, np.int32), 0

    def children(self, vs):
        first, count = self.start[vs], self.start[vs + 1] - self.start[vs]
        total = int(count.sum())
        if not total:
            return self.child[:0]
        skip = np.repeat(first - np.concatenate([[0], np.cumsum(count)[:-1]]), count)
        return self.child[skip + np.arange(total)]

    def __call__(self, v):
        self.turn += 1
        now = np.unique(self.children(np.array([v])))
        now = now[self.at[now] != self.at[v]]           # what is outside a group never leads back into it
        found = []
        while len(now):
            self.seen[now] = self.turn
            found.append(now)
            now = self.children(now)
            now = np.unique(now[self.seen[now] != self.turn])
        return np.concatenate(found) if found else self.child[:0]


def tied_picks(p, c, at, size):
    """Categories with two or more eligible parents in one group. Tied spans leave them to file order
    whenever that group has the smallest span."""
    ok = (size[p] >= 2) & (size[p] <= CAP) & (at[p] >= 0) & (p != c)
    pairs, times = np.unique(np.stack([c[ok], at[p[ok]]]), axis=1, return_counts=True)
    return len(np.unique(pairs[0][times > 1]))


def slice_titles(slices=SLICES):
    out = set()
    for name, want in slices.items():
        data = (C.REPO / "data" / "benchmark" / name / "category_parent.tsv").read_bytes()
        if hashlib.sha256(data).hexdigest() != want:
            raise SystemExit(f"{name} is not the pinned slice")
        for line in data.decode("utf-8").splitlines()[1:]:
            out.update(line.split("\t"))
    return out


def count(path, known):
    clock, times = time.perf_counter(), {}

    def lap(name):
        nonlocal clock
        times[name], clock = round(time.perf_counter() - clock, 1), time.perf_counter()
        print(f"  {name}: {times[name]} s", file=sys.stderr, flush=True)

    titles, p, c, notes = read(path)
    n = len(titles)
    lap("read")
    members, links, at = find_groups(n, p, c)
    lap("groups")
    size, below = np.bincount(p, minlength=n), Below(n, p, c, at)
    out_of_all = (at[p] < 0) | (at[p] != at[c])
    below_all = Below(n, p[out_of_all], c[out_of_all], at)
    need, rows = np.zeros(n, bool), []
    for g, (vs, own) in enumerate(zip(members, links)):
        names = [titles[v] for v in vs]
        row = {"size": len(vs), "links": len(own), "fresh": not known.intersection(names),
               "admin": any(ADMIN.search(t) for t in names)}
        if len(own) > MOST_ARCS:
            state = "too large to try"
        else:
            arcs = {j: (int(p[j]), int(c[j])) for j in own}
            sets, _, done, _ = K.smallest_sets(arcs, MOST_STEPS, K.back_arcs(arcs))
            state = ("not settled" if not done else "over the limit of sets" if len(sets) > MOST_SETS
                     else "one smallest cut" if len(sets) == 1 else "a choice")
            row.update(cut=len(sets[0]) if done else None, choices=len(sets) if done else None)
        row.update(state=state, usable=row["fresh"] and state == "a choice")
        if row["usable"]:
            found = [below(v) for v in vs]
            row.update(titles=names, below=[len(f) for f in found],
                       below_all_groups_out=[len(below_all(v)) for v in vs],
                       arcs=[f"{titles[p[j]]} > {titles[c[j]]}" for j in own])
            for f in found:
                if len(f) <= SAMPLE:
                    need[f] = True
        rows.append(row)
    lap("cuts and categories below")

    def sign(two):
        return (two[0] > two[1]) - (two[0] < two[1])

    def tally(some):
        two = [r for r in some if r["size"] == 2]
        return {"groups": len(some), "two_categories": len(two),
                "two_and_counts_differ": sum(r["below"][0] != r["below"][1] for r in two),
                "two_and_counts_tie": sum(r["below"][0] == r["below"][1] for r in two),
                "two_and_reversed_with_all_groups_out": sum(
                    sign(r["below"]) * sign(r["below_all_groups_out"]) < 0 for r in two),
                "two_and_a_tie_on_one_side_only": sum(
                    (sign(r["below"]) == 0) != (sign(r["below_all_groups_out"]) == 0) for r in two),
                "two_and_entropy_could_differ": sum(max(r["below"]) >= 2 for r in two),
                "two_and_either_side_empty": sum(min(r["below"]) == 0 for r in two)}

    def states(some):
        return {k: {"groups": len(own), "two_categories": sum(r["size"] == 2 for r in own)}
                for k in sorted({r["state"] for r in some}) for own in [[r for r in some if r["state"] == k]]}

    usable = [r for r in rows if r["usable"]]
    large = sum(b > SAMPLE for r in usable for b in r["below"])
    sizes = collections.Counter(r["size"] for r in rows)
    out = {"graph": {**notes, "categories": n, "links": len(p), "links_to_itself": int((p == c).sum())},
           "groups": len(rows), "categories_on_a_cycle": sum(r["size"] for r in rows),
           "largest": sorted((r["size"] for r in rows), reverse=True)[:10],
           "sizes": {str(k): sizes[k] for k in sorted(sizes)},
           "fresh": sum(r["fresh"] for r in rows), "states": states(rows),
           "states_of_fresh": states([r for r in rows if r["fresh"]]),
           "usable": tally(usable), "usable_without_admin_titles": tally([r for r in usable if not r["admin"]]),
           # only what lies below the members: the links used for percentiles need titles too
           "titles_below_in_sets_up_to_the_sample": int(need.sum()), "sets_over_the_sample": large,
           "titles_below_at_most": int(need.sum()) + large * SAMPLE,
           "picks_that_can_tie_in_a_group": tied_picks(p, c, at, size),
           "limits": {"cap": CAP, "arcs": MOST_ARCS, "steps": MOST_STEPS, "sets": MOST_SETS, "sample": SAMPLE}}
    return out, rows, times


def git(*args):
    return subprocess.run(["git", "-C", str(C.REPO), *args], capture_output=True, text=True, check=True).stdout.strip()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("graph", type=Path)
    ap.add_argument("--commit", required=True, help="the full hash this has to run at, with no tracked file changed")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--groups", type=Path, required=True, help="one line for each usable group")
    a = ap.parse_args(argv)
    if git("rev-parse", "HEAD") != a.commit or git("status", "--porcelain", "-uno"):
        raise SystemExit(f"not a clean checkout of {a.commit}")
    for f in (a.out, a.groups):
        if f.exists():
            raise SystemExit(f"{f} is there already")
    stat, known = a.graph.stat(), slice_titles()
    out, rows, times = count(a.graph, known)
    out["graph"].update(bytes=stat.st_size, changed=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(stat.st_mtime)))
    lines = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows if r["usable"])
    a.groups.write_text(lines, encoding="utf-8")
    out.update(kind="full_graph_loops", commit=a.commit, slices=SLICES, slice_titles=len(known),
               numpy=np.__version__, groups_sha256=hashlib.sha256(lines.encode()).hexdigest())
    a.out.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=1))
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024
    print(f"seconds: {times}, peak memory: {peak} MB", file=sys.stderr)


if __name__ == "__main__":
    main()
