#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""How many cycles does the full English category graph have, and could Part 1 of
docs/proposals/CATEGORY_PARENT_MEANING_DESIGN.md be tested on them? Links and titles
only: no embedding, no entropy, no judging. CPU, numpy. From the repo root:

    python3 examples/ptx_category_neighbours/full_graph_loops.py \\
        data/benchmark/enwiki_named/category_parent.tsv --out loops.json --groups loops.jsonl

A *group* is a strongly connected component with a cycle, as in cycle_cuts.py. It is
*fresh* if none of its categories is in a ``wide_*`` slice, and *usable* if it is fresh,
all its smallest cuts were found, and there is more than one. Every limit is on steps or
sizes and not on time, so a run can be repeated.

What lies below a category is counted in two ways: with the links inside its *own* group
out, as the design says, and with those inside *every* group out, as meaning.py does. One
very large group could make them differ, so the output says how often the direction does.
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
# Housekeeping and list-like titles, as in prototypes/mu_cosine/find_data_gaps.py. Counted apart, not left out.
ADMIN = re.compile(r"(Wikipedia|Articles?_|All_|Hidden_|CS1|Pages_|Webarchive|Commons|_stubs?$|Stub|"
                   r"Redirects|Short_desc|Use_|Templates?|Track|_by_|_in_\d|established_in|introductions|"
                   r"disambiguation|_people$|_journals$|_awards$|Wikipedians)")


def read(path):
    """(titles, parents, children, notes): 0-based ids by first appearance, each link once, in file order."""
    ids, parent, child, bad, sha = {}, [], [], 0, hashlib.sha256()
    with open(path, "rb") as fh:
        head = fh.readline()
        if head.rstrip(b"\r\n") != b"child\tparent":
            raise SystemExit(f"{path}: the first line is not 'child<TAB>parent'")
        sha.update(head)
        for line in fh:
            sha.update(line)
            two = line.rstrip(b"\r\n").split(b"\t")
            if len(two) != 2 or not two[0] or not two[1]:
                bad += 1
                continue
            child.append(ids.setdefault(two[0], len(ids)))
            parent.append(ids.setdefault(two[1], len(ids)))
    p, c = np.array(parent, np.int64), np.array(child, np.int64)
    _, first = np.unique(p * max(len(ids), 1) + c, return_index=True)
    first.sort()
    notes = {"sha256": sha.hexdigest(), "lines": len(p) + bad, "bad_lines": bad, "repeated_links": len(p) - len(first)}
    return [t.decode("utf-8", "replace") for t in ids], p[first], c[first], notes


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


def slice_titles():
    out = set()
    for f in sorted((C.REPO / "data" / "benchmark").glob("wide_*/category_parent.tsv")):
        for line in f.read_text(encoding="utf-8").splitlines()[1:]:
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
    need, rows, kinds = np.zeros(n, bool), [], collections.Counter()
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
        kinds[state] += 1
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
                "two_and_direction_changes_with_all_groups_out": sum(
                    sign(r["below"]) != sign(r["below_all_groups_out"]) for r in two),
                "two_and_entropy_could_differ": sum(max(r["below"]) >= 2 for r in two),
                "two_and_either_side_empty": sum(min(r["below"]) == 0 for r in two)}

    usable = [r for r in rows if r["usable"]]
    sizes = collections.Counter(r["size"] for r in rows)
    out = {"graph": {**notes, "categories": n, "links": len(p), "links_to_itself": int((p == c).sum())},
           "groups": len(rows), "categories_on_a_cycle": sum(r["size"] for r in rows),
           "largest": sorted((r["size"] for r in rows), reverse=True)[:10],
           "sizes": {str(k): sizes[k] for k in sorted(sizes)},
           "fresh": sum(r["fresh"] for r in rows), "states": dict(sorted(kinds.items())),
           "usable": tally(usable), "usable_without_admin_titles": tally([r for r in usable if not r["admin"]]),
           "titles_to_encode": int(need.sum()),
           "usable_categories_over_sample_limit": sum(b > SAMPLE for r in usable for b in r["below"]),
           "picks_that_can_tie_in_a_group": tied_picks(p, c, at, size),
           "limits": {"cap": CAP, "arcs": MOST_ARCS, "steps": MOST_STEPS, "sets": MOST_SETS, "sample": SAMPLE}}
    return out, rows, times


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("graph", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--groups", type=Path, required=True, help="one line for each usable group")
    a = ap.parse_args(argv)
    known = slice_titles()
    out, rows, times = count(a.graph, known)

    def git(*args):
        return subprocess.run(["git", "-C", str(C.REPO), *args], capture_output=True, text=True).stdout.strip()
    out.update(kind="full_graph_loops", slice_titles=len(known), numpy=np.__version__,
               git={"commit": git("rev-parse", "HEAD"),
                    "changed_files": len(git("status", "--porcelain", "-uno").splitlines())})
    lines = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows if r["usable"])
    a.groups.write_text(lines, encoding="utf-8")
    out["groups_sha256"] = hashlib.sha256(lines.encode()).hexdigest()
    a.out.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=1))
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024
    print(f"seconds: {times}, peak memory: {peak} MB", file=sys.stderr)


if __name__ == "__main__":
    main()
