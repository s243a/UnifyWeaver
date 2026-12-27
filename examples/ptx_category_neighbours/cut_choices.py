#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""How much can the choice of links to cut matter? The numbers marked with a dagger
in docs/proposals/CATEGORY_PARENT_MEANING_DESIGN.md. CPU, no embeddings. From the repo root:

    python3 examples/ptx_category_neighbours/cut_choices.py wide_enwiki        # about a minute a graph
    python3 examples/ptx_category_neighbours/cut_choices.py wide_simplewiki
"""

import bisect
import collections
import itertools
import json
import math
import sys

import categories as C
import compare as Q
import cycle_cuts as K
import descendants as D

CAP = 32
g = C.load(sys.argv[1])
arcs = [(p, c) for c, p in g.links]
parts, cuts = K.cyclic_parts(g.n, arcs), K.cuts(g.n, arcs)
assert all(c.gap == 0 and c.optimal for c in cuts)
name = lambda ks: [f"{g.names[arcs[k][0] - 1]} > {g.names[arcs[k][1] - 1]}" for k in ks]
# picks: each category with an eligible parent -> the parent with the fewest descendants
picks = lambda gone: Q.chosen(g, CAP, K.spans_without(g.n, arcs, sorted(gone)))
first = [k for c in cuts for k in c.links]
base = picks(first)

# 1. Every way to choose one smallest set per component.
seen, most, ways = collections.defaultdict(set), 0, 0
for combo in itertools.product(*[c.optimal for c in cuts]):
    p = picks([k for s in combo for k in s])
    ways, most = ways + 1, max(most, Q.moved(base, p))
    for x, v in p.items():
        seen[x].add(v)

# 2. Direction from counts: log(1 + categories below), links inside components out.
inside = {k for _, own in parts for k in own}
down = collections.defaultdict(list)
for k, (p, c) in enumerate(arcs):
    if k not in inside:
        down[p].append(c)
whole = [0] * (g.n + 1)
for (v,) in D.components(g.n, down):
    whole[v] = 1 << v
    for c in down.get(v, ()):
        whole[v] |= whole[c]
below = [0] + [whole[v].bit_count() - 1 for v in range(1, g.n + 1)]
gaps, right, equal, other_way, ordinary, more = [], 0, 0, 0, 0, 0
for k, (p, c) in enumerate(arcs):                  # ordinary links, each taken out in turn
    if k in inside:
        continue
    rest = 0
    for q in down[p]:
        if q != c:
            rest |= whole[q]
    a, b = rest.bit_count(), below[c]
    ordinary, more = ordinary + 1, more + (a > b)
    if rest >> c & 1:                              # still above the child, so above all it has
        other_way += 1
        continue
    right, equal = right + (a > b), equal + (a == b)
    gaps.append(math.log1p(a) - math.log1p(b))
gaps.sort()
def rank(x):                                       # mid-rank percentile among links without another way down
    return (bisect.bisect_left(gaps, x) + bisect.bisect_right(gaps, x)) / (2 * len(gaps))
by_count, rows, undecided, differs = [], [], 0, 0
for c in cuts:
    broader = {k: rank(math.log1p(below[arcs[k][0]]) - math.log1p(below[arcs[k][1]])) for s in c.optimal for k in s}
    keep = [(round(sum(broader[k] for k in s), 9), s)
            for s in c.optimal]
    low = min(v for v, _ in keep)
    best = [s for v, s in keep if v == low]
    by_count += best[0]
    undecided += len(best) > 1
    differs += best[0] != c.links
    rows.append({"nodes": len(c.nodes), "cut": len(c.links), "choices": len(c.optimal), "baseline": name(c.links),
                 "by_count": name(best[0]), "tied": len(best)})
assert K.acyclic(g.n, arcs, by_count)

# 3. Changed picks left for the test in Part 2, on the first graph: titles not in the other one,
# not an example in DESCENDANTS.md, not in a cycle.
EXAMPLES = {"Computer_vision", "Determinacy", "Hypertext_Transfer_Protocol", "Abstract_data_types",
            "Awards_by_subject", "Process_safety", "Mechanics_journals", "Companies_by_continent"}
other = set(C.load("wide_simplewiki" if g.name == "wide_enwiki" else "wide_enwiki").names)
control = Q.chosen(g, CAP, [g.size.get(v, 0) for v in range(g.n + 1)])
changed = [x for x in base if base[x] != control[x]]
looped = {v for nodes, _ in parts for v in nodes}
fresh = [x for x in changed if g.names[x - 1] not in other | EXAMPLES and x not in looped]
varying = {k for c in cuts for k in set().union(*c.optimal) - set.intersection(*map(set, c.optimal))}
print(json.dumps({"data": g.name, "links": len(arcs), "with_eligible_parent": len(base),
    "cut": len(first), "ways": ways,
    "picks_that_can_depend_on_the_choice": sum(len(s) > 1 for s in seen.values()), "most_moved_at_once": most,
    "ordinary_links": ordinary, "count_puts_parent_above_on_all": round(100 * more / ordinary, 1),
    "links_with_another_way_down": other_way, "links_without": len(gaps), 
    "count_puts_parent_above": round(100 * right / len(gaps), 1),
    "count_equal": round(100 * equal / len(gaps), 1), "by_count_differs_on": differs, "by_count_undecided": undecided,
    "by_count_moves": Q.moved(base, picks(by_count)), "changed_from_children": len(changed), "changed_and_fresh": len(fresh),
    "varying_links": sorted(name(varying)),
    "components": rows}, indent=1))
