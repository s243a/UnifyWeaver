#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""In how many cycles of just two categories does topic entropy keep the other link than counts do?
And which groups go to the judges of docs/proposals/CATEGORY_LOOP_CUTS_TEST_PLAN.md? Nothing is
judged here. CPU, numpy, and the pinned e5 from the local Hugging Face cache. From the repo root:

    python3 examples/ptx_category_neighbours/full_graph_entropy.py GRAPH LOOPS CUTS --commit HASH \\
        --out entropy.json --roster roster.jsonl

GRAPH, LOOPS and CUTS are those of the runs of full_graph_loops.py and full_graph_cuts.py, and have to
have the hashes in results/full_graph_cuts.json.

The rule of arm E, for a pair where counts differ and both categories have at least two below them:
H is the entropy of the topics of what lies below, with the pair's own two links out. E keeps the link
whose parent has the higher H. H isn't turned into a percentile, and no weight is fitted.

* 64 topics, from 50,000 titles drawn with seed 0 among the categories that are in no group.
* Where more than 10,000 lie below, H comes from 10,000 of them, drawn without repeats with a seed of
  its own. Then E decides only if the two differ by more than twice the standard error of that draw.
* Equal H at 9 decimals is a tie. A tie, or a draw that can't tell, is no decision, and not file order.
"""

import argparse
import base64
import collections
import gzip
import hashlib
import json
import math
import resource
import sys
import time
from pathlib import Path

import cycle_cuts as K
import encode_titles as E
import full_graph_loops as F
import meaning as M
import numpy as np

CORPUS, SEED, LEAST = 50_000, 0, 20                     # titles for the topics; pairs worth judging
HUB = 500                                               # with more children than this, a shared category joins nothing
PART = 20_000                                           # characters of the packed roster in one file


def error(counts, whole):
    """The standard error of the entropy of ``counts``, when they were drawn out of ``whole`` without repeats."""
    n = sum(counts)
    if n >= whole or n < 2:
        return 0.0
    h = M.entropy(counts)
    spread = math.fsum(c / n * (math.log(c / n) + h) ** 2 for c in sorted(counts) if c)
    return math.sqrt(spread / n * (whole - n) / (whole - 1))


def decide(up, down, wholes):
    """What E says of a pair, from the topic counts of its two categories: 0 or 1 for the broader one,
    or why it can't say; and the two entropies and the error of their difference."""
    h, err = [M.entropy(x) for x in (up, down)], math.hypot(*(error(x, w) for x, w in zip((up, down), wholes)))
    d = round(h[0] - h[1], M.DIGITS)
    says = "tie" if d == 0 else "the draw can't tell" if abs(d) <= 2 * err else int(d < 0)
    return says, h, err


def some_of(found, place):
    """What H is taken from: all, or as many as the design allows, drawn with the category's own seed."""
    found = np.sort(found)
    if len(found) <= F.SAMPLE:
        return found
    return found[np.sort(np.random.default_rng([SEED, place]).choice(len(found), F.SAMPLE, replace=False))]


def clusters(members, p, c, titles, hub=HUB):
    """A number for each group: the same for two that share a category, counting their members and what is
    directly above or below them, or that are joined through others in the list. And what is shared most.
    A shared category with more than ``hub`` children is a list or a tracking category, and joins nothing."""
    at = np.full(len(titles), -1, np.int64)
    for g, vs in enumerate(members):
        at[vs] = g
    touches = collections.defaultdict(set)
    for g, vs in enumerate(members):
        for v in vs:
            touches[v].add(g)
    for near, far in ((p, c), (c, p)):
        k = np.flatnonzero(at[near] >= 0)
        for v, g in zip(far[k].tolist(), at[near[k]].tolist()):
            touches[v].add(g)
    children = np.bincount(p, minlength=len(titles))
    touches = {v: gs for v, gs in touches.items() if at[v] >= 0 or children[v] <= hub}
    root = list(range(len(members)))

    def find(g):
        while root[g] != g:
            g = root[g]
        return g
    for gs in touches.values():
        low = min(find(g) for g in gs)
        for g in gs:
            root[find(g)] = low
    found = [find(g) for g in range(len(members))]
    most = sorted(((len(gs), titles[v]) for v, gs in touches.items() if len(gs) > 1), key=lambda x: (-x[0], x[1]))[:5]
    return found, most


def spread_of(found):
    """How many clusters, the largest, and how many equal ones would weigh as much."""
    sizes = sorted(collections.Counter(found).values(), reverse=True)
    return {"groups": len(found), "clusters": len(sizes), "largest": sizes[:5],
            "effective": sum(sizes) ** 2 / sum(s * s for s in sizes) if sizes else 0.0}


def roster(path, loops, cuts, encode, receipt=None):
    """``receipt`` is the output of full_graph_cuts.py: the graph and the number of groups have to be its."""
    clock, times = time.perf_counter(), {}

    def lap(name):
        nonlocal clock
        times[name], clock = round(time.perf_counter() - clock, 1), time.perf_counter()
        print(f"  {name}: {times[name]} s", file=sys.stderr, flush=True)

    titles, p, c, notes = F.read(path)
    if receipt and receipt["graph"]["sha256"] != notes["sha256"]:
        raise SystemExit(f"{path} is not the graph of the cuts")
    n = len(titles)
    members, links, at = F.find_groups(n, p, c)
    below = F.Below(n, p, c, at)
    by_title = {titles[vs[0]]: g for g, vs in enumerate(members)}
    rows, from_h, need = [], {}, np.zeros(n, bool)
    for i, (a, b) in enumerate(zip(loops, cuts, strict=True)):
        g = by_title[a["titles"][0]]
        vs, own = members[g], links[g]
        name = {f"{titles[p[j]]} > {titles[c[j]]}": j for j in own}
        if not [titles[v] for v in vs] == a["titles"] == b["titles"] or list(name) != a["arcs"]:
            raise RuntimeError(f"the group of {a['titles'][0]} isn't as it was counted")
        cut = {"file_order": [name[x] for x in b["file_order_cuts"]], "counts": [name[x] for x in b["counts_cut"]]}
        at_home = {v: k for k, v in enumerate(vs, 1)}
        arcs = [(at_home[int(p[j])], at_home[int(c[j])]) for j in own]
        for js in cut.values():
            if len(set(js)) != a["cut"] or not K.acyclic(len(vs), arcs, [own.index(j) for j in js]):
                raise RuntimeError(f"not a smallest cut of the group of {a['titles'][0]}")
        if (set(cut["file_order"]) != set(cut["counts"])) != b["differ"]:
            raise RuntimeError(f"the cuts of {a['titles'][0]} don't say whether they differ")
        row = {"group": i, "titles": a["titles"], "admin": a["admin"], "below": a["below"], "cut_size": a["cut"],
               "cuts": cut, "primary": b["differ"] and b["tied"] == 1, "entropy": None}
        if len(vs) == 2 and a["below"][0] != a["below"][1] and min(a["below"]) >= 2:
            found = [below(v) for v in vs]
            if [len(f) for f in found] != a["below"]:
                raise RuntimeError(f"what lies below {a['titles']} isn't as it was counted")
            from_h[i] = [some_of(f, v) for f, v in zip(found, vs)]
            for f in from_h[i]:
                need[f] = True
        rows.append((row, vs))
    if receipt:
        want = receipt["groups"]["all"]
        if (len(rows), sum(r["primary"] for r, _ in rows), len(from_h)) != (
                want["groups"], want["counts_decide_and_differ"],
                receipt["groups"]["entropy_in_a_pair"]["could_go_against_counts"]):
            raise SystemExit("not the groups of the earlier run")
    free = np.flatnonzero(at < 0)
    corpus = free if len(free) <= CORPUS else free[
        np.sort(np.random.default_rng(SEED).choice(len(free), CORPUS, replace=False))]
    lap("graph")
    asked = np.union1d(np.flatnonzero(need), corpus)
    texts = [titles[v] for v in asked]
    vectors, about = encode([t.replace("_", " ") for t in texts])
    vectors = np.ascontiguousarray(vectors, dtype=np.float32)
    if len(vectors) != len(asked) or not np.isfinite(vectors).all():
        raise E.BadTitles("not one vector of finite numbers for each title")
    off = float(max(abs(np.linalg.norm(vectors[k:k + F.SAMPLE].astype(np.float64), axis=1) - 1).max()
                    for k in range(0, len(vectors), F.SAMPLE)))
    if off > 1e-3:
        raise E.BadTitles("a vector's length is not 1")
    lap("titles encoded")
    places = np.searchsorted(asked, corpus)
    centres = M.fit_topics([titles[v] for v in corpus], vectors[places])
    lap("topics")
    topic = np.concatenate([M.topic_of(vectors[k:k + F.SAMPLE], centres) for k in range(0, len(vectors), F.SAMPLE)])
    tally = collections.Counter()
    for i, two in from_h.items():
        row, vs = rows[i]
        counts = [np.bincount(topic[np.searchsorted(asked, f)], minlength=len(centres)).tolist() for f in two]
        says, h, err = decide(*counts, row["below"])
        row["entropy"] = {"h": h, "error_of_the_difference": err, "drawn": [len(f) for f in two],
                          "topic_counts": counts, "drawn_places_sha256": [E.digest(f.astype("<i8").tobytes()) for f in two]}
        if says in (0, 1):
            narrow = [j for j in links[by_title[row["titles"][0]]] if int(p[j]) != vs[says]]
            row["cuts"]["entropy"] = narrow                     # the link whose parent is the narrower one goes
            says = "as counts" if narrow == row["cuts"]["counts"] else "against counts"
        row["entropy"]["says"] = says
        tally[says] += 1
    out = {"graph": {**notes, "categories": n, "links": len(p)}, "encoder": about,
           "numbers": int(vectors.shape[1]), "furthest_length_from_1": off,
           "titles_encoded": len(asked), "titles_sha256": E.digest("\n".join(texts).encode()),
           "vectors_sha256": E.digest(vectors.tobytes()), "topics": len(centres), "topic_titles": len(corpus),
           "topic_titles_places_sha256": E.digest(corpus.astype("<i8").tobytes()),
           "centres_sha256": E.digest(centres.tobytes()),
           "topic_sizes": sorted(np.bincount(topic[places], minlength=len(centres)).tolist(), reverse=True),
           "pairs_where_entropy_could_differ": len(from_h), "entropy_says": dict(sorted(tally.items())),
           "against_counts_without_admin_titles": sum(
               r["entropy"]["says"] == "against counts" and not r["admin"] for r, _ in rows if r["entropy"])}
    sets = {"primary": [r["primary"] for r, _ in rows],
            "entropy": [bool(r["entropy"]) and r["entropy"]["says"] == "against counts" for r, _ in rows]}
    out["entropy_goes_to_the_judges"] = sum(sets["entropy"]) >= LEAST
    for name, chosen in sets.items():
        some = [x for x, yes in zip(rows, chosen) if yes]
        found, most = clusters([vs for _, vs in some], p, c, titles)
        joined, most_joined = clusters([vs for _, vs in some], p, c, titles, hub=n)
        out[f"clusters_{name}"] = {**spread_of(found), "shared_most": most,
                                   "with_hubs": {**spread_of(joined), "shared_most": most_joined}}
        for (row, _), k, j in zip(some, found, joined):
            row.setdefault("cluster", {})[name] = some[k][0]["group"]
            row.setdefault("cluster_with_hubs", {})[name] = some[j][0]["group"]
    kept = [r for r, _ in rows if r["primary"] or r["entropy"]]
    for r in kept:
        r["links"] = {j: [titles[p[j]], titles[c[j]]] for j in sorted({j for js in r["cuts"].values() for j in js})}
    lap("entropy and clusters")
    return out, kept, times


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("graph", type=Path)
    ap.add_argument("loops", type=Path, help="loops.jsonl of full_graph_loops.py")
    ap.add_argument("cuts", type=Path, help="cuts.jsonl of full_graph_cuts.py")
    ap.add_argument("--commit", required=True, help="the full hash this has to run at, with no tracked file changed")
    ap.add_argument("--receipt", type=Path, default=Path(__file__).with_name("results") / "full_graph_cuts.json")
    ap.add_argument("--gate", type=Path, default=Path(__file__).with_name("results") / "meaning_gate.json",
                    help="has the hashes of the pinned e5's files")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--roster", type=Path, required=True, help="one line for each group; also packed, in ROSTER.b64.N")
    ap.add_argument("--fake", action="store_true", help="made-up vectors, to try the code")
    a = ap.parse_args(argv)

    def clean():
        if F.git("rev-parse", "HEAD") != a.commit or F.git("status", "--porcelain", "-uno"):
            raise SystemExit(f"not a clean checkout of {a.commit}")
    clean()
    if a.out.exists() or list(a.roster.parent.glob(a.roster.name + "*")):
        raise SystemExit("the output is there already")
    receipt, read = json.loads(a.receipt.read_text(encoding="utf-8")), []
    for path, key in ((a.loops, "loops_sha256"), (a.cuts, "groups_sha256")):
        data = path.read_bytes()
        if E.digest(data) != receipt[key]:
            raise SystemExit(f"{path} is not the file of the earlier run")
        read.append([json.loads(line) for line in data.decode("utf-8").splitlines()])
    files = json.loads(a.gate.read_text(encoding="utf-8"))["titles"]["files"]
    encode = (lambda t: E.fake(t, 64)) if a.fake else (lambda t: E.e5(t, 64, at_once=5000, files=files))
    out, rows, times = roster(a.graph, *read, encode, receipt)
    if out["numbers"] != E.NUMBERS and not a.fake:
        raise E.BadTitles(f"not {E.NUMBERS} numbers for a title")
    clean()
    sha = hashlib.sha256()                                      # nothing has changed under the run
    with open(a.graph, "rb") as fh:
        while block := fh.read(1 << 24):
            sha.update(block)
    if [sha.hexdigest(), E.digest(a.loops.read_bytes()), E.digest(a.cuts.read_bytes())] != [
            receipt["graph"]["sha256"], receipt["loops_sha256"], receipt["groups_sha256"]]:
        raise SystemExit("an input changed during the run")
    data = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows).encode()
    a.roster.write_bytes(data)
    packed = base64.b64encode(gzip.compress(data, 9, mtime=0)).decode()
    parts = [packed[k:k + PART] for k in range(0, len(packed), PART)]
    for k, part in enumerate(parts):
        a.roster.with_name(f"{a.roster.name}.b64.{k}").write_text(part + "\n")
    out.update(kind="full_graph_entropy", planned=not a.fake, commit=a.commit, cuts_commit=receipt["commit"], seed=SEED,
               loops_sha256=receipt["loops_sha256"], cuts_sha256=receipt["groups_sha256"], numpy=np.__version__,
               roster_sha256=hashlib.sha256(data).hexdigest(), roster_groups=len(rows), roster_parts=len(parts))
    a.out.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=1), flush=True)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024
    print(f"seconds: {times}, peak memory: {peak} MB", file=sys.stderr)


if __name__ == "__main__":
    main()
