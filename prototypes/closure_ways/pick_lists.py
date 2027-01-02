#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""What picks.cpp times: the padded rows of a graph, and for 60 single moves the
categories whose closest parent can change. No card.

    python3 pick_lists.py GRAPH.tsv COUNTS.u32 NEW_FOLDER

A choice can change where a parent's count or number of children did, if that
parent has 2 to 32 children before or after, and where the links did."""

import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "examples" / "ptx_category_neighbours"), str(REPO / "src" / "unifyweaver" / "targets")]

import gpu_check_diffs as R  # noqa: E402
import gpu_check_sweep as G  # noqa: E402

graph, counts, out = sys.argv[1:]
out = Path(out)
out.mkdir()
n, links, _ = G.read_links(Path(graph))
pick = R.S.lower_pick(G.PICKS, G.CLOSEST)
engine = R.D.NumpyEngine(pick)
engine.pick_all = lambda: None                            # picks.cpp does that
live = R.D.Live(pick, n, links, engine, counts=np.fromfile(counts, "<u4"))
rng, ledger, lists, sizes = np.random.default_rng(11), R.Ledger(n, links), [], []
for _ in range(60):
    add, remove = ledger.draw(rng, links, links, 1)
    if not add:
        continue
    spans, degree = live.spans.copy(), live.degree.copy()
    live.update(add, remove)
    ledger.change(add, remove)
    fits = ((degree >= 2) & (degree <= 32)) | ((live.degree >= 2) & (live.degree <= 32))
    who = np.flatnonzero(((spans != live.spans) | (degree != live.degree)) & fits)
    below, _of = R.D.View(live.down, {}).spread(who)
    lists.append(np.unique(np.append(below, add[0][0] - 1)))
    sizes.append((len(who), len(lists[-1])))
for name, table in engine.tables.items():
    table.astype("<u4").tofile(out / name)
np.concatenate([np.append(len(x), x) for x in lists]).astype("<u4").tofile(out / "lists")
print(len(sizes), "moves; changed parents that fit, and categories to pick for again: median", np.median(sizes, 0),
      "90%", np.percentile(sizes, 90, 0), "most", np.max(sizes, 0))
