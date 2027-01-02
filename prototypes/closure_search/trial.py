#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""The searches of docs/proposals/PTX_CLOSURE_SEARCH_DESIGN.md against the counts that ``Live`` gives.

    python3 prototypes/closure_search/trial.py [SEED] [GRAPHS]

Random small graphs, loops and repeated links included, with up to three links gone and three come at a
time. Every category whose count changes, and by how much, has to be the same.
"""
import ctypes as C
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1] / p) for p in ("examples/ptx_category_neighbours", "src/unifyweaver/targets")]
import gpu_check_sweep as G                               # noqa: E402
from wam_circuit_py import ptx_sweep as S, ptx_sweep_diffs as D  # noqa: E402

INT = C.c_int64


class Table(C.Structure):
    _fields_ = [(k, C.c_void_p) for k in ("at", "used", "to", "who", "start", "list")] + [("lists", INT)]


def library(folder):
    out = Path(folder) / "trial.so"
    subprocess.run(["g++", "-std=c++17", "-O3", "-Wall", "-shared", "-fPIC", "-o", out, HERE / "trial.cpp"], check=True)
    lib = C.CDLL(str(out))
    lib.down.restype = lib.change.restype = INT
    return lib


def table(rows, lists):
    """A table's rows as they are, with the new lists of some in place of the old; and what keeps them alive."""
    parts = [rows.at.astype(np.int64), rows.used.astype(np.int64), rows.to, np.array(list(lists), np.int64),
             np.cumsum([0, *map(len, lists.values())]).astype(np.int64),
             np.concatenate([np.zeros(0, np.uint32), *lists.values()]).astype(np.uint32)]
    return Table(*(p.ctypes.data for p in parts), len(lists)), parts


def change(lib, up, down, after, seeds, n, most=1024):
    """(whose count changes, by how much), or None if more than ``most`` columns are affected."""
    def at(a):
        return a.ctypes.data_as(C.c_void_p)
    cols, who, much, said = np.empty(n, np.int64), np.empty(2 * n, np.uint32), np.empty(2 * n, np.int64), np.zeros(8, np.int64)
    links, _keep = table(down, {})
    m = lib.down(C.byref(links), INT(n), at(seeds), INT(len(seeds)), INT(most), at(cols))
    if m < 0:
        return None
    (a, _keep_a), (b, _keep_b) = table(up, {}), table(up, after)
    k = lib.change((Table * 2)(a, b), INT(n), at(cols), INT(m), at(who), at(much), at(said))
    order = np.argsort(who[:k])
    return who[:k][order].astype(np.int64), much[:k][order]


def main(seed=1, graphs=600):
    rng, pick, seen, plain = np.random.default_rng(seed), S.lower_pick(G.PICKS, G.CLOSEST), [], D.Live._new_spans
    with tempfile.TemporaryDirectory() as folder:
        lib = library(folder)
        none = D.Rows(4, np.zeros(0, np.int64), np.zeros(0, np.int64), 2)
        for seeds, most, fits in ([0, 1], 1, False), ([0, 1], 2, True), ([1, 1], 1, True), ([], 1, True):
            if (change(lib, none, none, {}, np.array(seeds, np.int64), 4, most) is not None) != fits:
                raise AssertionError("the limit on columns")

        def both(self, up, down, gone, came, stats):
            who, new = plain(self, up, down, gone, came, stats)
            if gone or came:
                seeds = np.array(sorted({x for x, _ in gone | came}), np.int64)
                mine, order = change(lib, self.up, self.down, up.lists, seeds, self.n), np.argsort(who)
                if not (np.array_equal(mine[0], who[order]) and np.array_equal(mine[1], (new - self.spans[who])[order])):
                    raise AssertionError(f"another answer, for links gone {gone} and come {came}")
                seen.append(len(who))
            return who, new

        D.Live._new_spans = both
        try:
            for g in range(graphs):
                n = int(rng.integers(2, 150 if g % 10 == 0 else 14))
                live = D.Live(pick, n, rng.integers(1, n + 1, (int(rng.integers(0, 3 * n)), 2)), D.NumpyEngine(pick), share=1e9)
                for _ in range(4):
                    have = live.facts()
                    live.update(add=rng.integers(1, n + 1, (rng.integers(0, 4), 2)),
                                remove=have[rng.permutation(len(have))[:rng.integers(0, 4)]])
        finally:
            D.Live._new_spans = plain
    print(f"{len(seen)} updates of changed links, all right; {sum(x > 0 for x in seen)} changed a count, {max(seen)} of them at most")


if __name__ == "__main__":
    main(*map(int, sys.argv[1:3]))
