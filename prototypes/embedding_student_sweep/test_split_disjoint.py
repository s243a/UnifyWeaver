#!/usr/bin/env python3
"""Checks for unfreeze_e5.split_disjoint_test, the split behind the split 3
confirmation (dot's review of #4548). Runs under pytest or as a script.
Needs numpy and torch (unfreeze_e5 imports torch), not the data.

  python3 test_split_disjoint.py
"""
import numpy as np

import unfreeze_e5 as U

N = 21283                     # WordNet whole.n.02 leaves, as in every fixture here


def earlier_held_and_test(n, seeds=(0, 1, 2)):
    seen = set()
    for s in seeds:
        _, ho, te = U.split_indices(n, s)
        seen |= set(ho.tolist()) | set(te.tolist())
    return seen


def test_sizes_match_split_indices():
    for n in (N, 1000, 997):
        tr, ho, te = U.split_disjoint_test(n, 3, [1, 2])
        tr0, ho0, te0 = U.split_indices(n, 3)
        assert (len(tr), len(ho), len(te)) == (len(tr0), len(ho0), len(te0))


def test_partition():
    tr, ho, te = U.split_disjoint_test(N, 3, [1, 2])
    assert len(set(tr) | set(ho) | set(te)) == N
    assert not (set(tr) & set(ho)) and not (set(tr) & set(te)) and not (set(ho) & set(te))


def test_no_overlap_with_earlier_held_or_test():
    _, ho, te = U.split_disjoint_test(N, 3, [1, 2])
    seen = earlier_held_and_test(N)
    assert not (set(te.tolist()) & seen)
    assert not (set(ho.tolist()) & seen)


def test_deterministic():
    a = U.split_disjoint_test(N, 3, [1, 2])
    b = U.split_disjoint_test(N, 3, [1, 2])
    assert all(np.array_equal(x, y) for x, y in zip(a, b))
    c = U.split_disjoint_test(N, 4, [1, 2])
    assert not np.array_equal(a[2], c[2])


def test_committed_split3_ranks_use_this_split():
    import os
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ranks_split3_e5_b1_tau038.npz")
    if not os.path.exists(path):
        return
    _, _, te = U.split_disjoint_test(N, 3, [1, 2])
    assert np.array_equal(np.load(path)["test_items"], te)


def test_split_indices_unchanged():
    # earlier runs depend on these exact splits
    perm = np.random.default_rng(0).permutation(N)
    tr0, ho0, te0 = U.split_indices(N, 0)
    assert np.array_equal(te0, perm[int(0.8 * N) + int(0.1 * N):])


if __name__ == "__main__":
    for name, f in sorted(globals().items()):
        if name.startswith("test_") and callable(f):
            f()
            print("pass", name)
