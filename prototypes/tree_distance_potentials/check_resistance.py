# SPDX-License-Identifier: MIT OR Apache-2.0
"""Effective resistance versus common-ancestor distance, on CPU with NumPy.

Trees: check that unit-edge effective resistance equals
depth(a) + depth(b) - 2 depth(LCA) for every pair, that the Green kernel
grounded at the root is G[a, b] = depth(LCA(a, b)), and that the reflexive
ancestor-indicator Gram matrix M M^T equals G + 1 (count-to-dot).

Loop-free DAGs (nodes may have several parents): compare, for every pair,
  d_ud  common-ancestor distance, min over common ancestors c of
        up(a -> c) + up(b -> c), with up() the fewest upward hops;
  d_sp  shortest path in the undirected graph;
  R     unit-edge effective resistance.
Rayleigh monotonicity gives R <= d_sp, and d_ud is the length of one
undirected path, so R <= d_sp <= d_ud. The script asserts this and counts
how often each inequality is strict.

    python3 prototypes/tree_distance_potentials/check_resistance.py
"""
import collections

import numpy as np

TOL = 1e-9


def laplacian(n, parents):
    L = np.zeros((n, n))
    for child, ps in enumerate(parents):
        for p in ps:
            L[child, child] += 1
            L[p, p] += 1
            L[child, p] -= 1
            L[p, child] -= 1
    return L


def resistance(L):
    P = np.linalg.pinv(L, hermitian=True)
    d = np.diag(P)
    return d[:, None] + d[None, :] - 2 * P


def grounded_green(L, root=0):
    """Inverse of L with the root's row and column removed, padded with 0."""
    keep = [i for i in range(len(L)) if i != root]
    G = np.zeros_like(L)
    G[np.ix_(keep, keep)] = np.linalg.inv(L[np.ix_(keep, keep)])
    return G


def up_hops(n, parents):
    """up[a][c] = fewest upward hops from a to ancestor c (reflexive)."""
    up = []
    for a in range(n):
        dist, queue = {a: 0}, collections.deque([a])
        while queue:
            x = queue.popleft()
            for p in parents[x]:
                if p not in dist:
                    dist[p] = dist[x] + 1
                    queue.append(p)
        up.append(dist)
    return up


def undirected_hops(n, parents):
    adj = [[] for _ in range(n)]
    for child, ps in enumerate(parents):
        for p in ps:
            adj[child].append(p)
            adj[p].append(child)
    D = np.full((n, n), np.inf)
    for s in range(n):
        D[s, s], queue = 0, collections.deque([s])
        while queue:
            x = queue.popleft()
            for y in adj[x]:
                if D[s, y] == np.inf:
                    D[s, y] = D[s, x] + 1
                    queue.append(y)
    return D


def common_ancestor_distance(n, parents):
    up = up_hops(n, parents)
    D = np.empty((n, n))
    for a in range(n):
        for b in range(n):
            shared = up[a].keys() & up[b].keys()
            D[a, b] = min(up[a][c] + up[b][c] for c in shared)
    return D


def random_tree(n, rng, shape):
    if shape == "path":
        return [[]] + [[i - 1] for i in range(1, n)]
    if shape == "star":
        return [[]] + [[0] for _ in range(1, n)]
    if shape == "binary":
        return [[]] + [[(i - 1) // 2] for i in range(1, n)]
    return [[]] + [[int(rng.integers(0, i))] for i in range(1, n)]


def random_dag(n, rng, max_parents, multi=1.0):
    """Topologically numbered: every parent ID is smaller than its child's.

    A node draws 1..max_parents parents (uniformly) with probability
    `multi`, else exactly one, so the expected share of nodes with two or
    more parents is multi * (max_parents - 1) / max_parents: 5% for
    multi = 0.1 and max_parents = 2.
    """
    parents = [[]]
    for i in range(1, n):
        top = min(max_parents, i) if rng.random() < multi else 1
        k = int(rng.integers(1, top + 1))
        parents.append(sorted(rng.choice(i, size=k, replace=False).tolist()))
    return parents


def average_ranks(x):
    order = np.argsort(x, kind="stable")
    ranks = np.empty(len(x))
    ranks[order] = np.arange(len(x))
    _, inverse, counts = np.unique(x, return_inverse=True, return_counts=True)
    sums = np.bincount(inverse, weights=ranks)
    return (sums / counts)[inverse]


def spearman(x, y):
    return float(np.corrcoef(average_ranks(x), average_ranks(y))[0, 1])


def check_tree(n, parents):
    L = laplacian(n, parents)
    R = resistance(L)
    G = grounded_green(L)
    D = common_ancestor_distance(n, parents)
    up = up_hops(n, parents)
    depth = np.array([up[a][0] for a in range(n)])
    lca_depth = (depth[:, None] + depth[None, :] - D) / 2
    M = np.zeros((n, n))
    for a in range(n):
        M[a, list(up[a])] = 1
    Gd = np.diag(G)
    return {
        "R vs LCA formula": np.abs(R - D).max(),
        "G vs depth(LCA)": np.abs(G - lca_depth).max(),
        "M M^T vs G + 1": np.abs(M @ M.T - (G + 1)).max(),
        "grounded vs pinv R": np.abs(Gd[:, None] + Gd[None, :] - 2 * G - R).max(),
    }


def check_dag(n, parents):
    L = laplacian(n, parents)
    R = resistance(L)
    Dud = common_ancestor_distance(n, parents)
    Dsp = undirected_hops(n, parents)
    # Exact route: G grounded at the root gives R(a, b) = G_aa + G_bb - 2 G_ab.
    G = grounded_green(L)
    Gd = np.diag(G)
    assert np.abs(Gd[:, None] + Gd[None, :] - 2 * G - R).max() < 1e-8
    off = ~np.eye(n, dtype=bool)
    r, sp, ud = R[off], Dsp[off], Dud[off]
    assert (r <= sp + TOL).all() and (sp <= ud).all(), "R <= d_sp <= d_ud violated"
    return {
        "pairs": int(off.sum()),
        "R < d_ud": float(np.mean(r < ud - TOL)),
        "d_sp < d_ud": float(np.mean(sp < ud)),
        "R < d_sp": float(np.mean(r < sp - TOL)),
        "mean R/d_ud": float(np.mean(r / ud)),
        "min R/d_ud": float(np.min(r / ud)),
        "spearman": spearman(np.round(r, 9), ud),
        "edges/node": sum(map(len, parents)) / n,
        "two_plus": sum(len(ps) >= 2 for ps in parents) / n,
    }


def main():
    rng = np.random.default_rng(4471)
    print("Trees: max |difference| over all ordered pairs")
    print("| tree | N | R vs LCA formula | G vs depth(LCA) | M M^T vs G + 1 | grounded vs pinv R |")
    print("|---|---:|---:|---:|---:|---:|")
    worst = 0.0
    for shape, n in [("random", 50), ("random", 200), ("path", 60), ("star", 60), ("binary", 127)]:
        res = check_tree(n, random_tree(n, rng, shape))
        worst = max(worst, *res.values())
        print(f"| {shape} | {n} | " + " | ".join(f"{v:.1e}" for v in res.values()) + " |")
    assert worst < 1e-8, worst

    diamond = [[], [0], [0], [1, 2]]  # node 3 has parents 1 and 2, both under 0
    R = resistance(laplacian(4, diamond))
    D = common_ancestor_distance(4, diamond)
    print(f"\nDiamond 0 -> {{1, 2}} -> 3: d_ud(3, 0) = {D[3, 0]:.0f}, R(3, 0) = {R[3, 0]:.3f}; "
          f"d_ud(1, 2) = {D[1, 2]:.0f}, R(1, 2) = {R[1, 2]:.3f}")

    print("\nLoop-free DAGs: share of ordered pairs (a != b) and resistance ratio")
    print("| N | draw prob. | max parents | nodes with 2+ parents | edges/node | pairs | R < d_ud "
          "| d_sp < d_ud | R < d_sp | mean R/d_ud | min R/d_ud | Spearman(R, d_ud) |")
    print("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for n, k, multi in [(120, 1, 1.0), (120, 2, 0.1), (120, 2, 0.3), (40, 2, 1.0),
                        (120, 2, 1.0), (40, 3, 1.0), (120, 3, 1.0), (300, 2, 0.1)]:
        res = check_dag(n, random_dag(n, rng, k, multi))
        print(f"| {n} | {multi:.0%} | {k} | {res['two_plus']:.1%} | {res['edges/node']:.2f} | {res['pairs']} | "
              f"{res['R < d_ud']:.1%} | {res['d_sp < d_ud']:.1%} | {res['R < d_sp']:.1%} | "
              f"{res['mean R/d_ud']:.3f} | {res['min R/d_ud']:.3f} | {res['spearman']:.3f} |")


if __name__ == "__main__":
    main()
