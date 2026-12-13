# SPDX-License-Identifier: MIT OR Apache-2.0
"""Random-projection effective resistance with a batched sparse PCG, on CPU.

The GPU plan in docs/proposals/TREE_DISTANCE_POTENTIALS.md, run small:

1. B is the signed edge-node incidence matrix (m x n) and Q a random +-1/sqrt(k)
   matrix (k x m). Spielman-Srivastava: for Z = Q B L^+, every pair has
   R(a, b) ~= ||Z[:, a] - Z[:, b]||^2.
2. Each row of Q B sums to zero, so Z can come from the Laplacian grounded at
   node 0 (symmetric positive definite) instead of L^+: the grounded solution
   differs per row by a constant, which cancels in Z[:, a] - Z[:, b].
3. The k systems are solved together by Jacobi-preconditioned conjugate
   gradient. Every step is one sparse matrix times an n x k dense block: the
   shape a GPU (e.g. jax.experimental.sparse) is good at.

Exact R comes from the dense pseudoinverse, as in check_resistance.py.

    python3 prototypes/tree_distance_potentials/check_projection.py
"""
import numpy as np
import scipy.sparse as sp

from check_resistance import laplacian, random_dag, random_tree, resistance


def incidence(n, parents):
    rows, cols, vals = [], [], []
    for e, (child, p) in enumerate((c, p) for c, ps in enumerate(parents) for p in ps):
        rows += [e, e]
        cols += [child, p]
        vals += [1.0, -1.0]
    return sp.csr_matrix((vals, (rows, cols)), shape=(len(rows) // 2, n))


def batched_pcg(A, B, tol=1e-10, max_iter=10_000):
    """Solve A X = B for all columns at once; A sparse SPD, B dense n x k.

    Returns X and the iteration count of the slowest column. Columns that
    have converged are frozen (step 0), so they cannot divide 0 by 0.
    """
    inv_diag = 1.0 / A.diagonal()
    X = np.zeros_like(B)
    Rr = B - A @ X
    Zr = inv_diag[:, None] * Rr
    P = Zr.copy()
    rz = np.einsum("ij,ij->j", Rr, Zr)
    limit = tol * np.linalg.norm(B, axis=0)
    active = np.linalg.norm(Rr, axis=0) > limit
    if not active.any():
        return X, 0
    for it in range(1, max_iter + 1):
        AP = A @ P
        pap = np.einsum("ij,ij->j", P, AP)
        alpha = np.where(active, rz / np.where(active, pap, 1.0), 0.0)
        X += alpha * P
        Rr -= alpha * AP
        active &= np.linalg.norm(Rr, axis=0) > limit
        if not active.any():
            return X, it
        Zr = inv_diag[:, None] * Rr
        rz_new = np.einsum("ij,ij->j", Rr, Zr)
        beta = np.where(active, rz_new / np.where(active, rz, 1.0), 0.0)
        P = Zr + beta * P
        rz = rz_new
    raise RuntimeError("PCG did not converge")


def projected_resistance(n, parents, k, rng):
    B = incidence(n, parents)
    Q = rng.choice([-1.0, 1.0], size=(k, B.shape[0])) / np.sqrt(k)
    rhs = (B.T @ Q.T)[1:]                       # n-1 x k, grounded at node 0
    L = sp.csr_matrix(laplacian(n, parents))[1:, 1:]
    Y, iters = batched_pcg(L, rhs)
    Z = np.vstack([np.zeros((1, k)), Y])        # node 0 at potential 0
    sq = (Z * Z).sum(axis=1)
    return sq[:, None] + sq[None, :] - 2 * Z @ Z.T, iters


def main():
    rng = np.random.default_rng(4471)
    graphs = [
        ("random tree", 300, random_tree(300, rng, "random")),
        ("path (deep chain)", 300, random_tree(300, rng, "path")),
        ("DAG, 10% two parents", 300, random_dag(300, rng, 2, 0.1)),
        ("DAG, all 1-3 parents", 300, random_dag(300, rng, 3, 1.0)),
    ]
    print("| Graph | N | k | PCG iterations | median rel. error | 95th pct | max | sqrt(2/k) |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    for name, n, parents in graphs:
        exact = resistance(laplacian(n, parents))
        off = ~np.eye(n, dtype=bool)
        for k in (25, 50, 100, 200):
            est, iters = projected_resistance(n, parents, k, rng)
            rel = np.abs(est[off] - exact[off]) / exact[off]
            print(f"| {name} | {n} | {k} | {iters} | {np.median(rel):.3f} | "
                  f"{np.quantile(rel, 0.95):.3f} | {rel.max():.3f} | {np.sqrt(2 / k):.3f} |")


if __name__ == "__main__":
    main()
