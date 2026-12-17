# SPDX-License-Identifier: MIT OR Apache-2.0
"""Sparse JAX Laplacian solves on CPU or GPU, checked against float64 SciPy.

One solver for both problems in docs/proposals/TREE_DISTANCE_POTENTIALS.md:

  grounded  L_g X = E, with L_g the unit-edge Laplacian with the root's row
            and column removed. Column s is G[., s], and
            R(s, x) = G[s, s] + G[x, x] - 2 G[s, x] is the effective
            resistance of the undirected graph. On a unit-edge tree that is
            the hop count; on a DAG it is a different distance.
  leaky     (L + g I) V = E. Column s is a similarity to s whose reach
            depends on g. It is neither a resistance nor a hop count.

The matrix is a jax.experimental.sparse BCOO, the solver is
jax.scipy.sparse.linalg.cg vmapped over a block of right-hand sides (unit
currents at k sampled sources), with a Jacobi preconditioner. Everything runs
in float32 (or float64 with --dtype float64) with the same stopping rule
(relative residual tol, maxiter) on either device. JAX's cg stops on its own
running residual, so the true residual reported below can sit above tol.

Timings: upload (matrix, preconditioner and right-hand sides, synchronised),
compile (jit lower + compile), and the warm solve (median of 3 runs, or 1 run
for N >= 1,000,000; synchronised). A later problem with the same shapes reuses
the compiled program, so its compile time is a cache hit.
Accuracy, computed on the host in float64 and outside the timings:
  residual   max over columns of ||E - A X|| / ||E|| with the exact matrix;
  col error  max over columns of ||X - X_ref|| / ||X_ref||, X_ref from a
             float64 sparse LU (scipy.sparse.linalg.splu, symmetric
             ordering), or, for 1-3-parent DAGs above 10,000 nodes where LU
             fills in, float64 Jacobi PCG to relative residual 1e-12;
  tree       grounded only: max |R(s, x) - hops(s, x)| over all x, using the
             exact diagonal G[x, x] = depth(x) and BFS hop counts;
  dag pinv   grounded, N <= 2000 only: max |R - R_pinv| against #4471's dense
             pseudoinverse (check_resistance.resistance), with the diagonal
             from the same dense inverse.

A separate cost reference ("lca") times the exact common-ancestor lookup of
#4469 (padded root paths, gather, compare) for the same k sources against all
N nodes on random trees. It answers a different question (exact d_ud) and is
reported apart from the solves.

    python3 jax_laplacian.py --device gpu --out results_gpu.jsonl
"""
import argparse
import json
import statistics
import sys
import time
from functools import partial
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.sparse.csgraph import shortest_path

sys.path.insert(0, str(Path(__file__).parent))

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
from jax.experimental import sparse  # noqa: E402
from jax.scipy.sparse.linalg import cg  # noqa: E402


# ---------------------------------------------------------------- graphs

def make_graph(kind, n, rng):
    """Edges (child, parent) of a rooted, topologically numbered graph.

    Every node i > 0 has a first parent in [0, i), so the graph is connected
    and node 0 is the only root. DAG kinds add extra parents.
    """
    child = np.arange(1, n)
    if kind == "path":
        first = child - 1
    else:
        first = np.floor(rng.random(n - 1) * child).astype(np.int64)
    edges = [np.stack([child, first], 1)]
    if kind.startswith("dag"):
        multi, max_parents = {"dag10": (0.1, 2), "dag13": (1.0, 3)}[kind]
        for extra in range(1, max_parents):
            # A node draws 1..max_parents parents with probability `multi`.
            take = (rng.random(n - 1) < multi) & (rng.integers(1, max_parents + 1, n - 1) > extra)
            c = child[take]
            p = np.floor(rng.random(c.size) * c).astype(np.int64)
            edges.append(np.stack([c, p], 1))
    e = np.unique(np.concatenate(edges), axis=0)
    return e[:, 0], e[:, 1]


def adjacency(n, child, parent):
    A = sp.csr_matrix((np.ones(child.size), (child, parent)), shape=(n, n))
    return A + A.T


def laplacian(n, child, parent):
    rows = np.concatenate([child, parent, child, parent])
    cols = np.concatenate([parent, child, child, parent])
    vals = np.concatenate([-np.ones(2 * child.size), np.ones(2 * child.size)])
    return sp.csr_matrix((vals, (rows, cols)), shape=(n, n))


def depths(n, child, parent):
    """Tree depths; children are numbered after their parent."""
    p = np.empty(n, dtype=np.int64)
    p[child] = parent
    d = np.zeros(n, dtype=np.int64)
    for i in range(1, n):
        d[i] = d[p[i]] + 1
    return p, d


# ---------------------------------------------------------------- solver

@partial(jax.jit, static_argnames=("tol", "maxiter"))
def batched_cg(A, inv_diag, B, tol, maxiter):
    def one(b):
        x, _ = cg(lambda v: A @ v, b, M=lambda v: inv_diag * v,
                  tol=tol, atol=0.0, maxiter=maxiter)
        return x
    return jax.vmap(one, in_axes=1, out_axes=1)(B)


def timed(fn, *args):
    t = time.perf_counter()
    out = jax.block_until_ready(fn(*args))
    return out, 1e3 * (time.perf_counter() - t)


def run_solve(device, A64, E64, tol, maxiter, dtype, repeats=3):
    """Upload, compile and solve on `device`; return X (float64) and timings."""
    t = time.perf_counter()
    A = jax.device_put(sparse.BCOO.from_scipy_sparse(A64.astype(dtype).tocoo()), device)
    inv = jax.device_put(np.asarray(1.0 / A64.diagonal(), dtype=dtype), device)
    B = jax.device_put(np.asarray(E64, dtype=dtype), device)
    jax.block_until_ready((A, inv, B))
    upload = 1e3 * (time.perf_counter() - t)

    t = time.perf_counter()
    compiled = batched_cg.lower(A, inv, B, tol=tol, maxiter=maxiter).compile()
    compile_ms = 1e3 * (time.perf_counter() - t)

    times = []
    for _ in range(repeats):
        X, ms = timed(compiled, A, inv, B)
        times.append(ms)
    return np.asarray(X, dtype=np.float64), upload, compile_ms, statistics.median(times)


# ---------------------------------------------------------------- exact lookup (cost reference)

@jax.jit
def lca_rows(paths, depth, sources):
    """#4469-style exact distance from each source to every node (trees)."""
    def row(s):
        same = paths == paths[s][None, :]
        lca = jnp.max(jnp.where(same, paths, -1), axis=1)
        return depth[s] + depth - 2 * depth[lca]
    return jax.lax.map(row, sources)


def run_lca(device, parent, depth, sources, repeats=3):
    n = depth.size
    D = int(depth.max())
    paths = np.full((n, D + 1), -1, dtype=np.int32)
    paths[0, 0] = 0
    for i in range(1, n):
        paths[i] = paths[parent[i]]
        paths[i, depth[i]] = i
    t = time.perf_counter()
    P = jax.device_put(paths, device)
    Dd = jax.device_put(depth.astype(np.int32), device)
    S = jax.device_put(sources.astype(np.int32), device)
    jax.block_until_ready((P, Dd, S))
    upload = 1e3 * (time.perf_counter() - t)
    t = time.perf_counter()
    compiled = lca_rows.lower(P, Dd, S).compile()
    compile_ms = 1e3 * (time.perf_counter() - t)
    times = []
    for _ in range(repeats):
        out, ms = timed(compiled, P, Dd, S)
        times.append(ms)
    return np.asarray(out), upload, compile_ms, statistics.median(times), paths.nbytes


# ---------------------------------------------------------------- driver

def reference_solver(A, kind, n):
    """A float64 reference solve for column errors, and its name."""
    if kind == "dag13" and n > 10_000:
        from check_projection import batched_pcg
        return (lambda E: batched_pcg(A.tocsr(), E, tol=1e-12, max_iter=200_000)[0]), "pcg64"
    lu = spla.splu(A.tocsc(), permc_spec="MMD_AT_PLUS_A")
    return lu.solve, "lu64"


def residual(A64, X, E):
    R = E - A64 @ X
    return float(np.max(np.linalg.norm(R, axis=0) / np.linalg.norm(E, axis=0)))


def col_error(X, Xref):
    return float(np.max(np.linalg.norm(X - Xref, axis=0) / np.linalg.norm(Xref, axis=0)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", choices=("cpu", "gpu"), required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cases", default="tree:1000,tree:10000,tree:100000,tree:1000000,"
                    "dag10:1000,dag10:10000,dag10:100000,dag13:1000,dag13:10000,dag13:100000,"
                    "path:1000,path:10000")
    ap.add_argument("--ks", default="1,16,128")
    ap.add_argument("--tol", type=float, default=1e-5)
    ap.add_argument("--leaks", default="1,0.01")
    ap.add_argument("--dtype", choices=("float32", "float64"), default="float32")
    ap.add_argument("--max-nk", type=float, default=32e6,
                    help="skip a (graph, k) case when N * k exceeds this")
    args = ap.parse_args()
    if args.dtype == "float64":
        jax.config.update("jax_enable_x64", True)
    dtype = np.dtype(args.dtype)

    device = jax.devices(args.device)[0]
    if device.platform != args.device:
        raise SystemExit(f"requested {args.device}, got {device.platform}")
    out = open(args.out, "a")
    print(f"JAX {jax.__version__} on {device.device_kind}, {args.dtype}", flush=True)
    # Start the backend before any timing, so the first upload is not charged
    # for device initialisation.
    jax.block_until_ready(jax.device_put(np.zeros(8, dtype=dtype), device) + 1)

    for case in args.cases.split(","):
        kind, n = case.split(":")
        n = int(n)
        rng = np.random.default_rng([4474, n, sum(map(ord, kind))])
        child, parent = make_graph(kind, n, rng)
        L = laplacian(n, child, parent)
        Adj = adjacency(n, child, parent)
        is_tree = kind in ("tree", "path")
        if is_tree:
            par, dep = depths(n, child, parent)
        Lg = L[1:, 1:].tocsc()
        ref_g, ref_name = reference_solver(Lg, kind, n)
        leaky = {}
        for g in map(float, args.leaks.split(",")):
            A = (L + g * sp.identity(n)).tocsc()
            leaky[g] = (A, reference_solver(A, kind, n)[0])
        maxiter = max(1000, 4 * n) if kind == "path" else 20000
        repeats = 1 if n >= 1_000_000 else 3

        for k in map(int, args.ks.split(",")):
            if n * k > args.max_nk:  # GPU memory (default) or CPU time (smaller cap)
                continue
            sources = np.sort(rng.choice(np.arange(1, n), size=min(k, n - 1), replace=False))
            base = dict(device=args.device, dtype=args.dtype, kind=kind, n=n, edges=int(child.size),
                        k=int(sources.size), tol=args.tol, reference=ref_name)

            # Grounded: effective resistance.
            E = np.zeros((n - 1, sources.size))
            E[sources - 1, np.arange(sources.size)] = 1.0
            X, up, comp, solve = run_solve(device, Lg, E, args.tol, maxiter, dtype, repeats)
            Xref = ref_g(E)
            rec = dict(base, problem="grounded", upload_ms=up, compile_ms=comp, solve_ms=solve,
                       residual=residual(Lg, X, E), col_error=col_error(X, Xref))
            G = np.vstack([np.zeros((1, sources.size)), X])  # root at 0 V
            if is_tree:
                hops = shortest_path(Adj, unweighted=True, indices=sources)
                Rrow = dep[sources][None, :] + dep[:, None] - 2 * G  # G[s,s] = depth(s)
                rec["tree_max_abs_err"] = float(np.max(np.abs(Rrow - hops.T)))
            elif n <= 2000:
                from check_resistance import resistance
                Rp = resistance(L.toarray())
                Ginv = np.linalg.inv(Lg.toarray())
                diag = np.concatenate([[0.0], np.diag(Ginv)])
                gss = G[sources, np.arange(sources.size)]
                Rrow = gss[None, :] + diag[:, None] - 2 * G
                rec["dag_pinv_max_abs_err"] = float(np.max(np.abs(Rrow - Rp[:, sources])))
            print(json.dumps(rec), flush=True)
            out.write(json.dumps(rec) + "\n")
            out.flush()

            # Leaky: a similarity, one solve per source.
            for g, (A, ref_l) in leaky.items():
                El = np.zeros((n, sources.size))
                El[sources, np.arange(sources.size)] = 1.0
                X, up, comp, solve = run_solve(device, A, El, args.tol, 20000, dtype, repeats)
                Xref = ref_l(El)
                rec = dict(base, problem=f"leaky g={g:g}", upload_ms=up, compile_ms=comp, solve_ms=solve,
                           residual=residual(A, X, El), col_error=col_error(X, Xref))
                print(json.dumps(rec), flush=True)
                out.write(json.dumps(rec) + "\n")
            out.flush()

            # Exact lookup on trees: a cost reference for a different problem.
            if kind == "tree":
                Dl, up, comp, solve, nbytes = run_lca(device, par, dep, sources, repeats)
                hops = shortest_path(Adj, unweighted=True, indices=sources)
                rec = dict(base, problem="lca lookup (exact d_ud, reference)", upload_ms=up,
                           compile_ms=comp, solve_ms=solve, table_bytes=int(nbytes),
                           exact=bool(np.array_equal(Dl, hops.astype(np.int64))))
                print(json.dumps(rec), flush=True)
                out.write(json.dumps(rec) + "\n")
            out.flush()
    out.close()


if __name__ == "__main__":
    main()
