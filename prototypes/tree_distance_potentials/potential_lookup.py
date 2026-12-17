# SPDX-License-Identifier: MIT OR Apache-2.0
"""Precompute potentials once, then time distance lookups, on CPU or GPU.

The potential view of TREE_DISTANCE_POTENTIALS.md: k Laplacian solves give
every node a k-vector Z (Spielman-Srivastava random projection), after which
the effective resistance of any pair is approximately ||Z[a] - Z[b]||^2.
This script times the two phases separately:

  precompute  host preparation (incidence, random signs, right-hand sides),
              upload, compile and one synchronised grounded solve of the k
              systems (jax_laplacian.run_solve: BCOO + vmapped cg, Jacobi),
              reported with its true residual; then the upload of Z and its
              squared row norms. A (kind, k) listed in --load-z reuses Z saved
              by an earlier run instead (its precompute is not timed here).
  lookup      with Z resident on the device:
                pairs  d = sum((Z[a] - Z[b])^2) for batches of 1, 16, 64, 256
                       and 4,096 random pairs (#4468/#4469 batch sizes);
                block  a Q x C block as one matrix product,
                       |Z_q|^2 + |Z_c|^2 - 2 Z_Q Z_C^T, for 1,000 x 1,000 and
                       4,096 x 4,096.
              Warm, synchronised medians; pair ids are already on the device.

Reference, labelled as a different (exact) method: on trees, the #4469-style
resident table (padded root paths and depths) answers the same pairs and
blocks exactly; its table build and upload are reported as its precompute.

Accuracy: on a 256 x 256 sub-block of the 1,000 x 1,000 block, the relative
error of the potential distances against exact values: BFS hop counts on
trees (= effective resistance there), and on DAGs the exact effective
resistance G_aa + G_bb - 2 G_ab from float64 grounded reference solves.

    python3 potential_lookup.py --device gpu --out lookup_gpu.jsonl --save-z zdir
"""
import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import shortest_path

sys.path.insert(0, str(Path(__file__).parent))

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

import jax_laplacian as jl  # noqa: E402

PAIR_BATCHES = (1, 16, 64, 256, 4096)
BLOCKS = (1000, 4096)
ERR_BLOCK = 256


@jax.jit
def pair_dist(Z, a, b):
    d = Z[a] - Z[b]
    return jnp.sum(d * d, axis=1)


@jax.jit
def block_dist(Z, sq, q, c):
    return sq[q][:, None] + sq[c][None, :] - 2.0 * (Z[q] @ Z[c].T)


@jax.jit
def lca_pairs(P, D, a, b):
    pa, pb = P[a], P[b]
    lca = jnp.max(jnp.where(pa == pb, pa, -1), axis=1)
    return D[a] + D[b] - 2 * D[lca]


@jax.jit
def lca_block(P, D, q, c):
    Pc, Dc = P[c], D[c]

    def row(qi):
        lca = jnp.max(jnp.where(Pc == P[qi][None, :], Pc, -1), axis=1)
        return D[qi] + Dc - 2 * D[lca]
    return jax.lax.map(row, q, batch_size=64)


def median_ms(fn, *args, repeats):
    jax.block_until_ready(fn(*args))  # compile / warm
    times = []
    for _ in range(repeats):
        t = time.perf_counter()
        jax.block_until_ready(fn(*args))
        times.append(1e3 * (time.perf_counter() - t))
    return statistics.median(times)


def incidence(n, child, parent):
    m = child.size
    rows = np.repeat(np.arange(m), 2)
    cols = np.stack([child, parent], 1).ravel()
    vals = np.tile([1.0, -1.0], m)
    return sp.csr_matrix((vals, (rows, cols)), shape=(m, n))


def paths_table(par, dep):
    n = dep.size
    P = np.full((n, int(dep.max()) + 1), -1, dtype=np.int32)
    P[0, 0] = 0
    for i in range(1, n):
        P[i] = P[par[i]]
        P[i, dep[i]] = i
    return P


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", choices=("cpu", "gpu"), required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cases", default="tree:100000,dag10:100000,dag13:100000")
    ap.add_argument("--ks", default="64,256")
    ap.add_argument("--tol", type=float, default=1e-5)
    ap.add_argument("--save-z", help="directory to save each Z for later runs")
    ap.add_argument("--load-z", default="", help="comma list of kind:k whose Z is loaded from --z-dir")
    ap.add_argument("--z-dir", help="directory with Z saved by an earlier run")
    args = ap.parse_args()

    device = jax.devices(args.device)[0]
    if device.platform != args.device:
        raise SystemExit(f"requested {args.device}, got {device.platform}")
    print(f"JAX {jax.__version__} on {device.device_kind}", flush=True)
    jax.block_until_ready(jax.device_put(np.zeros(8, np.float32), device) + 1)
    load = set(filter(None, args.load_z.split(",")))
    out = open(args.out, "a")

    def emit(rec):
        print(json.dumps(rec), flush=True)
        out.write(json.dumps(rec) + "\n")
        out.flush()

    for case in args.cases.split(","):
        kind, n = case.split(":")
        n = int(n)
        rng = np.random.default_rng([4474, n, sum(map(ord, kind))])  # same graphs as jax_laplacian.py
        child, parent = jl.make_graph(kind, n, rng)
        L = jl.laplacian(n, child, parent)
        Lg = L[1:, 1:].tocsc()
        Adj = jl.adjacency(n, child, parent)
        is_tree = kind in ("tree", "path")
        qrng = np.random.default_rng([4475, n, sum(map(ord, kind))])
        pair_ids = {b: qrng.integers(0, n, size=(2, b)) for b in PAIR_BATCHES}
        blocks = {s: (qrng.choice(n, s, replace=False), qrng.choice(n, s, replace=False)) for s in BLOCKS}
        base = dict(device=args.device, kind=kind, n=n, edges=int(child.size))

        # Exact reference values on the error sub-block.
        qe, ce = blocks[1000][0][:ERR_BLOCK], blocks[1000][1][:ERR_BLOCK]
        if is_tree:
            exact = shortest_path(Adj, unweighted=True, indices=qe)[:, ce]
        else:
            ref, _ = jl.reference_solver(Lg, kind, n)
            nodes = np.unique(np.concatenate([qe, ce]))
            nodes = nodes[nodes != 0]
            E = np.zeros((n - 1, nodes.size))
            E[nodes - 1, np.arange(nodes.size)] = 1.0
            G = np.zeros((n, nodes.size))
            G[1:] = ref(E)
            col = {v: j for j, v in enumerate(nodes)}
            g = lambda a, b: 0.0 if a == 0 or b == 0 else G[a, col[b]]
            exact = np.array([[g(a, a) + g(b, b) - 2 * g(a, b) for b in ce] for a in qe])
        mask = exact > 0

        for k in map(int, args.ks.split(",")):
            rec0 = dict(base, k=k, method="potentials (approx. resistance)")
            if f"{kind}:{k}" in load:
                Z = np.load(Path(args.z_dir) / f"Z_{kind}_{n}_{k}.npy")
                rec0.update(precompute="loaded", note="Z from an earlier run; precompute not timed here")
            else:
                t = time.perf_counter()
                B = incidence(n, child, parent)
                zrng = np.random.default_rng([4476, n, sum(map(ord, kind)), k])
                Qm = zrng.choice([-1.0, 1.0], size=(k, B.shape[0])) / np.sqrt(k)
                rhs = np.asarray(B.T @ Qm.T)[1:]
                host_ms = 1e3 * (time.perf_counter() - t)
                X, up, comp, solve = jl.run_solve(device, Lg, rhs, args.tol, 20000, np.float32, repeats=1)
                Z = np.vstack([np.zeros((1, k)), X])
                rec0.update(precompute="timed", host_prep_ms=host_ms, upload_ms=up, compile_ms=comp,
                            solve_ms=solve, residual=jl.residual(Lg, X, rhs))
                if args.save_z:
                    Path(args.save_z).mkdir(parents=True, exist_ok=True)
                    np.save(Path(args.save_z) / f"Z_{kind}_{n}_{k}.npy", Z)
            t = time.perf_counter()
            Zd = jax.device_put(Z.astype(np.float32), device)
            sq = jax.block_until_ready(jnp.sum(Zd * Zd, axis=1))
            rec0["z_upload_ms"] = 1e3 * (time.perf_counter() - t)
            rec0["z_bytes"] = int(Z.size * 4)

            est = np.asarray(block_dist(Zd, sq, jax.device_put(qe, device), jax.device_put(ce, device)))
            rel = np.abs(est[mask] - exact[mask]) / exact[mask]
            rec0.update(err_median=float(np.median(rel)), err_p95=float(np.quantile(rel, 0.95)),
                        err_max=float(rel.max()), err_pairs=int(mask.sum()))
            emit(dict(rec0, phase="precompute"))

            for b, (a_ids, b_ids) in pair_ids.items():
                a_d, b_d = jax.device_put(a_ids, device), jax.device_put(b_ids, device)
                ms = median_ms(pair_dist, Zd, a_d, b_d, repeats=200 if b <= 256 else 50)
                emit(dict(base, k=k, method="potentials (approx. resistance)", phase="lookup",
                          shape=f"pairs {b}", pairs=b, ms=ms, pairs_per_s=b / ms * 1e3))
            for s, (q, c) in blocks.items():
                q_d, c_d = jax.device_put(q, device), jax.device_put(c, device)
                ms = median_ms(block_dist, Zd, sq, q_d, c_d, repeats=50)
                emit(dict(base, k=k, method="potentials (approx. resistance)", phase="lookup",
                          shape=f"block {s}x{s}", pairs=s * s, ms=ms, pairs_per_s=s * s / ms * 1e3))

        if is_tree:
            # Exact common-ancestor reference (#4469-style resident table): a different method.
            t = time.perf_counter()
            par, dep = jl.depths(n, child, parent)
            P = paths_table(par, dep)
            host_ms = 1e3 * (time.perf_counter() - t)
            t = time.perf_counter()
            Pd = jax.device_put(P, device)
            Dd = jax.block_until_ready(jax.device_put(dep.astype(np.int32), device))
            up = 1e3 * (time.perf_counter() - t)
            check = np.asarray(lca_block(Pd, Dd, jax.device_put(qe, device), jax.device_put(ce, device)))
            emit(dict(base, k=None, method="lca table (exact d_ud)", phase="precompute",
                      host_prep_ms=host_ms, upload_ms=up, table_bytes=int(P.nbytes + dep.size * 4),
                      exact=bool(np.array_equal(check, exact.astype(np.int64)))))
            for b, (a_ids, b_ids) in pair_ids.items():
                a_d, b_d = jax.device_put(a_ids, device), jax.device_put(b_ids, device)
                ms = median_ms(lca_pairs, Pd, Dd, a_d, b_d, repeats=200 if b <= 256 else 50)
                emit(dict(base, k=None, method="lca table (exact d_ud)", phase="lookup",
                          shape=f"pairs {b}", pairs=b, ms=ms, pairs_per_s=b / ms * 1e3))
            for s, (q, c) in blocks.items():
                q_d, c_d = jax.device_put(q, device), jax.device_put(c, device)
                ms = median_ms(lca_block, Pd, Dd, q_d, c_d, repeats=10)
                emit(dict(base, k=None, method="lca table (exact d_ud)", phase="lookup",
                          shape=f"block {s}x{s}", pairs=s * s, ms=ms, pairs_per_s=s * s / ms * 1e3))
    out.close()


if __name__ == "__main__":
    main()
