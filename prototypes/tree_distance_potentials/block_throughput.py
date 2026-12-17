# SPDX-License-Identifier: MIT OR Apache-2.0
"""Back-to-back block throughput for potentials and the exact lookup.

potential_lookup.py times each block call synchronised on its own, which on
this GPU includes waking from an idle power state (about 1.4 ms per call).
This script issues `--reps` calls back to back and synchronises once, which
is how a batch pipeline would run. It reuses Z saved by
`potential_lookup.py --save-z DIR` (so the precompute is not repeated) and the
same graphs.

    python3 block_throughput.py --device gpu --z-dir DIR
"""
import argparse
import time

import numpy as np
import jax
import jax.numpy as jnp

import jax_laplacian as jl
import potential_lookup as pl


def throughput(fn, args, reps):
    jax.block_until_ready(fn(*args))
    t = time.perf_counter()
    outs = [fn(*args) for _ in range(reps)]
    jax.block_until_ready(outs)
    return 1e3 * (time.perf_counter() - t) / reps


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", choices=("cpu", "gpu"), required=True)
    ap.add_argument("--z-dir", required=True)
    ap.add_argument("--n", type=int, default=100_000)
    ap.add_argument("--reps", type=int, default=10)
    args = ap.parse_args()
    dev = jax.devices(args.device)[0]
    n = args.n
    print("| Graph | Method | k | Block | ms per call (back to back) | pairs/s |")
    print("|---|---|---:|---|---:|---:|")
    for kind in ("tree", "dag10", "dag13"):
        rng = np.random.default_rng([0, n, sum(map(ord, kind))])
        blocks = {s: tuple(jax.device_put(rng.choice(n, s, replace=False), dev) for _ in range(2))
                  for s in pl.BLOCKS}
        for k in (64, 256):
            Zd = jax.device_put(np.load(f"{args.z_dir}/Z_{kind}_{n}_{k}.npy").astype(np.float32), dev)
            sq = jax.block_until_ready(jnp.sum(Zd * Zd, axis=1))
            for s, (q, c) in blocks.items():
                ms = throughput(pl.block_dist, (Zd, sq, q, c), args.reps)
                print(f"| {kind} | potentials | {k} | {s}x{s} | {ms:.3f} | {s * s / ms * 1e3:.3g} |", flush=True)
            del Zd, sq
        if kind == "tree":
            child, parent = jl.make_graph(kind, n, np.random.default_rng([4474, n, sum(map(ord, kind))]))
            par, dep = jl.depths(n, child, parent)
            Pd = jax.device_put(pl.paths_table(par, dep), dev)
            Dd = jax.device_put(dep.astype(np.int32), dev)
            for s, (q, c) in blocks.items():
                ms = throughput(pl.lca_block, (Pd, Dd, q, c), args.reps)
                print(f"| {kind} | lca table (exact) | — | {s}x{s} | {ms:.3f} | {s * s / ms * 1e3:.3g} |", flush=True)
            del Pd, Dd


if __name__ == "__main__":
    main()
