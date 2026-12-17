#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Time the tree-distance versions against each other on one device.

Versions (all exact, all checked against each other on every timed batch):

* ``ptx``   - the PTX row kernel (``TreeDistanceOp``): one thread per pair
              compares the two padded ancestor lists. GPU only (on the CPU
              it would run the Python simulator; use ``--cpu-ptx`` to
              include it at small batches anyway).
* ``list``  - the same padded ancestor lists as PyTorch tensor ops
              (``AncestorListDistance``): sparse dot product, O(max_depth)
              per pair.
* ``dense`` - the dense N x N ancestor matrix (``AncestorDotDistance``):
              gathered row pairs, O(N) per pair, chunked. Skipped when the
              matrix exceeds ``--dense-limit-mb``.
* ``dense_all_pairs`` - ``M[S] @ M[S].T`` for a node set S of size K:
              K^2 distances from one matrix product.
* ``jax_int`` - #4469's integer arm (``resident_jax.integer_batch``), when
              JAX can see the same kind of device.

Trees are synthetic: a complete binary tree and a random tree with every
node's depth capped at ``--max-depth``. For each tree size and batch size
it prints median time per call (device-synchronised), pairs per second and
peak device memory, as a Markdown table; ``--json`` saves the rows.

On the GTX 1660 SUPER (6 GB), from the repo root::

    pip install numpy torch cuda-python
    python3 benchmarks/ptx_tree_distance/compare_versions.py --device cuda --json tree_distance_versions.json

Here (CPU only) it was run with ``--device cpu`` at small sizes.
"""

from __future__ import annotations

import argparse
import json
import random
import runpy
import statistics
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src" / "unifyweaver" / "targets"))

import torch  # noqa: E402

from wam_circuit_py.ptx_tree_distance import TreeDistanceOp  # noqa: E402
from wam_circuit_py.tree_distance_dot import (  # noqa: E402
    AncestorDotDistance,
    AncestorListDistance,
)

RESIDENT_JAX = REPO_ROOT / "examples" / "declarative_phase_distance_demo" / "resident_jax.py"


def binary_tree(n):
    return [i // 2 for i in range(1, n + 1)]


def random_tree(n, max_depth, seed):
    """Deep, uneven trees: mostly a parent among the last 64 nodes (which
    drives depth up to the bound), otherwise any earlier node; only nodes
    still below max_depth can be parents, so the bound always holds."""
    rng = random.Random(seed)
    parents, depth = [0], [0]
    open_nodes = [1]  # nodes whose children stay within the bound
    for node in range(2, n + 1):
        recent = [q for q in open_nodes[-64:] if q >= node - 64]
        p = rng.choice(recent) if recent and rng.random() < 0.9 else rng.choice(open_nodes)
        parents.append(p)
        depth.append(depth[p - 1] + 1)
        if depth[-1] < max_depth:
            open_nodes.append(node)
    return parents


def pairs_for(n, batch, seed):
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(1, n + 1, (batch, 2), generator=g)
    if batch >= 4:  # a few unknown IDs on every batch
        ids[0, 0] = 0
        ids[1, 1] = n + 1
    return ids


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def time_call(fn, arg, device, iters):
    fn(arg)  # warm: loads modules, uploads tables
    sync(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    samples = []
    for _ in range(iters):
        sync(device)
        t0 = time.perf_counter()
        out = fn(arg)
        sync(device)
        samples.append((time.perf_counter() - t0) * 1000.0)
    peak = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0
    return statistics.median(samples), out, peak


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--sizes", default="255,4095,16383")
    ap.add_argument("--batches", default="1,1024,65536,1048576")
    ap.add_argument("--all-pairs", default="256,1024,4096", help="K for dense_all_pairs")
    ap.add_argument("--max-depth", type=int, default=64)
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--dense-limit-mb", type=float, default=1500.0)
    ap.add_argument("--cpu-ptx", action="store_true", help="time the PTX simulator on CPU too (slow)")
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        print("No CUDA device visible to PyTorch.")
        return 2
    name = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    print(f"device: {name} | torch {torch.__version__} | max_depth {args.max_depth}")

    jax_int = None
    try:
        import jax
        import jax.numpy as jnp
        import numpy as np

        jdev = jax.devices("gpu" if device.type == "cuda" else "cpu")[0]
        rj = runpy.run_path(str(RESIDENT_JAX))
        jax_int = (jax, jnp, np, jdev, rj)
    except Exception as exc:  # noqa: BLE001
        print(f"(jax_int skipped: {exc})")

    rows = []
    for n in [int(s) for s in args.sizes.split(",")]:
        for kind, parents in (("binary", binary_tree(n)),
                              ("random", random_tree(n, args.max_depth, seed=n))):
            depth_needed = max(args.max_depth, 0)
            versions = {}
            if device.type == "cuda" or args.cpu_ptx:
                versions["ptx"] = TreeDistanceOp(parents, max_depth=depth_needed)
            versions["list"] = AncestorListDistance(parents, max_depth=depth_needed)
            dense = AncestorDotDistance(parents, max_depth=depth_needed)
            dense_mb = dense.matrix_bytes() / 2**20
            if dense_mb <= args.dense_limit_mb:
                versions["dense"] = dense
            else:
                print(f"(dense skipped for n={n}: matrix {dense_mb:.0f} MB > limit)")
            if jax_int is not None:
                jax, jnp, np, jdev, rj = jax_int
                paths = np.asarray(versions["list"].tree["paths"], dtype=np.int32).reshape(n, -1)
                depths = np.asarray(versions["list"].tree["depth"], dtype=np.int32)
                jp = jax.device_put(paths, jdev)
                jd = jax.device_put(depths, jdev)

                def run_jax(ids, jp=jp, jd=jd):
                    jids = jax.device_put(ids.cpu().numpy().astype(np.int32), jdev)
                    bad, dist = rj["integer_batch"](jp, jd, jids)
                    jax.block_until_ready(dist)
                    return torch.as_tensor(np.asarray(dist)), torch.as_tensor(np.asarray(bad))

                versions["jax_int"] = run_jax

            for batch in [int(s) for s in args.batches.split(",")]:
                ids = pairs_for(n, batch, seed=batch).to(device)
                ref = None
                for vname, fn in versions.items():
                    if vname == "ptx" and device.type == "cpu" and batch > 4096:
                        continue
                    ms, out, peak = time_call(fn, ids, device, args.iters)
                    dist = out[0].cpu().to(torch.int64)
                    bad = out[1].cpu().to(torch.int64)
                    if ref is None:
                        ref = (dist, bad)
                    agree = torch.equal(dist, ref[0]) and torch.equal(bad, ref[1])
                    row = {"tree": kind, "n": n, "batch": batch, "version": vname,
                           "ms": round(ms, 4), "pairs_per_s": round(batch / (ms / 1000.0)),
                           "peak_mb": round(peak / 2**20, 1), "agrees": agree}
                    rows.append(row)
                    print(json.dumps(row), flush=True)
                    if not agree:
                        print(f"MISMATCH: {vname} disagrees with {list(versions)[0]}")
            if "dense" in versions:
                for k in [int(s) for s in args.all_pairs.split(",")]:
                    if k > n:
                        continue
                    nodes = torch.arange(1, k + 1, device=device)
                    ms, grid, peak = time_call(dense.all_pairs, nodes, device, args.iters)
                    # check the whole K x K grid against the padded-list version,
                    # a block of rows at a time to keep the gathers small
                    agree, step = True, max(1, (1 << 17) // k)
                    for r0 in range(0, k, step):
                        ii, jj = torch.meshgrid(nodes[r0:r0 + step], nodes, indexing="ij")
                        want = versions["list"](torch.stack([ii.reshape(-1), jj.reshape(-1)], 1))[0]
                        agree = agree and torch.equal(grid[r0:r0 + step].reshape(-1).to(torch.int64),
                                                      want.to(torch.int64))
                    del grid
                    row = {"tree": kind, "n": n, "batch": k * k, "version": f"dense_all_pairs(K={k})",
                           "ms": round(ms, 4), "pairs_per_s": round(k * k / (ms / 1000.0)),
                           "peak_mb": round(peak / 2**20, 1), "agrees": agree}
                    rows.append(row)
                    print(json.dumps(row), flush=True)
                    if not agree:
                        print(f"MISMATCH: dense_all_pairs(K={k}) disagrees with list")

    print()
    print("| tree | n | pairs | version | ms | pairs/s | peak MB | agrees |")
    print("|---|---|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['tree']} | {r['n']} | {r['batch']} | {r['version']} | {r['ms']} "
              f"| {r['pairs_per_s']:,} | {r['peak_mb']} | {r['agrees']} |")
    if args.json:
        args.json.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return 0 if all(r["agrees"] is not False for r in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
