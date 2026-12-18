#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""PTX tree-distance kernel through XLA FFI vs #4469's JAX integer path.

Both run on the same GPU inside jax.jit. Run from the repo root with JAX
on CUDA:

    python3 benchmarks/ptx_tree_distance/jax_ffi_timing.py --json jax_ffi_timing.json

Versions: ``ffi_builder``, ``ffi_ancestry`` and ``ffi_bsearch``
(TreeDistanceJax, the three lowerings) and ``jax_int`` (``resident_jax.integer_batch``, jitted). Trees
and pairs are compare_versions.py's (binary and random, uniform random IDs
with a few unknown ones). Three times per version and batch, labelled
separately:

* ``end_to_end``: int32 IDs start on the host; the call uploads them, runs
  the jitted function and reads ``dist`` and ``bad`` back. Wall clock.
* ``resident``: IDs already on the GPU, results left there; one jitted
  call, wall clock to block_until_ready (includes JAX dispatch).
* ``device``: ``--repeat`` dependent calls inside one jitted program
  (lax.fori_loop; each call's IDs depend on the previous call's output, so
  none can be removed), wall clock divided by the count. Dispatch is paid
  once, so this approximates the kernel's time on the device. It is not a
  profiler measurement.

The tables are uploaded once, before timing. Every version's dist and bad
are compared on every batch; MISMATCH is printed and the exit code is 1 if
any disagree. Times are medians.
"""

from __future__ import annotations

import argparse
import json
import os
import runpy
import statistics
import sys
import time
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src" / "unifyweaver" / "targets"))

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from wam_circuit_py.ptx_tree_distance import prepare_tree  # noqa: E402
from wam_circuit_py.ptx_tree_distance_jax import TreeDistanceJax  # noqa: E402

RJ = runpy.run_path(str(REPO_ROOT / "examples" / "declarative_phase_distance_demo" / "resident_jax.py"))


def binary_tree(n):
    return [i // 2 for i in range(1, n + 1)]


def random_tree(n, max_depth, seed):
    """compare_versions.random_tree (copied: that script imports torch)."""
    import random
    rng = random.Random(seed)
    parents, depth = [0], [0]
    open_nodes = [1]
    for node in range(2, n + 1):
        recent = [q for q in open_nodes[-64:] if q >= node - 64]
        p = rng.choice(recent) if recent and rng.random() < 0.9 else rng.choice(open_nodes)
        parents.append(p)
        depth.append(depth[p - 1] + 1)
        if depth[-1] < max_depth:
            open_nodes.append(node)
    return parents


def pairs_for(n, batch, seed):
    rng = np.random.default_rng(seed)
    ids = rng.integers(1, n + 1, size=(batch, 2), dtype=np.int32)
    if batch >= 4:
        ids[0, 0] = 0
        ids[1, 1] = n + 1
    return ids


def median_ms(fn, iters, min_s=0.2):
    fn()
    samples, total = [], 0.0
    while len(samples) < iters or total < min_s:
        t0 = time.perf_counter()
        fn()
        dt = time.perf_counter() - t0
        samples.append(dt * 1000.0)
        total += dt
        if len(samples) >= 200:
            break
    return statistics.median(samples)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sizes", default="255,16383")
    ap.add_argument("--batches", default="1,1024,65536,1048576")
    ap.add_argument("--max-depth", type=int, default=64)
    ap.add_argument("--repeat", type=int, default=20)
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--json", type=Path)
    a = ap.parse_args()
    if jax.default_backend() != "gpu":
        print("needs JAX with a CUDA GPU")
        return 2
    gpu = jax.devices()[0].device_kind
    print(f"device: {gpu} | jax {jax.__version__}")

    rows, mismatches = [], 0
    for n in [int(s) for s in a.sizes.split(",")]:
        for kind, parents in (("binary", binary_tree(n)), ("random", random_tree(n, a.max_depth, n))):
            tree = prepare_tree(parents, a.max_depth)
            paths = jax.device_put(np.asarray(tree["paths"], np.int32).reshape(n, -1))
            depths = jax.device_put(np.asarray(tree["depth"], np.int32))
            versions = {}
            for lw in ("builder", "ancestry", "bsearch"):
                op = TreeDistanceJax(parents, max_depth=a.max_depth, lowering=lw)
                tables = op.tables
                versions[f"ffi_{lw}"] = (lambda ids, op=op, t=tables: op.apply(t, ids)[:2])

            def jax_int(ids):
                bad, dist = RJ["integer_batch"](paths, depths, ids)
                return dist, bad
            versions["jax_int"] = jax_int

            for batch in [int(s) for s in a.batches.split(",")]:
                host = pairs_for(n, batch, seed=batch)
                dev = jax.device_put(host)
                ref = None
                for name, fn in versions.items():
                    jf = jax.jit(fn)
                    out = jax.device_get(jf(dev))
                    d, b = np.asarray(out[0], np.int64), np.asarray(out[1], np.int64)
                    if ref is None:
                        ref = (d, b)
                    agree = bool(np.array_equal(d, ref[0]) and np.array_equal(b, ref[1]))
                    if not agree:
                        mismatches += 1
                        print(f"MISMATCH: {kind} n={n} batch={batch} {name}")

                    def e2e(jf=jf):
                        return jax.device_get(jf(jax.device_put(host)))

                    def resident(jf=jf):
                        return jax.block_until_ready(jf(dev))

                    R = a.repeat

                    @jax.jit
                    def looped(ids, fn=fn):
                        def body(_, carry):
                            ids, acc = carry
                            d, b = fn(ids)
                            s = (d.sum() + b.sum()).astype(jnp.int32)
                            ids = ids + (s > 2**30).astype(ids.dtype)   # data-dependent, never true
                            return ids, acc + s
                        return jax.lax.fori_loop(0, R, body, (ids, jnp.int32(0)))[1]

                    def device(looped=looped):
                        return jax.block_until_ready(looped(dev))

                    r = {"tree": kind, "n": n, "batch": batch, "version": name, "agrees": agree,
                         "end_to_end_ms": median_ms(e2e, a.iters),
                         "resident_ms": median_ms(resident, a.iters),
                         "device_ms": median_ms(device, max(3, a.iters // 2)) / R}
                    for k in ("end_to_end_ms", "resident_ms", "device_ms"):
                        r[k] = round(r[k], 5)
                    rows.append(r)
                    print(json.dumps(r), flush=True)

    if a.json:
        a.json.write_text(json.dumps({"gpu": gpu, "jax": jax.__version__, "repeat": a.repeat,
                                      "rows": rows}, indent=1))
    if mismatches:
        print(f"{mismatches} MISMATCH(ES)")
        return 1
    print("all versions agree")
    return 0


if __name__ == "__main__":
    sys.exit(main())
