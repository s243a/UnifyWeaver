#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""CPU vs GPU for tree_distance/3: batch-size sweep, crossover, plot.

Run from the repo root on a machine with CUDA (the GPU rows are skipped
without it):

    python3 benchmarks/ptx_tree_distance/cpu_vs_gpu.py \
        --json cpu_vs_gpu.json --plot cpu_vs_gpu.png

Trees: the binary and random (deep, uneven) trees of ``compare_versions.py``
at 255, 4,095 and 16,383 nodes. Pairs: ``pairs_for`` (uniform random IDs,
a few unknown IDs per batch), batch 1 to 4^10 = 1,048,576 in x4 steps.

CPU versions (IDs and results on the host):

* ``cpu_list``: ``AncestorListDistance`` on CPU (PyTorch, padded rows of
  ``max_depth + 1``), PyTorch's default thread count;
* ``cpu_walk``: a plain Python per-pair walk (climb the deeper node to the
  other's depth, then both until they meet), up to ``--walk-max`` pairs;
* ``cpu_jax_int``: #4469's integer arm (``resident_jax.integer_batch``,
  jitted) on JAX's CPU device, when JAX is importable. Its path and depth
  tables are put on the device once; the timed call converts the IDs, runs
  the jitted function and returns NumPy results.

GPU versions, each timed three ways:

* ``*_e2e``: IDs start on the host and the results end there. The timed
  call copies the IDs to the GPU, runs the op and copies ``dist`` and
  ``bad`` back. Launch and both copies are inside; the table upload and the
  module load are not (see the cold costs);
* ``*_resident``: IDs already on the GPU and the results left there (the
  case of an op inside a GPU model);
* ``*_kernel``: the row kernel alone (``forward_rows`` on IDs already
  converted), timed with CUDA events. For ``gpu_list`` there is no single
  kernel, so it has no kernel row.

``gpu_ancestry`` is ``TreeDistanceOp(lowering="ancestry")`` (rows padded to
the tree's real depth), ``gpu_builder`` the default lowering (rows padded to
``max_depth + 1`` = 65), ``gpu_list`` ``AncestorListDistance`` on the GPU.

Cold costs per tree and GPU version: ``build_ms`` (construct the op: for
the PTX versions export, lower and emit the PTX; ancestry also runs swipl)
and ``first_call_ms`` (first call on a 1-pair batch: module load, table
upload, launch).

Every version's results are compared with the first version that ran on
the same batch; the script prints MISMATCH and exits 1 if any disagree.
Times are medians of repeated calls (at least ``--min-iters``, until
``--min-seconds`` of samples).
"""

from __future__ import annotations

import argparse
import json
import runpy
import statistics
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src" / "unifyweaver" / "targets"))

import torch  # noqa: E402

from wam_circuit_py.ptx_tree_distance import TreeDistanceOp, prepare_tree, sanitize_ids  # noqa: E402
from wam_circuit_py.tree_distance_dot import AncestorListDistance  # noqa: E402

CV = runpy.run_path(str(Path(__file__).with_name("compare_versions.py")), run_name="cpu_vs_gpu")
binary_tree, random_tree, pairs_for = CV["binary_tree"], CV["random_tree"], CV["pairs_for"]

GPU_VERSIONS = ("gpu_ancestry", "gpu_builder", "gpu_list")
RESIDENT_JAX = REPO_ROOT / "examples" / "declarative_phase_distance_demo" / "resident_jax.py"


def jax_cpu_arm():
    """#4469's integer arm on JAX's CPU device, or None without JAX."""
    try:
        import jax
        import numpy as np

        jdev = jax.devices("cpu")[0]
        rj = runpy.run_path(str(RESIDENT_JAX))
    except Exception as exc:  # noqa: BLE001
        print(f"(cpu_jax_int skipped: {exc})")
        return None

    def make(list_version, n):
        paths = np.asarray(list_version.tree["paths"], dtype=np.int32).reshape(n, -1)
        depths = np.asarray(list_version.tree["depth"], dtype=np.int32)
        jp = jax.device_put(paths, jdev)
        jd = jax.device_put(depths, jdev)

        def run(ids):
            jids = jax.device_put(ids.numpy().astype(np.int32), jdev)
            bad, dist = rj["integer_batch"](jp, jd, jids)
            jax.block_until_ready(dist)
            return torch.as_tensor(np.array(dist)), torch.as_tensor(np.array(bad))

        return run

    return make


def tree_depth(parents):
    depth = [0] * (len(parents) + 1)
    for i, p in enumerate(parents, start=1):
        depth[i] = 0 if p == 0 else depth[p] + 1
    return max(depth[1:])


class PythonWalk:
    """dist(a, b) by walking parent links; unknown IDs give bad = 1 / 2."""

    def __init__(self, parents):
        self.parent = [0] + list(parents)
        self.depth = [0] * len(self.parent)
        for i in range(1, len(self.parent)):
            p = self.parent[i]
            self.depth[i] = 0 if p == 0 else self.depth[p] + 1
        self.n = len(parents)

    def __call__(self, ids):
        parent, depth, n = self.parent, self.depth, self.n
        dist, bad = [], []
        for a, b in ids.tolist():
            if not 1 <= a <= n:
                dist.append(0), bad.append(1)
                continue
            if not 1 <= b <= n:
                dist.append(0), bad.append(2)
                continue
            d = 0
            while depth[a] > depth[b]:
                a, d = parent[a], d + 1
            while depth[b] > depth[a]:
                b, d = parent[b], d + 1
            while a != b:
                a, b, d = parent[a], parent[b], d + 2
            dist.append(d), bad.append(0)
        return torch.tensor(dist, dtype=torch.int32), torch.tensor(bad, dtype=torch.int32)


def median_ms(fn, sync, min_iters, min_seconds):
    fn()
    sync()
    samples, total = [], 0.0
    while len(samples) < min_iters or total < min_seconds:
        t0 = time.perf_counter()
        fn()
        sync()
        dt = time.perf_counter() - t0
        samples.append(dt * 1000.0)
        total += dt
        if len(samples) >= 200:
            break
    return statistics.median(samples)


def event_ms(fn, min_iters, min_seconds):
    fn()
    torch.cuda.synchronize()
    samples, total = [], 0.0
    while len(samples) < min_iters or total < min_seconds:
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        e.synchronize()
        ms = s.elapsed_time(e)
        samples.append(ms)
        total += ms / 1000.0
        if len(samples) >= 200:
            break
    return statistics.median(samples)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sizes", default="255,4095,16383")
    ap.add_argument("--max-batch-exp", type=int, default=10, help="largest batch is 4^this")
    ap.add_argument("--max-depth", type=int, default=64)
    ap.add_argument("--walk-max", type=int, default=262144)
    ap.add_argument("--min-iters", type=int, default=5)
    ap.add_argument("--min-seconds", type=float, default=0.3)
    ap.add_argument("--json", type=Path)
    ap.add_argument("--plot", type=Path)
    args = ap.parse_args()

    cuda = torch.cuda.is_available()
    dev = torch.device("cuda") if cuda else None
    gpu_name = torch.cuda.get_device_name(dev) if cuda else "none"
    print(f"cpu threads {torch.get_num_threads()} | gpu {gpu_name} | torch {torch.__version__}")

    def cpu_sync():
        pass

    def gpu_sync():
        torch.cuda.synchronize(dev)

    jax_make = jax_cpu_arm()
    rows, cold, mismatches = [], [], 0
    batches = [4 ** k for k in range(args.max_batch_exp + 1)]
    for n in [int(s) for s in args.sizes.split(",")]:
        for kind, parents in (("binary", binary_tree(n)),
                              ("random", random_tree(n, args.max_depth, seed=n))):
            depth = tree_depth(parents)
            cpu = {"cpu_list": AncestorListDistance(parents, max_depth=args.max_depth),
                   "cpu_walk": PythonWalk(parents)}
            if jax_make is not None:
                cpu["cpu_jax_int"] = jax_make(cpu["cpu_list"], n)
            gpu = {}
            if cuda:
                makers = {
                    "gpu_ancestry": lambda: TreeDistanceOp(parents, max_depth=args.max_depth,
                                                           lowering="ancestry"),
                    "gpu_builder": lambda: TreeDistanceOp(parents, max_depth=args.max_depth),
                    "gpu_list": lambda: AncestorListDistance(parents, max_depth=args.max_depth),
                }
                one = pairs_for(n, 1, seed=1).to(dev)
                for name, mk in makers.items():
                    torch.cuda.synchronize(dev)
                    t0 = time.perf_counter()
                    op = mk()
                    build = (time.perf_counter() - t0) * 1000.0
                    t0 = time.perf_counter()
                    op(one)
                    torch.cuda.synchronize(dev)
                    first = (time.perf_counter() - t0) * 1000.0
                    gpu[name] = op
                    c = {"tree": kind, "n": n, "depth": depth, "version": name,
                         "build_ms": round(build, 2), "first_call_ms": round(first, 2)}
                    cold.append(c)
                    print(json.dumps(c), flush=True)
            for batch in batches:
                host = pairs_for(n, batch, seed=batch)
                ref = None

                def record(version, ms, out):
                    nonlocal ref, mismatches
                    agree = None
                    if out is not None:
                        d = out[0].cpu().to(torch.int64)
                        b = out[1].cpu().to(torch.int64)
                        if ref is None:
                            ref = (d, b)
                        agree = torch.equal(d, ref[0]) and torch.equal(b, ref[1])
                        if not agree:
                            mismatches += 1
                            print(f"MISMATCH: {kind} n={n} batch={batch} {version}")
                    r = {"tree": kind, "n": n, "depth": depth, "batch": batch,
                         "version": version, "ms": round(ms, 5),
                         "pairs_per_s": round(batch / (ms / 1000.0)), "agrees": agree}
                    rows.append(r)
                    print(json.dumps(r), flush=True)

                kw = dict(min_iters=args.min_iters, min_seconds=args.min_seconds)
                record("cpu_list", median_ms(lambda: cpu["cpu_list"](host), cpu_sync, **kw),
                       cpu["cpu_list"](host))
                if "cpu_jax_int" in cpu:
                    record("cpu_jax_int",
                           median_ms(lambda: cpu["cpu_jax_int"](host), cpu_sync, **kw),
                           cpu["cpu_jax_int"](host))
                if batch <= args.walk_max:
                    record("cpu_walk", median_ms(lambda: cpu["cpu_walk"](host), cpu_sync, **kw),
                           cpu["cpu_walk"](host))
                if cuda:
                    resident = host.to(dev)
                    x = sanitize_ids(resident)
                    for name, op in gpu.items():
                        short = name[len("gpu_"):]

                        def e2e(op=op):
                            out = op(host.to(dev, non_blocking=False))
                            return out[0].cpu(), out[1].cpu()

                        record(f"e2e_{short}", median_ms(e2e, gpu_sync, **kw), e2e())
                        record(f"resident_{short}",
                               median_ms(lambda op=op: op(resident), gpu_sync, **kw), op(resident))
                        if name != "gpu_list":
                            record(f"kernel_{short}",
                                   event_ms(lambda op=op: op.forward_rows(x), **kw), None)
            del gpu
            torch.cuda.empty_cache() if cuda else None

    summary = []
    for n in [int(s) for s in args.sizes.split(",")]:
        for kind in ("binary", "random"):
            entry = {"tree": kind, "n": n}
            # Crossover: the smallest batch from which the best GPU time (end
            # to end, or resident) stays below the best CPU time.
            for gk in ("e2e", "resident"):
                best = {}
                for r in rows:
                    if r["tree"] != kind or r["n"] != n:
                        continue
                    side = "cpu" if r["version"].startswith("cpu_") else (
                        "gpu" if r["version"].startswith(gk + "_") else None)
                    if side is None:
                        continue
                    b = best.setdefault(r["batch"], {})
                    if side not in b or r["ms"] < b[side][0]:
                        b[side] = (r["ms"], r["version"])
                bs = sorted(best)
                wins = [("gpu" in best[b] and "cpu" in best[b]
                         and best[b]["gpu"][0] < best[b]["cpu"][0]) for b in bs]
                cross = next((b for i, b in enumerate(bs) if all(wins[i:])), None)
                small, large = best[bs[0]], best[bs[-1]]
                entry[gk] = {
                    "crossover_batch": cross,
                    "batch1_cpu": small.get("cpu"), "batch1_gpu": small.get("gpu"),
                    "batch1_cpu_wins_by": (small["gpu"][0] / small["cpu"][0]
                                           if "gpu" in small else None),
                    "max_batch": bs[-1],
                    "max_cpu": large.get("cpu"), "max_gpu": large.get("gpu"),
                    "max_gpu_wins_by": (large["cpu"][0] / large["gpu"][0]
                                        if "gpu" in large else None),
                }
            summary.append(entry)
            print("SUMMARY", json.dumps(entry), flush=True)

    out = {"gpu": gpu_name, "cpu_threads": torch.get_num_threads(), "torch": torch.__version__,
           "rows": rows, "cold": cold, "summary": summary}
    if args.json:
        args.json.write_text(json.dumps(out, indent=1))
    if args.plot:
        plot(out, args.plot)
    if mismatches:
        print(f"{mismatches} MISMATCH(ES)")
        return 1
    print("all versions agree")
    return 0


STYLE = {
    "cpu_walk": ("CPU Python walk", "#8c8c8c", ":"),
    "cpu_list": ("CPU PyTorch list", "#d95f02", "-"),
    "cpu_jax_int": ("CPU JAX integer arm (#4469)", "#e6ab02", "-"),
    "e2e_ancestry": ("GPU ancestry, end to end", "#1b5fa8", "-"),
    "e2e_builder": ("GPU builder, end to end", "#6a3d9a", "-"),
    "e2e_list": ("GPU PyTorch list, end to end", "#1a9850", "-"),
    "kernel_ancestry": ("GPU ancestry, kernel only", "#1b5fa8", "--"),
}


def plot(out, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows, summary = out["rows"], out["summary"]
    sizes = sorted({r["n"] for r in rows})
    fig, axes = plt.subplots(2, len(sizes), figsize=(5.2 * len(sizes), 8.4), squeeze=False,
                             sharex=True)
    for i, kind in enumerate(("binary", "random")):
        for j, n in enumerate(sizes):
            ax = axes[i][j]
            sel = [r for r in rows if r["tree"] == kind and r["n"] == n]
            depth = sel[0]["depth"] if sel else "?"
            for v, (label, color, ls) in STYLE.items():
                pts = sorted((r["batch"], r["ms"]) for r in sel if r["version"] == v)
                if pts:
                    ax.plot([p[0] for p in pts], [p[1] for p in pts], ls, color=color,
                            label=label, linewidth=1.8, marker="o", markersize=3)
            s = next((e for e in summary if e["tree"] == kind and e["n"] == n), None)
            if s and s["e2e"]["crossover_batch"]:
                x = s["e2e"]["crossover_batch"]
                ax.axvline(x, color="#444444", linewidth=1, linestyle="-.")
                ax.annotate(f"crossover\n{x:,} pairs", (x, 0.98), xycoords=("data", "axes fraction"),
                            ha="left", va="top", fontsize=8, xytext=(4, 0),
                            textcoords="offset points")
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_title(f"{kind}, {n:,} nodes, depth {depth}", fontsize=10)
            ax.grid(True, which="major", linewidth=0.4, alpha=0.6)
            if i == 1:
                ax.set_xlabel("pairs per call")
            if j == 0:
                ax.set_ylabel("ms per call (median)")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=9, frameon=False)
    fig.suptitle(f"tree_distance/3: CPU vs GPU ({out['gpu']}, CPU {out['cpu_threads']} threads)",
                 fontsize=12)
    fig.tight_layout(rect=(0, 0.07, 1, 0.97))
    fig.savefig(path, dpi=130)


if __name__ == "__main__":
    sys.exit(main())
