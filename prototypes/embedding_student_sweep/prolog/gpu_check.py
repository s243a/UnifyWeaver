#!/usr/bin/env python3
"""What still needs a GPU: 32-bit behaviour, both kernels on the device, memory at scale.

Runs the generated re-ranker (JAX and PyTorch) on the available device
in 32-bit and 64-bit, compares it with a 64-bit CPU reference, times
it, and grows the tree until memory runs out. Needs SWI-Prolog (to
generate the modules), SciPy, and JAX and/or PyTorch with GPU support.
Without a GPU it runs on the CPU and says so.

    python gpu_check.py --out gpu_check.json                 # random tree, 6,174 folders
    python gpu_check.py --data fixture.npz --out gpu_check.json
    python gpu_check.py --scale --out gpu_scale.json         # memory at scale
"""
import argparse
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)            # this folder first: the parent has another check_parity.py


def random_tree(n, rng):
    parent = np.full(n, -1)
    lo = np.maximum(0, np.arange(n) - 4000)                 # keeps the depth moderate at large n
    for i in range(1, n):
        parent[i] = rng.integers(lo[i], i) if rng.random() < 0.6 else rng.integers(0, min(i, 8))
    return parent


def generate(backend, changes, tmp):
    src = subprocess.run(["swipl", "-q", "-g", f"main({backend})", "-t", "halt",
                          os.path.join(HERE, "reranker_gen.pl"), "--",
                          os.path.join(HERE, "reranker_spec.pl")] + changes,
                         check=True, capture_output=True, text=True).stdout
    path = os.path.join(tmp, f"gen_{backend}_{abs(hash(tuple(changes)))}.py")
    open(path, "w").write(src)
    s = importlib.util.spec_from_file_location(os.path.basename(path)[:-3], path)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data")
    ap.add_argument("--nodes", type=int, default=6174)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--scale", action="store_true", help="grow the tree and the batch until memory runs out")
    ap.add_argument("--scale-nodes", type=int, nargs="+", default=[10_000, 100_000, 1_000_000])
    ap.add_argument("--scale-batches", type=int, nargs="+", default=[1, 8, 64, 512])
    ap.add_argument("--out")
    a = ap.parse_args()

    import jax
    jax.config.update("jax_enable_x64", True)               # 32-bit runs pass float32 arrays explicitly
    import jax.numpy as jnp
    import reranker_runtime as rt
    try:
        import torch
    except ImportError:
        torch = None
    jax_dev = str(jax.devices()[0])
    torch_dev = "cuda" if torch is not None and torch.cuda.is_available() else "cpu"
    out = dict(jax_device=jax_dev, torch_device=None if torch is None else torch_dev,
               gpu=("gpu" in jax_dev.lower() or "cuda" in jax_dev.lower() or torch_dev == "cuda"))
    print(f"JAX device: {jax_dev}; PyTorch device: {out['torch_device']}"
          + ("" if out["gpu"] else "  (NO GPU FOUND: these are CPU numbers)"), flush=True)

    rng = np.random.default_rng(0)
    tmp = tempfile.mkdtemp()
    variants = {"default (uniform leak, current, prior)": [],
                "degree leak": ["leak(degree)"],
                "item-count leak": ["leak(item_count)"],
                "hop kernel": ["combine(hop)"],
                "combined softmax": ["readout(current,no_prior)", "setting(leak_scale,0.3)",
                                     "combine(softmax,[student-w_student,hop-w_hop,laplace-w_laplace])"]}

    def run(backend, module, graph, counts, q, dtype):
        """Logits as float64 NumPy, and seconds per call after a warm-up."""
        if backend == "jax":
            qd = jnp.asarray(q, dtype=dtype)
            params = {k: jnp.asarray(v, dtype=dtype) for k, v, _ in module.PARAMS}
            fn = jax.jit(lambda x: rt.logits(module, graph, counts.astype(dtype), x, params))
            fn(qd).block_until_ready()
            t = time.perf_counter()
            z = fn(qd)
            z.block_until_ready()
            return np.asarray(z, np.float64), time.perf_counter() - t
        td = getattr(torch, dtype)
        qd = torch.as_tensor(q, dtype=td, device=torch_dev)
        params = {k: torch.tensor(v, dtype=td, device=torch_dev) for k, v, _ in module.PARAMS}
        rt.logits(module, graph, counts, qd, params)
        if torch_dev == "cuda":
            torch.cuda.synchronize()
        t = time.perf_counter()
        z = rt.logits(module, graph, counts, qd, params)
        if torch_dev == "cuda":
            torch.cuda.synchronize()
        return z.double().cpu().numpy(), time.perf_counter() - t

    if not a.scale:
        spec_ = importlib.util.spec_from_file_location("rr_check_parity", os.path.join(HERE, "check_parity.py"))
        cp = importlib.util.module_from_spec(spec_)
        spec_.loader.exec_module(cp)
        Reference = cp.Reference
        if a.data:
            zf = np.load(a.data)
            parent = zf["parent"].astype(int)
            from sweep import split_indices
            counts = np.bincount(zf["true_folder"][split_indices(len(zf["q_vec"]), 1)[0]],
                                 minlength=len(parent)).astype(float)
        else:
            parent = random_tree(a.nodes, rng)
            counts = rng.poisson(2.0, a.nodes).astype(float)
        n = len(parent)
        q = rng.random((a.batch, n)) ** 12
        q = q / q.sum(1, keepdims=True)
        graph, ref = rt.Graph(parent), Reference(parent, counts)
        log = lambda x: np.log(np.maximum(x, 1e-30))
        rows = []
        for vname, changes in variants.items():
            mods = {"jax": generate("jax", changes, tmp)}
            if torch is not None:
                mods["torch"] = generate("torch", changes, tmp)
            s = dict(mods["jax"].SETTINGS, **{k: v for k, v, _ in mods["jax"].PARAMS})
            lap = lambda prior: ref.laplace(q, mods["jax"].LEAK, "current", prior, s)
            if mods["jax"].COMBINE == "laplace":
                truth = log(lap(True))
            elif mods["jax"].COMBINE == "hop":
                truth = log(ref.hop(q, 0.5))
            else:
                truth = (s["w_student"] * log(q) + s["w_hop"] * log(ref.hop(q, 0.5))
                         + s["w_laplace"] * log(lap(False)))
            top = np.argsort(-truth, 1, kind="stable")
            for backend, module in mods.items():
                for dtype in ("float64", "float32"):
                    z, sec = run(backend, module, graph, counts, q, dtype)
                    got = np.argsort(-z, 1, kind="stable")
                    rows.append(dict(
                        variant=vname, backend=backend, dtype=dtype, seconds=sec,
                        max_abs_logit_error=float(np.abs(z - truth).max()),
                        error_in_true_top50=float(np.abs(np.take_along_axis(z - truth, top[:, :50], 1)).max()),
                        top1_same=float((got[:, 0] == top[:, 0]).mean()),
                        top10_set_same=float(np.mean([set(x) == set(y) for x, y in
                                                      zip(got[:, :10], top[:, :10])])),
                        top50_set_same=float(np.mean([set(x) == set(y) for x, y in
                                                      zip(got[:, :50], top[:, :50])])),
                        finite=bool(np.isfinite(z).all())))
                    r = rows[-1]
                    print(f"{vname:40s} {backend:5s} {dtype}: {1000 * sec:8.1f} ms  max error "
                          f"{r['max_abs_logit_error']:.1e}  in true top 50 {r['error_in_true_top50']:.1e}  "
                          f"top-1 same {100 * r['top1_same']:.1f}%  top-10 set {100 * r['top10_set_same']:.1f}%  "
                          f"top-50 set {100 * r['top50_set_same']:.1f}%", flush=True)
        out.update(folders=n, batch=a.batch, real_tree=bool(a.data), accuracy=rows)
    else:
        module = {"jax": generate("jax", [], tmp)}
        if torch is not None:
            module["torch"] = generate("torch", [], tmp)
        rows = []
        for n in a.scale_nodes:
            parent = random_tree(n, rng)
            counts = np.zeros(n)
            graph = rt.Graph(parent)
            for backend, mod in module.items():
                for dtype in ("float32", "float64"):
                    for b in a.scale_batches:
                        q = np.full((b, n), 1.0 / n)
                        row = dict(folders=n, levels=len(graph.levels), backend=backend, dtype=dtype, batch=b)
                        try:
                            if backend == "torch" and torch_dev == "cuda":
                                torch.cuda.reset_peak_memory_stats()
                            z, sec = run(backend, mod, graph, counts, q, dtype)
                            row.update(ok=True, seconds=sec, finite=bool(np.isfinite(z).all()))
                            if backend == "torch" and torch_dev == "cuda":
                                row["peak_gpu_mb"] = torch.cuda.max_memory_allocated() / 2 ** 20
                        except Exception as e:                      # out of memory is the expected one
                            row.update(ok=False, error=type(e).__name__ + ": " + str(e)[:120])
                        rows.append(row)
                        print(row, flush=True)
                        if not row["ok"]:
                            break
        out["scale"] = rows
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
