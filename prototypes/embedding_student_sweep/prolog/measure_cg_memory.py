#!/usr/bin/env python3
"""Peak memory of the PyTorch gradient through the graph solve: the implicit
rule (one more solve) against backpropagation through the iterations.

    python measure_cg_memory.py --data fixture.npz --mode implicit
    python measure_cg_memory.py --data fixture.npz --mode through_loop
Each mode in its own process, so the peaks do not mix. Prints one JSON line.
"""
import argparse
import importlib.util
import json
import os
import resource
import subprocess
import sys
import tempfile
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--mode", choices=["implicit", "through_loop"], required=True)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--torch-device", default="cpu")
    a = ap.parse_args()
    import torch
    torch.set_default_dtype(torch.float64)
    import array_runtime as ar

    rng = np.random.default_rng(0)
    parent = np.load(a.data)["parent"].astype(int)
    n = len(parent)
    extra = {tuple(sorted(rng.choice(n, 2, replace=False))) for _ in range(n // 40)}
    tmp = tempfile.mkdtemp()
    data_pl, js, gen_py = (os.path.join(tmp, x) for x in ("data.pl", "indices.json", "model_gen.py"))
    with open(data_pl, "w") as f:
        f.write("".join(f"folder({i}).\n" for i in range(n)))
        f.write("".join(f"parent({c}, {parent[c]}).\nedge({c}, {parent[c]}).\n" for c in range(1, n)))
        f.write("".join(f"edge({x}, {y}).\n" for x, y in extra if parent[x] != y and parent[y] != x))
        f.write("head(0).\ndim(0).\n")
    run = lambda *args: subprocess.run(["swipl", "-q", "-g", "main", "-t", "halt", *args], check=True,
                                       capture_output=True, text=True).stdout
    spec = os.path.join(HERE, "model_spec.pl")
    run(os.path.join(HERE, "array_eval.pl"), "--", spec, data_pl, js)       # writes the indices only
    open(gen_py, "w").write(run(os.path.join(HERE, "array_gen.pl"), "--", spec))
    s = importlib.util.spec_from_file_location("model_gen", gen_py)
    gen = importlib.util.module_from_spec(s)
    s.loader.exec_module(gen)

    ctx = ar.Context("torch", js, module=gen, device=a.torch_device)
    steps = [0]
    inner = ar.cg_torch

    def counted(op, diag, b, tol=1e-12, maxiter=5000):
        def op2(x):
            steps[0] += 1
            return op(x)
        return inner(op2, diag, b, tol, maxiter)
    ar.cg_torch = counted
    if a.mode == "through_loop":
        ctx.solve_cg = lambda r_, args_, diag_, b_: ar.cg_torch(lambda x: r_(ctx, x, *args_), diag_, b_)
    q = rng.random((a.batch, n)) ** 12
    q = ctx.array(q / q.sum(1, keepdims=True))
    alpha = torch.tensor(gen.SETTINGS["alpha"], requires_grad=True, device=a.torch_device)
    ctx.s["alpha"] = alpha
    base = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if a.torch_device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t = time.perf_counter()
    gen.rerank_graph_cg(ctx, q).sum().backward()
    out = dict(mode=a.mode, folders=n, batch=a.batch, operator_applications=steps[0],
               seconds=time.perf_counter() - t, gradient=float(alpha.grad),
               peak_rss_mb_above_start=(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss - base) / 1024)
    if a.torch_device == "cuda":
        out["peak_gpu_mb"] = torch.cuda.max_memory_allocated() / 2 ** 20
    print(json.dumps(out))


if __name__ == "__main__":
    main()
