#!/usr/bin/env python3
"""The network's own quantities in a 16-bit run: degree, conductance, prior.

fp16 ends at 65,504, and conductance squares the degree: one folder with more
than 255 neighbours made every conductance NaN, and with it every score. fp16
also cannot count past 2,048 by adding ones. The spec now declares these rules
float32 (precision/2); this checks them in a float16 context, on both backends,
against float64: on the real tree if --data is given, and on a made-up tree
with one folder of 3,000 children.

    python check_fp16_network.py [--data fixture.npz] [--torch-device cuda] [--out results.json]
"""
import argparse
import importlib.util
import json
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
NETWORK = ("degree", "conductance", "prior")
EPS16 = float(np.finfo(np.float16).eps)        # 9.8e-4: one part in 1,024


def tree_meta(parent, settings=None):
    n = len(parent)
    depth = np.zeros(n, int)
    for i in range(1, n):
        depth[i] = depth[parent[i]] + 1
    child = np.arange(1, n)
    levels = [np.flatnonzero(depth[child] == d).tolist() for d in range(depth.max(), 0, -1)]
    ix = dict(child=child.tolist(), parent=parent[1:].tolist(), edge_u=child.tolist(), edge_v=parent[1:].tolist())
    return dict(axes=dict(folder=n, tree_edge=n - 1, edge=n - 1), members=dict(folder=list(range(n))),
                settings=settings or {},
                index={k: dict(positions=v, to="folder", **{"from": "tree_edge"}) for k, v in ix.items()},
                trees=[dict(edge_axis="tree_edge", child="child", parent="parent", levels=levels)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data")
    ap.add_argument("--torch-device", default="cpu")
    ap.add_argument("--out")
    a = ap.parse_args()
    import jax
    jax.config.update("jax_enable_x64", True)
    import array_runtime as ar

    gen_py = os.path.join(tempfile.mkdtemp(), "model_gen.py")
    src = subprocess.run(["swipl", "-q", "-g", "main", "-t", "halt", os.path.join(HERE, "array_gen.pl"), "--",
                          os.path.join(HERE, "model_spec.pl")], check=True, capture_output=True, text=True,
                         stdin=subprocess.DEVNULL).stdout
    open(gen_py, "w").write(src)
    s = importlib.util.spec_from_file_location("model_gen", gen_py)
    gen = importlib.util.module_from_spec(s)
    s.loader.exec_module(gen)

    rng = np.random.default_rng(0)
    trees = {}
    hub = np.zeros(3400, int)                              # folder 0 has 3,000 children; a chain hangs off the rest
    hub[3001:] = np.arange(3000, 3399)
    hub[0] = -1
    trees["made-up tree, one folder with 3,000 children"] = hub
    if a.data:
        trees["real tree"] = np.load(a.data)["parent"].astype(int)

    rows, ok = [], True
    for tree_name, parent in trees.items():
        n = len(parent)
        meta = tree_meta(parent)
        q = rng.random((8, n)) ** 12
        q = q / q.sum(1, keepdims=True)
        dev = lambda b: a.torch_device if b == "torch" else None
        ref_ctx = ar.Context("jax", meta, module=gen, dtype="float64")
        ref = {r: np.asarray(getattr(gen, r)(ref_ctx)) for r in NETWORK}
        ref["rerank_default"] = np.asarray(gen.rerank_default(ref_ctx, ref_ctx.array(q)))
        print(f"\n{tree_name}: {n:,} folders, largest degree {int(ref['degree'].max()):,}")
        for backend in ("jax", "torch"):
            for dtype in ("float16", "float32", "float64"):
                K = ar.Context(backend, meta, module=gen, dtype=dtype, device=dev(backend))
                for rule in NETWORK + ("rerank_default",):
                    out = getattr(gen, rule)(K, K.array(q)) if rule == "rerank_default" else getattr(gen, rule)(K)
                    got_dtype = str(out.dtype).replace("torch.", "")
                    v = np.asarray(out.detach().cpu() if backend == "torch" else out, np.float64)
                    finite = bool(np.isfinite(v).all())
                    if rule == "rerank_default":           # logits: what matters is the ranking
                        top = np.argsort(-ref[rule], 1)[:, :10]
                        mine = np.argsort(-np.where(np.isnan(v), -np.inf, v), 1)[:, :10]
                        measure = float(np.mean([len(set(x) & set(y)) / 10 for x, y in zip(top, mine)]))
                        # a logit may be minus infinity in 16-bit (the floor under the log underflows); NaN may not
                        good = not np.isnan(v).any() and (measure >= 0.9 if dtype == "float16" else measure == 1.0)
                        what = f"top-10 shared with float64: {measure:.3f}"
                    else:                                  # the network's numbers: right to 16-bit rounding
                        measure = float(np.nanmax(np.abs(v - ref[rule]) / np.abs(ref[rule]))) if finite else float("nan")
                        limit = {"float16": 2 * EPS16, "float32": 1e-5, "float64": 1e-12}[dtype]
                        good = finite and measure <= limit
                        what = f"largest relative error {measure:.1e} (limit {limit:.0e})"
                    good = good and got_dtype == dtype
                    ok &= good
                    rows.append(dict(tree=tree_name, backend=backend, context=dtype, rule=rule, result_dtype=got_dtype,
                                     finite=finite, nan=int(np.isnan(v).sum()), measure=measure, passed=bool(good)))
                    if dtype == "float16" or not good:
                        print(f"{'PASS' if good else 'FAIL'}  {backend:5s} float16 context  {rule:15s} "
                              f"result {got_dtype}, NaN {int(np.isnan(v).sum()):,} of {v.size:,}, {what}"
                              if dtype == "float16" else f"FAIL  {backend} {dtype} {rule}: {what}")
    print("\nPASS" if ok else "\nFAIL")
    if a.out:
        json.dump(dict(torch_device=a.torch_device, passed=bool(ok), rows=rows), open(a.out, "w"), indent=1)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
