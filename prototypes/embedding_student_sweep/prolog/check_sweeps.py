#!/usr/bin/env python3
"""The solve and the hop kernel written as sweeps in the spec, checked
against the hand-written kernels: values, gradients and time.

    python check_sweeps.py                       # random tree
    python check_sweeps.py --data fixture.npz    # the real folder tree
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
sys.path.insert(0, HERE)
TOL = 1e-9


def load(path, name):
    s = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data")
    ap.add_argument("--nodes", type=int, default=300)
    ap.add_argument("--items", type=int, default=4)
    ap.add_argument("--swi-items", type=int, default=2)
    ap.add_argument("--time-batch", type=int, default=256)
    ap.add_argument("--torch-device", default="cpu")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out")
    a = ap.parse_args()

    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    import torch
    torch.set_default_dtype(torch.float64)
    import array_runtime as ar
    cp = load(os.path.join(HERE, "check_parity.py"), "rr_check_parity")
    rng = np.random.default_rng(a.seed)
    tmp = tempfile.mkdtemp()
    gen_path = os.path.join(tmp, "model_gen.py")
    open(gen_path, "w").write(subprocess.run(
        ["swipl", "-q", "-g", "main", "-t", "halt", os.path.join(HERE, "array_gen.pl"), "--",
         os.path.join(HERE, "model_spec.pl")], check=True, capture_output=True, text=True).stdout)
    gen = load(gen_path, "model_gen")
    s = gen.SETTINGS

    if a.data:
        z = np.load(a.data)
        parent = z["parent"].astype(int)
    else:
        parent = np.full(a.nodes, -1)
        for i in range(1, a.nodes):
            parent[i] = rng.integers(0, i) if rng.random() < 0.6 else rng.integers(0, min(i, 8))
    n = len(parent)
    counts = rng.poisson(2.0, n).astype(float)
    q = rng.random((a.items, n)) ** 12
    q = q / q.sum(1, keepdims=True)
    cond = rng.random(n - 1) + 0.2                         # arbitrary positive conductances and leaks,
    leak = rng.random(n) + 0.5                             # in ID order: edge (c, parent[c]) for c = 1..n-1
    r_hop = float(np.exp(-1.0 / s["hop_temperature"]))
    folder_order = rng.permutation(n)
    edge_order = rng.permutation(np.arange(1, n))
    fmt = lambda x: "[" + ", ".join(fmt(v) for v in x) + "]" if np.ndim(x) else repr(float(x))

    data_pl, json_path = os.path.join(tmp, "data.pl"), os.path.join(tmp, "indices.json")
    k = a.swi_items
    with open(data_pl, "w") as f:
        for i in folder_order:
            f.write(f"folder({i}).\n")
        for c in edge_order:
            f.write(f"parent({c}, {parent[c]}).\nedge({c}, {parent[c]}).\n")
        f.write("head(0).\ndim(0).\n")
        f.write(f"data_value(item_count, {fmt(counts[folder_order])}).\n")
        f.write(f"arg_value(p, {fmt(q[:k][:, folder_order])}).\n")
        f.write(f"arg_value(cond, {fmt(cond[edge_order - 1])}).\n")
        f.write(f"arg_value(leak, {fmt(leak[folder_order])}).\n")
        f.write(f"arg_value(r, {r_hop!r}).\n")
    rules = ["solve_leaky_lowered(cond,leak,p)", "hop_lowered(p,r)", "rerank_default_lowered(p)",
             "hop_score_lowered(p)", "rerank_default(p)", "hop_score(p)"]
    out = subprocess.run(["swipl", "-q", "-g", "main", "-t", "halt", os.path.join(HERE, "array_eval.pl"), "--",
                          os.path.join(HERE, "model_spec.pl"), data_pl, json_path] + rules,
                         check=True, capture_output=True, text=True).stdout
    swi, cur = {}, None
    for line in out.splitlines():
        if line.startswith("## "):
            cur = line[3:]
            swi[cur] = []
        else:
            swi[cur].append([float(x) for x in line.split()])
    swi = {kk: np.array(v) for kk, v in swi.items()}

    # NumPy/SciPy reference, in ID order
    import scipy.sparse as sp
    import scipy.sparse.linalg as spla
    child = np.arange(1, n)
    lap = sp.coo_matrix((np.concatenate([-cond, -cond, cond, cond]),
                         (np.concatenate([child, parent[1:], child, parent[1:]]),
                          np.concatenate([parent[1:], child, child, parent[1:]]))), shape=(n, n))
    v_ref = spla.splu((lap + sp.diags(leak)).tocsc()).solve(q.T).T
    R = cp.Reference(parent, counts)
    from tree_two_pass import tree_sum
    h_ref = tree_sum(q, parent, R.levels, r_hop)
    vals = dict(alpha=s["alpha"], leak_scale=s["leak_scale"], gamma=s["gamma"], prior_exponent=s["prior_exponent"])
    rr_ref = np.log(np.maximum(R.laplace(q, "uniform", "current", True, vals), s["tiny"]))
    hs_ref = R.hop(q, s["hop_temperature"])
    ref = {"solve_leaky_lowered(cond,leak,p)": v_ref, "hop_lowered(p,r)": h_ref,
           "rerank_default_lowered(p)": rr_ref, "hop_score_lowered(p)": hs_ref}

    ids = np.arange(n)
    rows = []

    def ctx_for(backend):
        c = ar.Context(backend, json_path, module=gen, device=a.torch_device if backend == "torch" else None)
        c.d["item_count"] = c.array(c.reorder("folder", counts, ids))
        return c

    def tensors(c, qq=q):
        """Inputs in the declared order: edges follow edge_order, folders follow folder_order."""
        edge_pos = np.asarray(c._meta["index"]["child"]["positions"])       # child folder position per edge
        child_id = np.asarray(c.members["folder"])[edge_pos]               # its ID
        return (c.array(cond[child_id - 1]), c.array(c.reorder("folder", leak, ids)),
                c.array(c.reorder("folder", qq, ids)))

    num = lambda x: np.asarray(x.detach().cpu().numpy() if hasattr(x, "detach") else x, float)
    for rule, want in ref.items():
        row = dict(case=rule, swi=float(np.abs(swi[rule] - want[:k][:, folder_order]).max()))
        for backend in ("jax", "torch"):
            c = ctx_for(backend)
            tc, tl, tq = tensors(c)
            got = {"solve_leaky_lowered(cond,leak,p)": lambda: gen.solve_leaky_lowered(c, tc, tl, tq),
                   "hop_lowered(p,r)": lambda: gen.hop_lowered(c, tq, r_hop),
                   "rerank_default_lowered(p)": lambda: gen.rerank_default_lowered(c, tq),
                   "hop_score_lowered(p)": lambda: gen.hop_score_lowered(c, tq)}[rule]()
            hand = {"solve_leaky_lowered(cond,leak,p)": lambda: c.solve_leaky(tc, tl, tq),
                    "hop_lowered(p,r)": lambda: c.hop(tq, r_hop),
                    "rerank_default_lowered(p)": lambda: gen.rerank_default(c, tq),
                    "hop_score_lowered(p)": lambda: gen.hop_score(c, tq)}[rule]()
            row[backend] = float(np.abs(num(got) - want[:, folder_order]).max())
            row[backend + "_vs_hand_kernel"] = float(np.abs(num(got) - num(hand)).max())
        row["passed"] = all(v <= TOL for kk, v in row.items() if kk not in ("case", "passed"))
        rows.append(row)
    swi_same = {r: float(np.abs(swi[r + "_lowered(p)"] - swi[r + "(p)"]).max())
                for r in ("rerank_default", "hop_score")}

    # gradients of sum(V * W) with respect to the conductances, the leaks and the input
    w = rng.standard_normal((a.items, n))
    grads = {}
    cj = ctx_for("jax")
    tc, tl, tq = tensors(cj)
    wj = cj.array(cj.reorder("folder", w, ids))
    fl = lambda c_, l_, q_: (gen.solve_leaky_lowered(cj, c_, l_, q_) * wj).sum()
    fk = lambda c_, l_, q_: (cj.solve_leaky(c_, l_, q_) * wj).sum()
    gl, gk = jax.grad(fl, (0, 1, 2))(tc, tl, tq), jax.grad(fk, (0, 1, 2))(tc, tl, tq)
    hl = jax.grad(lambda q_: (gen.hop_lowered(cj, q_, r_hop) * wj).sum())(tq)
    hk = jax.grad(lambda q_: (cj.hop(q_, r_hop) * wj).sum())(tq)
    rel = lambda x, y: float(np.abs(num(x) - num(y)).max() / max(1e-30, np.abs(num(y)).max()))
    grads["jax"] = dict(conductance=rel(gl[0], gk[0]), leak=rel(gl[1], gk[1]), input=rel(gl[2], gk[2]),
                        hop_input=rel(hl, hk))
    ct = ctx_for("torch")
    tc, tl, tq = (x.clone().requires_grad_(True) for x in tensors(ct))
    wt = ct.array(ct.reorder("folder", w, ids))
    g_low = torch.autograd.grad((gen.solve_leaky_lowered(ct, tc, tl, tq) * wt).sum(), (tc, tl, tq))
    g_ker = torch.autograd.grad((ct.solve_leaky(tc, tl, tq) * wt).sum(), (tc, tl, tq))
    h_low = torch.autograd.grad((gen.hop_lowered(ct, tq, r_hop) * wt).sum(), tq)[0]
    h_ker = torch.autograd.grad((ct.hop(tq, r_hop) * wt).sum(), tq)[0]
    grads["torch"] = dict(conductance=rel(g_low[0], g_ker[0]), leak=rel(g_low[1], g_ker[1]),
                          input=rel(g_low[2], g_ker[2]), hop_input=rel(h_low, h_ker))
    grads["jax_vs_torch"] = dict(conductance=rel(gl[0], g_low[0]), leak=rel(gl[1], g_low[1]),
                                 input=rel(gl[2], g_low[2]))
    grad_ok = all(v <= TOL for g_ in grads.values() for v in g_.values())

    # time per call, lowered against hand-written
    qb = rng.random((a.time_batch, n)) ** 12
    qb = qb / qb.sum(1, keepdims=True)
    timing = {}
    cj = ctx_for("jax")
    tc, tl, tq = tensors(cj, qb)
    for name, fn in (("solve, hand-written", jax.jit(lambda q_: cj.solve_leaky(tc, tl, q_))),
                     ("solve, lowered", jax.jit(lambda q_: gen.solve_leaky_lowered(cj, tc, tl, q_))),
                     ("hop, hand-written", jax.jit(lambda q_: cj.hop(q_, r_hop))),
                     ("hop, lowered", jax.jit(lambda q_: gen.hop_lowered(cj, q_, r_hop)))):
        fn(tq).block_until_ready()
        t = time.perf_counter()
        for _ in range(5):
            fn(tq).block_until_ready()
        timing["jax, " + name] = (time.perf_counter() - t) / 5
    ct = ctx_for("torch")
    tc, tl, tq = tensors(ct, qb)
    for name, fn in (("solve, hand-written", lambda: ct.solve_leaky(tc, tl, tq)),
                     ("solve, lowered", lambda: gen.solve_leaky_lowered(ct, tc, tl, tq)),
                     ("hop, hand-written", lambda: ct.hop(tq, r_hop)),
                     ("hop, lowered", lambda: gen.hop_lowered(ct, tq, r_hop))):
        fn()
        t = time.perf_counter()
        for _ in range(5):
            fn()
        if a.torch_device == "cuda":
            torch.cuda.synchronize()
        timing["torch, " + name] = (time.perf_counter() - t) / 5

    ok = all(r["passed"] for r in rows) and grad_ok and all(v <= TOL for v in swi_same.values())
    print(f"{n} folders, {len(json.load(open(json_path))['trees'][0]['levels'])} levels, {a.items} items "
          f"({k} in SWI)\n")
    print("| Rule | SWI | JAX | PyTorch | JAX, lowered minus hand-written kernel | PyTorch, the same |")
    print("| --- | --- | --- | --- | --- | --- |")
    for r in rows:
        print(f"| {r['case']} | {r['swi']:.1e} | {r['jax']:.1e} | {r['torch']:.1e} | "
              f"{r['jax_vs_hand_kernel']:.1e} | {r['torch_vs_hand_kernel']:.1e} |")
    print(f"\nSWI, lowered against its own kernels: {swi_same}")
    print("gradients, largest relative difference:")
    for kk, v in grads.items():
        print(f"  {kk}: " + ", ".join(f"{x} {y:.1e}" for x, y in v.items()))
    print(f"time per call, batch {a.time_batch}:")
    for kk, v in timing.items():
        print(f"  {kk}: {1000 * v:.1f} ms")
    print("PASS" if ok else "FAIL")
    if a.out:
        json.dump(dict(folders=n, real_tree=bool(a.data), passed=ok, results=rows, swi_lowered_vs_kernel=swi_same,
                       gradients=grads, seconds_per_call=timing, time_batch=a.time_batch), open(a.out, "w"),
                  indent=1)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
