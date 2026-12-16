#!/usr/bin/env python3
"""Three answers for the re-ranker, compared: the sparse solve the tests
used, the SWI-Prolog reference, and the generated JAX module.

No data files are needed: a random tree and random score vectors come
from a fixed seed. With --data fixture.npz the real folder tree and its
item counts are used instead (score vectors stay random).

    python check_parity.py
"""
import argparse
import importlib.util
import itertools
import json
import os
import subprocess
import sys
import tempfile

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
TOL = 1e-9


def reference(parent, counts, q, leak_kind, readout, prior, s):
    """The computation of the test scripts (degree_leak.py and friends)."""
    n = len(parent)
    child = np.arange(1, n)
    degree = (np.bincount(parent[1:], minlength=n) + (parent >= 0)).astype(float)
    c = ((degree[child] ** 2 + degree[parent[1:]] ** 2) / np.mean(degree ** 2)) ** (-s["alpha"] / 2)
    c = c / c.mean()
    lap = sp.coo_matrix((np.concatenate([-c, -c, c, c]),
                         (np.concatenate([child, parent[1:], child, parent[1:]]),
                          np.concatenate([parent[1:], child, child, parent[1:]]))), shape=(n, n))
    g = {"uniform": np.ones(n), "degree": degree ** s["gamma"], "item_count": 1.0 + counts}[leak_kind]
    g = s["leak_scale"] * g / g.mean()
    v = spla.splu((lap + sp.diags(g)).tocsc()).solve(q.T).T
    score = v if readout == "voltage" else g * v
    return score * degree ** s["prior_exponent"] if prior else score


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", help="fixture.npz: use the real folder tree")
    ap.add_argument("--split-seed", type=int, default=1)
    ap.add_argument("--nodes", type=int, default=300)
    ap.add_argument("--items", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out")
    a = ap.parse_args()

    rng = np.random.default_rng(a.seed)
    if a.data:
        z = np.load(a.data)
        parent = z["parent"].astype(int)
        sys.path.insert(0, os.path.dirname(HERE))
        from sweep import split_indices
        tr = split_indices(len(z["q_vec"]), a.split_seed)[0]
        counts = np.bincount(z["true_folder"][tr], minlength=len(parent)).astype(float)
    else:
        # a random tree with a few busy folders: parent drawn from earlier nodes, biased to hubs
        parent = np.full(a.nodes, -1)
        for i in range(1, a.nodes):
            parent[i] = rng.integers(0, i) if rng.random() < 0.6 else rng.integers(0, min(i, 8))
        counts = rng.poisson(2.0, a.nodes).astype(float)
    n = len(parent)
    q = rng.random((a.items, n)) ** 12                     # peaked, like a student's scores
    q = q / q.sum(1, keepdims=True)

    import jax
    jax.config.update("jax_enable_x64", True)
    import reranker_runtime as rt

    spec = os.path.join(HERE, "reranker_spec.pl")
    settings = [{}, {"alpha": 0.6, "leak_scale": 10.0, "gamma": -1.0, "prior_exponent": 0.5}]
    results, worst = [], dict(swi=0.0, jax=0.0)
    with tempfile.TemporaryDirectory() as tmp:
        data = os.path.join(tmp, "data.pl")
        with open(data, "w") as f:
            for c in range(1, n):
                f.write(f"parent({c}, {parent[c]}).\n")
            for i in range(n):
                f.write(f"item_count({i}, {float(counts[i])!r}).\n")
            for i, row in enumerate(q):
                f.write(f"q({i}, [{', '.join(repr(float(x)) for x in row)}]).\n")
        tree = rt.Tree(parent)
        for leak, readout, prior, si in itertools.product(
                ("uniform", "degree", "item_count"), ("current", "voltage"), (True, False),
                range(len(settings))):
            changes = [f"leak({leak})", f"readout({readout},{'with_prior' if prior else 'no_prior'})"]
            changes += [f"setting({k},{v})" for k, v in settings[si].items()]
            run = lambda goal, script: subprocess.run(
                ["swipl", "-q", "-g", goal, "-t", "halt", os.path.join(HERE, script), "--", spec]
                + ([data] if script == "reranker_eval.pl" else []) + changes,
                check=True, capture_output=True, text=True).stdout
            swi = np.array([[float(x) for x in line.split()]
                            for line in run("main", "reranker_eval.pl").splitlines()])
            path = os.path.join(tmp, f"gen_{len(results)}.py")
            open(path, "w").write(run("main(jax)", "reranker_gen.pl"))
            sp_ = importlib.util.spec_from_file_location(f"gen_{len(results)}", path)
            module = importlib.util.module_from_spec(sp_)
            sp_.loader.exec_module(module)
            got = np.asarray(rt.rerank(module, tree, counts, q))
            ref = reference(parent, counts, q, leak, readout, prior, dict(module.SETTINGS))
            unit = lambda x: x / x.sum(1, keepdims=True)
            d_swi = float(np.abs(unit(swi) - unit(ref)).max())
            d_jax = float(np.abs(unit(got) - unit(ref)).max())
            same = lambda x: bool((np.argsort(-x, 1, kind="stable")[:, :50]
                                   == np.argsort(-ref, 1, kind="stable")[:, :50]).all())
            results.append(dict(leak=leak, readout=readout, prior=prior, settings=si,
                                swi_max_abs=d_swi, jax_max_abs=d_jax,
                                swi_top50_same=same(swi), jax_top50_same=same(got),
                                spec_hash=module.SPEC_HASH))
            worst["swi"], worst["jax"] = max(worst["swi"], d_swi), max(worst["jax"], d_jax)
            print(f"{leak:10s} {readout:7s} prior={prior!s:5s} settings {si}: "
                  f"SWI {d_swi:.1e} JAX {d_jax:.1e} "
                  f"top-50 order same: SWI {results[-1]['swi_top50_same']}, "
                  f"JAX {results[-1]['jax_top50_same']}", flush=True)

        # the generated module differentiates: d(sum of the top score)/d(alpha) against a finite difference
        open(path, "w").write(subprocess.run(
            ["swipl", "-q", "-g", "main(jax)", "-t", "halt", os.path.join(HERE, "reranker_gen.pl"),
             "--", spec], check=True, capture_output=True, text=True).stdout)
        sp_ = importlib.util.spec_from_file_location("gen_grad", path)
        module = importlib.util.module_from_spec(sp_)
        sp_.loader.exec_module(module)
        f = lambda alpha: rt.rerank(module, tree, counts, q, {"alpha": alpha}).max(1).sum()
        grad = float(jax.grad(f)(2.0))
        fd = float((f(2.0 + 1e-5) - f(2.0 - 1e-5)) / 2e-5)
    ok = (worst["swi"] <= TOL and worst["jax"] <= TOL
          and all(r["swi_top50_same"] and r["jax_top50_same"] for r in results))
    summary = dict(folders=n, items=a.items, real_tree=bool(a.data), tolerance=TOL, cases=len(results),
                   worst_swi=worst["swi"], worst_jax=worst["jax"], passed=ok,
                   gradient_wrt_alpha=dict(autodiff=grad, finite_difference=fd), results=results)
    print(f"\n{n} folders, {a.items} score vectors, {len(results)} cases: worst SWI {worst['swi']:.1e}, "
          f"worst JAX {worst['jax']:.1e}, tolerance {TOL:.0e}: {'PASS' if ok else 'FAIL'}")
    print(f"d/d(alpha): autodiff {grad:+.8e}, finite difference {fd:+.8e}")
    if a.out:
        json.dump(summary, open(a.out, "w"), indent=1)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
