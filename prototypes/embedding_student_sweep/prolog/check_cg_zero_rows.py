#!/usr/bin/env python3
"""Conjugate gradients on a batch that mixes zero and nonzero right-hand sides.

A row whose right-hand side is all zeros has nothing to solve. A loop that
divides by that row's p.Ap = 0 turns it into NaN, and the NaN then breaks the
stopping test for the whole batch. Every route to the graph solve is run on
such a batch, on both backends and in the SWI reference, against a dense
solve; then the gradients, including one whose adjoint right-hand side has
zero rows.

    python check_cg_zero_rows.py [--torch-device cuda] [--out results.json]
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
ROUTES = ["solve_leaky_iterated", "solve_leaky_declared", "solve_leaky_cg", "kernel"]
TOL = 1e-8          # agreement with the dense solve; the loops stop at a relative residual of 1e-12


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folders", type=int, default=300)
    ap.add_argument("--torch-device", default="cpu")
    ap.add_argument("--out")
    a = ap.parse_args()
    import jax
    jax.config.update("jax_enable_x64", True)
    import torch
    torch.set_default_dtype(torch.float64)
    import array_runtime as ar

    rng = np.random.default_rng(0)
    n = a.folders
    parent = np.array([-1] + [rng.integers(0, i) for i in range(1, n)])
    extra = {tuple(sorted(rng.choice(n, 2, replace=False))) for _ in range(n // 20)}
    extra = [(x, y) for x, y in extra if parent[x] != y and parent[y] != x]

    # The batch: an ordinary row, a zero row, a one-hot row, a zero row, a tiny row.
    q = np.zeros((5, n))
    q[0] = rng.random(n) ** 12
    q[2, 7] = 1.0
    q[4] = 1e-30 * rng.random(n)
    zero_rows, live_rows = [1, 3], [0, 2, 4]

    tmp = tempfile.mkdtemp()
    data_pl, js, gen_py = (os.path.join(tmp, x) for x in ("data.pl", "indices.json", "model_gen.py"))
    n_edges = n - 1 + len(extra)
    cond = 0.5 + rng.random(n_edges)
    leak = 0.05 + 0.1 * rng.random(n)
    lst = lambda v: "[" + ",".join(repr(float(x)) for x in v) + "]"
    with open(data_pl, "w") as f:
        f.write("".join(f"folder({i}).\n" for i in range(n)))
        f.write("".join(f"parent({c}, {parent[c]}).\nedge({c}, {parent[c]}).\n" for c in range(1, n)))
        f.write("".join(f"edge({x}, {y}).\n" for x, y in extra))
        f.write("head(0).\ndim(0).\n")
        f.write(f"arg_value(cond, {lst(cond)}).\narg_value(leak, {lst(leak)}).\n")
        f.write("arg_value(q, [" + ",".join(lst(r) for r in q) + "]).\n")
    swipl = lambda *args: subprocess.run(["swipl", "-q", "-g", "main", "-t", "halt", *args],
                                         capture_output=True, text=True)
    spec = os.path.join(HERE, "model_spec.pl")
    ref_run = swipl(os.path.join(HERE, "array_eval.pl"), "--", spec, data_pl, js, "solve_leaky_iterated(cond,leak,q)")
    gen_run = swipl(os.path.join(HERE, "array_gen.pl"), "--", spec)
    assert gen_run.returncode == 0, gen_run.stderr
    open(gen_py, "w").write(gen_run.stdout)
    s = importlib.util.spec_from_file_location("model_gen", gen_py)
    gen = importlib.util.module_from_spec(s)
    s.loader.exec_module(gen)
    meta = json.load(open(js))
    eu, ev = (np.array(meta["index"][k]["positions"]) for k in ("edge_u", "edge_v"))

    def dense(c, g):
        A = np.diag(g + np.bincount(eu, c, n) + np.bincount(ev, c, n))
        np.add.at(A, (eu, ev), -c)
        np.add.at(A, (ev, eu), -c)
        return A
    exact = np.linalg.solve(dense(cond, leak), q.T).T
    scale = np.abs(exact).max(1)

    rows, ok = [], True

    def report(case, value, steps=None, note=""):
        nonlocal ok
        value = np.asarray(value, dtype=float)
        finite = bool(np.isfinite(value).all())
        zero_exact = finite and bool((value[zero_rows] == 0).all())
        err = float(np.nanmax(np.abs(value[live_rows] - exact[live_rows]).max(1) / scale[live_rows])) if finite or \
            np.isfinite(value[live_rows]).all() else float("nan")
        passed = finite and zero_exact and err < TOL
        ok &= passed
        rows.append(dict(case=case, finite=finite, zero_rows_stay_zero=zero_exact, worst_relative_error=err,
                         steps=steps, passed=passed, note=note))
        print(f"{'PASS' if passed else 'FAIL'}  {case:48s} finite={finite!s:5s} zero rows exact={zero_exact!s:5s} "
              f"worst error on the other rows={err:.1e}" + (f"  steps={steps}" if steps is not None else "")
              + (f"  {note}" if note else ""))

    # ---- the SWI reference ----
    if ref_run.returncode == 0 and "##" in ref_run.stdout:
        vals = [[float(x) for x in line.split()] for line in ref_run.stdout.splitlines() if not line.startswith("#")]
        report("SWI reference, loop written in the spec", vals)
    else:
        msg = (ref_run.stderr.strip().splitlines() or ["no output"])[0][:110]
        report("SWI reference, loop written in the spec", np.full_like(q, np.nan), note=msg)

    # ---- forward, both backends, every route ----
    ctxs = {}
    for backend in ("jax", "torch"):
        K = ar.Context(backend, js, module=gen, device=a.torch_device if backend == "torch" else None)
        ctxs[backend] = K
        c_, g_, q_ = K.array(cond), K.array(leak), K.array(q)
        for route in ROUTES:
            steps = [0]
            real_step = gen.cg_step

            def counted(*args, _f=real_step):
                steps[0] += 1
                return _f(*args)
            gen.cg_step = counted
            try:
                if route == "kernel":
                    v = K.solve_leaky_graph(c_, g_, q_, "edge_u", "edge_v")
                else:
                    v = getattr(gen, route)(K, c_, g_, q_)
                v = np.asarray(v.detach().cpu() if backend == "torch" else v)
                note = ""
            except Exception as e:
                v, note = np.full_like(q, np.nan), f"{type(e).__name__}: {str(e)[:80]}"
            gen.cg_step = real_step
            # JAX traces the step once, so a count means something for PyTorch only
            count = steps[0] if backend == "torch" and route.endswith(("iterated", "declared")) else None
            report(f"{backend}: {route}", v, count, note)

    # ---- gradients: d/d(cond), d/d(leak) of sum(W * V), against a dense solve ----
    # W has a zero row on a nonzero right-hand side, so the adjoint solve gets a zero row too.
    W = rng.standard_normal(q.shape)
    W[2] = 0.0
    tc, tg = torch.tensor(cond, requires_grad=True), torch.tensor(leak, requires_grad=True)
    A = torch.diag(tg + torch.zeros(n).index_add(0, torch.tensor(eu), tc).index_add(0, torch.tensor(ev), tc))
    A = A.index_put((torch.tensor(eu), torch.tensor(ev)), -tc, accumulate=True)
    A = A.index_put((torch.tensor(ev), torch.tensor(eu)), -tc, accumulate=True)
    (torch.linalg.solve(A, torch.tensor(q).T).T * torch.tensor(W)).sum().backward()
    want = np.concatenate([tc.grad.numpy(), tg.grad.numpy()])

    def grad_report(case, got, note=""):
        nonlocal ok
        got = np.asarray(got, dtype=float)
        finite = bool(np.isfinite(got).all())
        err = float(np.abs(got - want).max() / np.abs(want).max()) if finite else float("nan")
        passed = finite and err < TOL
        ok &= passed
        rows.append(dict(case=case, finite=finite, worst_relative_error=err, passed=passed, note=note))
        print(f"{'PASS' if passed else 'FAIL'}  {case:48s} finite={finite!s:5s} "
              f"worst error against the dense gradient={err:.1e}" + (f"  {note}" if note else ""))

    for route in ROUTES:
        fn = (lambda K, c, g, x: K.solve_leaky_graph(c, g, x, "edge_u", "edge_v")) if route == "kernel" \
            else getattr(gen, route)
        how = "through the loop" if route in ("solve_leaky_iterated", "kernel") else "implicit"
        try:
            K = ctxs["jax"]
            f = lambda c, g: (fn(K, c, g, K.array(q)) * K.array(W)).sum()
            gc, gg = jax.grad(f, argnums=(0, 1))(K.array(cond), K.array(leak))
            grad_report(f"gradient, jax: {route}", np.concatenate([np.asarray(gc), np.asarray(gg)]),
                        "")
        except Exception as e:
            # reverse mode cannot go through a JAX while_loop; that is why the solve is declared
            expected = route == "solve_leaky_iterated"
            if expected:
                rows.append(dict(case=f"gradient, jax: {route}", passed=None, note="not differentiable by design"))
                print(f"n/a   gradient, jax: {route:33s} reverse mode cannot go through a while_loop "
                      f"({type(e).__name__}); use solve_leaky_declared")
            else:
                grad_report(f"gradient, jax: {route}", np.full_like(want, np.nan), f"{type(e).__name__}")
        try:
            K = ctxs["torch"]
            c_ = K.array(cond).clone().requires_grad_(True)
            g_ = K.array(leak).clone().requires_grad_(True)
            (fn(K, c_, g_, K.array(q)) * K.array(W)).sum().backward()
            grad_report(f"gradient, torch: {route} ({how})",
                        np.concatenate([c_.grad.cpu().numpy(), g_.grad.cpu().numpy()]))
        except Exception as e:
            grad_report(f"gradient, torch: {route}", np.full_like(want, np.nan), f"{type(e).__name__}: {str(e)[:60]}")

    print("\nPASS" if ok else "\nFAIL")
    if a.out:
        json.dump(dict(folders=n, edges=int(n_edges), batch=len(q), zero_rows=zero_rows, tolerance=TOL,
                       torch_device=a.torch_device, passed=bool(ok), results=rows), open(a.out, "w"), indent=1)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
