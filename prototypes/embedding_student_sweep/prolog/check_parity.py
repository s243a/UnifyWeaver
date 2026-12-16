#!/usr/bin/env python3
"""The Prolog re-ranker checked against the Python the tests used.

For each case, up to four answers are compared with a NumPy/SciPy
reference written the way the test scripts compute it: the SWI-Prolog
reference, the generated JAX module, the generated PyTorch module.

No data files are needed: a random tree and random score vectors come
from a fixed seed. With --data fixture.npz the real folder tree and its
item counts are used (score vectors stay random), and the gradient is
also compared with learn_edges.py's hand-written adjoint.

    python check_parity.py [--data fixture.npz] [--out results.json]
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
sys.path.insert(0, os.path.dirname(HERE))
TOL, TOL_CG = 1e-9, 1e-8
EPS = 1e-30


class Reference:
    """The computations of the test scripts, in NumPy/SciPy."""

    def __init__(self, parent, counts, extra=None):
        self.parent, self.counts, self.n = parent, counts, len(parent)
        child = np.arange(1, self.n)
        extra = np.zeros((0, 2), int) if extra is None else extra
        self.u = np.concatenate([child, extra[:, 0]])
        self.v = np.concatenate([parent[1:], extra[:, 1]])
        self.degree = (np.bincount(self.u, minlength=self.n)
                       + np.bincount(self.v, minlength=self.n)).astype(float)
        depth = np.zeros(self.n, int)
        for i in range(1, self.n):
            depth[i] = depth[parent[i]] + 1
        self.levels = [np.flatnonzero(depth == d) for d in range(depth.max() + 1)]

    def laplace(self, q, leak_kind, readout, prior, s):
        d, u, v, n = self.degree, self.u, self.v, self.n
        c = ((d[u] ** 2 + d[v] ** 2) / np.mean(d ** 2)) ** (-s["alpha"] / 2)
        c = c / c.mean()
        lap = sp.coo_matrix((np.concatenate([-c, -c, c, c]),
                             (np.concatenate([u, v, u, v]), np.concatenate([v, u, u, v]))), shape=(n, n))
        g = {"uniform": np.ones(n), "degree": d ** s["gamma"], "item_count": 1.0 + self.counts}[leak_kind]
        g = s["leak_scale"] * g / g.mean()
        volt = spla.splu((lap + sp.diags(g)).tocsc()).solve(q.T).T
        score = volt if readout == "voltage" else g * volt
        return score * d ** s["prior_exponent"] if prior else score

    def hop(self, q, temperature):
        from tree_two_pass import tree_sum                    # the test scripts' kernel
        r = float(np.exp(-1.0 / temperature))
        z = tree_sum(np.ones((1, self.n)), self.parent, self.levels, r)[0]
        return tree_sum(q / z, self.parent, self.levels, r)

    @staticmethod
    def margin(z, target, top=10, margin=1.0):
        own = z[np.arange(len(target)), target]
        others = z.copy()
        others[np.arange(len(target)), target] = -np.inf
        nth = -np.sort(-others, 1)[:, top - 1]
        return float(np.maximum(0.0, margin + nth - own).mean())

    @staticmethod
    def cross_entropy(z, target):
        m = z.max(1, keepdims=True)
        lse = m[:, 0] + np.log(np.exp(z - m).sum(1))
        return float((lse - z[np.arange(len(target)), target]).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", help="fixture.npz: use the real folder tree")
    ap.add_argument("--split-seed", type=int, default=1)
    ap.add_argument("--nodes", type=int, default=300)
    ap.add_argument("--items", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-torch", action="store_true")
    ap.add_argument("--out")
    a = ap.parse_args()

    rng = np.random.default_rng(a.seed)
    if a.data:
        z = np.load(a.data)
        parent = z["parent"].astype(int)
        from sweep import split_indices
        tr = split_indices(len(z["q_vec"]), a.split_seed)[0]
        counts = np.bincount(z["true_folder"][tr], minlength=len(parent)).astype(float)
    else:
        parent = np.full(a.nodes, -1)
        for i in range(1, a.nodes):                 # a random tree with a few busy folders
            parent[i] = rng.integers(0, i) if rng.random() < 0.6 else rng.integers(0, min(i, 8))
        counts = rng.poisson(2.0, a.nodes).astype(float)
    n = len(parent)
    q = rng.random((a.items, n)) ** 12              # peaked, like a student's scores
    q = q / q.sum(1, keepdims=True)
    target = rng.integers(0, n, a.items)
    n_extra = max(4, n // 40)
    extra = np.array([sorted(rng.choice(n, 2, replace=False)) for _ in range(n_extra)])
    extra = np.array([e for e in extra if parent[e[1]] != e[0] and parent[e[0]] != e[1]])

    import jax
    jax.config.update("jax_enable_x64", True)
    import reranker_runtime as rt
    torch = None
    if not a.no_torch:
        try:
            import torch
            torch.set_default_dtype(torch.float64)
        except ImportError:
            torch = None

    spec = os.path.join(HERE, "reranker_spec.pl")
    tmp_dir = tempfile.TemporaryDirectory()
    tmp = tmp_dir.name
    counter = itertools.count()

    def swipl(goal, script, args):
        return subprocess.run(["swipl", "-q", "-g", goal, "-t", "halt", os.path.join(HERE, script), "--",
                               spec] + args, check=True, capture_output=True, text=True).stdout

    def write_data(with_extra, with_target):
        path = os.path.join(tmp, f"data_{next(counter)}.pl")
        with open(path, "w") as f:
            for c in range(1, n):
                f.write(f"parent({c}, {parent[c]}).\n")
            for i in range(n):
                f.write(f"item_count({i}, {float(counts[i])!r}).\n")
            if with_extra:
                for x, y in extra:
                    f.write(f"extra_edge({x}, {y}).\n")
            for i, row in enumerate(q):
                f.write(f"q({i}, [{', '.join(repr(float(x)) for x in row)}]).\n")
            if with_target:
                for i, t in enumerate(target):
                    f.write(f"target({i}, {t}).\n")
        return path

    def generated(backend, changes):
        path = os.path.join(tmp, f"gen_{next(counter)}.py")
        open(path, "w").write(swipl(f"main({backend})", "reranker_gen.pl", changes))
        s = importlib.util.spec_from_file_location(os.path.basename(path)[:-3], path)
        m = importlib.util.module_from_spec(s)
        s.loader.exec_module(m)
        return m

    def swi_run(data, changes):
        lines = swipl("main", "reranker_eval.pl", [data] + changes).splitlines()
        loss = float(lines[-1].split()[1]) if lines[-1].startswith("loss") else None
        rows = [l for l in lines if not l.startswith("loss")]
        return np.array([[float(x) for x in l.split()] for l in rows]), loss

    tree_data = write_data(False, True)
    graphs = {False: rt.Graph(parent), True: rt.Graph(parent, extra)}
    refs = {False: Reference(parent, counts), True: Reference(parent, counts, extra)}
    values = lambda m: dict(m.SETTINGS, **{k: v for k, v, _ in m.PARAMS})
    log = lambda x: np.log(np.maximum(x, EPS))
    results, worst = [], {}

    def record(group, name, ref, answers, tol):
        row = dict(group=group, case=name, tolerance=tol)
        for who, got in answers.items():
            if got is None:
                continue
            d = float(np.abs(np.asarray(got, float) - ref).max())
            row[who] = d
            worst[(group, who)] = max(worst.get((group, who), 0.0), d)
        row["passed"] = all(v <= tol for k, v in row.items() if k in answers)
        results.append(row)
        return row

    def answers(changes, extra_graph=False, swi=True, data=None):
        g = graphs[extra_graph]
        out = {}
        if swi:
            out["swi"], out["swi_loss"] = swi_run(data or tree_data, changes)
        mj = generated("jax", changes)
        out["jax"] = np.asarray(rt.logits(mj, g, counts, q))
        out["jax_loss"] = float(rt.loss(mj, g, counts, q, target))
        if torch is not None and not extra_graph:
            mt = generated("torch", changes)
            tq = torch.as_tensor(q)
            out["torch"] = rt.logits(mt, g, counts, tq).numpy()
            out["torch_loss"] = float(rt.loss(mt, g, counts, tq, target))
        return mj, out

    # ---- A. the leaky re-ranker on a tree: every leak, readout, prior ----
    alt = ["setting(alpha,0.6)", "setting(leak_scale,10.0)", "setting(gamma,-1.0)",
           "setting(prior_exponent,0.5)"]
    for leak, readout, prior, other in itertools.product(
            ("uniform", "degree", "item_count"), ("current", "voltage"), (True, False), (False, True)):
        changes = [f"leak({leak})", f"readout({readout},{'with_prior' if prior else 'no_prior'})"]
        changes += alt if other else []
        mj, out = answers(changes)
        ref = log(refs[False].laplace(q, leak, readout, prior, values(mj)))
        record("leaky solve, tree", " ".join(changes[:2]) + (" alt" if other else ""), ref,
               {k: out.get(k) for k in ("swi", "jax", "torch")}, TOL)
    print("A done", flush=True)

    # ---- B. the hop kernel ----
    for temp in (0.5, 1.0):
        changes = ["combine(hop)", f"hop(temperature({temp}))"]
        mj, out = answers(changes)
        record("hop kernel", f"T = {temp}", log(refs[False].hop(q, temp)),
               {k: out.get(k) for k in ("swi", "jax", "torch")}, TOL)

    # ---- C. the combined softmax, and both objectives ----
    std = dict(student=(-9.1, 2.3), hop=(-8.0, 1.7), laplace=(-8.6, 1.9), prior=(0.2, 0.25))
    w = dict(w_student=0.9, w_hop=1.05, w_laplace=0.7)
    for pairs, objective in ((["student", "hop", "laplace"], "margin(top(10),margin(1.0))"),
                             (["student", "laplace", "prior"], "cross_entropy"),
                             (["student", "hop"], "cross_entropy")):
        wname = dict(student="w_student", hop="w_hop", laplace="w_laplace", prior="w_hop")
        changes = ["readout(current,no_prior)", "setting(leak_scale,0.3)",
                   "combine(softmax,[" + ",".join(f"{p}-{wname[p]}" for p in pairs) + "])",
                   f"objective({objective})"]
        changes += [f"standardize({k},{m},{s})" for k, (m, s) in std.items()]
        changes += [f"setting({k},{v})" for k, v in w.items()]
        mj, out = answers(changes)
        s = values(mj)
        feats = dict(student=q, hop=refs[False].hop(q, 0.5),
                     laplace=refs[False].laplace(q, "uniform", "current", False, s),
                     prior=np.broadcast_to(refs[False].degree ** s["prior_exponent"], q.shape))
        ref = sum(w[wname[p]] * (log(feats[p]) - std[p][0]) / std[p][1] for p in pairs)
        record("combined softmax", "+".join(pairs), ref,
               {k: out.get(k) for k in ("swi", "jax", "torch")}, TOL)
        ref_loss = (Reference.margin(ref, target) if objective.startswith("margin")
                    else Reference.cross_entropy(ref, target))
        record("objective", objective.split("(")[0] + " on " + "+".join(pairs), ref_loss,
               {k[:-5]: out.get(k) for k in ("swi_loss", "jax_loss", "torch_loss")}, TOL)
    mj, out = answers([])
    ref = log(refs[False].laplace(q, "uniform", "current", True, values(mj)))
    record("objective", "margin on the default re-ranker", Reference.margin(ref, target),
           {k[:-5]: out.get(k) for k in ("swi_loss", "jax_loss", "torch_loss")}, TOL)
    print("B, C done", flush=True)

    # ---- D. a graph that is not a tree: conjugate gradients ----
    small = n <= 600                                   # the SWI dense solve is cubic
    extra_data = write_data(True, True) if small else None
    for leak, readout in (("uniform", "current"), ("degree", "current"), ("item_count", "voltage")):
        changes = [f"leak({leak})", f"readout({readout},with_prior)"]
        mj, out = answers(changes, extra_graph=True, swi=small, data=extra_data)
        ref = log(refs[True].laplace(q, leak, readout, True, values(mj)))
        record(f"leaky solve, {len(extra)} extra edges", " ".join(changes), ref,
               {k: out.get(k) for k in ("swi", "jax")}, TOL_CG)
    print("D done", flush=True)

    # ---- E. gradients of the margin loss, and a short fit ----
    changes = ["readout(current,no_prior)"]
    mj = generated("jax", changes)
    g = graphs[False]
    p0 = {k: v.astype(np.float64) if hasattr(v, "astype") else v for k, v in rt.init_params(mj).items()}
    grads = jax.grad(lambda p: rt.loss(mj, g, counts, q, target, p))(p0)
    gradient = {}
    for name in ("alpha", "leak_scale"):
        h = 1e-6
        f = lambda x: float(rt.loss(mj, g, counts, q, target, dict(p0, **{name: x})))
        gradient[name] = dict(jax=float(grads[name]),
                              finite_difference=(f(float(p0[name]) + h) - f(float(p0[name]) - h)) / (2 * h))
    if torch is not None:
        mt = generated("torch", changes)
        tp = {k: torch.tensor(float(v), requires_grad=True) for k, v, _ in mt.PARAMS}
        rt.loss(mt, g, counts, torch.as_tensor(q), target, tp).backward()
        for name in gradient:
            gradient[name]["torch"] = float(tp[name].grad)
    if a.data:                                         # the hand-written adjoint of the tests
        import learn_edges as le
        child = np.arange(1, n)
        gr = le.Graph(n, child, parent[1:], np.zeros(n - 1), 0.1)
        theta = np.array([float(p0["alpha"]), 0.0, np.log(float(p0["leak_scale"]))])
        value, dth, _ = le.loss_grad(gr, theta, np.zeros(n - 1), 0.0, q, target)
        gradient["alpha"]["learn_edges_adjoint"] = float(dth[0])
        gradient["leak_scale"]["learn_edges_adjoint"] = float(dth[2] / float(p0["leak_scale"]))
        gradient["loss_learn_edges"] = float(value)
        gradient["loss_generated"] = float(rt.loss(mj, g, counts, q, target, p0))
    grad_ok = all(abs(v[k] - v["jax"]) <= 1e-6 * max(1e-3, abs(v["jax"]))
                  for v in gradient.values() if isinstance(v, dict) for k in v)
    _, trace = rt.fit(mj, g, counts, q, target, steps=30)
    fit_ok = trace[-1] < trace[0]

    ok = all(r["passed"] for r in results) and grad_ok and fit_ok
    print(f"\n{n} folders, {a.items} score vectors, {len(results)} cases; "
          f"PyTorch {'checked' if torch is not None else 'NOT checked (not installed)'}\n")
    print("| Group | Cases | Worst SWI | Worst JAX | Worst PyTorch | Tolerance |")
    print("| --- | --- | --- | --- | --- | --- |")
    for group in dict.fromkeys(r["group"] for r in results):
        rows = [r for r in results if r["group"] == group]
        cell = lambda who: (f"{worst[(group, who)]:.1e}" if (group, who) in worst else "not run")
        print(f"| {group} | {len(rows)} | {cell('swi')} | {cell('jax')} | {cell('torch')} | "
              f"{rows[0]['tolerance']:.0e} |")
    print("\ngradients of the margin loss:")
    for name, v in gradient.items():
        print(f"  {name}: " + (", ".join(f"{k} {x:+.9e}" for k, x in v.items()) if isinstance(v, dict)
                                else f"{v:.12f}"))
    print(f"fit, 30 SGD steps: loss {trace[0]:.6f} -> {trace[-1]:.6f}")
    print("PASS" if ok else "FAIL")
    if a.out:
        json.dump(dict(folders=n, items=a.items, real_tree=bool(a.data), extra_edges=len(extra),
                       torch_checked=torch is not None, passed=ok, gradient=gradient,
                       fit_loss=[trace[0], trace[-1]],
                       worst={f"{g_}: {w_}": v for (g_, w_), v in worst.items()}, results=results),
                  open(a.out, "w"), indent=1)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
