#!/usr/bin/env python3
"""A flattened input, and a leak that grows faster than voltage.

See the README's "Flattened input and a nonlinear leak" plan.

Nonlinear leak: L V + lam V (V / V0)^(p-1) = q, V0 = c / lam, solved by
Newton's method. Every Newton step is a tree system with a per-item
diagonal, solved exactly for all items at once by one pass up the tree
and one pass down.
"""
import argparse
import glob
import json
import os

import jax.numpy as jnp
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

import model
from fresh_split_eval import NAMES, paired, rank_of
from sweep import split_indices
from teacher_spread import laplacian

HITS = (10, 50, 120)
P_IN = (1.0, 0.75, 0.5, 0.35, 0.25)
LEAKS_IN = (30.0, 10.0, 3.0, 1.0, 0.3)
POWERS = (1.25, 1.5, 2.0)
LEVELS = (0.01, 0.1, 1.0)
LEAKS_NL = (1.0, 3.0, 10.0)
N_MAX = 512
TOL = 1e-9
MAX_STEPS = 40


class Tree:
    """Solves (L(c) + diag(d)) x = r on the tree, d and r given per item."""

    def __init__(self, parent, depth, cond):
        self.parent, self.n = parent, len(parent)
        self.cond = np.concatenate([[0.0], cond])                 # edge to the parent, per node
        self.incident = np.bincount(parent[1:], cond, self.n) + self.cond
        self.levels = [np.flatnonzero(depth == d) for d in range(depth.max(), 0, -1)]

    def solve(self, d, r):
        a = d + self.incident                                     # [B, F]
        b = r.copy()
        for lv in self.levels:                                    # deepest first
            c, par = self.cond[lv], self.parent[lv]
            np.subtract.at(a, (slice(None), par), c * c / a[:, lv])
            np.add.at(b, (slice(None), par), c * b[:, lv] / a[:, lv])
        x = np.empty_like(b)
        x[:, 0] = b[:, 0] / a[:, 0]
        for lv in self.levels[::-1]:                              # shallowest first
            x[:, lv] = (b[:, lv] + self.cond[lv] * x[:, self.parent[lv]]) / a[:, lv]
        return x

    def apply(self, x):
        """L x."""
        out = self.incident * x
        ch = np.arange(1, self.n)
        out[:, ch] -= self.cond[ch] * x[:, self.parent[ch]]
        np.subtract.at(out, (slice(None), self.parent[ch]), self.cond[ch] * x[:, ch])
        return out


def nonlinear_solve(tree, q, lam, power, v0):
    """Returns V, steps taken, largest residual."""
    v = tree.solve(np.full_like(q, lam), q)                       # linear start
    res = np.inf
    for step in range(1, MAX_STEPS + 1):
        v = np.maximum(v, 0.0)
        ratio = (v / v0) ** (power - 1.0)
        f = tree.apply(v) + lam * v * ratio - q
        res = float(np.abs(f).max())
        if res < TOL:
            return v, step - 1, res
        v = v - tree.solve(lam * power * ratio, f)
    v = np.maximum(v, 0.0)
    res = float(np.abs(tree.apply(v) + lam * v * (v / v0) ** (power - 1.0) - q).max())
    return v, MAX_STEPS, res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--ckpt-dir", required=True)
    ap.add_argument("--split-seed", type=int, required=True)
    ap.add_argument("--degree-leak", required=True, help="results_degree_leak.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--only-label")
    ap.add_argument("--resamples", type=int, default=1000)
    a = ap.parse_args()

    z = np.load(a.data)
    parent, depth = z["parent"], z["depth"]
    n_f = len(parent)
    tr, ho, te = split_indices(len(z["q_vec"]), a.split_seed)
    g_ho, g_te = z["true_folder"][ho], z["true_folder"][te]
    title = jnp.asarray(z["title_vec"])
    idx = np.random.default_rng(0).integers(0, len(te), (a.resamples, len(te)))
    child = np.arange(1, n_f)
    degree = (np.bincount(parent[1:], minlength=n_f) + (parent >= 0)).astype(float)
    form = (degree[child] ** 2 + degree[parent[1:]] ** 2) / np.mean(degree ** 2)
    prior = degree ** 0.25

    def probs(params, k, items):
        s = np.concatenate([np.asarray(model.logits(params, z["q_vec"][items][i:i + 512], title, k))
                            for i in range(0, len(items), 512)]).astype(np.float64)
        p = np.exp(s - s.max(1, keepdims=True))
        return p / p.sum(1, keepdims=True)

    def reliable(ranks):
        clipped = np.minimum(np.stack(ranks), N_MAX + 1)
        hit = (clipped[:, :, None] <= np.arange(1, N_MAX + 1)).mean(0)
        low = np.percentile(np.stack([hit[ix].mean(0) for ix in idx]), 2.5, axis=0)
        ok = np.flatnonzero(low >= 0.9)
        return int(ok[0] + 1) if len(ok) else None

    prev = {m["label"]: m for m in json.load(open(a.degree_leak))["models"]}
    out = dict(split_seed=a.split_seed, tolerance=TOL, max_steps=MAX_STEPS, models=[])
    for label, name in NAMES.items():
        if a.only_label and label != a.only_label:
            continue
        paths = sorted(glob.glob(os.path.join(a.ckpt_dir, f"{label}_lam*_s*.npz")))
        p_ho, p_te = [], []
        for path in paths:
            d = np.load(path)
            params = {k: jnp.asarray(v) for k, v in d.items() if not k.startswith("meta_")}
            p_ho.append(probs(params, int(d["meta_k"]), ho))
            p_te.append(probs(params, int(d["meta_k"]), te))
        u = prev[label]["uniform_leak"]
        cond = form ** (-u["alpha"] / 2)
        cond = cond / cond.mean()
        tree = Tree(parent, depth, cond)
        lap = laplacian(parent, cond)
        lus = {}

        def linear(p, lam):
            if lam not in lus:
                lus[lam] = spla.splu((lap + lam * sp.identity(n_f)).tocsc())
            return lam * lus[lam].solve(np.asarray(p, float).T).T

        # check: the tree solver at power 1 against the sparse linear solve
        ref = linear(p_te[0][:64], u["lam"]) / u["lam"]
        got, _, _ = nonlinear_solve(tree, p_te[0][:64], u["lam"], 1.0, 1.0)
        check = float(np.abs(got - ref).max() / np.abs(ref).max())

        held = lambda scores: float(np.mean([(rank_of(s, g_ho) <= 50).mean() for s in scores]))

        def flat(p, p_in):
            x = p ** p_in
            return x / x.sum(1, keepdims=True)

        # ---- test 1: flattened input ----
        grid1 = {(pi, lam): held(linear(flat(p, pi), lam) * prior for p in p_ho)
                 for pi in P_IN for lam in LEAKS_IN}
        best1 = max(grid1, key=lambda k: (grid1[k], k[0], k[1]))      # ties: less flattening
        best1_same_leak = max((k for k in grid1 if k[1] == u["lam"]), key=lambda k: (grid1[k], k[0]))
        print(f"  {label} flattened input: chosen p_in {best1[0]:g}, leak {best1[1]:g} "
              f"({grid1[best1]:.4f}); default {grid1[(1.0, u['lam'])]:.4f}", flush=True)

        # ---- test 2: nonlinear leak ----
        grid2, conv = {}, {}
        for power in POWERS:
            for level in LEVELS:
                for lam in LEAKS_NL:
                    hv, hc, steps, worst = [], [], 0, 0.0
                    for p in p_ho:
                        v, st, res = nonlinear_solve(tree, p, lam, power, level / lam)
                        steps, worst = max(steps, st), max(worst, res)
                        hv.append((rank_of(v * prior, g_ho) <= 50).mean())
                        hc.append((rank_of(v ** power * prior, g_ho) <= 50).mean())
                    key = (power, level, lam)
                    grid2[key] = (float(np.mean(hv)), float(np.mean(hc)))
                    conv[key] = dict(steps=steps, residual=worst, converged=worst < TOL)
            print(f"  {label} power {power:g}: best voltage "
                  f"{max(v[0] for k, v in grid2.items() if k[0] == power):.4f}, current "
                  f"{max(v[1] for k, v in grid2.items() if k[0] == power):.4f}", flush=True)
        ok = [k for k in grid2 if conv[k]["converged"]]
        best_v = max(ok, key=lambda k: grid2[k][0])
        best_c = max(ok, key=lambda k: grid2[k][1])

        def nl_scores(key, readout, sets):
            outp = []
            for p in sets:
                v, _, _ = nonlinear_solve(tree, p, key[2], key[0], key[1] / key[2])
                outp.append((v if readout == "voltage" else v ** key[0]) * prior)
            return outp

        arms = {
            "none": (lambda sets: sets, None, None),
            "default: uniform leak, then degree prior": (
                lambda sets: [linear(p, u["lam"]) * prior for p in sets], dict(leak=u["lam"]),
                grid1[(1.0, u["lam"])]),
            "flattened input": (
                lambda sets: [linear(flat(p, best1[0]), best1[1]) * prior for p in sets],
                dict(p_in=best1[0], leak=best1[1]), grid1[best1]),
            "flattened input, default leak": (
                lambda sets: [linear(flat(p, best1_same_leak[0]), u["lam"]) * prior for p in sets],
                dict(p_in=best1_same_leak[0], leak=u["lam"]), grid1[best1_same_leak]),
            "nonlinear leak, voltage readout": (
                lambda sets: nl_scores(best_v, "voltage", sets),
                dict(power=best_v[0], level=best_v[1], leak=best_v[2]), grid2[best_v][0]),
            "nonlinear leak, current readout": (
                lambda sets: nl_scores(best_c, "current", sets),
                dict(power=best_c[0], level=best_c[1], leak=best_c[2]), grid2[best_c][1])}
        ranks = {n: [rank_of(s, g_te) for s in fn(p_te)] for n, (fn, _, _) in arms.items()}
        hit = {n: {c: np.mean([r <= c for r in rs], 0) for c in HITS} for n, rs in ranks.items()}
        ref_name = "default: uniform leak, then degree prior"
        entry = dict(
            label=label, name=name, seeds=len(paths), default_setting=dict(alpha=u["alpha"], leak=u["lam"]),
            tree_solver_check_relative_error=check,
            flattened_grid={f"{pi:g}, {lam:g}": v for (pi, lam), v in grid1.items()},
            nonlinear_grid={f"{k[0]:g}, {k[1]:g}, {k[2]:g}": dict(voltage=v[0], current=v[1], **conv[k])
                            for k, v in grid2.items()},
            not_converged=[f"{k[0]:g}, {k[1]:g}, {k[2]:g}" for k in grid2 if not conv[k]["converged"]],
            arms={})
        for n, (_, setting, h50) in arms.items():
            entry["arms"][n] = dict(
                setting=setting, held_out_hit50=h50,
                test={f"hit@{c}": float(hit[n][c].mean()) for c in HITS},
                reliable_n90=reliable(ranks[n]),
                minus_default={f"hit@{c}": paired(hit[n][c], hit[ref_name][c], idx) for c in HITS})
        out["models"].append(entry)
        json.dump(out, open(a.out, "w"), indent=1)
        print(f"done: {name}", flush=True)

    dd = lambda d: (f"{100 * d['minus_ref']:+.1f} [{100 * d['minus_ref_ci95'][0]:+.1f}, "
                    f"{100 * d['minus_ref_ci95'][1]:+.1f}]")
    print("\n| Model | Arm | Setting | Held-out hit@50 | Test hit@10 / 50 / 120 | Reliable 90% list | "
          "Minus default: @10 | @50 | @120 |")
    print("| --- |" + " --- |" * 8)
    for m in out["models"]:
        for n, e in m["arms"].items():
            st = "" if e["setting"] is None else ", ".join(f"{k} {v:g}" for k, v in e["setting"].items())
            h50 = "" if e["held_out_hit50"] is None else f"{100 * e['held_out_hit50']:.2f}"
            print(f"| {m['name']} | {n} | {st} | {h50} | "
                  + " / ".join(f"{100 * e['test'][f'hit@{c}']:.1f}" for c in HITS)
                  + f" | {e['reliable_n90']} | "
                  + " | ".join(dd(e["minus_default"][f"hit@{c}"]) for c in HITS) + " |")
    for m in out["models"]:
        g = m["nonlinear_grid"]
        print(f"{m['name']}: tree solver check {m['tree_solver_check_relative_error']:.1e}; Newton steps "
              f"{min(v['steps'] for v in g.values())} to {max(v['steps'] for v in g.values())}; largest "
              f"residual {max(v['residual'] for v in g.values()):.1e}; not converged: "
              f"{m['not_converged'] or 'none'}")
        print(f"{m['name']}, flattened input by p_in (best leak): " + ", ".join(
            f"{pi:g}: {100 * max(m['flattened_grid'][f'{pi:g}, {lam:g}'] for lam in LEAKS_IN):.2f}"
            for pi in P_IN))


if __name__ == "__main__":
    main()
