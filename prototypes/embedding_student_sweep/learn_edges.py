#!/usr/bin/env python3
"""Train the leaky re-ranker's edge conductances. The students stay frozen.

    score' = g (L(c) + g I)^-1 q
    c_e ∝ ((n1^2 + n2^2) / E[n^2])^(-alpha/2) * (floor + s_e)^beta * exp(delta_e)

scaled to a mean of 1. Step 1 trains (alpha, beta, ln g) with delta = 0;
step 2 adds delta with a penalty lam * mean(delta^2). The loss is the
top-10 margin loss on log score', on training-split items. See the
README's "Learned edge weights" plan for the selection rule.

The gradient goes through the solve with one adjoint solve per step:
with A = L(c) + g I, Y = A^-1 Q^T, X = g Y and G = dLoss/dX,
    Lam        = A^-1 G                       (A is symmetric)
    dLoss/dc_e = -g sum_b (Lam_i - Lam_j)(Y_i - Y_j)   for edge e = (i, j)
    dLoss/dg   = sum(G * Y) - g sum(Lam * Y)
--check compares it with finite differences.
"""
import argparse
import glob
import json
import os

import jax
import jax.numpy as jnp
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

import model
from build_data import load_nouns
from fresh_split_eval import NAMES, paired, rank_of
from sweep import split_indices
from teacher_spread import gloss_similarity
from tree_two_pass import tree_sum

jax.config.update("jax_enable_x64", True)
jax.config.update("jax_platform_name", "cpu")
HITS = (10, 50, 120)
START_LEAK = {"h64_k12_sel10": 10.0, "h64_k12_m10only_sel10": 3.0, "h64_k12_m10kl_sel10": 3.0}


class Graph:
    def __init__(self, n_f, ei, ej, sim, floor):
        self.n, self.ei, self.ej = n_f, ei, ej
        self.degree = np.bincount(np.concatenate([ei, ej]), minlength=n_f)
        self.a = jnp.asarray(0.5 * np.log((self.degree[ei] ** 2 + self.degree[ej] ** 2)
                                          / np.mean(self.degree ** 2)))
        self.b = jnp.asarray(np.log(floor + sim))

    def conductance(self, theta, delta):
        raw = jnp.exp(-theta[0] * self.a + theta[1] * self.b + delta)
        return raw / jnp.mean(raw)

    def factor(self, c, g):
        c = np.asarray(c)
        rows = np.concatenate([self.ei, self.ej, self.ei, self.ej])
        cols = np.concatenate([self.ej, self.ei, self.ei, self.ej])
        vals = np.concatenate([-c, -c, c, c])
        a = sp.coo_matrix((vals, (rows, cols)), shape=(self.n, self.n)) + g * sp.identity(self.n)
        return spla.splu(a.tocsc())

    def spread(self, theta, delta, q):
        g = float(np.exp(theta[2]))
        return g * self.factor(self.conductance(theta, delta), g).solve(np.asarray(q, float).T).T


def margin_loss(x, target):
    s = jnp.log(jnp.maximum(x, 1e-30))
    return jnp.mean(model.top_n_margin(s, target, 10, 1.0))


def margin_loss_any(x, parents):
    """As margin_loss, but any of an item's parent folders counts as the true one.

    parents is [items, P], padded by repeating the designated parent. The
    best-scoring parent is the true folder, and no parent is a competitor.
    """
    s = jnp.log(jnp.maximum(x, 1e-30))
    own = jnp.max(jnp.take_along_axis(s, parents, 1), axis=1)
    rows = jnp.arange(s.shape[0])[:, None]
    others = s.at[rows, parents].set(-jnp.inf)
    nth = jax.lax.top_k(others, 10)[0][:, -1]
    return jnp.mean(jnp.maximum(0.0, 1.0 + nth - own))


loss_and_grad = jax.jit(jax.value_and_grad(margin_loss))
loss_and_grad_any = jax.jit(jax.value_and_grad(margin_loss_any))


def loss_grad(graph, theta, delta, lam, q, target):
    """target is [items] (designated parent) or [items, P] (any valid parent)."""
    """Loss and its gradient with respect to theta (3,) and delta (edges,)."""
    g = float(np.exp(theta[2]))
    c_fn = lambda th, de: graph.conductance(th, de)
    c, vjp = jax.vjp(c_fn, jnp.asarray(theta), jnp.asarray(delta))
    lu = graph.factor(c, g)
    y = lu.solve(np.asarray(q, float).T)                       # [F, B]
    fn = loss_and_grad if np.ndim(target) == 1 else loss_and_grad_any
    loss, big_g = fn(jnp.asarray(g * y.T), jnp.asarray(target))
    big_g = np.asarray(big_g).T                                # [F, B]
    adj = lu.solve(big_g)
    dc = -g * np.einsum("eb,eb->e", adj[graph.ei] - adj[graph.ej], y[graph.ei] - y[graph.ej])
    dg = float((big_g * y).sum() - g * (adj * y).sum())
    dtheta, ddelta = vjp(jnp.asarray(dc))
    dtheta = np.asarray(dtheta).copy()
    dtheta[2] += g * dg
    ddelta = np.asarray(ddelta) + 2 * lam * np.asarray(delta) / len(delta)
    return float(loss) + lam * float(np.mean(np.asarray(delta) ** 2)), dtheta, ddelta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--ckpt-dir", required=True)
    ap.add_argument("--split-seed", type=int, required=True)
    ap.add_argument("--wordnet-noun", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--train-items", type=int, default=3000)
    ap.add_argument("--steps", type=int, default=150)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--edge-steps", type=int, default=300)
    ap.add_argument("--edge-lr", type=float, default=0.02)
    ap.add_argument("--lams", type=float, nargs="+", default=[1.0, 0.1, 0.01])
    ap.add_argument("--gate", type=float, default=0.002)
    ap.add_argument("--floor", type=float, default=0.1)
    ap.add_argument("--resamples", type=int, default=1000)
    ap.add_argument("--reserve", type=int, default=0,
                    help="fit on the first N training items, which the students were "
                         "trained without (sweep.py --reserve N)")
    ap.add_argument("--losses", nargs="+", default=["designated"],
                    choices=["designated", "any"])
    ap.add_argument("--only-label", help="run one model (a key of NAMES)")
    ap.add_argument("--check", action="store_true", help="finite-difference check, then exit")
    a = ap.parse_args()

    z = np.load(a.data)
    parent, depth = z["parent"], z["depth"]
    n_f = len(parent)
    tr, ho, te = split_indices(len(z["q_vec"]), a.split_seed)
    title = jnp.asarray(z["title_vec"])
    syn = load_nouns(a.wordnet_noun)
    row = {str(f): i for i, f in enumerate(z["folder_id"])}
    extra = np.array([(row[f], row[h]) for f in row for h in syn[f][2][1:]
                      if h in row and row[h] != parent[row[f]]]).reshape(-1, 2)
    child = np.arange(1, n_f)
    tree_sim = gloss_similarity(syn, z["folder_id"], child, parent[1:])
    graphs = {"tree": Graph(n_f, child, parent[1:], tree_sim, a.floor),
              "all hypernyms": Graph(
                  n_f, np.concatenate([child, extra[:, 0]]), np.concatenate([parent[1:], extra[:, 1]]),
                  np.concatenate([tree_sim, gloss_similarity(syn, z["folder_id"], extra[:, 0],
                                                             extra[:, 1])]), a.floor)}

    r_hop = float(np.exp(-2.0))                                  # hop kernel, T = 0.5
    levels = [np.flatnonzero(depth == d) for d in range(depth.max() + 1)]
    z_hop = tree_sum(np.ones((1, n_f)), parent, levels, r_hop)[0]
    hop = lambda q: tree_sum(np.asarray(q, float) / z_hop, parent, levels, r_hop)

    def probs(params, k, items):
        s = np.concatenate([np.asarray(model.logits(params, z["q_vec"][items][i:i + 512], title, k))
                            for i in range(0, len(items), 512)]).astype(np.float64)
        p = np.exp(s - s.max(1, keepdims=True))
        return (p / p.sum(1, keepdims=True)).astype(np.float32)

    g_ho, g_te = z["true_folder"][ho], z["true_folder"][te]
    idx = np.random.default_rng(0).integers(0, len(te), (a.resamples, len(te)))
    # items outside the training split with more than one parent folder
    outside = np.concatenate([ho, te])
    par = [[row[h] for h in syn[str(x)][2] if h in row] for x in z["query_id"][outside]]
    multi = np.flatnonzero([len(p) > 1 for p in par])
    out = dict(split_seed=a.split_seed, two_parent_items_outside_training=len(multi),
               of_which_held_out=int((multi < len(ho)).sum()), extra_edges=len(extra), models=[])

    def padded_parents(items):
        ps = [[row[h] for h in syn[str(x)][2] if h in row] for x in z["query_id"][items]]
        width = max(len(p) for p in ps)
        return np.array([p + [p[0]] * (width - len(p)) for p in ps])

    for label, name in NAMES.items():
        if a.only_label and label != a.only_label:
            continue
        paths = sorted(glob.glob(os.path.join(a.ckpt_dir, f"{label}_lam*_s*.npz")))
        p_tr, t_tr, p_ho, p_te = [], [], [], []
        for path in paths:
            d = np.load(path)
            params = {k: jnp.asarray(v) for k, v in d.items() if not k.startswith("meta_")}
            pick = (tr[:a.reserve] if a.reserve else
                    np.random.default_rng(int(d["meta_seed"])).choice(tr, a.train_items, replace=False))
            p_tr.append(probs(params, int(d["meta_k"]), pick))
            t_tr.append(padded_parents(pick))
            p_ho.append(probs(params, int(d["meta_k"]), ho))
            p_te.append(probs(params, int(d["meta_k"]), te))
        q_tr, any_tr = np.concatenate(p_tr), np.concatenate(t_tr)
        targets = {"designated": any_tr[:, 0], "any": any_tr}
        y_tr = targets["designated"]

        if a.check:
            gr = graphs["all hypernyms"]
            rng = np.random.default_rng(0)
            b = rng.choice(len(q_tr), 64, replace=False)
            th = np.array([0.8, 0.6, np.log(3.0)])
            de = 0.1 * rng.standard_normal(len(gr.ei))
            y_chk = targets[a.losses[0]]
            _, dth, dde = loss_grad(gr, th, de, 0.1, q_tr[b], y_chk[b])
            f = lambda th_, de_: loss_grad(gr, th_, de_, 0.1, q_tr[b], y_chk[b])[0]
            for i in range(3):
                e = np.zeros(3)
                e[i] = 1e-5
                print(f"theta[{i}]: adjoint {dth[i]:+.6e}  finite difference "
                      f"{(f(th + e, de) - f(th - e, de)) / 2e-5:+.6e}")
            v = rng.standard_normal(len(de))
            fd = (f(th, de + 1e-5 * v) - f(th, de - 1e-5 * v)) / 2e-5
            print(f"delta along a random direction: adjoint {dde @ v:+.6e}  finite difference {fd:+.6e}")
            return

        def held50(gr, theta, delta):
            return float(np.mean([(rank_of(gr.spread(theta, delta, p), g_ho) <= 50).mean()
                                  for p in p_ho]))

        def train(gr, theta, delta, lam, steps, lr, edges, seed, y_tr):
            rng = np.random.default_rng(seed)
            x = np.concatenate([theta, delta]) if edges else theta.copy()
            m, v = np.zeros_like(x), np.zeros_like(x)
            trace = [dict(step=0, held_hit50=held50(gr, theta, delta), theta=theta.tolist())]
            best = (trace[0]["held_hit50"], 0, theta.copy(), delta.copy())
            for t in range(1, steps + 1):
                b = rng.choice(len(q_tr), a.batch, replace=False)
                loss, dth, dde = loss_grad(gr, theta, delta, lam, q_tr[b], y_tr[b])
                grad = np.concatenate([dth, dde]) if edges else dth
                m = 0.9 * m + 0.1 * grad
                v = 0.999 * v + 0.001 * grad ** 2
                x = x - lr * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
                theta, delta = (x[:3].copy(), x[3:].copy()) if edges else (x.copy(), delta)
                if t % 10 == 0:
                    h = held50(gr, theta, delta)
                    if t % 50 == 0:
                        print(f"  step {t}/{steps} lam {lam:g} held hit@50 {h:.4f}", flush=True)
                    trace.append(dict(step=t, held_hit50=h, train_loss=loss, theta=theta.tolist(),
                                      delta_rms=float(np.sqrt(np.mean(delta ** 2)))))
                    if h > best[0]:
                        best = (h, t, theta.copy(), delta.copy())
            return best, trace

        def test_ranks(fn):
            return [rank_of(fn(p), g_te) for p in p_te]
        hit = lambda ranks, c: np.mean([r <= c for r in ranks], 0)
        none_r, hop_r = test_ranks(lambda p: np.asarray(p, float)), test_ranks(hop)
        entry = dict(label=label, name=name, seeds=len(paths),
                     held_out_hit50_none=float(np.mean([(rank_of(p, g_ho) <= 50).mean() for p in p_ho])),
                     held_out_hit50_hop=float(np.mean([(rank_of(hop(p), g_ho) <= 50).mean()
                                                       for p in p_ho])),
                     train_hit10_none=float((rank_of(q_tr, y_tr) <= 10).mean()),
                     held_out_hit10_none=float(np.mean([(rank_of(p, g_ho) <= 10).mean() for p in p_ho])),
                     test_none={f"hit@{c}": float(hit(none_r, c).mean()) for c in HITS},
                     test_hop={f"hit@{c}": paired(hit(hop_r, c), hit(none_r, c), idx) for c in HITS},
                     fit_rows=len(q_tr),
                     fit_rows_with_two_parents=int((any_tr != any_tr[:, :1]).any(1).sum()),
                     graphs={})
        settings = {}                                  # name -> (graph, theta, delta)
        for gname, gr, loss_name in [(gn, g_, ln) for gn, g_ in graphs.items() for ln in a.losses]:
            tag = gname if a.losses == ["designated"] else f"{gname}, {loss_name} parent"
            print(f"start: {label}, {tag}", flush=True)
            theta0 = np.array([1.0, 1.0, np.log(START_LEAK[label])])
            delta0 = np.zeros(len(gr.ei))
            best, trace = train(gr, theta0, delta0, 0.0, a.steps, a.lr, False, 0,
                                targets[loss_name])
            fixed_r = test_ranks(lambda p: gr.spread(theta0, delta0, p))
            learned_r = test_ranks(lambda p: gr.spread(best[2], delta0, p))

            def score(ranks):
                return {f"hit@{c}": dict(value=float(hit(ranks, c).mean()),
                                         minus_none=paired(hit(ranks, c), hit(none_r, c), idx),
                                         minus_fixed=paired(hit(ranks, c), hit(fixed_r, c), idx),
                                         minus_hop=paired(hit(ranks, c), hit(hop_r, c), idx))
                        for c in HITS}
            g_entry = dict(step1=dict(
                held_hit50_start=trace[0]["held_hit50"], held_hit50_best=best[0], kept_step=best[1],
                alpha=float(best[2][0]), beta=float(best[2][1]), leak=float(np.exp(best[2][2])),
                final=dict(alpha=trace[-1]["theta"][0], beta=trace[-1]["theta"][1],
                           leak=float(np.exp(trace[-1]["theta"][2]))),
                trace=trace, test_fixed=score(fixed_r), test_learned=score(learned_r)))
            settings[f"fixed, {gname}"] = (gr, theta0, delta0)
            settings[f"learned, {tag}"] = (gr, best[2], delta0)
            if best[0] - trace[0]["held_hit50"] >= a.gate:
                runs = []
                for lam in a.lams:
                    b2, tr2 = train(gr, best[2], delta0, lam, a.edge_steps, a.edge_lr, True, 1,
                                    targets[loss_name])
                    runs.append((b2, lam, tr2))
                b2, lam, tr2 = max(runs, key=lambda r: r[0][0])
                edge_r = test_ranks(lambda p: gr.spread(b2[2], b2[3], p))
                g_entry["step2"] = dict(
                    held_hit50_by_lam={f"{r[1]:g}": r[0][0] for r in runs}, lam=lam,
                    kept_step=b2[1], held_hit50_best=b2[0],
                    delta_rms=float(np.sqrt(np.mean(b2[3] ** 2))), test=score(edge_r),
                    trace=tr2)
                settings[f"per-edge, {tag}"] = (gr, b2[2], b2[3])
            else:
                g_entry["step2"] = None
            entry["graphs"][tag] = g_entry

        # several parents: every two-parent item outside the training split
        p_out = [np.concatenate([h, t])[multi] for h, t in zip(p_ho, p_te)]
        fns = {"none": lambda p: np.asarray(p, float), "hop kernel, T = 0.5": hop}
        for sname, (gr, th, de) in settings.items():
            fns[sname] = (lambda p, gr=gr, th=th, de=de: gr.spread(th, de, p))
        m_idx = np.random.default_rng(0).integers(0, len(multi), (a.resamples, len(multi)))
        rows, ref = [], None
        for sname, fn in fns.items():
            des, anyp = [], []
            for p in p_out:
                sc = fn(p)
                d_rank = np.array([rank_of(sc[i:i + 1], np.array([par[m][0]]))[0]
                                   for i, m in enumerate(multi)])
                a_rank = np.array([min(rank_of(sc[i:i + 1], np.array([alt]))[0] for alt in par[m])
                                   for i, m in enumerate(multi)])
                des.append(d_rank)
                anyp.append(a_rank)
            cur = {s: {c: hit(r, c) for c in HITS} for s, r in (("designated", des), ("any", anyp))}
            ref = ref or cur
            rows.append(dict(setting=sname, **{
                s: {f"hit@{c}": paired(cur[s][c], ref[s][c], m_idx) for c in HITS} for s in cur}))
        entry["two_parent_items"] = rows
        out["models"].append(entry)
        print(f"done: {name}", flush=True)
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
