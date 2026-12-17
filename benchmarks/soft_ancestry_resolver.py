#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Soft ancestry with a Procrustes-started resolver (synthetic trees).

The planned experiment of docs/proposals/EXPECTED_TREE_DISTANCE_PROPOSAL.md
(section 6), scoped by its review:

Keys and values are separate. The resolver maps a query into node-key
space with an orthogonal map W and attends over the node keys:

    p = softmax((q W) K^T / tau)

The values are the exact 0/1 ancestor-indicator rows M[v] of #4449. The
map never learns or encodes the chains; soft ancestry is mu = p M.

Stages, in order:
  1. Exact distances: the forest and its all-pairs distances come from
     Prolog (#4446's generator, #4449's count-to-dot tables); this script
     checks |M[a] - M[b]|^2 == dist(a, b) on every pair.
  2. The identity, before training: E_p[dist(v, c)] - |M[c] - mu|^2 is
     the same for every candidate c, so argmin E and nearest-to-mu agree.
     (The exact rational check is tests/test_soft_ancestry.pl; here it is
     rechecked in float64 on the resolver's own distributions.)
  3. Temperature sweep (tau relative to the top-two gap): a unique top
     key's mu converges to its exact row; a tie converges to the average
     of the two rows; a wrong top key converges to the wrong node's exact
     row.
  4. Training, on held-out queries: unrotated baseline (W = I), the
     Procrustes start (closed form), and resolvers fine-tuned from it
     with W kept orthogonal, under three declared losses at a fixed
     temperature, then each again with a learned temperature.
  5. Regularized Procrustes, each setting chosen on validation NLL:
     ridge toward the identity, rotating only the best-supported SVD
     directions (identity or truncation elsewhere), log-space angle
     shrinkage and the angle penalty of scripts/test_rotation_distillation.py,
     and per-cluster Procrustes smoothed across clusters with the
     operators of python_runtime/minimal_transform.py, in matrix space
     and in log space.

Declared losses (mean over training queries; no regularizer):
  ce   cross-entropy on the true node g:          -log p(g)
  kl   KL to a distance-softened teacher:         KL(softmax(-dist(., g)/T) || p), T = 1
  eh   expected hops:                             sum_v p(v) dist(v, g)
These are different objectives: kl rewards spreading mass over near
neighbours of g; eh is linear in p and is minimized by all mass on g.

Usage:
    python3 benchmarks/soft_ancestry_resolver.py --json results.json
Needs swipl and torch. No private data: everything is generated from
the seeds.
"""

import argparse
import json
import math
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
DUMP = ROOT / "benchmarks" / "soft_ancestry_dump.pl"
torch.set_default_dtype(torch.float64)

TAU_LR = 0.03      # Adam step for log(tau) in the learned-temperature arms
TAU_GRID = [10 ** (k / 8) for k in range(-40, 1)]   # 1e-5 .. 1

LOSSES = {
    "ce": "-log p(g)",
    "kl": "KL(softmax(-dist(., g) / 1) || p)",
    "eh": "sum_v p(v) dist(v, g)",
}


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def load_forest(n, roots, depth, seed, work):
    out = Path(work) / ("forest_%d.json" % seed)
    proc = subprocess.run(["swipl", str(DUMP), str(n), str(roots), str(depth),
                           str(seed), str(out)], capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr)
    f = json.loads(out.read_text())
    parents = f["parents"]
    dist = torch.tensor(f["dist"], dtype=torch.float64)   # small integers: exact
    return parents, dist, f["max_depth"]


def ancestor_rows(parents):
    """M[v-1, x] = 1 iff x is v, an ancestor of v, or NONE (column 0)."""
    n = len(parents)
    M = torch.zeros(n, n + 1)
    for v in range(1, n + 1):
        M[v - 1, 0] = 1.0
        u = v
        while u != 0:
            M[v - 1, u] = 1.0
            u = parents[u - 1]
    return M


def depths(parents):
    d = []
    for v in range(1, len(parents) + 1):
        k, u = 0, parents[v - 1]
        while u != 0:
            k, u = k + 1, parents[u - 1]
        d.append(k)
    return d


def make_keys(parents, dim, sigma, gen):
    """key(v) = normalize(key(parent) + sigma * noise); roots: normalize(noise).
    Parents have smaller IDs (#4446), so one pass in ID order works."""
    n = len(parents)
    K = torch.zeros(n, dim)
    for v in range(1, n + 1):
        g = torch.randn(dim, generator=gen)
        p = parents[v - 1]
        x = g if p == 0 else K[p - 1] + sigma * g
        K[v - 1] = x / x.norm()
    return K


def random_rotation(dim, gen):
    A = torch.randn(dim, dim, generator=gen)
    Q, R = torch.linalg.qr(A)
    return Q * torch.sign(torch.diagonal(R))


def make_queries(K, R, count, sigma_q, gen):
    n, dim = K.shape
    g = torch.randint(0, n, (count,), generator=gen)
    q = K[g] @ R + sigma_q * torch.randn(count, dim, generator=gen)
    return q / q.norm(dim=1, keepdim=True), g


# ---------------------------------------------------------------------------
# Resolver and losses
# ---------------------------------------------------------------------------

def probs(q, W, K, tau):
    return torch.softmax((q @ W) @ K.T / tau, dim=1)


def loss_value(name, p, g, dist):
    if name == "ce":
        return -torch.log(p[torch.arange(len(g)), g].clamp_min(1e-300)).mean()
    if name == "kl":
        t = torch.softmax(-dist[g] / 1.0, dim=1)
        return (t * (torch.log(t) - torch.log(p.clamp_min(1e-300)))).sum(1).mean()
    if name == "eh":
        return (p * dist[g]).sum(1).mean()
    raise ValueError(name)


def procrustes(q, k):
    """argmin_W |q W - k|_F over orthogonal W: W = U V^T, U S V^T = q^T k."""
    U, _, Vh = torch.linalg.svd(q.T @ k)
    return U @ Vh


def polar(A):
    """The orthogonal factor of A (nearest orthogonal matrix)."""
    U, _, Vh = torch.linalg.svd(A)
    return U @ Vh


def ridge_procrustes(q, k, lam):
    """Procrustes with a pull toward the identity map: the orthogonal factor
    of q^T k + lam * mean(singular values) * I. lam = 0 is plain Procrustes."""
    C = q.T @ k
    s = torch.linalg.svdvals(C).mean()
    return polar(C + lam * s * torch.eye(C.shape[0]))


def partial_procrustes(q, k, r, mode):
    """Use only the r best-supported directions of the SVD of q^T k.
    identity: rotate those r directions, leave the rest unrotated (the
              orthogonal factor of U_r V_r^T + (I - U_r U_r^T)(I - V_r V_r^T));
    truncate: map the r directions and discard the rest (rank r, so not
              orthogonal: scores use only the supported subspace)."""
    U, S, Vh = torch.linalg.svd(q.T @ k)
    Ur, Vr = U[:, :r], Vh[:r].T
    if mode == "truncate":
        return Ur @ Vr.T
    I = torch.eye(U.shape[0])
    return polar(Ur @ Vr.T + (I - Ur @ Ur.T) @ (I - Vr @ Vr.T))



# ---------------------------------------------------------------------------
# Rotation logs, cross-cluster smoothing and the angle penalty
# ---------------------------------------------------------------------------

def logm_rotation(W):
    """The principal real skew-symmetric log S of W in SO(d), so that
    expm(S) = W, with every rotation angle in (-pi, pi]. W is normal, so
    an eigendecomposition gives it (torch has no logm)."""
    if torch.linalg.det(W) < 0:
        raise ValueError("no real log: det W = -1")
    lam, V = torch.linalg.eig(W)
    L = (V @ torch.diag(1j * torch.angle(lam)) @ torch.linalg.inv(V)).real
    return (L - L.T) / 2


def procrustes_det(q, k, sign):
    """Orthogonal Procrustes restricted to det W = sign (flip the weakest
    singular direction if needed), so that W W_base^T has a real log."""
    U, _, Vh = torch.linalg.svd(q.T @ k)
    W = U @ Vh
    if torch.sign(torch.linalg.det(W)) != sign:
        D = torch.ones(W.shape[0])
        D[-1] = -1
        W = U @ torch.diag(D) @ Vh
    return W


def spherical_kmeans(X, c, gen, iters=50):
    """Cosine k-means over the node keys (deterministic from gen)."""
    C = X[torch.randperm(X.shape[0], generator=gen)[:c]].clone()
    for _ in range(iters):
        lab = (X @ C.T).argmax(1)
        for j in range(c):
            m = X[lab == j]
            if len(m):
                v = m.sum(0)
                C[j] = v / v.norm()
    return (X @ C.T).argmax(1)


def chain_order(cent):
    """minimal_transform.py's cluster order: a greedy nearest-neighbour walk
    over the normalized centroids, starting at cluster 0."""
    c = cent / cent.norm(dim=1, keepdim=True)
    order, rest = [0], set(range(1, len(c)))
    while rest:
        last = order[-1]
        nxt = max(rest, key=lambda j: float(c[last] @ c[j]))
        order.append(nxt)
        rest.remove(nxt)
    return order


def smoothing_operator(cent, method, fidelity, cutoff_ratio=0.3):
    """The linear map over clusters that minimal_transform.py applies to the
    per-cluster transforms, as an N x N matrix A (smoothed_i = sum_j A_ij X_j):
      kernel: row-normalized cosine similarity of the centroids;
      fft:    low-pass along the greedy centroid chain, keeping the lowest
              cutoff_ratio of frequencies (symmetric mask);
    then final = fidelity * minimal + (1 - fidelity) * smoothed.
    Every row sums to 1, so applying A to log generators is a weighted mean."""
    n = cent.shape[0]
    I = torch.eye(n)
    if method == "none":
        S = I
    elif method == "kernel":
        c = cent / cent.norm(dim=1, keepdim=True)
        Kc = c @ c.T
        S = Kc / (Kc.sum(1, keepdim=True) + 1e-8)
    elif method == "fft":
        order = chain_order(cent)
        P = I[order]                                   # chain position <- cluster
        cut = max(1, int(n * cutoff_ratio))
        mask = torch.zeros(n)
        mask[:cut] = 1
        if n > 1 and cut > 1:
            mask[-cut + 1:] = 1
        F = torch.fft.fft(torch.eye(n, dtype=torch.complex128), dim=0)
        Lp = torch.fft.ifft(mask.to(torch.complex128).unsqueeze(1) * F, dim=0).real
        S = P.T @ Lp @ P
    else:
        raise ValueError(method)
    return fidelity * I + (1 - fidelity) * S


def cluster_fits(qt, gt, K, labels, c, sign):
    """Per-cluster Procrustes (det matched to the global fit) and the query
    centroid of each cluster's training queries, which routes test queries."""
    cl = labels[gt]
    Ws, cents, counts = [], [], []
    for j in range(c):
        m = cl == j
        counts.append(int(m.sum()))
        if counts[-1] == 0:
            return None
        Ws.append(procrustes_det(qt[m], K[gt[m]], sign))
        cents.append(qt[m].mean(0))
    return torch.stack(Ws), torch.stack(cents), counts


def route(q, cents, Wc):
    """Hard routing to the nearest query centroid (cosine), then that
    cluster's map: every query is turned by one exactly orthogonal map in the
    log-space arms. (minimal_transform.py routes softly and blends outputs.)"""
    c = cents / cents.norm(dim=1, keepdim=True)
    lab = (q @ c.T).argmax(1)
    return torch.einsum("nd,nde->ne", q, Wc[lab])


SMOOTH_SPACES = ("matrix", "log_base", "log_identity")
SMOOTH_GRID = [("none", 1.0), ("kernel", 0.5), ("kernel", 0.0),
               ("fft", 0.5), ("fft", 0.0)]
CLUSTER_GRID = [4, 8, 16]


def smoothed_maps(Wc, cent, method, fidelity, space, W_base, logs):
    """Apply the smoothing operator to the per-cluster maps:
      matrix:       to the raw matrix entries (minimal_transform.py; the result
                    is not orthogonal);
      log_base:     to S_j = log(W_j W_base^T), the generators at the global
                    Procrustes fit, then W_i = expm(sum_j A_ij S_j) W_base;
      log_identity: to S_j = log(W_j), the generators at the identity."""
    A = smoothing_operator(cent, method, fidelity)
    if space == "matrix":
        return torch.einsum("ij,jde->ide", A, Wc)
    S = torch.einsum("ij,jde->ide", A, logs)
    E = torch.linalg.matrix_exp(S)
    return E @ W_base if space == "log_base" else E


def cluster_smoothing_arms(data, K, W_base, labels_by_c, a, M, dist):
    """Fit, select on validation NLL, and evaluate on test, for each space."""
    (qt, gt), (qv, gv), (qs, gs) = data["train"], data["val"], data["test"]
    sign = float(torch.sign(torch.linalg.det(W_base)))
    out, sweeps, timing = {}, {}, {"logm_seconds": 0.0, "logm_count": 0,
                                   "expm_seconds": 0.0, "expm_count": 0,
                                   "log_roundtrip_err": 0.0}
    prepared = {}
    for c, labels in labels_by_c.items():
        fit = cluster_fits(qt, gt, K, labels, c, sign)
        if fit is None:
            continue
        Wc, cent, counts = fit
        logs = {}
        t0 = time.perf_counter()
        logs["log_base"] = torch.stack([logm_rotation(W @ W_base.T) for W in Wc])
        if sign > 0:
            logs["log_identity"] = torch.stack([logm_rotation(W) for W in Wc])
        timing["logm_seconds"] += time.perf_counter() - t0
        timing["logm_count"] += len(Wc) * len(logs)
        for sp, L in logs.items():
            base = W_base if sp == "log_base" else torch.eye(W_base.shape[0])
            err = (torch.linalg.matrix_exp(L) @ base - Wc).abs().max()
            timing["log_roundtrip_err"] = max(timing["log_roundtrip_err"], float(err))
        prepared[c] = (Wc, cent, counts, logs)
    for space in SMOOTH_SPACES:
        if space == "log_identity" and sign < 0:
            out[space] = None                         # no real log of an improper map
            continue
        rows, best = [], None
        t0 = time.perf_counter()
        for c, (Wc, cent, counts, logs) in prepared.items():
            for method, fid in SMOOTH_GRID:
                te = time.perf_counter()
                Wf = smoothed_maps(Wc, cent, method, fid, space, W_base, logs.get(space))
                if space != "matrix":
                    timing["expm_seconds"] += time.perf_counter() - te
                    timing["expm_count"] += len(Wc)
                qv2 = route(qv, cent, Wf)
                I = torch.eye(K.shape[1])
                tau = fit_tau(qv2, I, K, gv, TAU_GRID)
                nll = float(loss_value("ce", probs(qv2, I, K, tau), gv, None))
                row = {"clusters": c, "method": method, "fidelity": fid,
                       "tau": tau, "val_nll": nll,
                       "min_cluster_train_queries": min(counts)}
                rows.append(row)
                if best is None or nll < best[0]["val_nll"]:
                    best = (row, Wf, cent)
        secs = time.perf_counter() - t0
        row, Wf, cent = best
        I = torch.eye(K.shape[1])
        r = evaluate(I, row["tau"], route(qs, cent, Wf), gs, K, M, dist)
        r["orth_err"] = float(max((W.T @ W - I).abs().max() for W in Wf))
        r.update({"selected": "%d/%s/%.1f" % (row["clusters"], row["method"], row["fidelity"]),
                  "choice": [row["clusters"], row["method"], row["fidelity"]],
                  "fit_seconds": secs})
        out[space] = r
        sweeps[space] = rows
    return out, sweeps, timing


def angle_shrink(W_proc, s):
    """Closed-form log-space ridge: shrink every rotation angle of the
    Procrustes map by the factor s (s = 1 is plain Procrustes)."""
    return torch.linalg.matrix_exp(s * logm_rotation(W_proc))


def train_angle_penalty(W0, tau, data, K, steps, lr, weight):
    """W = expm(G), started at G = log(W_proc), trained on cross-entropy plus
    weight * mean squared rotation angle (scripts/test_rotation_distillation.py:
    angle_reg = mean(angles ** 2), weight 0.01). For skew G the angles are
    +-theta_k over d/2 planes, so mean(theta^2) = |G|_F^2 / d. The step kept
    is the one with the best validation cross-entropy (the data term)."""
    (qt, gt), (qv, gv) = data["train"], data["val"]
    d = W0.shape[0]
    G = logm_rotation(W0).clone().requires_grad_(True)
    opt = torch.optim.Adam([G], lr=lr)
    best = (float("inf"), W0.clone(), 0)
    t0 = time.perf_counter()
    for step in range(steps + 1):
        with torch.no_grad():
            W = torch.linalg.matrix_exp((G - G.T) / 2)
            v = float(loss_value("ce", probs(qv, W, K, tau), gv, None))
            if v < best[0]:
                best = (v, W.clone(), step)
        if step == steps:
            break
        opt.zero_grad()
        S = (G - G.T) / 2
        W = torch.linalg.matrix_exp(S)
        loss = (loss_value("ce", probs(qt, W, K, tau), gt, None)
                + weight * (S ** 2).sum() / d)
        loss.backward()
        opt.step()
    with torch.no_grad():
        ang0 = float((logm_rotation(W0) ** 2).sum() / d)
        ang1 = float((logm_rotation(best[1]) ** 2).sum() / d)
    return best[1], {"best_step": best[2], "steps": steps, "weight": weight,
                     "fit_seconds": time.perf_counter() - t0,
                     "mean_sq_angle_start": ang0, "mean_sq_angle_kept": ang1}



# ---------------------------------------------------------------------------
# Routing in rotation space, and the boundary distortion test
# ---------------------------------------------------------------------------

def router_weights(q, cents, temp):
    """Soft routing weights: softmax over clusters of cos(q, centroid) / temp;
    temp = 0 is hard routing (one-hot on the nearest centroid)."""
    c = cents / cents.norm(dim=1, keepdim=True)
    s = q @ c.T
    if temp == 0:
        return torch.nn.functional.one_hot(s.argmax(1), c.shape[0]).double()
    return torch.softmax(s / temp, dim=1)


def apply_router(q, cents, logs, W_base, Wc, temp, mode, chunk=250):
    """mode generator: S(q) = sum_i w_i(q) S_i, then q expm(S(q)) W_base,
                       one genuine rotation per query;
       mode output:    sum_i w_i(q) (q W_i), a blend of rotated outputs, as
                       minimal_transform.py routes (not a rotation)."""
    w = router_weights(q, cents, temp)
    if mode == "output":
        return torch.einsum("nc,nd,cde->ne", w, q, Wc)
    out = []
    for i in range(0, len(q), chunk):
        S = torch.einsum("nc,cde->nde", w[i:i + chunk], logs)
        out.append(torch.einsum("nd,nde->ne", q[i:i + chunk],
                                torch.linalg.matrix_exp(S)))
    return torch.cat(out) @ W_base


def boundary_distortion(q, cents, f, count, delta=1e-4, gen=None):
    """Nudge queries across a routing boundary and measure how far the
    output moves: for each query, walk along the great circle toward the
    second-nearest centroid until the starting nearest centroid stops
    winning against every other centroid (bisection), then step +-delta/2
    around that point. Ratio = |f(q+) - f(q-)| / |q+ - q-|; a single
    rotation gives 1. Control: the same step at the query itself.

    Each measured point is verified over all centroids: a boundary point
    counts only if the winning centroid differs at q- and q+ (two centroids
    can tie while a third wins on both sides), and a control point only if
    the winner is the same at both. Dropped points are counted."""
    c = cents / cents.norm(dim=1, keepdim=True)
    idx = torch.randperm(len(q), generator=gen)[:count]
    q = q[idx]
    s = q @ c.T
    top2 = s.topk(2, dim=1).indices
    a = top2[:, 0]
    ca, cb = c[a], c[top2[:, 1]]
    d = cb - ca
    d = d - (d * q).sum(1, keepdim=True) * q         # tangent at q
    d = d / d.norm(dim=1, keepdim=True)
    rows = torch.arange(len(q))

    def at(t):
        x = torch.cos(t).unsqueeze(1) * q + torch.sin(t).unsqueeze(1) * d
        return x / x.norm(dim=1, keepdim=True)

    def winner(x):
        return (x @ c.T).argmax(1)

    def margin(t):            # > 0 while the starting winner beats every other centroid
        sc = at(t) @ c.T
        own = sc[rows, a].clone()
        sc[rows, a] = -math.inf
        return own - sc.max(1).values

    lo = torch.zeros(len(q))
    hi = torch.full((len(q),), math.pi / 2)
    ok = margin(hi) < 0
    for _ in range(60):
        mid = (lo + hi) / 2
        m = margin(mid) > 0
        lo = torch.where(m, mid, lo)
        hi = torch.where(m, hi, mid)
    t = (lo + hi) / 2
    res = {}
    for label, tt, crosses in (("across_boundary", t, True),
                               ("control_no_boundary", torch.zeros_like(t), False)):
        qm, qp = at(tt - delta / 2), at(tt + delta / 2)
        changed = winner(qm) != winner(qp)
        keep = ok & (changed if crosses else ~changed)
        jump = (f(qp) - f(qm)).norm(dim=1)
        r = (jump / (qp - qm).norm(dim=1))[keep]
        jump = jump[keep]
        res[label] = {"median": float(r.median()), "p90": float(torch.quantile(r, 0.9)),
                      "max": float(r.max()), "n": int(keep.sum()),
                      "dropped_by_winner_check": int((ok & ~keep).sum()), "delta": delta,
                      "jump_median": float(jump.median()), "jump_max": float(jump.max())}
    return res


def boundary_distortion_pair_tie(q, cents, f, count, delta=1e-4, gen=None):
    """The original measurement, kept only for comparison: it stops where the
    nearest and second-nearest centroids tie, without checking that the
    winner over all centroids changes there.

    Nudge queries across a routing boundary and measure how far the
    output moves: for each query, walk along the great circle toward the
    second-nearest centroid until the nearest centroid changes (bisection),
    then step +-delta/2 around that point. Ratio = |f(q+) - f(q-)| / |q+ - q-|;
    a single rotation gives 1. Control: the same step at the query itself,
    away from any boundary."""
    c = cents / cents.norm(dim=1, keepdim=True)
    idx = torch.randperm(len(q), generator=gen)[:count]
    q = q[idx]
    s = q @ c.T
    top2 = s.topk(2, dim=1).indices
    ca, cb = c[top2[:, 0]], c[top2[:, 1]]
    d = cb - ca
    d = d - (d * q).sum(1, keepdim=True) * q         # tangent at q
    d = d / d.norm(dim=1, keepdim=True)

    def at(t):
        x = torch.cos(t).unsqueeze(1) * q + torch.sin(t).unsqueeze(1) * d
        return x / x.norm(dim=1, keepdim=True)

    def margin(t):                                   # > 0 while a still wins
        x = at(t)
        return (x * ca).sum(1) - (x * cb).sum(1)

    lo = torch.zeros(len(q))
    hi = torch.full((len(q),), math.pi / 2)
    ok = margin(hi) < 0
    for _ in range(60):
        mid = (lo + hi) / 2
        m = margin(mid) > 0
        lo = torch.where(m, mid, lo)
        hi = torch.where(m, hi, mid)
    t = (lo + hi) / 2
    res = {}
    for label, tt in (("across_boundary", t), ("control_no_boundary", torch.zeros_like(t))):
        qm, qp = at(tt - delta / 2), at(tt + delta / 2)
        jump = (f(qp) - f(qm)).norm(dim=1)
        r = (jump / (qp - qm).norm(dim=1))[ok]
        jump = jump[ok]
        res[label] = {"median": float(r.median()), "p90": float(torch.quantile(r, 0.9)),
                      "max": float(r.max()), "n": int(ok.sum()), "delta": delta,
                      "jump_median": float(jump.median()), "jump_max": float(jump.max())}
    return res


ROUTER_TEMPS = [0.003, 0.01, 0.03, 0.1, 0.3]


def routing_comparison(data, K, W_base, labels_by_c, choice, M, dist, seed):
    """With the cluster maps that the log_base arm selected, compare routers:
    hard (as in the main table), soft in generator space (one rotation per
    query), and soft blending of outputs; plus the global fit as the
    control. Router temperatures are chosen on validation NLL."""
    (qt, gt), (qv, gv), (qs, gs) = data["train"], data["val"], data["test"]
    c, method, fid = choice
    sign = float(torch.sign(torch.linalg.det(W_base)))
    Wc, cent, _ = cluster_fits(qt, gt, K, labels_by_c[c], c, sign)
    L = torch.stack([logm_rotation(W @ W_base.T) for W in Wc])
    A = smoothing_operator(cent, method, fid)
    logs = torch.einsum("ij,jde->ide", A, L)
    Ws = torch.linalg.matrix_exp(logs) @ W_base      # smoothed cluster maps
    I = torch.eye(K.shape[1])
    gen = torch.Generator().manual_seed(3000 + seed)
    out = {}
    routers = {"global_fit_control": (None, None),
               "hard": ("generator", [0]),
               "soft_generator": ("generator", ROUTER_TEMPS),
               "soft_output_blend": ("output", ROUTER_TEMPS)}
    for name, (mode, temps) in routers.items():
        t0 = time.perf_counter()
        if mode is None:
            f = lambda x: x @ W_base
            temp = None
        else:
            best = None
            for tr in temps:
                qv2 = apply_router(qv, cent, logs, W_base, Ws, tr, mode)
                tau = fit_tau(qv2, I, K, gv, TAU_GRID)
                nll = float(loss_value("ce", probs(qv2, I, K, tau), gv, None))
                if best is None or nll < best[1]:
                    best = (tr, nll)
            temp = best[0]
            f = (lambda m, tr: (lambda x: apply_router(x, cent, logs, W_base, Ws, tr, m)))(mode, temp)
        qv2 = f(qv)
        tau = fit_tau(qv2, I, K, gv, TAU_GRID)
        qs2 = f(qs)
        r = evaluate(I, tau, qs2, gs, K, M, dist)
        r["output_norm_min"] = float(qs2.norm(dim=1).min())
        r["output_norm_mean"] = float(qs2.norm(dim=1).mean())
        r["router_temperature"] = temp
        r["fit_seconds"] = time.perf_counter() - t0
        state = gen.get_state()                      # same 200 queries for both measurements
        r["distortion"] = boundary_distortion(qs, cent, f, 200, gen=gen)
        legacy_gen = torch.Generator()
        legacy_gen.set_state(state)
        r["distortion_pair_tie_legacy"] = boundary_distortion_pair_tie(qs, cent, f, 200, gen=legacy_gen)
        out[name] = r
    return out


def select_on_val(make, params, qt, gt, qv, gv, K):
    """Fit each candidate on the training queries, fit tau on validation,
    keep the candidate with the least validation NLL."""
    rows = []
    for prm in params:
        W = make(qt, K[gt], prm)
        tau = fit_tau(qv, W, K, gv, TAU_GRID)
        nll = float(loss_value("ce", probs(qv, W, K, tau), gv, None))
        rows.append({"param": prm, "tau": tau, "val_nll": nll})
    best = min(rows, key=lambda r: r["val_nll"])
    return make(qt, K[gt], best["param"]), best, rows


def fit_tau(q, W, K, g, grid):
    """The temperature with the least validation NLL, for a fixed map."""
    best = None
    for tau in grid:
        nll = float(loss_value("ce", probs(q, W, K, tau), g, None))
        if best is None or nll < best[1]:
            best = (tau, nll)
    return best[0]


def sign_check(qt, gt, qv, gv, qs, gs, K, M, dist, det_teacher):
    """A control for the determinant: fit Procrustes once under each sign
    (det W = +1 and det W = -1; the unconstrained fit is one of them), fit
    tau on validation for each, and keep the sign with the lower validation
    NLL. The fine-tuner cannot change the sign it starts from, since
    det expm(A - A^T) = +1."""
    out = {"teacher_det": det_teacher, "signs": {}}
    for sign in (1.0, -1.0):
        W = procrustes_det(qt, K[gt], sign)
        tau = fit_tau(qv, W, K, gv, TAU_GRID)
        nll = float(loss_value("ce", probs(qv, W, K, tau), gv, None))
        r = evaluate(W, tau, qs, gs, K, M, dist)
        out["signs"]["%+d" % sign] = {"val_nll": nll, "tau": tau, "test": r, "W": W}
    best = min(out["signs"], key=lambda s: out["signs"][s]["val_nll"])
    out["selected"] = best
    out["selected_matches_teacher"] = (int(best) == round(det_teacher))
    return out


def train(name, learn_tau, W0, tau0, data, K, dist, steps, lr):
    """Fine-tune W = W0 expm(A - A^T) (exactly orthogonal) on the declared
    loss; keep the step with the best validation value of the same loss.
    det W stays det W0: this cannot flip the sign (see sign_check)."""
    (qt, gt), (qv, gv) = data["train"], data["val"]
    dim = W0.shape[0]
    A = torch.zeros(dim, dim, requires_grad=True)
    log_tau = torch.tensor(math.log(tau0), requires_grad=learn_tau)
    groups = [{"params": [A], "lr": lr}]
    if learn_tau:
        groups.append({"params": [log_tau], "lr": TAU_LR})
    opt = torch.optim.Adam(groups)

    def current():
        S = A - A.T
        return W0 @ torch.linalg.matrix_exp(S), log_tau.exp()

    best = (float("inf"), W0.clone(), tau0, 0)
    curve = []
    t0 = time.perf_counter()
    for step in range(steps + 1):
        with torch.no_grad():
            W, tau = current()
            v = float(loss_value(name, probs(qv, W, K, tau), gv, dist))
            tr = float(loss_value(name, probs(qt, W, K, tau), gt, dist))
            curve.append((tr, v))
            if v < best[0]:
                best = (v, W.clone(), float(tau), step)
        if step == steps:
            break
        opt.zero_grad()
        W, tau = current()
        loss = loss_value(name, probs(qt, W, K, tau), gt, dist)
        loss.backward()
        opt.step()
    return best[1], best[2], {
        "best_step": best[3], "steps": steps,
        "fit_seconds": time.perf_counter() - t0,
        "train_loss_start": curve[0][0], "train_loss_end": curve[-1][0],
        "val_loss_start": curve[0][1], "val_loss_best": best[0],
        "val_loss_end": curve[-1][1]}


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def evaluate(W, tau, q, g, K, M, dist):
    t0 = time.perf_counter()
    with torch.no_grad():
        p = probs(q, W, K, tau)
        top = p.argmax(1)
        mu = p @ M                                    # soft ancestry
        nearest = ((M.unsqueeze(0) - mu.unsqueeze(1)) ** 2).sum(2)   # |M[c]-mu|^2
        exp_d = p @ dist                              # E_p[dist(v, c)]
    secs = time.perf_counter() - t0
    pick_mu = nearest.argmin(1)
    pick_e = exp_d.argmin(1)
    hop_top = dist[top, g]
    hop_mu = dist[pick_mu, g]
    offset = exp_d - nearest
    n = len(g)
    return {
        "hits_top": float((top == g).double().mean()),
        "hop_top_mean": float(hop_top.mean()),
        "hop_top_p90": float(torch.quantile(hop_top, 0.9)),
        "hits_argmin_e": float((pick_mu == g).double().mean()),
        "hop_argmin_e_mean": float(hop_mu.mean()),
        "expected_hops": float((p * dist[g]).sum(1).mean()),
        "nll": float(-torch.log(p[torch.arange(n), g].clamp_min(1e-300)).mean()),
        "tau": float(tau),
        "orth_err": float((W.T @ W - torch.eye(W.shape[0])).abs().max()),
        # identity on this arm's own distributions (float64)
        "identity_offset_spread": float((offset.max(1).values - offset.min(1).values).max()),
        "identity_pick_agree": int((pick_mu == pick_e).sum()),
        "identity_pick_agree_or_tie": int(((pick_mu == pick_e)
            | ((exp_d[torch.arange(n), pick_mu] - exp_d[torch.arange(n), pick_e]).abs() < 1e-9)).sum()),
        "queries": n,
        "eval_seconds": secs,
    }


def temperature_sweep(q, g, W, K, M, dist):
    """mu as tau -> 0, on held-out queries.

    tau is given relative to the query's top-two score gap: tau = gap / k.
    With a unique top key, |mu - M[top]|_inf <= sum of the other weights
    <= (N - 1) exp(-k), so it reaches the exact row once k is large
    enough. A tie converges to the average of the tied rows instead, and
    a wrong top key converges to the wrong node's exact row.
    """
    ks = [1, 3, 10, 30, 100]
    with torch.no_grad():
        s = (q @ W) @ K.T
    top = s.argmax(1)
    srt = s.sort(1, descending=True)
    gaps = srt.values[:, 0] - srt.values[:, 1]
    n = K.shape[0]

    def sweep(scores, gap, target):
        return [{"k": k, "tau": float(gap / k),
                 "max_abs_from_target": float((torch.softmax(scores / (gap / k), 0) @ M
                                               - target).abs().max()),
                 "bound": min(1.0, (n - 1) * math.exp(-k))}
                for k in ks]

    out = {}
    right = torch.nonzero(top == g).flatten()
    wrong = torch.nonzero(top != g).flatten()
    if len(right):
        order = right[gaps[right].argsort()]
        for label, i in (("unique_top_correct_median_gap", int(order[len(order) // 2])),
                         ("unique_top_correct_smallest_gap", int(order[0]))):
            out[label] = {"gap": float(gaps[i]), "hop": 0,
                          "sweep": sweep(s[i], gaps[i], M[top[i]])}
    if len(wrong):
        i = int(wrong[gaps[wrong].argmax()])           # most confident mistake
        out["unique_top_wrong"] = {"gap": float(gaps[i]),
                                   "hop": int(dist[top[i], g[i]]),
                                   "sweep": sweep(s[i], gaps[i], M[top[i]]),
                                   "note": "converges to the wrong node's exact row"}
    i = int(right[len(right) // 2]) if len(right) else 0
    a, b = int(srt.indices[i, 0]), int(srt.indices[i, 1])
    tied = s[i].clone()
    tied[b] = tied[a]                                  # force an exact tie
    third = float(tied[a] - srt.values[i, 2])          # gap to the next key
    out["tie"] = {"hop_between": int(dist[a, b]), "gap_to_third": third,
                  "sweep_vs_row_a": sweep(tied, third, M[a]),
                  "sweep_vs_average": sweep(tied, third, (M[a] + M[b]) / 2)}
    return out


# ---------------------------------------------------------------------------
# One seed
# ---------------------------------------------------------------------------

def run_seed(seed, a, train_size, work):
    parents, dist, max_depth = load_forest(a.nodes, a.roots, a.depth, seed, work)
    M = ancestor_rows(parents)
    sizes = M.sum(1)
    dm = sizes.unsqueeze(1) + sizes.unsqueeze(0) - 2 * (M @ M.T)
    exact = bool(torch.equal(dm, dist))

    gen = torch.Generator().manual_seed(1000 + seed)
    K = make_keys(parents, a.dim, a.key_sigma, gen)
    R = random_rotation(a.dim, gen)
    data = {}
    for split, count in (("train", train_size), ("val", a.val), ("test", a.test)):
        data[split] = make_queries(K, R, count, a.query_sigma, gen)
    qt, gt = data["train"]
    qv, gv = data["val"]
    qs, gs = data["test"]

    t0 = time.perf_counter()
    W_proc = procrustes(qt, K[gt])
    proc_secs = time.perf_counter() - t0
    I = torch.eye(a.dim)
    tau_proc = fit_tau(qv, W_proc, K, gv, TAU_GRID)
    tau_id = fit_tau(qv, I, K, gv, TAU_GRID)

    tau_oracle = fit_tau(qv, R.T, K, gv, TAU_GRID)

    arms = {}
    arms["unrotated"] = evaluate(I, tau_id, qs, gs, K, M, dist)
    # Reference only: the hidden rotation itself (q = k R + noise, so W = R^T).
    arms["oracle_rotation"] = evaluate(R.T, tau_oracle, qs, gs, K, M, dist)
    arms["procrustes"] = evaluate(W_proc, tau_proc, qs, gs, K, M, dist)
    arms["procrustes"]["fit_seconds"] = proc_secs

    # Determinant control: both signs, chosen on validation.
    sc = sign_check(qt, gt, qv, gv, qs, gs, K, M, dist, float(torch.linalg.det(R)))
    sel = sc["signs"][sc["selected"]]
    arms["procrustes_sign_selected"] = dict(sel["test"], selected=sc["selected"])
    sign_summary = {
        "teacher_det": sc["teacher_det"],
        "unconstrained_det": float(torch.linalg.det(W_proc)),
        "selected": sc["selected"],
        "selected_matches_teacher": sc["selected_matches_teacher"],
        "signs": {s: {"val_nll": v["val_nll"], "tau": v["tau"],
                      "test_hits_top": v["test"]["hits_top"],
                      "test_hop_top_mean": v["test"]["hop_top_mean"]}
                  for s, v in sc["signs"].items()}}

    # Regularized Procrustes: parameter chosen on validation NLL.
    with torch.no_grad():
        svals = torch.linalg.svdvals(qt.T @ K[gt])
    reg_sweeps = {}
    for label, make, grid in (
            ("procrustes_ridge",
             lambda q, k, lam: ridge_procrustes(q, k, lam),
             [0.0, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0]),
            ("procrustes_partial_identity",
             lambda q, k, r: partial_procrustes(q, k, r, "identity"),
             [4, 8, 16, 32, 64, 96, 128]),
            ("procrustes_truncated",
             lambda q, k, r: partial_procrustes(q, k, r, "truncate"),
             [4, 8, 16, 32, 64, 96, 128])):
        t0 = time.perf_counter()
        W, best, rows = select_on_val(make, grid, qt, gt, qv, gv, K)
        secs = time.perf_counter() - t0
        r = evaluate(W, best["tau"], qs, gs, K, M, dist)
        r.update({"selected": best["param"], "fit_seconds": secs})
        arms[label] = r
        reg_sweeps[label] = rows
    # Cross-cluster smoothing (minimal_transform.py's per-cluster fits and
    # smoothing operators), in matrix space and in log space.
    kgen = torch.Generator().manual_seed(2000 + seed)
    labels_by_c = {c: spherical_kmeans(K, c, kgen) for c in CLUSTER_GRID}
    sm, sm_sweeps, sm_timing = cluster_smoothing_arms(data, K, W_proc, labels_by_c,
                                                      a, M, dist)
    for space, r in sm.items():
        if r is not None:
            arms["procrustes_smooth_" + space] = r
    reg_sweeps.update({"procrustes_smooth_" + k: v for k, v in sm_sweeps.items()})

    routing = None
    if a.routing and "procrustes_smooth_log_base" in arms:
        routing = routing_comparison(data, K, W_proc, labels_by_c,
                                     arms["procrustes_smooth_log_base"]["choice"],
                                     M, dist, seed)

    # Log-space ridge: shrink the rotation angles (closed form, s chosen on
    # validation) and the angle penalty of test_rotation_distillation.py.
    # Both need a real log of W_proc, so det W_proc = +1.
    det_proc = float(torch.linalg.det(W_proc))
    if det_proc > 0:
        t0 = time.perf_counter()
        W, best, rows = select_on_val(lambda q, k, s: angle_shrink(W_proc, s),
                                      [1.0, 0.99, 0.97, 0.95, 0.9, 0.8, 0.5],
                                      qt, gt, qv, gv, K)
        r = evaluate(W, best["tau"], qs, gs, K, M, dist)
        r.update({"selected": best["param"], "fit_seconds": time.perf_counter() - t0})
        arms["procrustes_angle_shrink"] = r
        reg_sweeps["procrustes_angle_shrink"] = rows
        if not a.skip_finetune:
            W, info = train_angle_penalty(W_proc, tau_proc, data, K, a.steps, a.lr, 0.01)
            r = evaluate(W, tau_proc, qs, gs, K, M, dist)
            r.update(info)
            arms["trained_ce_angle_penalty_0.01"] = r

    for name in ([] if a.skip_finetune else LOSSES):
        for learn in (False, True):
            W, tau, info = train(name, learn, W_proc, tau_proc, data, K, dist,
                                 a.steps, a.lr)
            r = evaluate(W, tau, qs, gs, K, M, dist)
            r.update(info)
            arms["trained_%s_%s" % (name, "learned_tau" if learn else "fixed_tau")] = r

    return {
        "seed": seed,
        "train_queries": train_size,
        "nodes": len(parents),
        "max_depth": max_depth,
        "dim": a.dim,
        "rows_match_exact_distances": exact,
        "tau_fixed": tau_proc,
        "tau_unrotated": tau_id,
        "arms": arms,
        "temperature_sweep": temperature_sweep(qs, gs, W_proc, K, M, dist),
        "regularized_sweeps": reg_sweeps,
        "train_val_nll_procrustes": [
            float(loss_value("ce", probs(qt, W_proc, K, tau_proc), gt, None)),
            float(loss_value("ce", probs(qv, W_proc, K, tau_proc), gv, None))],
        "det_hidden_rotation": float(torch.linalg.det(R)),
        "det_procrustes": det_proc,
        "smoothing_timing": sm_timing,
        "routing_comparison": routing,
        "sign_check": sign_summary,
        "singular_value_share_top": {
            str(r): float(svals[:r].sum() / svals.sum()) for r in (4, 8, 16, 32, 64)},
    }


def summarize(runs):
    """Mean and standard deviation over the seeds that have the arm (the
    log-at-identity arms need det = +1, so a seed can lack them)."""
    names = []
    for r in runs:
        names += [n for n in r["arms"] if n not in names]
    keys = ["hits_top", "hop_top_mean", "hop_top_p90", "hits_argmin_e",
            "hop_argmin_e_mean", "expected_hops", "nll", "tau"]
    table = {}
    for n in names:
        have = [r for r in runs if n in r["arms"]]
        table[n] = {"seeds": [r["seed"] for r in have]}
        for k in keys:
            xs = [r["arms"][n][k] for r in have]
            table[n][k] = (statistics.mean(xs),
                           statistics.stdev(xs) if len(xs) > 1 else 0.0)
    return table


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--nodes", type=int, default=400)
    ap.add_argument("--roots", type=int, default=3)
    ap.add_argument("--depth", type=int, default=6)
    ap.add_argument("--dim", type=int, default=128)
    ap.add_argument("--key-sigma", type=float, default=0.02)
    ap.add_argument("--query-sigma", type=float, default=0.08)
    ap.add_argument("--train", type=int, nargs="+", default=[400, 3000, 20000])
    ap.add_argument("--val", type=int, default=1000)
    ap.add_argument("--test", type=int, default=2000)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--skip-finetune", action="store_true",
                    help="closed-form and selected arms only (a quick run)")
    ap.add_argument("--routing", action="store_true",
                    help="also compare routers (hard, soft in generator space, "
                         "soft output blend) and run the boundary distortion test")
    ap.add_argument("--json")
    a = ap.parse_args()

    results = {}
    with tempfile.TemporaryDirectory() as work:
        for size in a.train:
            results[size] = [run_seed(s, a, size, work) for s in a.seeds]
    all_runs = [r for runs in results.values() for r in runs]

    print("rows match exact distances (all seeds):",
          all(r["rows_match_exact_distances"] for r in all_runs))
    worst = max(arm["identity_offset_spread"] for r in all_runs for arm in r["arms"].values())
    agree = sum(arm["identity_pick_agree_or_tie"] for r in all_runs for arm in r["arms"].values())
    total = sum(arm["queries"] for r in all_runs for arm in r["arms"].values())
    print("identity (float64): max offset spread %.2e; argmin E == nearest-to-mu (or exact tie) %d/%d"
          % (worst, agree, total))
    summaries = {}
    for size, runs in results.items():
        table = summarize(runs)
        summaries[size] = table
        print()
        print("== %d training queries, seeds %s; fixed tau %s" % (
            size, a.seeds, ["%.4f" % r["tau_fixed"] for r in runs]))
        print("%-32s %13s %13s %8s %13s %13s %13s %15s %9s" % (
            "arm", "hits@1", "hop(top)", "hop p90", "hits(argminE)",
            "hop(argminE)", "E[hops]", "tau", "step/param"))
        for n, row in table.items():
            f = lambda k, d=3: "%.*f±%.*f" % (d, row[k][0], d, row[k][1])
            steps = [r["arms"][n].get("best_step", r["arms"][n].get("selected"))
                     for r in runs if n in r["arms"]]
            if len(row["seeds"]) < len(runs):
                steps.append("(seeds %s)" % ",".join(map(str, row["seeds"])))
            print("%-32s %13s %13s %8.2f %13s %13s %13s %15s %9s" % (
                n, f("hits_top"), f("hop_top_mean"), row["hop_top_p90"][0],
                f("hits_argmin_e"), f("hop_argmin_e_mean"), f("expected_hops"),
                f("tau", 4), "-" if steps[0] is None else ",".join(map(str, steps))))
    print()
    print("Procrustes train vs validation NLL (mean over seeds), at the fixed tau:")
    for size, runs in results.items():
        tv = [r["train_val_nll_procrustes"] for r in runs]
        print("  %6d training queries: train %.3f  validation %.3f" % (
            size, statistics.mean(x[0] for x in tv), statistics.mean(x[1] for x in tv)))
    print()
    print("temperature sweep (Procrustes map, first seed of each size; tau = gap / k, k = 1, 3, 10, 30, 100):")
    for size, runs in results.items():
        for label, case in runs[0]["temperature_sweep"].items():
            rows = case.get("sweep") or case["sweep_vs_average"]
            extra = ""
            if label == "tie":
                extra = "  vs row a: " + " ".join("%.3g" % x["max_abs_from_target"]
                                                   for x in case["sweep_vs_row_a"])
            print("  %6d %-32s |mu - target|_inf: %s%s" % (
                size, label, " ".join("%.3g" % x["max_abs_from_target"] for x in rows), extra))
    print()
    for size, runs in results.items():
        fit = [r["arms"]["procrustes"]["fit_seconds"] for r in runs]
        msg = "%d training queries: Procrustes fit (one %dx%d SVD) %.4f s mean" % (
            size, a.dim, a.dim, statistics.mean(fit))
        if not a.skip_finetune:
            tr = [statistics.mean(r["arms"]["trained_%s_fixed_tau" % n]["fit_seconds"]
                                  for n in LOSSES) for r in runs]
            msg += "; fine-tune %d steps %.1f s mean per arm" % (a.steps, statistics.mean(tr))
        print(msg)
        tm = [r["smoothing_timing"] for r in runs]
        sel = {n: [r["arms"][n]["fit_seconds"] for r in runs if n in r["arms"]]
               for n in ("procrustes_ridge", "procrustes_partial_identity",
                         "procrustes_truncated", "procrustes_smooth_matrix",
                         "procrustes_smooth_log_base", "procrustes_smooth_log_identity",
                         "procrustes_angle_shrink")}
        print("    logm %.2f ms each (%d), expm %.2f ms each (%d), log round trip <= %.1e; "
              "dets: hidden %s, Procrustes %s" % (
                  1e3 * sum(x["logm_seconds"] for x in tm) / max(1, sum(x["logm_count"] for x in tm)),
                  sum(x["logm_count"] for x in tm),
                  1e3 * sum(x["expm_seconds"] for x in tm) / max(1, sum(x["expm_count"] for x in tm)),
                  sum(x["expm_count"] for x in tm),
                  max(x["log_roundtrip_err"] for x in tm),
                  ["%+.0f" % r["det_hidden_rotation"] for r in runs],
                  ["%+.0f" % r["det_procrustes"] for r in runs]))
        print("    fit + validation selection, s mean: " + "; ".join(
            "%s %.2f" % (n.replace("procrustes_", ""), statistics.mean(v))
            for n, v in sel.items() if v))
    print()
    print("determinant control (Procrustes under each sign; validation NLL picks one):")
    print("  %-7s %4s %8s %8s %10s %10s %10s %10s %9s" % (
        "train", "seed", "teacher", "fit", "val NLL +1", "val NLL -1",
        "hits +1", "hits -1", "picked"))
    for size, runs in results.items():
        for r in runs:
            s = r["sign_check"]
            print("  %-7d %4d %+8d %+8d %10.3f %10.3f %10.3f %10.3f %9s" % (
                size, r["seed"], round(s["teacher_det"]), round(s["unconstrained_det"]),
                s["signs"]["+1"]["val_nll"], s["signs"]["-1"]["val_nll"],
                s["signs"]["+1"]["test_hits_top"], s["signs"]["-1"]["test_hits_top"],
                s["selected"] + (" (teacher)" if s["selected_matches_teacher"] else "")))
    if a.routing:
        print()
        print("routing comparison (log_base cluster maps as selected; test queries; mean over seeds):")
        print("  %-7s %-20s %8s %8s %8s %10s %12s %12s %12s %10s" % (
            "train", "router", "hits@1", "hop", "E[hops]", "min |out|",
            "boundary med", "boundary max", "control max", "jump max"))
        for size, runs in results.items():
            rc = [r["routing_comparison"] for r in runs if r["routing_comparison"]]
            if not rc:
                continue
            for name in rc[0]:
                m = lambda k: statistics.mean(x[name][k] for x in rc)
                dm = lambda lab, k: statistics.mean(x[name]["distortion"][lab][k] for x in rc)
                print("  %-7d %-20s %8.3f %8.3f %8.3f %10.3f %12.3g %12.3g %12.3g %10.3g" % (
                    size, name, m("hits_top"), m("hop_top_mean"), m("expected_hops"),
                    min(x[name]["output_norm_min"] for x in rc),
                    dm("across_boundary", "median"), max(x[name]["distortion"]["across_boundary"]["max"] for x in rc),
                    max(x[name]["distortion"]["control_no_boundary"]["max"] for x in rc),
                    max(x[name]["distortion"]["across_boundary"]["jump_max"] for x in rc)))
    if a.json:
        Path(a.json).write_text(json.dumps({"args": vars(a), "losses": LOSSES,
                                            "summary": summaries,
                                            "runs": {str(k): v for k, v in results.items()}},
                                           indent=1))
    ok = all(r["rows_match_exact_distances"] for r in all_runs) and worst < 1e-9
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
