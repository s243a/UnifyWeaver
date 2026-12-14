# SPDX-License-Identifier: MIT OR Apache-2.0
"""A MINIMAL NumPy float64 reference of #4474's SGD step, for runner parity.

#4474's JAX loop is not built yet (draft PR, design only). Proposal check
1 asks the PyTorch runner in frozen mode to match that loop step for
step. Until the loop exists, the runner is checked against this minimal
reference instead: the same step written out by hand, with the analytic
gradient, reading the same sampler export. It is NOT #4474's loop: no
JAX, no scan, no device residency, no PRNG of its own. Replace it with
the real loop when #4474 lands (see stubs.py, `jax_loop_parity`).

One step, as #4474 "The device step" describes it (rows from the export):
  s   = sum_e w_e * clip_log(cos_e)                       [B, K]
  KL  = sum_k p_t (log p_t - log_softmax(s / tau))        [B]
  L   = mean_b KL + l2 * sum w^2
  dL/dw_e = mean_b sum_k (p_s - p_t) / tau * clip_log(cos_e) + 2 l2 w_e
  w  <- max(0, w - lr * dL/dw)
The reported loss of a step is the loss before its update.
"""

import numpy as np

CLIP_EPS = 1.0e-6


def clip_log(cos):
    return np.log(np.maximum(CLIP_EPS, (1 + cos) / 2))


def cosines(q, table, cands):
    """q [Q, D], table [F, D], cands [Q, K] (1-based) -> [Q, K] float64."""
    q = np.asarray(q, dtype=np.float64)
    t = np.asarray(table, dtype=np.float64)[np.asarray(cands) - 1]
    qn = q / np.linalg.norm(q, axis=-1, keepdims=True)
    tn = t / np.linalg.norm(t, axis=-1, keepdims=True)
    return (qn[:, None, :] * tn).sum(-1)


def _log_softmax(x):
    m = x.max(-1, keepdims=True)
    z = x - m
    return z - np.log(np.exp(z).sum(-1, keepdims=True))


def sgd_reference(feats, teacher_logp, rows, w0, tau, l2, lr):
    """feats [Q_train, K, E] clip_log values; teacher_logp [Q_train, K];
    rows [steps, B] training-row indices. Returns (losses, params[steps+1])."""
    w = np.array(w0, dtype=np.float64)
    losses, params = [], [w.copy()]
    pt = np.exp(teacher_logp)
    for r in rows:
        f = feats[r]                              # [B, K, E]
        s = (f * w).sum(-1)
        ls = _log_softmax(s / tau)
        kl = (pt[r] * (teacher_logp[r] - ls)).sum(-1)
        losses.append(kl.mean() + l2 * (w ** 2).sum())
        ps = np.exp(ls)
        g = (((ps - pt[r]) / tau)[..., None] * f).sum(1).mean(0) + 2 * l2 * w
        w = np.maximum(0.0, w - lr * g)
        params.append(w.copy())
    return np.array(losses), np.array(params)
