# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""The hand-written JAX form of the relaxed A7 logic, kept as a test oracle.

This is the arithmetic of ``wam_circuit_py/relaxed_logic.py`` as it was before
it moved onto real circuits (main at 1864efc), unchanged. The tests run it in
float64 and compare values and gradients with the circuits, which are
float32. Nothing outside the tests should import it.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple, Union

import jax
import jax.numpy as jnp
from jax.nn import sigmoid
from jax.scipy.special import logsumexp

Array = Any
Pair = Tuple[Array, Array]
Body = Union[str, Tuple]

K3_FALSE, K3_UNKNOWN, K3_TRUE = 0.0, 0.5, 1.0


# ---------------------------------------------------------------------------
# Soft max / min
# ---------------------------------------------------------------------------


def soft_max(x: Array, tau: Array, mask: Optional[Array] = None,
             empty: float = 0.0) -> Array:
    """Log-mean-exp over the last axis: τ log((1/n) Σ exp(x_i / τ)).

    n is the number of unmasked members; ``empty`` where there is none (or
    the axis has length 0). The result lies in [min x, max x], is
    monotone in each input, and is at most τ log n below the true max.
    """
    x = jnp.asarray(x)
    if x.shape[-1] == 0:
        return jnp.full(x.shape[:-1], empty, dtype=jnp.result_type(x, float))
    if mask is None:
        n = float(x.shape[-1])
        return tau * (logsumexp(x / tau, axis=-1) - jnp.log(n))
    m = jnp.broadcast_to(jnp.asarray(mask, dtype=bool), x.shape)
    count = jnp.sum(m, axis=-1)
    any_m = count > 0
    # Select, don't multiply: padding may be non-finite. All-masked rows
    # take `empty`; give them finite logits meanwhile so neither the value
    # nor the gradient sees inf - inf.
    # Select a finite x before dividing, so the gradient with respect to
    # tau never sees the padding either.
    xs = jnp.where(m, x, 0.0)
    z = jnp.where(m, xs / tau, -jnp.inf)
    z = jnp.where(any_m[..., None], z, 0.0)
    out = tau * (logsumexp(z, axis=-1) - jnp.log(jnp.maximum(count, 1).astype(z.dtype)))
    return jnp.where(any_m, out, jnp.asarray(empty, dtype=out.dtype))


def soft_min(x: Array, tau: Array, mask: Optional[Array] = None,
             empty: float = 1.0) -> Array:
    """The dual, -soft_max(-x): in [min x, max x], at most τ log n above min."""
    return -soft_max(-jnp.asarray(x), tau, mask=mask, empty=-empty)


def soft_or2(a: Array, b: Array, tau: Array) -> Array:
    """Two-argument log-mean-exp: in [min, max], at most τ log 2 below max."""
    return tau * (jnp.logaddexp(jnp.asarray(a) / tau, jnp.asarray(b) / tau)
                  - jnp.log(2.0))


def soft_and2(a: Array, b: Array, tau: Array) -> Array:
    """Two-argument dual: in [min, max], at most τ log 2 above min."""
    return -soft_or2(-jnp.asarray(a), -jnp.asarray(b), tau)


# ---------------------------------------------------------------------------
# Bodies (per-member formulas over atoms)
# ---------------------------------------------------------------------------

def k3_body(body: Body, atoms: Dict[str, Array], tau: Array) -> Array:
    """Relaxed K3 value of a body per member (values in [0, 1])."""
    if isinstance(body, str):
        return jnp.asarray(atoms[body])
    op = body[0]
    if op == "not":
        return 1.0 - k3_body(body[1], atoms, tau)
    if op == "implies":
        return k3_body(("or", ("not", body[1]), body[2]), atoms, tau)
    a = k3_body(body[1], atoms, tau)
    b = k3_body(body[2], atoms, tau)
    if op == "and":
        return soft_and2(a, b, tau)
    if op == "or":
        return soft_or2(a, b, tau)
    raise ValueError(f"unknown connective: {op}")


def belnap_body(body: Body, atoms: Dict[str, Pair], tau: Array) -> Pair:
    """Relaxed two-channel value (for, against) of a body per member."""
    if isinstance(body, str):
        f, a = atoms[body]
        return jnp.asarray(f), jnp.asarray(a)
    op = body[0]
    if op == "not":
        f, a = belnap_body(body[1], atoms, tau)
        return a, f
    if op == "implies":
        return belnap_body(("or", ("not", body[1]), body[2]), atoms, tau)
    f1, a1 = belnap_body(body[1], atoms, tau)
    f2, a2 = belnap_body(body[2], atoms, tau)
    if op == "and":
        return soft_and2(f1, f2, tau), soft_or2(a1, a2, tau)
    if op == "or":
        return soft_or2(f1, f2, tau), soft_and2(a1, a2, tau)
    raise ValueError(f"unknown connective: {op}")


# ---------------------------------------------------------------------------
# Quantifiers
# ---------------------------------------------------------------------------


def k3_forall(x: Array, tau: Array, mask: Optional[Array] = None) -> Array:
    return soft_min(x, tau, mask=mask, empty=K3_TRUE)


def k3_exists(x: Array, tau: Array, mask: Optional[Array] = None) -> Array:
    return soft_max(x, tau, mask=mask, empty=K3_FALSE)


def belnap_forall(f: Array, a: Array, tau: Array,
                  mask: Optional[Array] = None) -> Pair:
    """(min of fors, max of againsts); empty domain: true (1, 0)."""
    return (soft_min(f, tau, mask=mask, empty=1.0),
            soft_max(a, tau, mask=mask, empty=0.0))


def belnap_exists(f: Array, a: Array, tau: Array,
                  mask: Optional[Array] = None) -> Pair:
    """(max of fors, min of againsts); empty domain: false (0, 1)."""
    return (soft_max(f, tau, mask=mask, empty=0.0),
            soft_min(a, tau, mask=mask, empty=1.0))


def k3_told(x: Array) -> Pair:
    """Exact split of a K3 value into (told true, told false) evidence.

    relu(2x - 1) and relu(1 - 2x): (1, 0), (0, 0), (0, 1) on 1, ½, 0. This
    is the circuit's L/U split (relu(code - 1)) on the unscaled value.
    """
    x = jnp.asarray(x)
    return jnp.maximum(2.0 * x - 1.0, 0.0), jnp.maximum(1.0 - 2.0 * x, 0.0)


def _parse_quant(text: str) -> Any:
    name, _, k = text.rstrip(")").partition("(")
    return (name, int(k)) if k else name


def _quant_name(quant: Union[str, Tuple]) -> Tuple[str, Optional[int]]:
    if isinstance(quant, str):
        q = _parse_quant(quant)
    else:
        q = quant
    if isinstance(q, str):
        return q, None
    return q[0], int(q[1])


def soft_count_sides(quant: Union[str, Tuple], L: Array, U: Array, D: Array,
                     tau_c: Array, tau: Optional[Array] = None) -> Pair:
    """Soft (told true, told false) of a counting quantifier from L and U.

    Integer thresholds, each side softened to sigmoid((margin ± ½) / τ_c):
      at_least(K): true when L ≥ K, false when U < K
      at_most(K):  true when U ≤ K, false when L > K
      exactly(K):  both at_least and at_most (soft ∧ for true, soft ∨ for
                   false, at the truth temperature τ; τ_c if τ is None)
      most:        at_least(D // 2 + 1)
    """
    name, k = _quant_name(quant)
    if name == "most":
        name, k = "at_least", None
        K = jnp.floor(jnp.asarray(D) / 2.0) + 1.0
    else:
        K = jnp.asarray(float(k))

    def ge(Kv):
        return sigmoid((L - Kv + 0.5) / tau_c), sigmoid((Kv - 0.5 - U) / tau_c)

    def le(Kv):
        return sigmoid((Kv + 0.5 - U) / tau_c), sigmoid((L - Kv - 0.5) / tau_c)

    if name == "at_least":
        return ge(K)
    if name == "at_most":
        return le(K)
    if name == "exactly":
        t1, f1 = ge(K)
        t2, f2 = le(K)
        tt = tau_c if tau is None else tau
        return soft_and2(t1, t2, tt), soft_or2(f1, f2, tt)
    raise ValueError(f"unknown counting quantifier: {quant}")


def _counts(told_t: Array, told_f: Array, mask: Optional[Array]) -> Tuple[Array, Array, Array]:
    if mask is None:
        D = jnp.asarray(float(told_t.shape[-1]))
        L = jnp.sum(told_t, axis=-1)
        U = D - jnp.sum(told_f, axis=-1)
        return L, U, D
    # Broadcast the Boolean mask to the members first, so D counts the
    # same members as L and U; select rather than multiply, since padding
    # may be non-finite.
    m = jnp.broadcast_to(jnp.asarray(mask, dtype=bool), told_t.shape)
    D = jnp.sum(m, axis=-1).astype(told_t.dtype)
    L = jnp.sum(jnp.where(m, told_t, 0.0), axis=-1)
    U = D - jnp.sum(jnp.where(m, told_f, 0.0), axis=-1)
    return L, U, D


def _clean(v: Array, mask: Optional[Array], shape: Optional[tuple] = None) -> Array:
    """Zero the padding before any arithmetic, so non-finite padding can't
    reach a value or a gradient (0 * nan is nan). The value and the mask
    are first broadcast to a common shape (``shape`` if given), so a
    scalar such as a shared veto still lines up with a mask of members."""
    v = jnp.asarray(v)
    if mask is None:
        return v
    m = jnp.asarray(mask, dtype=bool)
    if shape is None:
        shape = jnp.broadcast_shapes(v.shape, m.shape)
    return jnp.where(jnp.broadcast_to(m, shape), jnp.broadcast_to(v, shape), 0.0)


def k3_quant(quant: Union[str, Tuple], body: Body, atoms: Dict[str, Array],
             tau: Array, tau_count: Optional[Array] = None,
             mask: Optional[Array] = None) -> Array:
    """Relaxed K3 quantifier over the last axis of the atom arrays.

    ``atoms`` maps each atom to its per-member values in [0, 1]. Returns
    the K3 value in [0, 1] (true 1, unknown ½, false 0, up to the
    relaxation error).
    """
    atoms = {k: _clean(v, mask) for k, v in atoms.items()}
    v = k3_body(body, atoms, tau)
    name, _ = _quant_name(quant)
    if name == "forall":
        return k3_forall(v, tau, mask)
    if name == "exists":
        return k3_exists(v, tau, mask)
    tc = tau if tau_count is None else tau_count
    told_t, told_f = k3_told(v)
    L, U, D = _counts(told_t, told_f, mask)
    t, f = soft_count_sides(quant, L, U, D, tc, tau)
    # [true] + [not false], halved onto [0, 1]; L ≤ U in K3 so t ≤ 1 - f.
    return 0.5 * (t + (1.0 - f))


def belnap_quant(quant: Union[str, Tuple], body: Body, atoms: Dict[str, Pair],
                 tau: Array, tau_count: Optional[Array] = None,
                 mask: Optional[Array] = None) -> Pair:
    """Relaxed two-channel quantifier: returns (for, against)."""
    atoms = {k: (_clean(v[0], mask), _clean(v[1], mask)) for k, v in atoms.items()}
    f, a = belnap_body(body, atoms, tau)
    name, _ = _quant_name(quant)
    if name == "forall":
        return belnap_forall(f, a, tau, mask)
    if name == "exists":
        return belnap_exists(f, a, tau, mask)
    tc = tau if tau_count is None else tau_count
    L, U, D = _counts(f, a, mask)
    return soft_count_sides(quant, L, U, D, tc, tau)


# ---------------------------------------------------------------------------
# Staged gate and keep mask
# ---------------------------------------------------------------------------


def sigmoid_veto(h: Array, theta: Array, tau: Array) -> Array:
    """Hard-ish veto for training: sigmoid((h - θ) / τ). ½ at h = θ."""
    return sigmoid((jnp.asarray(h) - theta) / tau)


def hard_veto(h: Array, theta: Array) -> Array:
    """The veto with the threshold written out (inference): [h > θ]."""
    return (jnp.asarray(h) > theta).astype(jnp.result_type(float))


def presence(h_for: Array, h_against: Array, eps: float = 0.0) -> Array:
    """Boolean P = [max(H_for, H_against) > eps], with no gradient.

    A7: P is a presence bit, not the evidence value, and stays Boolean in
    the relaxed mode, so hard evidence of any strength (0.2 included)
    vetoes the defaults. Use this only on exact hard wires (eps = 0). When
    the hard scores are relaxed, pass the hard path's own Boolean bit to
    ``soft_gate(presence=...)`` instead: no eps separates a relaxed zero
    from weak genuine evidence.
    """
    p = (jnp.maximum(jnp.asarray(h_for), jnp.asarray(h_against)) > eps)
    return jax.lax.stop_gradient(p.astype(jnp.result_type(h_for, float)))


def soft_gate(h_for: Array, h_against: Array, s_for: Array, s_against: Array,
              tau: Array, w_for: Array = 1.0, w_against: Array = 1.0,
              veto: Optional[Array] = None, presence: Optional[Array] = None,
              presence_eps: float = 0.0) -> Dict[str, Array]:
    """Relaxed staged gate (A7): hard evidence first, then weighted defaults.

    Returns a dict with the same wires as ``cir_lower_gate/3``: ``for``,
    ``against``, ``show``, ``keep``, ``hard_conflict``, ``soft_conflict``,
    plus the default wires ``s_for``, ``s_against`` and the presence bit
    ``p``. ``veto`` (V in [0, 1], e.g. ``sigmoid_veto``) blocks defaults
    the way (1 - P) does, but is learnable.

    ``presence`` is the hard path's own Boolean bit (some hard evidence
    bears on the conclusion). Pass it whenever the hard scores are relaxed;
    without it P is computed from exact hard wires (``presence_eps``). The
    hard scores enter the readout and the conflict flag only where P = 1,
    so an absent hard score can't leak into either, and the default wires
    only where P = 0, so the readout's max is exact.
    """
    if presence is None:
        P = _presence(h_for, h_against, presence_eps)
    else:
        P = jax.lax.stop_gradient(
            (jnp.asarray(presence) > 0.5).astype(jnp.result_type(h_for, float)))
    on = P > 0.5
    H_for = jnp.where(on, h_for, 0.0)
    H_against = jnp.where(on, h_against, 0.0)
    open_ = 1.0 - P
    if veto is not None:
        open_ = open_ * (1.0 - veto)
    S_for = open_ * w_for * s_for
    S_against = open_ * w_against * s_against
    F = jnp.maximum(H_for, S_for)
    A = jnp.maximum(H_against, S_against)
    show = soft_and2(F, 1.0 - A, tau)
    keep = 1.0 - soft_and2(A, 1.0 - F, tau)
    return {
        "for": F,
        "against": A,
        "show": show,
        "keep": keep,
        "hard_conflict": soft_and2(H_for, H_against, tau),
        "soft_conflict": soft_and2(S_for, S_against, tau),
        "s_for": S_for,
        "s_against": S_against,
        "p": P,
    }


_presence = presence


def soft_keep_mask(h_for: Array, h_against: Array, s_for: Array, s_against: Array,
                   score: Array, tau: Array, w_for: Array = 1.0, w_against: Array = 1.0,
                   veto: Optional[Array] = None, mask: Optional[Array] = None,
                   presence: Optional[Array] = None,
                   presence_eps: float = 0.0) -> Dict[str, Array]:
    """The staged gate per candidate (last axis), gated scores and counts.

    ``gated = keep * score`` (the circuit's reglu(Keep, Score)), and
    ``kept``, ``shown``, ``hard_conflicts``, ``soft_conflicts`` are sums
    over unmasked candidates (padding is selected out, so it may hold any
    value). Rank on ``keep`` first, as in exact mode.
    """
    if mask is not None:
        vals = [h_for, h_against, s_for, s_against, score, mask]
        vals += [x for x in (veto, presence, w_for, w_against) if x is not None]
        shape = jnp.broadcast_shapes(*(jnp.shape(jnp.asarray(x)) for x in vals))
        h_for, h_against, s_for, s_against, score = (
            _clean(v, mask, shape) for v in (h_for, h_against, s_for, s_against, score))
        if veto is not None:
            veto = _clean(veto, mask, shape)
        if presence is not None:
            presence = _clean(presence, mask, shape)
        w_for = _clean(w_for, mask, shape)
        w_against = _clean(w_against, mask, shape)
    g = soft_gate(h_for, h_against, s_for, s_against, tau, w_for, w_against,
                  veto, presence, presence_eps)
    if mask is None:
        def sel(v):
            return v
    else:
        m = jnp.broadcast_to(jnp.asarray(mask, dtype=bool), jnp.shape(g["keep"]))

        def sel(v):
            return jnp.where(m, v, 0.0)
    keep = sel(g["keep"])
    return {
        "keep": keep,
        "gated": sel(g["keep"] * score),
        "kept": jnp.sum(keep, axis=-1),
        "shown": jnp.sum(sel(g["show"]), axis=-1),
        "hard_conflicts": jnp.sum(sel(g["hard_conflict"]), axis=-1),
        "soft_conflicts": jnp.sum(sel(g["soft_conflict"]), axis=-1),
        "gate": g,
    }


# ---------------------------------------------------------------------------
# Decoding
# ---------------------------------------------------------------------------


def context_mix(logits: Array, for_c: Array, against_c: Array,
                tau: Array = 1.0) -> Dict[str, Array]:
    """Training readout over contexts (A7, "Contexts gate which hard rules
    apply"): π = softmax(logits / τ) over the last axis, then
    Σ_c π_c · (for^c, against^c).

    ``for_c`` and ``against_c`` are each context's completed two-channel
    answer, shape (..., C); with exact rule tables they are 0/1 and carry
    no gradient, so the gradient reaches only the classifier's logits. The
    context weight multiplies the readout, never the evidence inside a
    context, and the blend is for the loss only: a blended (½, ½) can't
    say whether two contexts disagreed or one had a contradiction, so
    inference picks a context by its margin instead (``cir_lower_context_
    pick/4`` in exact mode). Returns ``for``, ``against`` and ``pi``.
    """
    z = jnp.asarray(logits) / tau
    pi = jax.nn.softmax(z, axis=-1)
    f = jnp.sum(pi * jnp.asarray(for_c), axis=-1)
    a = jnp.sum(pi * jnp.asarray(against_c), axis=-1)
    return {"for": f, "against": a, "pi": pi}
