# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Relaxed (trainable) three-valued logic for A7, in JAX.

Exact mode stays in the Prolog lowering (``wam_circuit_quantifiers``,
``wam_circuit_gates``) and the exact backends. This module is the relaxed
mode the proposal describes for training (A7, "Relaxation for training"):
the same quantifiers, counts and staged gate on real values in [0, 1],
with a temperature τ, so gradients reach the inputs and the default
weights. As τ goes to zero every function here gives the exact answer on
the exact inputs; ``tests/test_wam_circuit_relaxed_logic.py`` checks that
against the parity dumps of the exact circuits.

Encodings (unscaled, unlike the exact circuits' integer K3 codes):

* K3, one value per statement: false 0, unknown ½, true 1
  (the exact circuits use the codes 0, 1, 2; divide by 2).
* Belnap (two channels), a pair (for, against), each in [0, 1]:
  true (1, 0), false (0, 1), unknown (0, 0), both (1, 1).

Relaxations:

* ∧ / ∀ use softmin and ∨ / ∃ use log-sum-exp at temperature τ:
  ``smax(x) = τ log Σ exp(x_i / τ)`` and ``smin(x) = -smax(-x)``.
  Over N values the error is at most τ log N (it overshoots max and
  undershoots min), so it vanishes as τ → 0. Each binary connective adds
  at most τ log 2. K3 ¬ is 1 - x and Belnap ¬ swaps the channels, both
  exact.
* Counting quantifiers keep the exact counts and soften only the
  threshold. L (members told true) and U (members not told false) come
  from the same split the circuit uses: in K3, told true is
  relu(2x - 1) and told false is relu(1 - 2x), exact on {0, ½, 1}; in
  Belnap they are the two channels. A comparison such as L ≥ K on
  integer counts becomes sigmoid((L - K + ½) / τ_c), so a count one step
  away from the threshold sits ½ / τ_c out on the sigmoid. ``exactly``
  combines two such sides with the soft ∧ / ∨.
* The staged gate keeps the presence bit P = [some hard evidence]
  Boolean, as A7 requires: no learned score can reopen a conclusion that
  hard evidence has decided, and the soft inputs get exactly zero
  gradient where P = 1. Defaults are S = (1 - P) · (1 - V) · w · soft,
  with learnable weights w (1 in exact mode) and an optional hard-ish
  veto V = sigmoid((h - θ) / τ) (A7, "Hard-ish rules for training"). The
  readout is the exact max of the hard and default wires, which is exact
  and differentiable here because P makes them disjoint: when P = 1 the
  default is 0 and when P = 0 the hard wires are 0. show, keep and the
  conflict flags use the soft connectives.

The sigmoid veto stays at ½ at h = θ however small τ gets, so inference
writes the threshold out (``hard_veto``), as A7 says. Masks let one
batch hold domains of different sizes (padding is ignored, and an empty
domain gives the quantifier's identity).

All functions are pure ``jax.numpy`` and work under ``jit``, ``vmap``
and ``grad``. Inputs in float32 are fine for the domains the tests use;
pass float64 arrays (with ``jax_enable_x64``) for very large counts.
"""

from __future__ import annotations

import re
from typing import Any, Dict, Optional, Tuple, Union

try:
    import jax
    import jax.numpy as jnp
    from jax.nn import sigmoid
    from jax.scipy.special import logsumexp

    HAVE_JAX = True
except ImportError:  # pragma: no cover
    HAVE_JAX = False
    jax = None  # type: ignore
    jnp = None  # type: ignore
    sigmoid = None  # type: ignore
    logsumexp = None  # type: ignore

Array = Any
Pair = Tuple[Array, Array]
Body = Union[str, Tuple]

K3_FALSE, K3_UNKNOWN, K3_TRUE = 0.0, 0.5, 1.0


def _require_jax() -> None:
    if not HAVE_JAX:
        raise ImportError(
            "jax is required for the relaxed logic; install with "
            "`pip install 'jax[cpu]'`"
        )


# ---------------------------------------------------------------------------
# Soft max / min
# ---------------------------------------------------------------------------


def soft_max(x: Array, tau: Array, mask: Optional[Array] = None,
             empty: float = 0.0) -> Array:
    """τ log Σ exp(x / τ) over the last axis; ``empty`` where no member is
    unmasked (or the axis has length 0).

    Overshoots the true max by at most τ log N (N = unmasked members).
    """
    _require_jax()
    x = jnp.asarray(x)
    if x.shape[-1] == 0:
        return jnp.full(x.shape[:-1], empty, dtype=jnp.result_type(x, float))
    z = x / tau
    if mask is None:
        return tau * logsumexp(z, axis=-1)
    m = jnp.broadcast_to(jnp.asarray(mask, dtype=bool), z.shape)
    any_m = jnp.any(m, axis=-1)
    # All-masked rows take `empty`; give them finite logits meanwhile so
    # neither the value nor the gradient sees inf - inf.
    zz = jnp.where(m, z, -jnp.inf)
    zz = jnp.where(any_m[..., None], zz, 0.0)
    out = tau * logsumexp(zz, axis=-1)
    return jnp.where(any_m, out, jnp.asarray(empty, dtype=out.dtype))


def soft_min(x: Array, tau: Array, mask: Optional[Array] = None,
             empty: float = 1.0) -> Array:
    """Softmin: -soft_max(-x); undershoots the true min by at most τ log N."""
    return -soft_max(-jnp.asarray(x), tau, mask=mask, empty=-empty)


def soft_or2(a: Array, b: Array, tau: Array) -> Array:
    """Two-argument log-sum-exp: max(a, b) + at most τ log 2."""
    _require_jax()
    return tau * jnp.logaddexp(jnp.asarray(a) / tau, jnp.asarray(b) / tau)


def soft_and2(a: Array, b: Array, tau: Array) -> Array:
    """Two-argument softmin: min(a, b) - at most τ log 2."""
    return -soft_or2(-jnp.asarray(a), -jnp.asarray(b), tau)


# ---------------------------------------------------------------------------
# Bodies (per-member formulas over atoms)
# ---------------------------------------------------------------------------

_TOKEN = re.compile(r"\s*([A-Za-z_][A-Za-z0-9_]*|\(|\)|,|\d+)")


def parse_term(text: str) -> Body:
    """Parse a Prolog term string such as ``or(not(p),and(p,q))``.

    Returns an atom name (str) or a tuple ``(functor, arg1, ...)``; integer
    arguments become ``int``. Only what the A7 bodies and quantifiers use.
    """
    tokens = _TOKEN.findall(text)
    if "".join(tokens) != re.sub(r"\s+", "", text):
        raise ValueError(f"cannot parse term: {text!r}")
    pos = 0

    def term() -> Any:
        nonlocal pos
        tok = tokens[pos]
        pos += 1
        if tok.isdigit():
            return int(tok)
        if pos < len(tokens) and tokens[pos] == "(":
            pos += 1
            args = [term()]
            while tokens[pos] == ",":
                pos += 1
                args.append(term())
            if tokens[pos] != ")":
                raise ValueError(f"cannot parse term: {text!r}")
            pos += 1
            return (tok, *args)
        return tok

    try:
        out = term()
    except IndexError:
        raise ValueError(f"cannot parse term: {text!r}") from None
    if pos != len(tokens):
        raise ValueError(f"cannot parse term: {text!r}")
    return out


def body_atoms(body: Body) -> list:
    """Atom names of a body, in first-seen order."""
    if isinstance(body, str):
        return [body]
    out: list = []
    for arg in body[1:]:
        for a in body_atoms(arg):
            if a not in out:
                out.append(a)
    return out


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


def body_connectives(body: Body) -> int:
    """Binary connectives on the deepest path (each adds at most τ log 2)."""
    if isinstance(body, str):
        return 0
    if body[0] == "not":
        return body_connectives(body[1])
    return 1 + max(body_connectives(body[1]), body_connectives(body[2]))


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


def _quant_name(quant: Union[str, Tuple]) -> Tuple[str, Optional[int]]:
    if isinstance(quant, str):
        q = parse_term(quant)
    else:
        q = quant
    if isinstance(q, str):
        return q, None
    return q[0], int(q[1])


def soft_count_sides(quant: Union[str, Tuple], L: Array, U: Array, D: Array,
                     tau_c: Array) -> Pair:
    """Soft (told true, told false) of a counting quantifier from L and U.

    Integer thresholds, each side softened to sigmoid((margin ± ½) / τ_c):
      at_least(K): true when L ≥ K, false when U < K
      at_most(K):  true when U ≤ K, false when L > K
      exactly(K):  both at_least and at_most (soft ∧ for true, soft ∨ for
                   false, at temperature τ_c)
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
        return soft_and2(t1, t2, tau_c), soft_or2(f1, f2, tau_c)
    raise ValueError(f"unknown counting quantifier: {quant}")


def _counts(told_t: Array, told_f: Array, mask: Optional[Array]) -> Tuple[Array, Array, Array]:
    if mask is None:
        D = jnp.asarray(float(told_t.shape[-1]))
        L = jnp.sum(told_t, axis=-1)
        U = D - jnp.sum(told_f, axis=-1)
        return L, U, D
    m = jnp.asarray(mask, dtype=told_t.dtype)
    D = jnp.sum(m, axis=-1)
    return jnp.sum(m * told_t, axis=-1), D - jnp.sum(m * told_f, axis=-1), D


def is_counting(quant: Union[str, Tuple]) -> bool:
    return _quant_name(quant)[0] in ("at_least", "at_most", "exactly", "most")


def k3_quant(quant: Union[str, Tuple], body: Body, atoms: Dict[str, Array],
             tau: Array, tau_count: Optional[Array] = None,
             mask: Optional[Array] = None) -> Array:
    """Relaxed K3 quantifier over the last axis of the atom arrays.

    ``atoms`` maps each atom to its per-member values in [0, 1]. Returns
    the K3 value in [0, 1] (true 1, unknown ½, false 0, up to the
    relaxation error).
    """
    _require_jax()
    if isinstance(body, str) and "(" in body:
        body = parse_term(body)
    v = k3_body(body, atoms, tau)
    name, _ = _quant_name(quant)
    if name == "forall":
        return k3_forall(v, tau, mask)
    if name == "exists":
        return k3_exists(v, tau, mask)
    tc = tau if tau_count is None else tau_count
    told_t, told_f = k3_told(v)
    L, U, D = _counts(told_t, told_f, mask)
    t, f = soft_count_sides(quant, L, U, D, tc)
    # [true] + [not false], halved onto [0, 1]; L ≤ U in K3 so t ≤ 1 - f.
    return 0.5 * (t + (1.0 - f))


def belnap_quant(quant: Union[str, Tuple], body: Body, atoms: Dict[str, Pair],
                 tau: Array, tau_count: Optional[Array] = None,
                 mask: Optional[Array] = None) -> Pair:
    """Relaxed two-channel quantifier: returns (for, against)."""
    _require_jax()
    if isinstance(body, str) and "(" in body:
        body = parse_term(body)
    f, a = belnap_body(body, atoms, tau)
    name, _ = _quant_name(quant)
    if name == "forall":
        return belnap_forall(f, a, tau, mask)
    if name == "exists":
        return belnap_exists(f, a, tau, mask)
    tc = tau if tau_count is None else tau_count
    L, U, D = _counts(f, a, mask)
    return soft_count_sides(quant, L, U, D, tc)


# ---------------------------------------------------------------------------
# Staged gate and keep mask
# ---------------------------------------------------------------------------


def sigmoid_veto(h: Array, theta: Array, tau: Array) -> Array:
    """Hard-ish veto for training: sigmoid((h - θ) / τ). ½ at h = θ."""
    _require_jax()
    return sigmoid((jnp.asarray(h) - theta) / tau)


def hard_veto(h: Array, theta: Array) -> Array:
    """The veto with the threshold written out (inference): [h > θ]."""
    _require_jax()
    return (jnp.asarray(h) > theta).astype(jnp.result_type(float))


def presence(h_for: Array, h_against: Array, eps: float = 0.0) -> Array:
    """Boolean P = [max(H_for, H_against) > eps], with no gradient.

    A7: P is a presence bit, not the evidence value, and stays Boolean in
    the relaxed mode, so hard evidence of any strength vetoes the
    defaults. Raise ``eps`` above the relaxation error when the hard wires
    come from relaxed quantifiers whose zero is only approximate.
    """
    p = (jnp.maximum(jnp.asarray(h_for), jnp.asarray(h_against)) > eps)
    return jax.lax.stop_gradient(p.astype(jnp.result_type(h_for, float)))


def soft_gate(h_for: Array, h_against: Array, s_for: Array, s_against: Array,
              tau: Array, w_for: Array = 1.0, w_against: Array = 1.0,
              veto: Optional[Array] = None, presence_eps: float = 0.0) -> Dict[str, Array]:
    """Relaxed staged gate (A7): hard evidence first, then weighted defaults.

    Returns a dict with the same wires as ``cir_lower_gate/3``: ``for``,
    ``against``, ``show``, ``keep``, ``hard_conflict``, ``soft_conflict``,
    plus the default wires ``s_for``, ``s_against`` and the presence bit
    ``p``. ``veto`` (V in [0, 1], e.g. ``sigmoid_veto``) blocks defaults
    the way (1 - P) does, but is learnable.
    """
    _require_jax()
    P = presence(h_for, h_against, presence_eps)
    open_ = 1.0 - P
    if veto is not None:
        open_ = open_ * (1.0 - veto)
    S_for = open_ * w_for * s_for
    S_against = open_ * w_against * s_against
    F = jnp.maximum(h_for, S_for)
    A = jnp.maximum(h_against, S_against)
    show = soft_and2(F, 1.0 - A, tau)
    keep = 1.0 - soft_and2(A, 1.0 - F, tau)
    return {
        "for": F,
        "against": A,
        "show": show,
        "keep": keep,
        "hard_conflict": soft_and2(h_for, h_against, tau),
        "soft_conflict": soft_and2(S_for, S_against, tau),
        "s_for": S_for,
        "s_against": S_against,
        "p": P,
    }


def soft_keep_mask(h_for: Array, h_against: Array, s_for: Array, s_against: Array,
                   score: Array, tau: Array, w_for: Array = 1.0, w_against: Array = 1.0,
                   veto: Optional[Array] = None, mask: Optional[Array] = None,
                   presence_eps: float = 0.0) -> Dict[str, Array]:
    """The staged gate per candidate (last axis), gated scores and counts.

    ``gated = keep * score`` (the circuit's reglu(Keep, Score)), and
    ``kept``, ``shown``, ``hard_conflicts``, ``soft_conflicts`` are sums
    over unmasked candidates. Rank on ``keep`` first, as in exact mode.
    """
    g = soft_gate(h_for, h_against, s_for, s_against, tau, w_for, w_against,
                  veto, presence_eps)
    m = 1.0 if mask is None else jnp.asarray(mask, dtype=g["keep"].dtype)
    gated = g["keep"] * score * m
    return {
        "keep": g["keep"] * m,
        "gated": gated,
        "kept": jnp.sum(g["keep"] * m, axis=-1),
        "shown": jnp.sum(g["show"] * m, axis=-1),
        "hard_conflicts": jnp.sum(g["hard_conflict"] * m, axis=-1),
        "soft_conflicts": jnp.sum(g["soft_conflict"] * m, axis=-1),
        "gate": g,
    }


# ---------------------------------------------------------------------------
# Decoding
# ---------------------------------------------------------------------------


def decode_k3(x: float) -> str:
    """Nearest of false 0, unknown ½, true 1."""
    x = float(x)
    if x < 0.25:
        return "false"
    if x > 0.75:
        return "true"
    return "unknown"


def decode_belnap(f: float, a: float) -> str:
    tf, ta = float(f) > 0.5, float(a) > 0.5
    return {(True, False): "true", (False, True): "false",
            (False, False): "unknown", (True, True): "both"}[(tf, ta)]


def decode_gate(g: Dict[str, Array], h_for: float, h_against: float,
                i: Any = ()) -> str:
    """'action/basis' as ``gate_ref/3`` names them, thresholds at ½."""
    def bit(k):
        return float(jnp.asarray(g[k])[i]) > 0.5

    if bit("show"):
        action = "show"
    elif bit("keep"):
        action = "keep"
    else:
        action = "prune"
    if bit("hard_conflict"):
        basis = "hard_conflict"
    elif bit("soft_conflict"):
        basis = "soft_conflict"
    elif float(h_for) > 0.5 or float(h_against) > 0.5:
        basis = "hard"
    elif action == "keep" and not bit("for"):
        basis = "unknown"
    else:
        basis = "soft"
    return f"{action}/{basis}"
