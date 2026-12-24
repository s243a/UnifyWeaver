# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""The relaxed A7 logic run as real circuits: opt-in, checked, float32.

The same functions as ``relaxed_logic`` (which stays the default and the fast
one), from rules written once in Prolog (``wam_circuit_relaxed.pl``) and
exported to ``relaxed_rules.json``. This module runs the circuits; it holds the
API, the broadcasting and the walk over a formula, but no arithmetic. What the
rules mean and their error against the exact circuits is in ``relaxed_logic``.
To use it, import the functions from here instead.

What differs from ``relaxed_logic``:

* **Arithmetic** is ``float32_ftz`` whatever the inputs' type, also for float64
  arrays. A domain has at most 2^24 members, so counts stay exact.
* **Errors.** A non-finite operand (a logit of -inf included), a zero
  temperature or a context mix over no contexts is an ``eval_error``, never a
  value. ``run_rule`` and ``run_circuit`` are the checked API: they return the
  failing op and its cause for each batch element, also under ``jit``, and take
  only Boolean arrays for bits. Training should test that status. The other
  functions have the return types of ``relaxed_logic``, so there a failed batch
  element is NaN, and the elements around it are what they would be without it.
  Don't reduce their results with a function that skips NaN.
* **What is not read may hold anything:** padding, hard scores where P = 0 and
  defaults where P = 1. The gate's wires are 0 in the padding.
* **Coercion.** For the callers' convenience these functions, like
  ``relaxed_logic``, turn a numeric ``mask`` into bits by "not 0" and a numeric
  ``presence`` by "> 1/2".
* **Cost.** Slower to compile and to run, see section 2.7 of
  ``docs/proposals/WAM_CIRCUIT_EXP_LOG_PROPOSAL.md``.
"""

from __future__ import annotations

import functools
import json
import math
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple, Union

from .real_circuit import check_real_circuit, trace
from .relaxed_logic import (  # noqa: F401  (the rest of the shared API)
    HAVE_JAX, K3_FALSE, K3_TRUE, K3_UNKNOWN, Array, Body, Pair, _clean, _quant_name,
    _require_jax, body_atoms, body_connectives, decode_belnap, decode_gate, decode_k3,
    is_counting, parse_term,
)  # fmt: skip

if HAVE_JAX:
    import jax
    import jax.numpy as jnp

# ---------------------------------------------------------------------------
# Running a rule
# ---------------------------------------------------------------------------

RULES_FILE = Path(__file__).with_name("relaxed_rules.json")


@functools.lru_cache(maxsize=None)
def _rules() -> Dict[str, Any]:
    rules = json.loads(RULES_FILE.read_text(encoding="utf-8"))
    for circuit in rules.values():
        check_real_circuit(circuit)
    return rules


def _program(circuit: Mapping[str, Any]) -> Tuple[Any, Any]:
    """The circuit for one batch element, and compiled for a flat batch.
    Without the compiled form a call outside jit would go through the many
    small checks one XLA call at a time."""
    def one(arrays):
        outs, op, cause = trace(circuit, arrays, jnp)
        return {k: v for k, (v, _) in outs.items()}, op, cause

    return one, jax.jit(jax.vmap(one))


@functools.lru_cache(maxsize=None)
def _rule_program(name: str) -> Tuple[Any, Any]:
    return _program(_rules()[name])


def run_rule(name: str, **inputs: Array) -> Tuple[Dict[str, Array], Array, Array]:
    """Run one rule of ``relaxed_rules.json``: see ``run_circuit``."""
    _require_jax()
    return _run(name, _rules()[name], _rule_program(name), inputs)


def run_circuit(circuit: Mapping[str, Any], **inputs: Array) -> Tuple[Dict[str, Array], Array, Array]:
    """Run a real circuit over a batch: ``(outputs, op, cause)``.

    For a whole formula, export ``relaxed_quant/4``'s circuit with
    ``cir_real_to_json/2``. Call it inside ``jit``: outside, it compiles anew at
    every call. All vector inputs of the circuit take their last
    axis as the members; every other axis is batch, and all inputs broadcast.

    ``op`` is the number of the op that failed in each batch element, or -1,
    and ``cause`` its code (``real_circuit.CAUSES``). The outputs of a failed
    element are 0 and mean nothing, so test ``op`` before using them. An
    element's failure doesn't touch the others. Bits must be Boolean arrays: a
    number is a TypeError, since 2 or NaN would otherwise become a 1.
    """
    _require_jax()
    check_real_circuit(circuit)
    return _run("circuit", circuit, _program(circuit), inputs)


def _run(name: str, circuit: Mapping[str, Any], program: Tuple[Any, Any],
         inputs: Mapping[str, Array]) -> Tuple[Dict[str, Array], Array, Array]:
    members, batch, arrays = (), (), {}
    for w in circuit["inputs"]:
        v = jnp.asarray(inputs[w["name"]])
        if w["kind"] == "real":
            v = v.astype(jnp.float32)
        elif v.dtype != bool:
            raise TypeError(f"{name}: {w['name']!r} must be a Boolean array, not {v.dtype}")
        if w["size"] is not None:
            v = v if v.ndim else v[None]
            members = jnp.broadcast_shapes(members, v.shape[-1:])
            batch = jnp.broadcast_shapes(batch, v.shape[:-1])
        else:
            batch = jnp.broadcast_shapes(batch, v.shape)
        arrays[w["name"]] = v
    flat = {}
    for w in circuit["inputs"]:
        core = () if w["size"] is None else members
        v = jnp.broadcast_to(arrays[w["name"]], batch + core)
        flat[w["name"]] = v.reshape((math.prod(batch),) + core)
    one, run = program
    if 0 in batch:  # vmap refuses an empty batch
        shapes = jax.eval_shape(one, {k: jax.ShapeDtypeStruct(v.shape[1:], v.dtype)
                                      for k, v in flat.items()})
        done = jax.tree_util.tree_map(lambda v: jnp.zeros((0,) + v.shape, v.dtype), shapes)
    else:
        done = run(flat)
    return jax.tree_util.tree_map(lambda v: v.reshape(batch + v.shape[1:]), done)


def _apply(name: str, **inputs: Array) -> Dict[str, Array]:
    """``run_rule`` with NaN in every output of a failed batch element."""
    outs, op, _ = run_rule(name, **inputs)
    return {k: jnp.where(op[(...,) + (None,) * (v.ndim - op.ndim)] < 0, v, jnp.nan)
            for k, v in outs.items()}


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
    return _apply("soft_max", x=x, m=_all(mask), tau=tau, empty=empty)["y"]


def soft_min(x: Array, tau: Array, mask: Optional[Array] = None,
             empty: float = 1.0) -> Array:
    """The dual, -soft_max(-x): in [min x, max x], at most τ log n above min."""
    return _apply("soft_min", x=x, m=_all(mask), tau=tau, empty=empty)["y"]


def _all(mask: Optional[Array]) -> Array:
    return True if mask is None else jnp.asarray(mask, dtype=bool)


def soft_or2(a: Array, b: Array, tau: Array) -> Array:
    """Two-argument log-mean-exp: in [min, max], at most τ log 2 below max."""
    return _apply("soft_or", a=a, b=b, tau=tau)["y"]


def soft_and2(a: Array, b: Array, tau: Array) -> Array:
    """Two-argument dual: in [min, max], at most τ log 2 above min."""
    return _apply("soft_and", a=a, b=b, tau=tau)["y"]


def soft_not(a: Array) -> Array:
    """K3 ¬: 1 - a. (Belnap ¬ swaps the channels.)"""
    return _apply("soft_not", a=a)["y"]


# ---------------------------------------------------------------------------
# Bodies (per-member formulas over atoms)
# ---------------------------------------------------------------------------

def k3_body(body: Body, atoms: Dict[str, Array], tau: Array) -> Array:
    """Relaxed K3 value of a body per member (values in [0, 1])."""
    if isinstance(body, str):
        return jnp.asarray(atoms[body])
    op = body[0]
    if op == "not":
        return soft_not(k3_body(body[1], atoms, tau))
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
    sides = {"l": L, "u": U, "tau_c": tau_c}
    if name == "most":
        out = _apply("most", d=D, **sides)
    elif name in ("at_least", "at_most"):
        out = _apply(name, k=k, **sides)
    elif name == "exactly":
        out = _apply("exactly", k=k, tau=tau_c if tau is None else tau, **sides)
    else:
        raise ValueError(f"unknown counting quantifier: {quant}")
    return out["t"], out["f"]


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
    atoms = {k: _clean(v, mask) for k, v in atoms.items()}
    v = k3_body(body, atoms, tau)
    name, _ = _quant_name(quant)
    if name == "forall":
        return k3_forall(v, tau, mask)
    if name == "exists":
        return k3_exists(v, tau, mask)
    tc = tau if tau_count is None else tau_count
    n = _apply("k3_tally", x=v, m=_all(mask))
    t, f = soft_count_sides(quant, n["l"], n["u"], n["d"], tc, tau)
    # [true] + [not false], halved onto [0, 1]; L ≤ U in K3 so t ≤ 1 - f.
    return _apply("k3_join", t=t, f=f)["y"]


def belnap_quant(quant: Union[str, Tuple], body: Body, atoms: Dict[str, Pair],
                 tau: Array, tau_count: Optional[Array] = None,
                 mask: Optional[Array] = None) -> Pair:
    """Relaxed two-channel quantifier: returns (for, against)."""
    _require_jax()
    if isinstance(body, str) and "(" in body:
        body = parse_term(body)
    atoms = {k: (_clean(v[0], mask), _clean(v[1], mask)) for k, v in atoms.items()}
    f, a = belnap_body(body, atoms, tau)
    name, _ = _quant_name(quant)
    if name == "forall":
        return belnap_forall(f, a, tau, mask)
    if name == "exists":
        return belnap_exists(f, a, tau, mask)
    tc = tau if tau_count is None else tau_count
    n = _apply("belnap_tally", **{"for": f, "against": a}, m=_all(mask))
    return soft_count_sides(quant, n["l"], n["u"], n["d"], tc, tau)


# ---------------------------------------------------------------------------
# Staged gate and keep mask
# ---------------------------------------------------------------------------


def sigmoid_veto(h: Array, theta: Array, tau: Array) -> Array:
    """Hard-ish veto for training: sigmoid((h - θ) / τ). ½ at h = θ."""
    return _apply("sigmoid_veto", h=h, theta=theta, tau=tau)["y"]


def hard_veto(h: Array, theta: Array) -> Array:
    """The veto with the threshold written out (inference): [h > θ]."""
    return _apply("hard_veto", h=h, theta=theta)["y"]


def presence(h_for: Array, h_against: Array, eps: float = 0.0) -> Array:
    """Boolean P = [max(H_for, H_against) > eps], with no gradient.

    A7: P is a presence bit, not the evidence value, and stays Boolean in
    the relaxed mode, so hard evidence of any strength (0.2 included)
    vetoes the defaults. Use this only on exact hard wires (eps = 0). When
    the hard scores are relaxed, pass the hard path's own Boolean bit to
    ``soft_gate(presence=...)`` instead: no eps separates a relaxed zero
    from weak genuine evidence.
    """
    return _apply("presence", hf=h_for, ha=h_against, eps=eps)["y"]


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
    scores = dict(hf=h_for, ha=h_against, sf=s_for, sa=s_against, wf=w_for,
                  wa=w_against, v=0.0 if veto is None else veto, tau=tau)
    if presence is None:
        g = _apply("gate_exact_hard", eps=presence_eps, **scores)
    else:
        g = _apply("gate", p=jnp.asarray(presence) > 0.5, **scores)
    g["p"] = g.pop("present")
    return g


def soft_keep_mask(h_for: Array, h_against: Array, s_for: Array, s_against: Array,
                   score: Array, tau: Array, w_for: Array = 1.0, w_against: Array = 1.0,
                   veto: Optional[Array] = None, mask: Optional[Array] = None,
                   presence: Optional[Array] = None,
                   presence_eps: float = 0.0) -> Dict[str, Array]:
    """The staged gate per candidate (last axis), gated scores and counts.

    ``gated = keep * score`` (the circuit's reglu(Keep, Score)), and
    ``kept``, ``shown``, ``hard_conflicts``, ``soft_conflicts`` are sums
    over unmasked candidates (padding is never read, so it may hold any
    value; every wire is 0 there). Rank on ``keep`` first, as in exact mode.
    """
    scores = dict(hf=h_for, ha=h_against, sf=s_for, sa=s_against, wf=w_for,
                  wa=w_against, v=0.0 if veto is None else veto, score=score,
                  m=_all(mask), tau=tau)
    if presence is None:
        g = _apply("keep_mask_exact_hard", eps=presence_eps, **scores)
    else:
        g = _apply("keep_mask", p=jnp.asarray(presence) > 0.5, **scores)
    out = {k: g.pop(k) for k in ("gated", "kept", "shown", "hard_conflicts",
                                 "soft_conflicts")}
    g["p"] = g.pop("present")
    return {"keep": g["keep"], **out, "gate": g}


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

    The accuracy limits hold for logits in [-8, 8]. The logits are divided by
    τ first, so a large common shift loses their gaps: center them before the
    call if they can be large.
    """
    return _apply("context_mix", logits=logits, for_c=for_c, against_c=against_c,
                  tau=tau)
