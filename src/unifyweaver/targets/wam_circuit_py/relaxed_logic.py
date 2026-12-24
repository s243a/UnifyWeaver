# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Relaxed (trainable) three-valued logic for A7, run as circuits on JAX.

The rules are written in Prolog (``wam_circuit_relaxed.pl``) and exported as
real circuits to ``relaxed_rules.json``; this module runs them. It holds the
API, the broadcasting and the walk over a formula, but no arithmetic: every
sum, exponential and threshold below is an op of a circuit.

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

* ∨ / ∃ use log-mean-exp at temperature τ and ∧ / ∀ its dual:
  ``smax(x) = τ log((1/N) Σ exp(x_i / τ))`` and ``smin(x) = -smax(-x)``.
  Both stay inside [min x, max x] (so truth values and counts stay in
  range: ``soft_and2(0, 0) = 0``), are monotone in each input, and are
  within τ log N of the exact max / min, so the error vanishes as τ → 0.
  Each binary connective adds at most τ log 2. K3 ¬ is 1 - x and Belnap
  ¬ swaps the channels, both exact.
* Counting quantifiers keep the exact counts and soften only the
  threshold. L (members told true) and U (members not told false) come
  from the same split the circuit uses: in K3, told true is
  relu(2x - 1) and told false is relu(1 - 2x), exact on {0, ½, 1}; in
  Belnap they are the two channels. A comparison such as L ≥ K on
  integer counts becomes sigmoid((L - K + ½) / τ_c), so a count one step
  away from the threshold sits ½ / τ_c out on the sigmoid. τ_c is in
  member units; ``exactly`` combines its two sides with the soft ∧ / ∨
  at the truth temperature τ.
* The staged gate keeps the presence bit P = [some hard evidence]
  Boolean, as A7 requires: no learned score can reopen a conclusion that
  hard evidence has decided, and the soft inputs get exactly zero
  gradient where P = 1. When the hard scores are themselves relaxed, the
  hard path passes its own Boolean bit (``presence=``); the hard scores
  count only where P = 1. Defaults are S = (1 - P) · (1 - V) · w · soft,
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
and ``grad``. The circuits compute in ``float32_ftz`` whatever the inputs'
type, so counts are exact up to 2^24 members and a larger domain is refused.

Errors. A circuit never puts a NaN on a wire: a non-finite operand, a zero
temperature or a context mix over no contexts ends in an ``eval_error``.
``run_rule`` returns it. The functions here, which have no other channel under
``jit``, give NaN for exactly the batch elements whose circuit failed, so a
failure can't pass as a truth value of 0. Padding and scores that a rule does
not read (hard scores where P = 0, defaults where P = 1) can hold anything.
"""

from __future__ import annotations

import functools
import json
import math
import re
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

try:
    from .real_circuit import check_real_circuit, trace

    HAVE_NUMPY = True
except ImportError:  # pragma: no cover
    HAVE_NUMPY = False

try:
    import jax
    import jax.numpy as jnp

    HAVE_JAX = HAVE_NUMPY
except ImportError:  # pragma: no cover
    HAVE_JAX = False
    jax = None  # type: ignore
    jnp = None  # type: ignore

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
# Running a rule
# ---------------------------------------------------------------------------

RULES_FILE = Path(__file__).with_name("relaxed_rules.json")
MAX_MEMBERS = 2**24  # float32 counts are exact up to here


@functools.lru_cache(maxsize=None)
def _rules() -> Dict[str, Any]:
    rules = json.loads(RULES_FILE.read_text(encoding="utf-8"))
    for circuit in rules.values():
        check_real_circuit(circuit)
    return rules


@functools.lru_cache(maxsize=None)
def _program(name: str) -> Tuple[Any, Any]:
    """The rule for one batch element, and compiled for a flat batch. Without
    the compiled form a call outside jit would go through a rule's many small
    status checks one XLA call at a time."""
    circuit = _rules()[name]

    def one(arrays):
        outs, op, cause = trace(circuit, arrays, jnp)
        return {k: v for k, (v, _) in outs.items()}, op, cause

    return one, jax.jit(jax.vmap(one))


def run_rule(name: str, **inputs: Array) -> Tuple[Dict[str, Array], Array, Array]:
    """Run one rule's circuit over a batch: ``(outputs, op, cause)``.

    A vector input of the circuit takes its last axis as the members; every
    other axis is batch, and all inputs broadcast. ``op`` is the number of the
    op that failed in each batch element, or -1, and ``cause`` its code
    (``real_circuit.CAUSES``). The outputs of a failed element are 0.
    """
    _require_jax()
    circuit = _rules()[name]
    members, batch, arrays = (), (), {}
    for w in circuit["inputs"]:
        v = jnp.asarray(inputs[w["name"]])
        v = v.astype(bool if w["kind"] == "bit" else jnp.float32)
        if w["size"] is not None:
            v = v if v.ndim else v[None]
            members = jnp.broadcast_shapes(members, v.shape[-1:])
            batch = jnp.broadcast_shapes(batch, v.shape[:-1])
        else:
            batch = jnp.broadcast_shapes(batch, v.shape)
        arrays[w["name"]] = v
    if members and members[0] > MAX_MEMBERS:
        raise ValueError(f"{name}: {members[0]} members, at most {MAX_MEMBERS}")
    flat = {}
    for w in circuit["inputs"]:
        core = () if w["size"] is None else members
        v = jnp.broadcast_to(arrays[w["name"]], batch + core)
        flat[w["name"]] = v.reshape((math.prod(batch),) + core)
    one, run = _program(name)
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
    return True if mask is None else mask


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


def _quant_name(quant: Union[str, Tuple]) -> Tuple[str, Optional[int]]:
    if isinstance(quant, str):
        q = parse_term(quant)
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
    return _apply("context_mix", logits=logits, for_c=for_c, against_c=against_c,
                  tau=tau)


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


def decode_gate(g: Dict[str, Array], i: Any = ()) -> str:
    """'action/basis' as ``gate_ref/3`` names them, thresholds at ½.

    The basis is hard when the gate's own presence bit ``g['p']`` is set
    (after the conflict flags), not when the raw hard scores look large:
    with an explicit absent bit, the decision was made by the defaults.
    """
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
    elif bit("p"):
        basis = "hard"
    elif action == "keep" and not bit("for"):
        basis = "unknown"
    else:
        basis = "soft"
    return f"{action}/{basis}"
