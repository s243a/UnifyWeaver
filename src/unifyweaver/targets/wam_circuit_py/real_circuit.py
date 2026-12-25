# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Real-valued circuits (exp, log and friends) on NumPy and JAX.

Runs the JSON export of ``wam_circuit_real.pl``, which holds the
definitions, the status rules and the tolerances (step 2 of
``docs/proposals/WAM_CIRCUIT_EXP_LOG_PROPOSAL.md``). The exact evaluators
are untouched and refuse these ops; this module refuses the exact ones.

One function, ``trace``, evaluates a circuit with either array library, in
float32 throughout. With ``jax.numpy`` it has no Python branch on a traced
value, so it works under ``jit``, ``vmap`` and ``grad``:

* each wire is a pair (value, valid). An inactive lane has value 0 and
  valid False;
* operands of inactive or failing lanes are replaced by a harmless number
  before the op runs, so no NaN reaches a wire or a gradient;
* the first failing op latches ``(op, cause)``; later ops can't replace it;
* the arithmetic is ``float32_ftz``, not IEEE float32 with its subnormals:
  a subnormal operand counts as 0, and a result is 0 when, rounded to 24
  bits with no lower limit on the exponent, it is below 2^-126. Explicit
  selects do this, so NumPy (which keeps subnormals) and XLA on CPU (which
  flushes) agree.

Gradients: an active, successful op has the derivative of its function where
that fits in float32, except that a flushed value passes its gradient straight
through (the derivative of the unflushed function, not of the flush). After an
eval_error the gradient means nothing and may not be finite.

The composites are computed from the primitives by the stable forms of the
proposal's section 4, not by library versions such as ``jax.nn.sigmoid``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, NamedTuple, Optional, Tuple, Union

import numpy as np

TINY = np.float32(2.0**-126)  # smallest normal float32
ARITHMETIC = "float32_ftz"

# Largest float32 input that does not overflow (same as real_limit/2).
LIMITS = {
    "exp": np.float32(88.72283172607422),
    "expm1": np.float32(88.72283172607422),
    "exp2": np.float32(127.99999237060547),
}

Size = Union[int, str, None]  # lanes of a wire: a count, a named size, or scalar

_SIZE_NAME = re.compile(r"[a-z][a-z0-9_]*", re.ASCII)  # as lane_count/1 in the spec
MAX_MEMBERS = 2**24  # of a reduction: member_limit/1 in the spec

OK = 0
CAUSES = {
    1: "invalid_operand",
    2: "non_finite",
    3: "domain",
    4: "overflow",
    5: "empty",
    # Not in the spec: a backend produced a non-finite value where the spec
    # has a finite one. Never expected; it would show as a parity failure.
    6: "backend_non_finite",
}

ARITY = {
    "add": 2, "sub": 2, "mul": 2, "div": 2, "min": 2, "max": 2,
    "neg": 1, "abs": 1, "floor": 1,
    "exp": 1, "log": 1, "exp2": 1, "log2": 1, "log1p": 1, "expm1": 1,
    "sigmoid": 1, "softplus": 1, "logit": 1, "logaddexp": 2,
}  # fmt: skip
_ARITHMETIC = ("add", "sub", "mul", "div", "min", "max", "neg", "abs", "floor")
_CLOSED = ("min", "max", "neg", "abs", "floor")  # finite and flushed on such operands
_COMPARE = ("lt", "le", "gt", "ge")
# The functions with a fast form (real_fast/2 in the spec; logsumexp has one
# too). Only the PTX backend has something faster to run: here an op marked
# "accuracy": "fast" runs at full accuracy, which its wider limit allows.
FAST = ("exp", "exp2", "log", "log2", "sigmoid", "softplus", "logaddexp")


@dataclass
class RealResult:
    """Host-side result. ``outputs`` is None after an eval_error."""

    status: str
    op: Optional[int]
    cause: Optional[str]
    outputs: Optional[Dict[str, Any]]  # lanes: float, 0/1 for a bit, None if inactive
    arithmetic: str = ARITHMETIC


# ---------------------------------------------------------------------------
# Kernels: float32 in, float32 out, no checks (callers pass safe operands)
# ---------------------------------------------------------------------------


def _neg_abs(xp: Any, x: Any) -> Any:
    # -|x| as a select, so that the derivative at 0 is one-sided whatever the
    # library's abs() does there: a 0 would give the sigmoid gradient 0 at
    # x = 0 instead of 1/4.
    return xp.where(x >= 0, -x, x)


UP, DOWN = np.float32(2.0**64), np.float32(2.0**-64)


def _settle(xp: Any, y: Any, scaled: Any) -> Any:
    """Decide the flush of a product or quotient near 2^-126 the same way
    everywhere. Hardware differs there: 2^-126 * (1 - 2^-24) is 2^-126 in
    gradual underflow and 0 with x86 flushing. ``scaled`` is the result times
    2^64, rounded once at full precision, and can't overflow where it is used
    (the scaled operand is then below 2^3).
    """
    near = xp.abs(y) < np.float32(4.0) * TINY
    right = xp.where(xp.abs(scaled) < TINY * UP, np.float32(0.0), scaled * DOWN)
    return y + _hold(xp, xp.where(near, right - y, np.float32(0.0)))


def _kernel(xp: Any, fn: str, a: List[Any]) -> Any:
    x = a[0]
    one = np.float32(1.0)
    if fn == "add":
        return x + a[1]
    if fn == "sub":
        return x - a[1]
    if fn == "mul":
        first = xp.abs(x) < xp.abs(a[1])
        small, big = xp.where(first, x, a[1]), xp.where(first, a[1], x)
        return _settle(xp, x * a[1], small * UP * big)
    if fn == "div":
        return _settle(xp, x / a[1], x * UP / a[1])
    if fn == "min":
        return xp.minimum(x, a[1])
    if fn == "max":
        return xp.maximum(x, a[1])
    if fn == "neg":
        return -x
    if fn == "abs":
        return xp.abs(x)
    if fn == "floor":
        return xp.floor(x)
    if fn == "log2" and xp is not np:
        # jnp.log2's gradient is infinite near 2^-126, where 1/(x ln 2) still
        # fits. Keep its value and take the gradient from log(x) / ln 2.
        g = xp.log(x) * np.float32(1.4426950408889634)
        return _hold(xp, xp.log2(x)) + (g - _hold(xp, g))
    if fn in ("exp", "log", "exp2", "log2", "log1p", "expm1"):
        return getattr(xp, fn)(x)
    if fn == "sigmoid":
        t = _kernel(xp, "exp", [_neg_abs(xp, x)])
        return xp.where(x >= 0, one / (one + t), t / (one + t))
    if fn == "softplus":
        t = _kernel(xp, "exp", [_neg_abs(xp, x)])
        return xp.where(x >= 0, x, np.float32(0.0)) + _kernel(xp, "log1p", [t])
    if fn == "logit":
        # The difference is taken before the division, so the result is
        # accurate near p = 1/2, where it goes through 0. The gradient holds
        # down to p = 2^-126 because JAX differentiates a quotient as
        # (a / b) / b, never forming 1 / p^2 (pinned in the tests).
        half, two = np.float32(0.5), np.float32(2.0)
        up = x >= half
        num = xp.where(up, two * x - one, one - two * x)
        z = _kernel(xp, "log1p", [num / xp.where(up, one - x, x)])
        return xp.where(up, z, -z)
    if fn == "logaddexp":
        first = x >= a[1]
        hi = xp.where(first, x, a[1])
        lo = xp.where(first, a[1], x)
        t = _kernel(xp, "exp", [lo - hi])
        return hi + _kernel(xp, "log1p", [t])
    raise ValueError(f"unsupported real fn: {fn!r}")


def _domain_ok(xp: Any, fn: str, a: List[Any]) -> Any:
    x = a[0]
    if fn in ("log", "log2"):
        return x > 0
    if fn == "log1p":
        return x > -1
    if fn == "logit":
        return (x > 0) & (x < 1)
    if fn == "div":
        return a[1] != 0
    return True


def sum_limit(n: int) -> np.float32:
    """Largest size of a member in a sum over n lanes (sum_limit/2 in the
    spec): no partial sum can overflow, so the order of adding can't matter.
    For n up to MAX_MEMBERS; ``trace`` refuses more."""
    return np.float32(2.0 ** (126 - (max(n, 1).bit_length() - 1)))


def _safe_operand(fn: str) -> np.float32:
    # Inside every domain, with a finite result and derivative.
    return np.float32(0.5)


def _hold(xp: Any, x: Any) -> Any:
    """x with no gradient."""
    if xp is np:
        return x
    from jax import lax

    return lax.stop_gradient(x)


def _flush(xp: Any, x: Any) -> Any:
    # Adding a held -x instead of selecting a constant 0 keeps the gradient
    # at x = 0, which the select would cut.
    return x + _hold(xp, xp.where(xp.abs(x) < TINY, -x, np.float32(0.0)))


# ---------------------------------------------------------------------------
# Static checks of the JSON (the Prolog side checks the same before export)
# ---------------------------------------------------------------------------


def check_real_circuit(case: Mapping[str, Any]) -> Dict[str, Tuple[str, Size]]:
    """Validate a circuit; return each wire's (kind, size). Every fault in the
    JSON is a ValueError here, before anything is traced."""
    try:
        return _check(case)
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError(f"malformed real circuit: {exc!r}") from exc


def _check(case: Mapping[str, Any]) -> Dict[str, Tuple[str, Size]]:
    if case.get("mode") != "real":
        raise ValueError("not a real circuit (mode must be 'real')")
    if case["arithmetic"] != ARITHMETIC:
        raise ValueError(f"real circuit: arithmetic must be {ARITHMETIC!r}")
    types: Dict[str, Tuple[str, Size]] = {}

    def declare(name: Any, kind: str, size: Size) -> None:
        if not isinstance(name, str) or name in types:
            raise ValueError(f"real circuit: bad or repeated wire {name!r}")
        types[name] = (kind, size)

    def size_of(ref: Any, kind: str) -> Size:
        if isinstance(ref, (int, float)) and not isinstance(ref, bool):
            if kind == "bit":
                if ref != 1:
                    raise ValueError(f"real circuit: bad bit constant {ref!r}")
                return None
            # Constants arrive already rounded to float32; a second, silent
            # rounding here would hide a wrong export.
            if not np.isfinite(ref) or float(np.float32(ref)) != float(ref):
                raise ValueError(f"real circuit: {ref!r} is not a float32")
            return None
        if not isinstance(ref, str) or ref not in types:
            raise ValueError(f"real circuit: unknown wire {ref!r}")
        if types[ref][0] != kind:
            raise ValueError(f"real circuit: {ref!r} is {types[ref][0]}, not {kind}")
        return types[ref][1]

    def join(sizes: List[Size], out: Any) -> Size:
        vec = {s for s in sizes if s is not None}
        if len(vec) > 1:
            raise ValueError(f"real circuit: sizes {sorted(map(str, vec))} differ at {out!r}")
        return vec.pop() if vec else None

    for w in case["inputs"]:
        if w["kind"] not in ("real", "bit"):
            raise ValueError(f"real circuit: bad input kind {w['kind']!r}")
        size = w["size"]  # a count, or a name for one that the inputs fix
        named = isinstance(size, str) and _SIZE_NAME.fullmatch(size)
        if not (size is None or named or (type(size) is int and 0 <= size)):
            raise ValueError(f"real circuit: bad size {size!r} of {w['name']!r}")
        declare(w["name"], w["kind"], size)
    made = {}
    for op in case["ops"]:
        kind, out = op["op"], op.get("out")
        if "accuracy" in op and not (
            op["accuracy"] == "fast"
            and (kind == "logsumexp" or (kind == "real" and op["fn"] in FAST))
        ):
            raise ValueError(f"real circuit: bad accuracy {op['accuracy']!r} at {out!r}")
        if kind == "real":
            if op["fn"] not in ARITY or len(op["args"]) != ARITY[op["fn"]]:
                raise ValueError(f"unsupported real fn: {op['fn']!r}/{len(op['args'])}")
            sizes = [size_of(a, "real") for a in op["args"]]
            declare(out, "real", join(sizes + [size_of(op["active"], "bit")], out))
        elif kind in ("logsumexp", "sum"):
            n = size_of(op["x"], "real")
            if isinstance(n, int) and n > MAX_MEMBERS:
                raise ValueError(f"real circuit: {n} members at {out!r}, over {MAX_MEMBERS}")
            if n is None or (op["mask"] != 1 and size_of(op["mask"], "bit") != n):
                raise ValueError(f"real circuit: bad members or mask at {out!r}")
            if size_of(op["active"], "bit") is not None:
                raise ValueError(f"real circuit: {out!r} needs a scalar active bit")
            if kind == "logsumexp" and not isinstance(op["extended"], bool):
                raise ValueError(f"real circuit: bad extended flag at {out!r}")
            extended = kind == "logsumexp" and op["extended"]
            declare(out, "extended" if extended else "real", None)
        elif kind == "compare":
            if op["rel"] not in _COMPARE or len(op["args"]) != 2:
                raise ValueError(f"unsupported comparison: {op['rel']!r}")
            sizes = [size_of(a, "real") for a in op["args"]]
            declare(out, "bit", join(sizes + [size_of(op["active"], "bit")], out))
        elif kind == "real_select":
            if len(op["args"]) != 2:
                raise ValueError(f"real circuit: {out!r} needs two choices")
            sizes = [size_of(a, "real") for a in op["args"]]
            bits = [size_of(op["cond"], "bit"), size_of(op["active"], "bit")]
            declare(out, "real", join(sizes + bits, out))
        elif kind == "bit_op":
            if {"and": 2, "or": 2, "not": 1}.get(op["fn"]) != len(op["args"]):
                raise ValueError(f"unsupported bit op: {op['fn']!r}")
            declare(out, "bit", join([size_of(a, "bit") for a in op["args"]], out))
        else:
            raise ValueError(f"unsupported real circuit op: {kind!r}")
        made[out] = kind
    seen = set()
    for o in case["outputs"]:
        name = o["name"]
        # A real result declares abs and rel, a compare's bit declares a band.
        want = {"name", "band"} if made.get(name) == "compare" else {"name", "abs", "rel"}
        if name not in made or made[name] == "bit_op" or name in seen or set(o) != want:
            raise ValueError(f"real circuit: bad output {name!r}")
        seen.add(name)
        for key in want - {"name"}:
            tol = o[key]
            if type(tol) not in (int, float) or not 0 <= tol < np.inf:
                raise ValueError(f"real circuit: bad tolerance {tol!r} of {name!r}")
    return types


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


class _Wire(NamedTuple):
    value: Any
    valid: Any  # a bit per lane, or True: valid unless an earlier op failed
    clean: bool = False  # every valid lane is finite and flushed


def _both(a: Any, b: Any) -> Any:
    """a and b, without an op for an operand that is known to be True."""
    if a is True or b is True:
        return b if a is True else a
    return a & b


def _pick(xp: Any, cond: Any, a: Any, b: Any) -> Any:
    return a if cond is True else xp.where(cond, a, b)


def trace(case: Mapping[str, Any], inputs: Mapping[str, Any], xp: Any) -> Tuple[Dict, Any, Any]:
    """Evaluate with ``xp`` (numpy or jax.numpy). The circuit must be checked.

    Returns ``(wires, op, cause)``: each output as (value, valid) arrays, the
    number of the first failing op or -1, and its cause code (0 if none).
    After a failure the values are 0 and invalid.

    Checks whose answer the circuit already fixes are left out. An op that is
    always active gives a value on every lane or fails, and only the first
    failure counts, so its readers needn't test validity; and what an op
    computed is finite and flushed, so only inputs are tested for that. Status,
    op and cause are the same as with every check in place.
    """
    env: Dict[str, _Wire] = {}
    for w in case["inputs"]:
        v = xp.asarray(inputs[w["name"]])
        if w["kind"] == "real":
            v = v.astype(xp.float32)
        elif v.dtype != bool:  # a cast would turn 2 or NaN into a 1
            raise TypeError(f"real circuit: {w['name']!r} must be Boolean, not {v.dtype}")
        env[w["name"]] = _Wire(v, True)
    err_op = xp.asarray(-1, dtype=xp.int32)
    err_cause = xp.asarray(OK, dtype=xp.int32)

    def real(ref: Any) -> _Wire:
        if isinstance(ref, str):
            return env[ref]
        return _Wire(xp.asarray(ref, dtype=xp.float32), True, True)

    def bit(ref: Any) -> _Wire:
        return env[ref] if isinstance(ref, str) else _Wire(True, True)

    def tidy(w: _Wire) -> Tuple[Any, Any]:
        """The value with 0 for a non-finite lane, and where it was finite."""
        if w.clean:
            return w.value, True
        finite = xp.isfinite(w.value)
        return _flush(xp, xp.where(finite, w.value, np.float32(0.0))), finite

    def cause_of(checks: List[Tuple[Any, int]], on: Any, shape: Tuple[int, ...]) -> Any:
        """The smallest cause of a check that fails on an active lane. A check
        may be a scalar for all lanes, so an op without lanes, which can't
        fail, needs its shape said."""
        worst: Any = np.int32(OK)
        if 0 in shape:
            return worst
        for good, c in reversed(checks):
            if good is not True:
                bad = xp.any(~good if on is True else on & ~good)
                worst = xp.where(bad, np.int32(c), worst)
        return worst

    for i, op in enumerate(case["ops"]):
        kind = op["op"]
        if kind == "bit_op":  # strong Kleene, never an error by itself
            bits = [bit(a) for a in op["args"]]
            if op["fn"] == "not":
                (a, a_ok, _), = bits
                y, y_ok = (xp.asarray(False) if a is True else ~a), a_ok
            else:
                (a, a_ok, _), (b, b_ok, _) = bits
                a, b = xp.asarray(a), xp.asarray(b)
                stop = op["fn"] == "or"  # the deciding value
                y, y_ok = (a | b) if stop else (a & b), _both(a_ok, b_ok)
                if y_ok is not True:
                    hit = _both(a_ok, a == stop) | _both(b_ok, b == stop)
                    y, y_ok = xp.where(hit, stop, y), hit | y_ok
            env[op["out"]] = _Wire(_both(y_ok, y), y_ok)
            continue
        on, on_ok, _ = bit(op["active"])
        # Lanes that may fail: an active bit without a value is a failure too.
        live = on if on_ok is True else on | ~on_ok
        if kind == "real":
            fn = op["fn"]
            wires = [real(a) for a in op["args"]]
            ok, finite, args = on_ok, True, []
            for w in wires:
                ok = _both(ok, w.valid)
                a, fine = tidy(w)
                finite = _both(finite, fine)
                args.append(a)
            shape = xp.broadcast_shapes(xp.shape(on), *(a.shape for a in args))
            args = [xp.broadcast_to(a, shape) for a in args]
            dom = _domain_ok(xp, fn, args)
            fits = args[0] <= LIMITS[fn] if fn in LIMITS else True
            run = _both(_both(_both(on, ok), _both(finite, dom)), fits)
            y = _kernel(xp, fn, [_pick(xp, run, a, _safe_operand(fn)) for a in args])
            if fn in _CLOSED:
                y_ok: Any = True
            else:
                y_ok = xp.isfinite(y)
                y = _flush(xp, xp.where(y_ok, y, np.float32(0.0)))
            late = 4 if fn in _ARITHMETIC else 6
            checks = [(ok, 1), (finite, 2), (dom, 3), (fits, 4), (y_ok if run is True else y_ok | ~run, late)]
            y = _pick(xp, run, y, np.float32(0.0))
        elif kind in ("logsumexp", "sum"):
            w = real(op["x"])
            m, m_ok, _ = bit(op["mask"])
            x, finite = tidy(w)
            if x.shape[0] > MAX_MEMBERS:
                raise ValueError(f"real circuit: {x.shape[0]} members at op {i}, over {MAX_MEMBERS}")
            ok = _both(m_ok, w.valid)
            use = _both(_both(m, ok), finite)
            lanes = m if m_ok is True else m | ~m_ok
            checks = [(ok, 1), (finite, 2)]
            zero = np.float32(0.0)
            if kind == "sum":
                checks.append((xp.abs(x) <= sum_limit(x.shape[0]), 4))
                worst = cause_of(checks, lanes, x.shape)
                # The members of a failing sum may add up to an infinity.
                keep = _both(use, worst == OK)
                y = _flush(xp, xp.sum(xp.where(keep, x, zero), dtype=xp.float32))
            else:
                use = xp.broadcast_to(xp.asarray(use), x.shape)
                has = xp.any(use)
                low = np.float32(-np.inf)
                top = xp.max(xp.where(use, x, low), initial=low)
                # Held: it cancels, and the gradient is then a softmax.
                top = _hold(xp, xp.where(has, top, zero))
                t = _kernel(xp, "exp", [xp.where(use, x - top, zero)])
                total = xp.sum(xp.where(use, t, zero), dtype=xp.float32)
                y = top + _kernel(xp, "log", [xp.where(has, total, np.float32(1.0))])
                empty = np.int32(OK if op["extended"] else 5)
                late = xp.where(xp.isfinite(y), np.int32(OK), np.int32(6))
                worst = cause_of(checks, lanes, x.shape)
                worst = xp.where(worst != OK, worst, xp.where(has, late, empty))
                y = xp.where(has, _flush(xp, y), low if op["extended"] else zero)
            # One scalar result, so the lanes' cause is an op's only if active.
            if on is not True:
                worst = xp.where(on, worst, np.int32(OK))
                y = xp.where(on, y, zero)
            if on_ok is not True:
                worst = xp.where(on_ok, worst, np.int32(1))
            err_op, err_cause = _latch(xp, i, worst, err_op, err_cause)
            env[op["out"]] = _Wire(y, on if on_ok is True else on & on_ok, True)
            continue
        else:  # compare, real_select
            a, b = (real(r) for r in op["args"])
            if kind == "real_select":
                c, c_ok, _ = bit(op["cond"])
                c = xp.asarray(c)
                ok = _both(on_ok, c_ok)
                if not (a.valid is True and b.valid is True):
                    ok = _both(ok, xp.where(c, a.valid, b.valid))
                y, finite = tidy(_Wire(xp.where(c, a.value, b.value), True, a.clean and b.clean))
                off: Any = np.float32(0.0)
            else:
                ok = _both(on_ok, _both(a.valid, b.valid))
                (x, x_fine), (z, z_fine) = tidy(a), tidy(b)
                finite = _both(x_fine, z_fine)
                y = {
                    "lt": lambda: x < z, "le": lambda: x <= z,
                    "gt": lambda: x > z, "ge": lambda: x >= z,
                }[op["rel"]]()  # fmt: skip
                off = False
            checks = [(ok, 1), (finite, 2)]
            shape = xp.broadcast_shapes(xp.shape(on), y.shape)
            y = _pick(xp, _both(_both(on, ok), finite), y, off)
        err_op, err_cause = _latch(xp, i, cause_of(checks, live, shape), err_op, err_cause)
        env[op["out"]] = _Wire(y, on if on_ok is True else on & on_ok, kind != "compare")

    good = err_op < 0
    outs = {}
    for o in case["outputs"]:
        v, valid, _ = env[o["name"]]
        v = xp.asarray(v)
        ok = xp.broadcast_to(_both(valid, good), v.shape)
        outs[o["name"]] = (xp.where(ok, v, xp.zeros_like(v)), ok)
    return outs, err_op, err_cause


def _latch(xp: Any, i: int, cause: Any, err_op: Any, err_cause: Any) -> Tuple[Any, Any]:
    """Record op i's cause, unless it has none or an earlier op failed."""
    new = (err_op < 0) & (cause != OK)
    return xp.where(new, np.int32(i), err_op), xp.where(new, cause, err_cause)


def _host_inputs(case: Mapping[str, Any], raw: Mapping[str, Any]) -> Dict[str, np.ndarray]:
    out = {}
    named: Dict[str, int] = {}
    for w in case["inputs"]:
        v = raw[w["name"]]
        if w["kind"] == "bit":
            a = np.asarray(v)
            if a.size and not np.isin(a, (0, 1)).all():
                raise ValueError(f"real circuit: {w['name']!r} must hold bits")
            a = a.astype(bool)
        else:
            d = np.asarray(v if not isinstance(v, (list, str)) else _floats(v), dtype=np.float64)
            with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                a = d.astype(np.float32)
            # Subnormals are accepted, but only the ones float32 has: a cast
            # could otherwise round a value up to 2^-126, past the flush.
            same = np.isnan(d) | (a.astype(np.float64) == d)
            if not np.all(same):
                raise ValueError(f"real circuit: {w['name']!r} is not float32")
        size = w["size"]
        if isinstance(size, str) and a.ndim == 1:
            size = named.setdefault(size, a.shape[0])
        want = () if size is None else (size,)
        if a.shape != want:
            raise ValueError(f"real circuit: {w['name']!r} has shape {a.shape}, not {want}")
        out[w["name"]] = a
    return out


def _floats(v: Any) -> Any:
    if isinstance(v, list):
        return [_floats(x) for x in v]
    if isinstance(v, str):
        return {"nan": np.nan, "inf": np.inf, "neg_inf": -np.inf}[v]
    return v


def _host_result(case: Mapping[str, Any], outs: Mapping, op: Any, cause: Any) -> RealResult:
    if int(op) >= 0:
        return RealResult("eval_error", int(op), CAUSES[int(cause)], None)
    host = {}
    for name, (v, ok) in outs.items():
        va, oa = np.asarray(v), np.asarray(ok)
        if va.ndim == 0:
            host[name] = float(va) if oa else None
        else:
            host[name] = [float(x) if k else None for x, k in zip(va, oa)]
    return RealResult("ok", None, None, host)


def evaluate_real_numpy(case: Mapping[str, Any], inputs: Mapping[str, Any]) -> RealResult:
    """Check, load and run one input set on NumPy."""
    check_real_circuit(case)
    with np.errstate(all="ignore"):
        return _host_result(case, *trace(case, _host_inputs(case, inputs), np))


def compile_real_jax(case: Mapping[str, Any], *, jit: bool = True) -> Callable:
    """Return ``run(inputs) -> RealResult`` on JAX (one XLA program if jit)."""
    import jax
    import jax.numpy as jnp

    check_real_circuit(case)

    def fn(arrays: Mapping[str, Any]) -> Tuple[Dict, Any, Any]:
        return trace(case, arrays, jnp)

    if jit:
        fn = jax.jit(fn)

    def run(inputs: Mapping[str, Any]) -> RealResult:
        return _host_result(case, *fn(_host_inputs(case, inputs)))

    return run
