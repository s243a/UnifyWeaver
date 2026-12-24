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

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple, Union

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
_COMPARE = ("lt", "le", "gt", "ge")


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
    return xp.ones(xp.shape(x), dtype=bool)


def sum_limit(n: int) -> np.float32:
    """Largest size of a member in a sum over n lanes (sum_limit/2 in the
    spec): no partial sum can overflow, so the order of adding can't matter."""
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
        named = isinstance(size, str) and size.isidentifier() and size[0] != "_"
        if not (size is None or named or (type(size) is int and size >= 0)):
            raise ValueError(f"real circuit: bad size {size!r} of {w['name']!r}")
        declare(w["name"], w["kind"], size)
    made = {}
    for op in case["ops"]:
        kind, out = op["op"], op.get("out")
        if kind == "real":
            if op["fn"] not in ARITY or len(op["args"]) != ARITY[op["fn"]]:
                raise ValueError(f"unsupported real fn: {op['fn']!r}/{len(op['args'])}")
            sizes = [size_of(a, "real") for a in op["args"]]
            declare(out, "real", join(sizes + [size_of(op["active"], "bit")], out))
        elif kind in ("logsumexp", "sum"):
            n = size_of(op["x"], "real")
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


def trace(case: Mapping[str, Any], inputs: Mapping[str, Any], xp: Any) -> Tuple[Dict, Any, Any]:
    """Evaluate with ``xp`` (numpy or jax.numpy). The circuit must be checked.

    Returns ``(wires, op, cause)``: each output as (value, valid) arrays, the
    number of the first failing op or -1, and its cause code (0 if none).
    After a failure the values are 0 and invalid.
    """
    env: Dict[str, Tuple[Any, Any]] = {}
    for w in case["inputs"]:
        dtype = xp.float32 if w["kind"] == "real" else bool
        v = xp.asarray(inputs[w["name"]], dtype=dtype)
        env[w["name"]] = (v, xp.ones(v.shape, dtype=bool))
    err_op = xp.asarray(-1, dtype=xp.int32)
    err_cause = xp.asarray(OK, dtype=xp.int32)

    def real(ref: Any) -> Tuple[Any, Any]:
        if isinstance(ref, str):
            return env[ref]
        return xp.asarray(ref, dtype=xp.float32), xp.asarray(True)

    def bit(ref: Any) -> Tuple[Any, Any]:
        if isinstance(ref, str):
            return env[ref]
        return xp.asarray(True), xp.asarray(True)

    def code_of(checks: List[Tuple[Any, int]], on: Any) -> Any:
        """Lane code: the first check that fails on an active lane."""
        code = xp.zeros(xp.shape(on), dtype=xp.int32)
        for good, c in reversed(checks):
            code = xp.where(good, code, np.int32(c))
        return xp.where(on, code, np.int32(OK))

    for i, op in enumerate(case["ops"]):
        kind = op["op"]
        code: Any = None
        if kind == "real":
            fn = op["fn"]
            on, on_ok = bit(op["active"])
            pairs = [real(a) for a in op["args"]]
            shape = xp.broadcast_shapes(on.shape, *(v.shape for v, _ in pairs))
            on, on_ok = (xp.broadcast_to(b, shape) for b in (on, on_ok))
            vals = [xp.broadcast_to(v, shape) for v, _ in pairs]
            ok = on_ok
            finite = xp.ones(shape, dtype=bool)
            for (_, valid), v in zip(pairs, vals):
                ok = ok & valid
                finite = finite & xp.isfinite(v)
            args = [_flush(xp, xp.where(finite, v, np.float32(0.0))) for v in vals]
            dom = _domain_ok(xp, fn, args)
            fits = args[0] <= LIMITS[fn] if fn in LIMITS else xp.ones(shape, dtype=bool)
            run = on & ok & finite & dom & fits
            safe = [xp.where(run, a, _safe_operand(fn)) for a in args]
            y = _kernel(xp, fn, safe)
            y_ok = xp.isfinite(y)
            late = 4 if fn in _ARITHMETIC else 6
            on = on | ~on_ok
            code = code_of([(ok, 1), (finite, 2), (dom, 3), (fits, 4), (y_ok, late)], on)
            keep = run & y_ok
            y = xp.where(keep, _flush(xp, xp.where(keep, y, np.float32(0.0))), np.float32(0.0))
            env[op["out"]] = (y, keep)
        elif kind in ("logsumexp", "sum"):
            on, on_ok = bit(op["active"])
            x, x_ok = real(op["x"])
            m, m_ok = bit(op["mask"])
            m, m_ok = xp.broadcast_to(m, x.shape), xp.broadcast_to(m_ok, x.shape)
            finite = xp.isfinite(x)
            use = m & m_ok & x_ok & finite
            checks = [(m_ok & x_ok, 1), (finite, 2)]
            xs = _flush(xp, xp.where(use, x, np.float32(0.0)))
            if kind == "sum":
                checks.append((xp.abs(xs) <= sum_limit(x.shape[0]), 4))
                worst = _first_code(xp, code_of(checks, m | ~m_ok))
                code = xp.where(on_ok, xp.where(on, worst, np.int32(OK)), np.int32(1))
                keep = on & on_ok & (code == OK)
                # The operands of a failing sum may add up to an infinity.
                xs = xp.where(keep, xs, np.float32(0.0))
                env[op["out"]] = (_flush(xp, xp.sum(xs, dtype=xp.float32)), keep)
                err_op, err_cause = _latch(xp, i, code, err_op, err_cause)
                continue
            lane = code_of(checks, m | ~m_ok)
            has = xp.any(use)
            low = np.float32(-np.inf)
            top = xp.max(xp.where(use, xs, low), initial=low)
            top = xp.where(has, top, np.float32(0.0))
            top = _hold(xp, top)  # cancels, and the gradient is then a softmax
            t = _kernel(xp, "exp", [xp.where(use, xs - top, np.float32(0.0))])
            total = xp.sum(xp.where(use, t, np.float32(0.0)), dtype=xp.float32)
            y = top + _kernel(xp, "log", [xp.where(has, total, np.float32(1.0))])
            worst = _first_code(xp, lane)
            empty = np.int32(OK if op["extended"] else 5)
            code = xp.where(worst != OK, worst, xp.where(has, np.int32(OK), empty))
            code = xp.where((code == OK) & ~xp.isfinite(y), np.int32(6), code)
            code = xp.where(on_ok, xp.where(on, code, np.int32(OK)), np.int32(1))
            keep = on & on_ok & (code == OK)
            y = xp.where(has, _flush(xp, y), low if op["extended"] else np.float32(0.0))
            env[op["out"]] = (xp.where(keep, y, np.float32(0.0)), keep)
        elif kind in ("compare", "real_select"):
            on, on_ok = bit(op["active"])
            (a, a_ok), (b, b_ok) = (real(r) for r in op["args"])
            if kind == "real_select":
                c, c_ok = bit(op["cond"])
                ok = on_ok & c_ok & xp.where(c, a_ok, b_ok)
                y = xp.where(c, a, b)
                finite = xp.isfinite(y)
                y = _flush(xp, xp.where(finite, y, np.float32(0.0)))
                zero: Any = np.float32(0.0)
            else:
                ok = on_ok & a_ok & b_ok
                finite = xp.isfinite(a) & xp.isfinite(b)
                a, b = (_flush(xp, xp.where(finite, v, np.float32(0.0))) for v in (a, b))
                y = {
                    "lt": lambda: a < b, "le": lambda: a <= b,
                    "gt": lambda: a > b, "ge": lambda: a >= b,
                }[op["rel"]]()  # fmt: skip
                zero = False
            on = xp.broadcast_to(on | ~on_ok, xp.broadcast_shapes(xp.shape(y), on.shape))
            code = code_of([(ok, 1), (finite, 2)], on)
            keep = on & (code == OK)
            env[op["out"]] = (xp.where(keep, y, zero), keep)
        else:  # bit_op: strong Kleene, never an error by itself
            bits = [bit(a) for a in op["args"]]
            if op["fn"] == "not":
                (a, a_ok), = bits
                y, y_ok = ~a, a_ok
            else:
                (a, a_ok), (b, b_ok) = bits
                stop = op["fn"] == "or"  # the deciding value
                hit = (a_ok & (a == stop)) | (b_ok & (b == stop))
                y, y_ok = (a | b) if stop else (a & b), hit | (a_ok & b_ok)
                y = xp.where(hit, stop, y)
            env[op["out"]] = (y & y_ok, y_ok)
            continue
        err_op, err_cause = _latch(xp, i, code, err_op, err_cause)

    good = err_op < 0
    outs = {}
    for o in case["outputs"]:
        v, valid = env[o["name"]]
        outs[o["name"]] = (xp.where(good, v, xp.zeros_like(v)), valid & good)
    return outs, err_op, err_cause


def _latch(xp: Any, i: int, code: Any, err_op: Any, err_cause: Any) -> Tuple[Any, Any]:
    """Record op i's first failing lane, unless an earlier op failed."""
    worst = _first_code(xp, code)
    new = (err_op < 0) & (worst != OK)
    return xp.where(new, np.int32(i), err_op), xp.where(new, worst, err_cause)


def _first_code(xp: Any, code: Any) -> Any:
    """Smallest nonzero lane code, or 0."""
    big = np.int32(99)
    m = xp.min(xp.where(code == OK, big, code), initial=big)
    return xp.where(m == big, np.int32(OK), m)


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
