# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Real circuits (exp, log and friends) as PTX kernels: values and status.

Step 3 of ``docs/proposals/WAM_CIRCUIT_EXP_LOG_PROPOSAL.md``. Runs the same
JSON export of ``wam_circuit_real.pl`` as ``real_circuit.py``, for a batch of
input sets. JAX stays the default. There are no gradients here.

One circuit becomes one kernel, lowered to a short list of PTX-shaped
instructions with two readers: ``emit_ptx`` prints it, and ``simulate`` runs
it on the CPU with NumPy, so everything but the hardware is tested without a
GPU.

**Full accuracy is bit for bit.** ``exp``, ``log`` and the others are
polynomials written here, in ``add``, ``mul``, ``fma`` and ``div`` with
``.rn``. IEEE 754 fixes the result of each of those, so the simulator gives
the bits that a GPU must give, and the error of every function can be
measured on a CPU, over all float32 operands if need be. (PTX may fuse an
``add`` and a ``mul`` without a rounding modifier, never one with ``.rn``.)

**Fast accuracy is not.** An op marked ``"accuracy": "fast"`` uses
``ex2.approx``, ``lg2.approx`` and ``rcp.approx``, whose bits are the
hardware's own. The simulator rounds the true value instead, so only a GPU
can say whether a fast op keeps its limit. Domain and overflow tests are the
full op's, so an op's status is the same function of its operands. (An
operand that a fast op computed can differ, as section 2.6 of the proposal
says of any computed operand.)

**The flush.** ``float32_ftz`` puts 0 for a result that is below 2^-126 after
rounding with no limit on the exponent. ``add.ftz`` is exactly that, because a
sum that small is exact. For ``mul`` and ``div`` the PTX manual doesn't say on
which side of the rounding ``.ftz`` decides, so those run without it and the
flush is computed.

**Zeros.** A flush keeps the sign, and a zero's sign never changes another value
or a status here. A zero output is always +0, so "the same bits" holds for
zeros too.

**Two layouts.** ``row``: one thread for each batch element, with loops over
the lanes. A reduction needs its loop to finish, so lanes that a later loop
reads again are computed again, not stored. ``lane``: one thread for each lane
of each batch element, for circuits without a reduction. The threads of one
element agree on its status by ``atom.min``.

**Status.** A failing check records 8 * op + cause, and the smallest number
wins. That is the first failing op and, in it, the first cause of the spec's
table, in whatever order the loops and threads meet them.
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, NamedTuple, Optional, Sequence, Tuple, Union

import numpy as np

from .real_circuit import (
    FAST, LIMITS, MAX_MEMBERS, TINY, RealResult, _host_inputs, _host_result,
    check_real_circuit, sum_limit,
)  # fmt: skip

DEFAULT_TARGET = "sm_75"
DEFAULT_PTX_VERSION = "7.0"
KERNEL_NAME = "real_circuit"
NO_ERROR = 0xFFFFFFFF
FLT_MAX = float(np.finfo(np.float32).max)

Ref = Union[str, float]  # a register or a float constant
Bit = Union[str, bool]  # a predicate register or a known bit

# --------------------------------------------------------------------------
# Instructions
# --------------------------------------------------------------------------
# (opcode, destination, sources...). A register's first letter is its type:
# f (f32), u (32 bits, for exponents) or p (predicate). f32 sources may be
# constants. Opcodes that are not one PTX instruction:
#
#   ("fail", code, p)            err = min(err, code) where p holds
#   ("loop", size, body)         row: for lane in 0 .. size - 1;
#                                lane: the thread's own lane, if it is below
#   ("ld_f"|"ld_p", d, wire)     an input, at the current lane if it has any
#   ("st_f", wire, f, p)         an output's value (0 where p doesn't hold);
#                                -0 is stored as +0
#   ("st_p", wire, p)            an output's validity, or a bit output's value
#   ("lim", d, size)             sum_limit(size), a kernel parameter
Ins = Tuple[Any, ...]

_F2 = {  # f32 = f32 op f32
    "add": "add.rn.f32", "sub": "sub.rn.f32", "mul": "mul.rn.f32", "div": "div.rn.f32",
    "add_z": "add.rn.ftz.f32", "sub_z": "sub.rn.ftz.f32", "mul_z": "mul.rn.ftz.f32",
    "min": "min.f32", "max": "max.f32",
}  # fmt: skip
_F1 = {
    "neg": "neg.f32", "abs": "abs.f32", "floor": "cvt.rmi.f32.f32",
    "ex2": "ex2.approx.ftz.f32", "lg2": "lg2.approx.ftz.f32", "rcp": "rcp.approx.ftz.f32",
}  # fmt: skip
APPROX = ("ex2", "lg2", "rcp")
_CMP = ("lt", "le", "gt", "ge", "eq")
_U2 = {"iadd": "add.s32", "isub": "sub.s32", "iand": "and.b32"}


class Builder:
    """Collects instructions; one method for each kind of arithmetic."""

    def __init__(self) -> None:
        self.count = 0
        self.body: List[Ins] = []

    def new(self, ty: str) -> str:
        self.count += 1
        return f"{ty}{self.count}"

    def emit(self, *ins: Any) -> None:
        self.body.append(tuple(ins))

    # -- one instruction --------------------------------------------------
    def f(self, op: str, *src: Ref) -> str:
        d = self.new("f")
        self.emit(op, d, *src)
        return d

    def u(self, op: str, *src: Any) -> str:
        d = self.new("u")
        self.emit(op, d, *src)
        return d

    def fma(self, a: Ref, b: Ref, c: Ref) -> str:
        return self.f("fma", a, b, c)

    def cmp(self, rel: str, a: Ref, b: Ref) -> str:
        d = self.new("p")
        self.emit("set", d, rel, a, b)
        return d

    def finite(self, a: str) -> str:
        d = self.new("p")
        self.emit("finite", d, a)
        return d

    # -- bits, without an instruction for what is known -------------------
    def both(self, a: Bit, b: Bit) -> Bit:
        if a is False or b is False:
            return False
        if a is True or b is True or a == b:
            return b if a is True else a
        d = self.new("p")
        self.emit("and", d, a, b)
        return d

    def either(self, a: Bit, b: Bit) -> Bit:
        if a is True or b is True:
            return True
        if a is False or b is False or a == b:
            return b if a is False else a
        d = self.new("p")
        self.emit("or", d, a, b)
        return d

    def no(self, a: Bit) -> Bit:
        if isinstance(a, bool):
            return not a
        d = self.new("p")
        self.emit("not", d, a)
        return d

    def pick(self, c: Bit, a: Ref, b: Ref) -> Ref:
        if isinstance(c, bool):
            return a if c else b
        return self.f("sel", a, b, c)

    def pick_bit(self, c: Bit, a: Bit, b: Bit) -> Bit:
        if a is True and b is True:
            return True
        return self.either(self.both(c, a), self.both(self.no(c), b))

    # -- arithmetic with the flush ----------------------------------------
    def mul(self, a: Ref, b: Ref) -> str:
        if not isinstance(a, str):
            a, b = b, a
        y = self.f("mul", a, b)
        if isinstance(b, str):
            # Both scalings and, where it matters, the product are exact up to
            # one rounding. An infinity or inf * 0 = NaN means "no flush".
            up = float(2.0**32)
            scaled = self.f("mul", self.f("mul", a, up), self.f("mul", b, up))
        elif abs(b) >= 1:  # a normal operand stays normal
            return y
        else:
            scaled = self.f("mul", a, b * 2.0**64)
        small = self.cmp("lt", self.f("abs", scaled), 2.0**-62)
        return self.f("sel", 0.0, y, small)

    def div(self, a: Ref, b: Ref) -> str:
        # a / b can't round to 2^-126 from below: the largest quotient under 1
        # of two 24-bit numbers is 1 - 2^-24. So the test is on a and b.
        y = self.f("div", a, b)
        if not isinstance(b, str) and abs(b) <= 1:
            return y
        if isinstance(a, str):
            top: Ref = self.f("mul", self.f("abs", a), 2.0**126)
        else:
            top = min(abs(a) * 2.0**126, FLT_MAX)
        size = self.f("abs", b) if isinstance(b, str) else abs(b)
        return self.f("sel", 0.0, y, self.cmp("lt", top, size))


# --------------------------------------------------------------------------
# The functions: finite float32 operands in their domain -> float32, flushed
# --------------------------------------------------------------------------

LN2 = float(np.float32(math.log(2.0)))
LN2_HI = 0.693145751953125  # 16 bits, so n * LN2_HI is exact for |n| <= 2^8
LN2_LO = float(np.float32(math.log(2.0) - LN2_HI))
LOG2_E = float(np.float32(1.0 / math.log(2.0)))
ROUND = 12582912.0  # 1.5 * 2^23: adding it leaves round(x) in the low bits
EXP_LOW = -87.33654022216797  # the least float32 whose exp is not below 2^-126
EXP2_LOW = -126.0

# Minimax fits, rounded to float32 one coefficient at a time (relative error
# of the fit alone: 2^-28.2, 2^-31.1, 2^-28.3 and 2^-27.6).
_EXP = (0.4999999403953552, 0.1666652113199234, 0.04166826233267784,
        0.008368671871721745, 0.0013821023749187589)  # (e^r - 1 - r) / r^2, |r| <= ln(2)/2
_EXPM1 = (0.5, 0.1666666567325592, 0.04166649281978607, 0.008333546109497547,
          0.001393232261762023, 0.0001976166822714731)  # the same, relative to e^r - 1
_EXP2 = (0.6931471824645996, 0.24022647738456726, 0.05550359934568405,
         0.009618505835533142, 0.0013390806270763278, 0.00015326461289077997)  # (2^r - 1) / r
_LOG = (-0.5, 0.3333345055580139, -0.25000107288360596, 0.19990837574005127,
        -0.1664695143699646, 0.14477932453155518, -0.1316368132829666,
        0.10470464825630188, -0.04513181746006012)  # (log(1+f) - f) / f^2, -1/4 <= f < 1/2


def _poly(b: Builder, cs: Sequence[float], r: str) -> str:
    y: Ref = float(np.float32(cs[-1]))
    for c in reversed(cs[:-1]):
        y = b.fma(y, r, float(np.float32(c)))
    return y  # type: ignore[return-value]


def _times_2n(b: Builder, p: str, shifted: str) -> str:
    # n sits in the low bits of the shifted sum; add it to p's exponent. For a
    # result below 2^-126 the exponent field ends at 0, a subnormal number.
    return b.f("as_f", b.u("iadd", b.u("as_u", p), b.u("shl23", b.u("as_u", shifted))))


def _exp(b: Builder, x: Ref) -> str:
    j = b.fma(x, LOG2_E, ROUND)
    n = b.f("sub", j, ROUND)
    r = b.fma(n, -LN2_LO, b.fma(n, -LN2_HI, x))
    p = _poly(b, _EXP, r)
    p = b.fma(b.fma(p, r, 1.0), r, 1.0)
    y = _times_2n(b, p, j)
    # Below the cut the bits are garbage, and x may be -inf there.
    return b.f("sel", y, 0.0, b.cmp("ge", x, EXP_LOW))


def _exp2(b: Builder, x: Ref) -> str:
    j = b.f("add", x, ROUND)
    r = b.f("sub", x, b.f("sub", j, ROUND))
    y = _times_2n(b, b.fma(_poly(b, _EXP2, r), r, 1.0), j)
    return b.f("sel", y, 0.0, b.cmp("ge", x, EXP2_LOW))


def _expm1(b: Builder, x: Ref) -> str:
    x = b.f("max", x, -18.0)  # e^x - 1 is -1 from about -17.3 down
    j = b.fma(x, LOG2_E, ROUND)
    n = b.f("sub", j, ROUND)
    r = b.fma(n, -LN2_LO, b.fma(n, -LN2_HI, x))
    q = b.fma(b.f("mul", r, r), _poly(b, _EXPM1, r), r)  # e^r - 1
    half = _times_2n(b, b.f("mov", 0.5), j)  # 2^(n-1), which can't overflow
    y = b.fma(q, half, b.f("sub", half, 0.5))
    return b.f("add", y, y)  # y may be subnormal, y + y is not


def _log1p_reduced(b: Builder, f: str) -> str:
    return b.fma(b.f("mul", f, f), _poly(b, _LOG, f), f)


def _split(b: Builder, bits: str) -> Tuple[str, str]:
    """(e * 2^23, e) with bits / 2^e in [3/4, 3/2)."""
    e = b.u("iand", b.u("isub", bits, 0x3F400000), 0xFF800000)
    return e, b.f("mul", b.f("cvt", e), 2.0**-23)


def _log_parts(b: Builder, x: str) -> Tuple[str, str]:
    bits = b.u("as_u", x)
    e, n = _split(b, bits)
    m = b.f("as_f", b.u("isub", bits, e))
    return n, _log1p_reduced(b, b.f("sub", m, 1.0))


def _log(b: Builder, x: Ref) -> str:
    n, r = _log_parts(b, _reg(b, x))
    return b.fma(n, LN2, r)


def _log2(b: Builder, x: Ref) -> str:
    n, r = _log_parts(b, _reg(b, x))
    return b.fma(r, LOG2_E, n)


def _log1p(b: Builder, x: Ref) -> str:
    x = _reg(b, x)
    e, n = _split(b, b.u("as_u", b.f("add", x, 1.0)))
    m = b.f("as_f", b.u("isub", b.u("as_u", x), e))  # x / 2^e, or x if e = 0
    four = b.f("as_f", b.u("isub", 0x40800000, e))  # 4 / 2^e: 1 / 2^128 is no normal number
    f = b.f("add", m, b.fma(0.25, four, -1.0))
    return b.fma(n, LN2, _log1p_reduced(b, f))


def _fast_exp2(b: Builder, power: Ref, x: Ref, low: float) -> str:
    """ex2(power), with the two ends decided on the operand x as in the full
    form: 0 exactly below ``low``, and not 0 or infinite from there to the limit,
    although ``power`` is rounded and ex2 has an error of its own."""
    y = b.f("max", b.f("min", b.f("ex2", power), FLT_MAX), float(TINY))
    return b.f("sel", y, 0.0, b.cmp("ge", x, low))


def _reg(b: Builder, x: Ref) -> str:
    return x if isinstance(x, str) else b.f("mov", x)


def _function(b: Builder, fn: str, a: Sequence[Ref], fast: bool) -> str:
    x = a[0]
    if fn == "add":
        return b.f("add_z", *a)
    if fn == "sub":
        return b.f("sub_z", *a)
    if fn == "mul":
        return b.mul(*a)
    if fn == "div":
        return b.div(*a)
    if fn in ("min", "max", "neg", "abs", "floor"):
        return b.f(fn, *a)
    if fn == "exp":
        return _fast_exp2(b, b.f("mul", x, LOG2_E), x, EXP_LOW) if fast else _exp(b, x)
    if fn == "exp2":
        return _fast_exp2(b, x, x, EXP2_LOW) if fast else _exp2(b, x)
    if fn == "log":
        return b.f("mul", b.f("lg2", x), LN2) if fast else _log(b, x)
    if fn == "log2":
        return b.f("lg2", x) if fast else _log2(b, x)
    if fn == "expm1":
        return _expm1(b, x)
    if fn == "log1p":
        return b.f("add_z", _log1p(b, x), 0.0)
    if fn == "sigmoid":
        t = _function(b, "exp", [b.f("neg", b.f("abs", x))], fast)
        d = b.f("add", t, 1.0)
        top = b.f("sel", 1.0, t, b.cmp("ge", x, 0.0))
        # t is 0 or at least 2^-126, and d is 1 unless t is far above that, so
        # the quotient is not subnormal. rcp(1) might be a little less than 1.
        return b.f("mul_z", top, b.f("rcp", d)) if fast else b.f("div", top, d)
    if fn == "softplus":
        t = _function(b, "exp", [b.f("neg", b.f("abs", x))], fast)
        return b.f("add_z", b.f("max", x, 0.0), _log1p(b, t))
    if fn == "logit":
        up = b.cmp("ge", x, 0.5)
        num = b.f("sel", b.fma(2.0, x, -1.0), b.fma(-2.0, x, 1.0), up)
        z = _log1p(b, b.f("div", num, b.f("sel", b.f("sub", 1.0, x), x, up)))
        return b.f("sel", z, b.f("neg", z), up)
    if fn == "logaddexp":
        hi, lo = b.f("max", *a), b.f("min", *a)
        t = _function(b, "exp", [b.f("sub", lo, hi)], fast)
        return b.f("add_z", hi, _log1p(b, t))
    raise ValueError(f"unsupported real fn: {fn!r}")


def function_program(fn: str, *, arity: int = 1, fast: bool = False) -> Tuple[List[Ins], List[str], str]:
    """One function alone: (instructions, operand registers, result register)."""
    b = Builder()
    a = [b.new("f") for _ in range(arity)]
    y = _function(b, fn, a, fast)
    return b.body, a, y


# --------------------------------------------------------------------------
# Lowering a circuit
# --------------------------------------------------------------------------


class _Val(NamedTuple):
    value: Any  # a register, a constant or a known bit; a real is flushed
    valid: Bit
    fine: Bit = True  # finite; only an input, or a select of one, may not be


@dataclass
class RealProgram:
    """A lowered circuit and the order of its kernel parameters."""

    layout: str
    body: List[Ins]
    registers: int
    inputs: List[Tuple[str, str, Any]]  # name, "real" or "bit", size
    outputs: List[Tuple[str, str, Any]]
    sizes: List[Any]  # the distinct sizes, each a parameter
    approx: bool  # uses a hardware approximation, so the bits are the GPU's


def default_layout(case: Mapping[str, Any]) -> str:
    return "lane" if _lane_problem(case) is None else "row"


def _lane_problem(case: Mapping[str, Any]) -> Optional[str]:
    sizes = {size for _, size in check_real_circuit(case).values() if size is not None}
    if any(op["op"] in ("logsumexp", "sum") for op in case["ops"]):
        return "a reduction"
    return "vectors of different sizes" if len(sizes) > 1 else None


class _Lowerer:
    """Vector ops go into loops, as early as their operands allow, and scalar
    ops between them. ``stage`` numbers both: the scalar ops of stage k come
    before the loops of stage k."""

    def __init__(self, case: Mapping[str, Any], layout: str) -> None:
        self.case, self.layout = case, layout
        self.types = check_real_circuit(case)
        if layout not in ("row", "lane"):
            raise ValueError(f"layout must be 'row' or 'lane', not {layout!r}")
        problem = _lane_problem(case)
        if layout == "lane" and problem:
            raise ValueError(f"the lane layout can't run {problem}")
        self.b = Builder()
        self.inputs = {w["name"]: w for w in case["inputs"]}
        self.made = {op["out"]: (i, op) for i, op in enumerate(case["ops"])}
        self.outs = {o["name"] for o in case["outputs"]}
        self.scalars: Dict[str, _Val] = {}
        self.stage: Dict[str, int] = {}
        for w in case["inputs"]:
            self.stage[w["name"]] = 0
        for op in case["ops"]:
            at = max([self.stage[r] for r in self._reads(op)] + [0])
            # A reduction gives its result after its last loop.
            self.stage[op["out"]] = at + {"sum": 1, "logsumexp": 2}.get(op["op"], 0)

    @staticmethod
    def _reads(op: Mapping[str, Any]) -> List[str]:
        refs = list(op.get("args", [])) + [op.get(k) for k in ("x", "mask", "active", "cond")]
        return [r for r in refs if isinstance(r, str)]

    def _is_vector(self, op: Mapping[str, Any]) -> bool:
        """Runs once for each lane (a reduction reads lanes, but gives one)."""
        return self.types[op["out"]][1] is not None

    def lower(self) -> RealProgram:
        b, case = self.b, self.case
        scalar_ops: Dict[int, List[int]] = {}
        loops: Dict[int, Dict[Any, List[Tuple[int, str]]]] = {}
        for i, op in enumerate(case["ops"]):
            k = self.stage[op["out"]]
            if op["op"] in ("sum", "logsumexp"):
                size = self.types[op["x"]][1]
                passes = ["sum"] if op["op"] == "sum" else ["top", "total"]
                for j, what in enumerate(passes):
                    at = k - len(passes) + j
                    loops.setdefault(at, {}).setdefault(size, []).append((i, what))
                scalar_ops.setdefault(k, []).append(i)
            elif self._is_vector(op):
                loops.setdefault(k, {}).setdefault(self.types[op["out"]][1], []).append((i, "op"))
            else:
                scalar_ops.setdefault(k, []).append(i)
        self.acc: Dict[Tuple[int, str], str] = {}
        for w in case["inputs"]:
            if w["size"] is None and any(w["name"] in self._reads(op) for op in case["ops"]):
                self.scalars[w["name"]] = self._load(w)
        for k in range(max([*scalar_ops, *loops, 0]) + 1):
            for i in scalar_ops.get(k, []):
                op = case["ops"][i]
                run = self._finish if op["op"] in ("sum", "logsumexp") else self._op
                self.scalars[op["out"]] = run(i, op, self.scalars.__getitem__, True)
            for size, jobs in loops.get(k, {}).items():
                self._loop(size, jobs)
        for o in case["outputs"]:
            if self.types[o["name"]][1] is None:
                self._store(o["name"], self.scalars[o["name"]])
        outputs = [(o["name"], "bit" if self.types[o["name"]][0] == "bit" else "real",
                    self.types[o["name"]][1]) for o in case["outputs"]]  # fmt: skip
        sizes = list(dict.fromkeys(s for _, s in self.types.values() if s is not None))
        return RealProgram(
            self.layout, b.body, b.count,
            [(w["name"], w["kind"], w["size"]) for w in case["inputs"]], outputs, sizes,
            any(ins[0] in APPROX for ins in walk(b.body)),
        )  # fmt: skip

    # -- wires ------------------------------------------------------------
    def _load(self, w: Mapping[str, Any]) -> _Val:
        if w["kind"] == "bit":
            d = self.b.new("p")
            self.b.emit("ld_p", d, w["name"])
            return _Val(d, True)
        d = self.b.new("f")
        self.b.emit("ld_f", d, w["name"])
        return _Val(self.b.f("add_z", d, 0.0), True, self.b.finite(d))

    def _store(self, name: str, v: _Val) -> None:
        if self.types[name][0] == "bit":
            self.b.emit("st_p", name, self.b.both(v.valid, v.value))
        elif v.valid is False:
            self.b.emit("st_f", name, 0.0, True)
        else:
            self.b.emit("st_f", name, v.value, v.valid)
        self.b.emit("st_p", name + "/valid", v.valid)

    # -- loops ------------------------------------------------------------
    def _loop(self, size: Any, jobs: List[Tuple[int, str]]) -> None:
        b, ops = self.b, self.case["ops"]
        for i, what in jobs:  # accumulators
            if what != "op":
                acc = b.f("mov", float("-inf") if what == "top" else 0.0)
                self.acc[i, what] = acc
        if any(what == "sum" for _, what in jobs):
            self.limit = b.new("f")
            b.emit("lim", self.limit, size)
        outer, b.body = b.body, []
        lanes: Dict[str, _Val] = {}

        def wire(name: str) -> _Val:
            """A wire at this lane. One that an earlier loop had is computed
            again, without its checks: that loop made them."""
            if name in self.scalars:
                return self.scalars[name]
            if name not in lanes:
                if name in self.inputs:
                    lanes[name] = self._load(self.inputs[name])
                else:
                    i, op = self.made[name]
                    lanes[name] = self._op(i, op, wire, False)
            return lanes[name]

        for i, what in jobs:
            op = ops[i]
            if what == "op":
                lanes[op["out"]] = self._op(i, op, wire, True)
                if op["out"] in self.outs:
                    self._store(op["out"], lanes[op["out"]])
            else:
                self._member(i, op, what, wire)
        body, b.body = b.body, outer
        b.emit("loop", size, body)

    def _ref(self, ref: Any, wire: Callable) -> _Val:
        if isinstance(ref, str):
            return wire(ref)
        return _Val(float(ref), True)

    @staticmethod
    def _bit(ref: Any, wire: Callable) -> _Val:
        return wire(ref) if isinstance(ref, str) else _Val(True, True)

    def _fail(self, op: int, cause: int, live: Bit, good: Bit) -> None:
        bad = self.b.both(live, self.b.no(good))
        if bad is not False:
            self.b.emit("fail", 8 * op + cause, bad)

    # -- ops --------------------------------------------------------------
    # A value on a lane that is inactive, or after a failed check, is
    # arbitrary: its validity bit is off, or the kernel has recorded an error.
    def _op(self, i: int, op: Mapping[str, Any], wire: Callable, checked: bool) -> _Val:
        b, kind = self.b, op["op"]
        if kind == "bit_op":
            bits = [self._bit(a, wire) for a in op["args"]]
            if op["fn"] == "not":
                return _Val(b.no(bits[0].value), bits[0].valid)
            (x, x_ok, _), (z, z_ok, _) = bits
            stop = op["fn"] == "or"
            y, ok = (b.either if stop else b.both)(x, z), b.both(x_ok, z_ok)
            if ok is not True:  # a deciding operand is enough
                hits = [b.both(v_ok, v if stop else b.no(v)) for v, v_ok in ((x, x_ok), (z, z_ok))]
                hit = b.either(*hits)
                y = b.either(hit, y) if stop else b.both(b.no(hit), y)
                ok = b.either(hit, ok)
            return _Val(y, ok)
        on, on_ok, _ = self._bit(op["active"], wire)
        live = b.either(on, b.no(on_ok))
        valid = b.both(on, on_ok)
        checks: List[Tuple[int, Bit]] = []
        if kind == "real":
            fn = op["fn"]
            wires = [self._ref(a, wire) for a in op["args"]]
            args = [w.value for w in wires]
            if not any(isinstance(a, str) for a in args):
                args[0] = b.f("mov", args[0])
            y = _function(b, fn, args, op.get("accuracy") == "fast")
            if checked:
                ok, fine = on_ok, True
                for w in wires:
                    ok, fine = b.both(ok, w.valid), b.both(fine, w.fine)
                checks = [(1, ok), (2, fine), (3, self._domain(fn, args))]
                if fn in LIMITS:
                    checks.append((4, b.cmp("le", args[0], float(LIMITS[fn]))))
                elif fn in ("add", "sub", "mul", "div"):
                    checks.append((4, b.finite(y)))
            out = _Val(y, valid)
        elif kind == "real_select":
            c, c_ok, _ = self._bit(op["cond"], wire)
            x, z = (self._ref(a, wire) for a in op["args"])
            if checked:
                ok = b.both(b.both(on_ok, c_ok), b.pick_bit(c, x.valid, z.valid))
                checks = [(1, ok), (2, b.pick_bit(c, x.fine, z.fine))]
            out = _Val(b.pick(c, x.value, z.value), valid)
        elif kind == "compare":
            x, z = (self._ref(a, wire) for a in op["args"])
            if checked:
                checks = [(1, b.both(on_ok, b.both(x.valid, z.valid))), (2, b.both(x.fine, z.fine))]
            left = x.value if isinstance(x.value, str) else b.f("mov", x.value)
            out = _Val(b.cmp(op["rel"], left, z.value), valid)
        else:  # pragma: no cover - check_real_circuit refuses it
            raise ValueError(f"unsupported real circuit op: {kind!r}")
        for cause, good in checks:
            self._fail(i, cause, live, good)
        return out

    def _domain(self, fn: str, args: Sequence[Ref]) -> Bit:
        b, x = self.b, args[0]
        if fn in ("log", "log2"):
            return b.cmp("gt", x, 0.0)
        if fn == "log1p":
            return b.cmp("gt", x, -1.0)
        if fn == "logit":
            return b.both(b.cmp("gt", x, 0.0), b.cmp("lt", x, 1.0))
        if fn == "div":  # a NaN must not add this cause; it has its own
            return b.no(b.cmp("eq", args[1], 0.0))
        return True

    def _member(self, i: int, op: Mapping[str, Any], what: str, wire: Callable) -> None:
        """One lane of a reduction's pass."""
        b = self.b
        on, on_ok, _ = self._bit(op["active"], wire)
        w = wire(op["x"])
        m, m_ok, _ = self._bit(op["mask"], wire)
        x = w.value
        use = b.both(m, m_ok)
        if what != "total":
            live = b.both(b.both(on, on_ok), b.either(m, b.no(m_ok)))
            self._fail(i, 1, live, b.both(m_ok, w.valid))
            self._fail(i, 2, live, w.fine)
        acc = self.acc[i, what]
        if what == "sum":
            self._fail(i, 4, live, b.cmp("le", b.f("abs", x), self.limit))
            y = b.f("add", acc, x)
        elif what == "top":
            y = b.f("max", acc, x)
        else:
            t = _function(b, "exp", [b.f("sub", x, self.acc[i, "top"])], op.get("accuracy") == "fast")
            y = b.f("add", acc, t)
        b.emit("set_f", acc, b.pick(use, y, acc))

    def _finish(self, i: int, op: Mapping[str, Any], wire: Callable, checked: bool) -> _Val:
        """A reduction's result, after its last pass."""
        b = self.b
        on, on_ok, _ = self._bit(op["active"], wire)
        valid = b.both(on, on_ok)
        self._fail(i, 1, True, on_ok)
        if op["op"] == "sum":
            return _Val(b.f("add_z", self.acc[i, "sum"], 0.0), valid)
        top = self.acc[i, "top"]
        # A member is finite, so -inf means none. (If one was not, the op failed.)
        has = b.cmp("gt", top, float("-inf"))
        fast = op.get("accuracy") == "fast"
        y = b.f("add_z", top, _function(b, "log", [self.acc[i, "total"]], fast))
        if op["extended"]:
            y = b.pick(has, y, float("-inf"))
        else:
            self._fail(i, 5, valid, has)
        return _Val(y, valid)


def lower_real(case: Mapping[str, Any], *, layout: Optional[str] = None) -> RealProgram:
    """Check and lower a circuit. ``layout`` None: ``lane`` where possible."""
    return _Lowerer(case, layout or default_layout(case)).lower()


def with_fast(case: Mapping[str, Any]) -> Dict[str, Any]:
    """The circuit with every op that has a fast form marked fast."""
    ops = [{**op, "accuracy": "fast"} if op["op"] == "logsumexp" or op.get("fn") in FAST else op
           for op in case["ops"]]  # fmt: skip
    return {**case, "ops": ops}


def walk(body: Sequence[Ins]):
    """Every instruction, those in loops included."""
    for ins in body:
        yield ins
        if ins[0] == "loop":
            yield from walk(ins[2])


# --------------------------------------------------------------------------
# PTX
# --------------------------------------------------------------------------


def _hex(v: float) -> str:
    return "0f" + struct.pack(">f", v).hex().upper()


def _src(x: Any) -> str:
    if isinstance(x, str):
        return "%" + x
    return _hex(x) if isinstance(x, float) else str(int(x))


def _ptx(ins: Ins) -> str:
    """An instruction that is one line of PTX."""
    op, d, src = ins[0], "%" + ins[1], [_src(x) for x in ins[2:]]
    args = ", ".join([d] + src)
    if op in _F2:
        return f"{_F2[op]} {args};"
    if op in _F1:
        return f"{_F1[op]} {args};"
    if op in _U2:
        return f"{_U2[op]} {args};"
    if op == "set":
        return f"setp.{ins[2]}.f32 {d}, {src[1]}, {src[2]};"
    simple = {
        "fma": "fma.rn.f32", "sel": "selp.f32", "mov": "mov.f32", "set_f": "mov.f32",
        "as_f": "mov.b32", "as_u": "mov.b32", "cvt": "cvt.rn.f32.s32",
        "finite": "testp.finite.f32", "and": "and.pred", "or": "or.pred", "not": "not.pred",
    }  # fmt: skip
    if op in simple:
        return f"{simple[op]} {args};"
    if op == "shl23":
        return f"shl.b32 {args}, 23;"
    raise ValueError(f"no PTX for {ins!r}")


def emit_ptx(prog: RealProgram, *, target: str = DEFAULT_TARGET,
             ptx_version: str = DEFAULT_PTX_VERSION, kernel_name: str = KERNEL_NAME) -> str:
    """The kernel's text. Parameters: a pointer for each input, a value and a
    validity pointer for each output, the error pointer, the batch size, and
    for each size its count and its sum limit.

    In the row layout, lane i of element b of a vector stands at i * batch + b,
    so that neighbouring threads read neighbouring words; in the lane layout it
    stands at b * size + i."""
    row = prog.layout == "row"
    size_of = {n: s for n, _, s in prog.inputs}
    size_of.update({n: s for n, _, s in prog.outputs})
    size_id = {s: k for k, s in enumerate(prog.sizes)}
    in_id = {n: k for k, (n, _, _) in enumerate(prog.inputs)}
    out_id = {n: k for k, (n, _, _) in enumerate(prog.outputs)}
    params = [f".param .u64 p_in{k}" for k in range(len(prog.inputs))]
    for k in range(len(prog.outputs)):
        params += [f".param .u64 p_out{k}", f".param .u64 p_ok{k}"]
    params += [".param .u64 p_err", ".param .u32 p_batch"]
    for k in range(len(prog.sizes)):
        params += [f".param .u32 p_n{k}", f".param .f32 p_lim{k}"]
    body: List[str] = []
    out = body.append

    def address(base: str, size: Any, shift: int) -> None:
        index = "%b64" if size is None else "%at"
        if shift:
            out(f"    shl.b64 %adr, {index}, {shift};")
            index = "%adr"
        out(f"    add.u64 %adr, {base}, {index};")

    def write(instructions: Sequence[Ins]) -> None:
        for ins in instructions:
            op = ins[0]
            if op == "loop":
                k = size_id[ins[1]]
                name = f"{len(body)}"
                out(f"    ld.param.u32 %n, [p_n{k}];")
                if row:
                    out("    mov.u32 %lane, 0;")
                    out("    mov.u64 %at, %b64;")
                    out("    setp.eq.u32 %q, %n, 0;")
                    out(f"    @%q bra $END_{name};")
                    out(f"$LOOP_{name}:")
                    write(ins[2])
                    out("    add.u32 %lane, %lane, 1;")
                    out("    add.u64 %at, %at, %step;")
                    out("    setp.lt.u32 %q, %lane, %n;")
                    out(f"    @%q bra $LOOP_{name};")
                else:
                    out("    setp.ge.u32 %q, %lane, %n;")
                    out(f"    @%q bra $END_{name};")
                    write(ins[2])
                out(f"$END_{name}:")
            elif op == "lim":
                out(f"    ld.param.f32 %{ins[1]}, [p_lim{size_id[ins[2]]}];")
            elif op == "fail":
                guard = "" if ins[2] is True else f"@%{ins[2]} "
                out(f"    {guard}min.u32 %err, %err, {ins[1]};")
            elif op == "ld_f":
                address(f"%in{in_id[ins[2]]}", size_of[ins[2]], 2)
                out(f"    ld.global.f32 %{ins[1]}, [%adr];")
            elif op == "ld_p":
                address(f"%in{in_id[ins[2]]}", size_of[ins[2]], 0)
                out("    ld.global.u8 %byte, [%adr];")
                out(f"    setp.ne.u16 %{ins[1]}, %byte, 0;")
            elif op in ("st_f", "st_p"):
                name, _, flag = ins[1].partition("/")
                size = size_of[name]
                # One thread for each lane: the first writes a scalar output.
                guard = "" if row or size is not None else "@%lead "
                is_f = op == "st_f"
                k = out_id[name]
                address(f"%ok{k}" if flag else f"%out{k}", size, 2 if is_f else 0)
                if is_f:
                    out(f"    add.rn.f32 %word, {_src(ins[2])}, {_hex(0.0)};")
                    value = "%word"
                    if ins[3] is not True:
                        out(f"    selp.f32 %word, {value}, {_hex(0.0)}, %{ins[3]};")
                    out(f"    {guard}st.global.f32 [%adr], {value};")
                else:
                    if isinstance(ins[2], bool):
                        out(f"    mov.u16 %byte, {int(ins[2])};")
                    else:
                        out(f"    selp.u16 %byte, 1, 0, %{ins[2]};")
                    out(f"    {guard}st.global.u8 [%adr], %byte;")
            else:
                out("    " + _ptx(ins))

    write(prog.body)
    n = prog.registers + 1
    lines = [
        f".version {ptx_version}", f".target {target}", ".address_size 64", "",
        f".visible .entry {kernel_name}(", "    " + ",\n    ".join(params), ")", "{",
        f"    .reg .f32 %f<{n}>;", f"    .reg .b32 %u<{n}>;", f"    .reg .pred %p<{n}>;",
        "    .reg .f32 %word;", "    .reg .u16 %byte;",
        "    .reg .u32 %r1, %r2, %batch, %b, %lane, %n, %err;",
        "    .reg .u64 %gid, %total, %wide, %b64, %at, %adr, %step, %perr;",
        "    .reg .pred %q, %lead;",
    ]  # fmt: skip
    pointers = [f"in{k}" for k in range(len(prog.inputs))]
    for k in range(len(prog.outputs)):
        pointers += [f"out{k}", f"ok{k}"]
    if pointers:
        lines.append("    .reg .u64 " + ", ".join("%" + p for p in pointers) + ";")
    lines += [
        "",
        "    mov.u32 %r1, %ctaid.x;", "    mov.u32 %r2, %ntid.x;",
        "    mul.wide.u32 %gid, %r1, %r2;", "    mov.u32 %r1, %tid.x;",
        "    cvt.u64.u32 %wide, %r1;", "    add.u64 %gid, %gid, %wide;",
        "    ld.param.u32 %batch, [p_batch];",
    ]  # fmt: skip
    if row:
        lines += [
            "    cvt.u64.u32 %total, %batch;", "    setp.ge.u64 %q, %gid, %total;",
            "    @%q bra $DONE;", "    mov.u64 %b64, %gid;", "    cvt.u32.u64 %b, %gid;",
            "    mov.u64 %step, %total;",
        ]  # fmt: skip
    else:
        # An element without lanes still has one thread, for its scalar ops.
        lines += ["    ld.param.u32 %n, [p_n0];" if prog.sizes else "    mov.u32 %n, 1;"]
        lines += [
            "    max.u32 %n, %n, 1;", "    mul.wide.u32 %total, %batch, %n;",
            "    setp.ge.u64 %q, %gid, %total;", "    @%q bra $DONE;",
            "    mov.u64 %b64, 0;", "    cvt.u32.u64 %lane, %gid;",
            "    setp.eq.u32 %q, %batch, 1;", "    @%q bra $ONE;",
            "    cvt.u64.u32 %wide, %n;", "    div.u64 %b64, %gid, %wide;",
            "    mul.lo.u64 %wide, %b64, %wide;", "    sub.u64 %wide, %gid, %wide;",
            "    cvt.u32.u64 %lane, %wide;", "$ONE:",
            # n is 0 only if no lane is read or written, so gid is the place.
            "    mov.u64 %at, %gid;", "    setp.eq.u32 %lead, %lane, 0;",
        ]  # fmt: skip
    for p in pointers:
        lines += [f"    ld.param.u64 %{p}, [p_{p}];", f"    cvta.to.global.u64 %{p}, %{p};"]
    lines += [f"    mov.u32 %err, {NO_ERROR};"]
    lines += body
    lines += [
        "    ld.param.u64 %perr, [p_err];", "    cvta.to.global.u64 %perr, %perr;",
        "    shl.b64 %adr, %b64, 2;", "    add.u64 %perr, %perr, %adr;",
    ]  # fmt: skip
    if row:
        lines += ["    st.global.u32 [%perr], %err;"]
    else:  # the host has set it to "no error"
        lines += [
            f"    setp.eq.u32 %q, %err, {NO_ERROR};", "    @%q bra $DONE;",
            "    atom.global.min.u32 %r1, [%perr], %err;",
        ]  # fmt: skip
    lines += ["$DONE:", "    ret;", "}", ""]
    return "\n".join(lines)


# --------------------------------------------------------------------------
# The same instructions on the CPU
# --------------------------------------------------------------------------


def _fma(a: Any, b: Any, c: Any) -> np.ndarray:
    """fma.rn.f32: exact product and sum, rounded once."""
    a, b, c = (np.asarray(v, dtype=np.float64) for v in (a, b, c))
    p = a * b  # exact: 48 bits
    t = p + c
    z = t - p
    err = (p - (t - z)) + (c - z)  # t + err is the exact sum
    # Round to odd, so that rounding again to float32 can't go wrong.
    bits = np.atleast_1d(t).view(np.int64)
    err = np.atleast_1d(np.broadcast_to(err, t.shape))
    fix = np.isfinite(err) & (err != 0) & ((bits & 1) == 0)
    toward = np.where(err > 0, np.inf, -np.inf)
    odd = np.where(fix, np.nextafter(np.atleast_1d(t), toward), np.atleast_1d(t))
    return odd.astype(np.float32).reshape(t.shape)


def _ftz(x: np.ndarray) -> np.ndarray:
    return np.where(np.abs(x) < TINY, np.copysign(np.float32(0.0), x), x)


def _rounded(fn: Callable, x: np.ndarray) -> np.ndarray:
    return _ftz(fn(_ftz(x).astype(np.float64)).astype(np.float32))


_NUMPY: Dict[str, Callable] = {
    "add": lambda a, b: a + b, "sub": lambda a, b: a - b, "mul": lambda a, b: a * b,
    "div": lambda a, b: a / b, "min": np.fmin, "max": np.fmax,
    "add_z": lambda a, b: _ftz(_ftz(a) + _ftz(b)), "sub_z": lambda a, b: _ftz(_ftz(a) - _ftz(b)),
    "mul_z": lambda a, b: _ftz(_ftz(a) * _ftz(b)),
    "neg": lambda a: -a, "abs": np.abs, "floor": np.floor, "fma": _fma,
    "mov": lambda a: a, "set_f": lambda a: a,
    # A stand-in for the hardware's approximations: the true value, rounded.
    "ex2": lambda a: _rounded(np.exp2, a), "lg2": lambda a: _rounded(np.log2, a),
    "rcp": lambda a: _rounded(np.reciprocal, a),
    "sel": lambda a, b, p: np.where(p, a, b),
    "as_f": lambda a: np.ascontiguousarray(a, dtype=np.uint32).view(np.float32),
    "as_u": lambda a: np.ascontiguousarray(a, dtype=np.float32).view(np.uint32),
    "iadd": lambda a, b: a + b, "isub": lambda a, b: a - b, "iand": lambda a, b: a & b,
    "shl23": lambda a: a << np.uint32(23),
    "cvt": lambda a: a.astype(np.int32).astype(np.float32),
    "finite": np.isfinite, "and": lambda a, b: a & b, "or": lambda a, b: a | b, "not": lambda a: ~a,
}  # fmt: skip
_REL = {"lt": np.less, "le": np.less_equal, "gt": np.greater, "ge": np.greater_equal, "eq": np.equal}


def run_body(body: Sequence[Ins], regs: Dict[str, np.ndarray]) -> None:
    """Run instructions without memory or control on arrays, one item per
    thread. ``regs`` maps registers to arrays and is updated."""
    for ins in body:
        regs[ins[1]] = _step(ins, regs)


def _step(ins: Ins, regs: Mapping[str, np.ndarray]) -> np.ndarray:
    op, ty = ins[0], ins[1][0]

    def val(x: Any) -> Any:
        if isinstance(x, str):
            return regs[x]
        return np.float32(x) if isinstance(x, float) else np.uint32(x)

    if op == "set":
        return _REL[ins[2]](val(ins[3]), val(ins[4]))
    y = _NUMPY[op](*(val(x) for x in ins[2:]))
    return np.asarray(y, dtype={"f": np.float32, "u": np.uint32, "p": bool}[ty])


def simulate(prog: RealProgram, inputs: Mapping[str, np.ndarray], batch: int,
             counts: Mapping[Any, int]) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
    """Run the kernel for every thread at once. ``inputs`` are the device
    arrays (flat, in the layout's order); returns the output arrays by
    ``name`` and ``name/valid``, and the error words."""
    row = prog.layout == "row"
    n0 = 1 if row or not prog.sizes else max(counts[prog.sizes[0]], 1)
    gid = np.arange(batch * n0)
    b, lane = gid // n0, gid % n0
    size_of = {n: s for n, _, s in prog.inputs}
    outs: Dict[str, np.ndarray] = {}
    for name, kind, size in prog.outputs:
        length = batch * (1 if size is None else counts[size])
        outs[name] = np.zeros(length, dtype=np.float32 if kind == "real" else np.uint8)
        outs[name + "/valid"] = np.zeros(length, dtype=np.uint8)
        size_of[name] = size_of[name + "/valid"] = size
    err = np.full(len(gid), NO_ERROR, dtype=np.uint32)
    regs: Dict[str, np.ndarray] = {}

    def threads(v: Any, count: int) -> np.ndarray:
        return np.broadcast_to(np.asarray(v), (count,))

    def go(body: Sequence[Ins], who: np.ndarray, at: Optional[np.ndarray], env: Dict) -> None:
        for ins in body:
            op = ins[0]
            if op == "loop":
                n = counts[ins[1]]
                if row:
                    for i in range(n):
                        go(ins[2], who, i * batch + b, env)
                else:
                    inside = lane < n
                    here = {k: threads(v, len(who))[inside] for k, v in env.items()}
                    go(ins[2], who[inside], gid[inside], here)
            elif op == "lim":
                env[ins[1]] = sum_limit(counts[ins[2]])
            elif op == "fail":
                bad = who if ins[2] is True else who[threads(env[ins[2]], len(who))]
                err[bad] = np.minimum(err[bad], np.uint32(ins[1]))
            elif op in ("ld_f", "ld_p"):
                v = inputs[ins[2]][b[who] if size_of[ins[2]] is None else at]
                env[ins[1]] = v if op == "ld_f" else v != 0
            elif op in ("st_f", "st_p"):
                name = ins[1]
                if op == "st_f":
                    v = env[ins[2]] if isinstance(ins[2], str) else np.float32(ins[2])
                    v = v + np.float32(0.0)
                    if ins[3] is not True:
                        v = np.where(env[ins[3]], v, np.float32(0.0))
                else:
                    v = env[ins[2]] if isinstance(ins[2], str) else ins[2]
                v = threads(v, len(who))
                if size_of[name] is not None:
                    outs[name][at] = v
                else:
                    lead = lane[who] == 0
                    outs[name][b[who][lead]] = v[lead]
            else:
                env[ins[1]] = _step(ins, env)

    with np.errstate(all="ignore"):
        go(prog.body, np.arange(len(gid)), None, regs)
    words = np.full(batch, NO_ERROR, dtype=np.uint32)
    np.minimum.at(words, b, err)
    return outs, words


# --------------------------------------------------------------------------
# Host side
# --------------------------------------------------------------------------


class RealBatch(NamedTuple):
    """``outputs``: name -> (values, valid), each (batch,) or (batch, size).
    ``op`` is the failing op of each batch element or -1, and ``cause`` its
    code (``real_circuit.CAUSES``). A failed element's outputs mean nothing:
    they are 0 and not valid."""

    outputs: Dict[str, Tuple[np.ndarray, np.ndarray]]
    op: np.ndarray
    cause: np.ndarray


class RealPtx:
    """A real circuit on ``engine="cuda"`` (needs ``cuda-python``) or ``"sim"``."""

    def __init__(self, case: Mapping[str, Any], *, layout: Optional[str] = None,
                 engine: str = "sim", target: str = DEFAULT_TARGET,
                 ptx_version: str = DEFAULT_PTX_VERSION, device: int = 0) -> None:
        if engine not in ("sim", "cuda"):
            raise ValueError(f"engine must be 'sim' or 'cuda', not {engine!r}")
        self.case, self.engine = case, engine
        self.prog = lower_real(case, layout=layout)
        self.ptx = emit_ptx(self.prog, target=target, ptx_version=ptx_version)
        self._kernel: Any = None
        if engine == "cuda":
            from .ptx_backend import CudaKernel

            self._kernel = CudaKernel(self.ptx, device=device, kernel_name=KERNEL_NAME)

    # -- arrays -----------------------------------------------------------
    def _arrays(self, inputs: Mapping[str, Any]) -> Tuple[Dict[str, np.ndarray], int, Dict[Any, int]]:
        """Checked device arrays, the batch size and the lanes of each size."""
        batch: Optional[int] = None
        counts: Dict[Any, int] = {s: s for s in self.prog.sizes if not isinstance(s, str)}
        arrays = {}
        for name, kind, size in self.prog.inputs:
            a = np.asarray(inputs[name])
            if kind == "bit" and a.dtype != bool:
                raise TypeError(f"real circuit: {name!r} must be Boolean, not {a.dtype}")
            if a.ndim != (1 if size is None else 2):
                raise ValueError(f"real circuit: {name!r} has shape {a.shape}")
            batch = a.shape[0] if batch is None else batch
            lanes = None if size is None else counts.setdefault(size, a.shape[1])
            if a.shape != ((batch,) if size is None else (batch, lanes)):
                raise ValueError(f"real circuit: {name!r} has shape {a.shape}, not {(batch, lanes)}")
            if kind == "real" and a.dtype != np.float32:
                # A cast could move a value across a domain's end or the flush.
                with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                    f = a.astype(np.float32)
                    if not np.all(np.isnan(f) & (a != a) | (f.astype(a.dtype) == a)):
                        raise ValueError(f"real circuit: {name!r} is not float32")
                a = f
            if size is not None and self.prog.layout == "row":
                a = a.T
            arrays[name] = np.ascontiguousarray(
                a, dtype=np.uint8 if kind == "bit" else np.float32).reshape(-1)  # fmt: skip
        for size, n in counts.items():
            if n > MAX_MEMBERS:
                raise ValueError(f"real circuit: {n} lanes, over {MAX_MEMBERS}")
        return arrays, 1 if batch is None else batch, counts

    def threads(self, batch: int, counts: Mapping[Any, int]) -> int:
        lanes = self.prog.layout == "lane" and self.prog.sizes
        return batch * (max(counts[self.prog.sizes[0]], 1) if lanes else 1)

    def _launch(self, arrays: Mapping[str, np.ndarray], batch: int,
                counts: Mapping[Any, int]) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
        self.upload(arrays, batch, counts)
        self.start()
        self._kernel.synchronize()
        outs = {}
        for name, kind, size in self.prog.outputs:
            length = batch * (1 if size is None else counts[size])
            for key, dtype in ((name, np.float32 if kind == "real" else np.uint8),
                               (name + "/valid", np.uint8)):  # fmt: skip
                host = np.zeros(length, dtype=dtype)
                outs[key] = self._kernel.download("out " + key, host) if length else host
        err = np.zeros(batch, dtype=np.uint32)
        return outs, self._kernel.download("err", err)

    def upload(self, arrays: Mapping[str, np.ndarray], batch: int, counts: Mapping[Any, int]) -> None:
        """Fill the device buffers and set the parameters of ``start``."""
        import ctypes

        k = self._kernel
        ptrs = []
        for name, _, _ in self.prog.inputs:
            a = arrays[name]
            ptrs.append(k.upload("in " + name, a) if a.size else k._buffer("in " + name, 0))
        for name, kind, size in self.prog.outputs:
            length = batch * (1 if size is None else counts[size])
            ptrs.append(k._buffer("out " + name, length * (4 if kind == "real" else 1)))
            ptrs.append(k._buffer("out " + name + "/valid", length))
        ptrs.append(k.upload("err", np.full(batch, NO_ERROR, dtype=np.uint32)))
        values: List[Any] = [*ptrs, batch]
        types: List[Any] = [None] * len(ptrs) + [ctypes.c_uint32]
        for s in self.prog.sizes:
            values += [counts[s], float(sum_limit(counts[s]))]
            types += [ctypes.c_uint32, ctypes.c_float]
        self._args = (tuple(values), tuple(types))
        self._threads = self.threads(batch, counts)

    def start(self, block: int = 128) -> None:
        """Launch the kernel on the uploaded buffers, without waiting."""
        from .ptx_backend import _cu_check, cu

        k = self._kernel
        grid = (self._threads + block - 1) // block
        _cu_check(cu.cuLaunchKernel(k.fn, grid, 1, 1, block, 1, 1, 0, k.stream, self._args, 0))

    def time_ms(self, inputs: Mapping[str, Any], *, iters: int = 20) -> float:
        """Mean device time of one launch in ms, by CUDA events."""
        from .ptx_backend import _cu_check, cu

        if self._kernel is None:
            raise RuntimeError("time_ms needs engine='cuda'")
        self.upload(*self._arrays(inputs))
        stream = self._kernel.stream
        marks = [_cu_check(cu.cuEventCreate(0)) for _ in range(2)]
        self.start()  # warm
        _cu_check(cu.cuEventRecord(marks[0], stream))
        for _ in range(iters):
            self.start()
        _cu_check(cu.cuEventRecord(marks[1], stream))
        _cu_check(cu.cuEventSynchronize(marks[1]))
        ms = float(_cu_check(cu.cuEventElapsedTime(*marks)))
        for m in marks:
            _cu_check(cu.cuEventDestroy(m))
        return ms / iters

    # -- running ----------------------------------------------------------
    def run_batch(self, inputs: Mapping[str, Any]) -> RealBatch:
        """Run a batch: scalars of shape (batch,), vectors (batch, size), bits
        Boolean. As in ``evaluate``, a real that is no float32 is a ValueError
        and never rounded; that is about the call, not an ``eval_error``."""
        arrays, batch, counts = self._arrays(inputs)
        if batch == 0:
            raise ValueError("real circuit: an empty batch")
        if self.engine == "sim":
            outs, err = simulate(self.prog, arrays, batch, counts)
        else:
            outs, err = self._launch(arrays, batch, counts)
        bad = err != NO_ERROR
        found = {}
        for name, kind, size in self.prog.outputs:
            pair = []
            for key in (name, name + "/valid"):
                a = outs[key]
                if size is not None:
                    row = self.prog.layout == "row"
                    a = a.reshape(counts[size], batch).T if row else a.reshape(batch, counts[size])
                if kind == "bit" or key != name:
                    a = a != 0
                a = np.array(a)
                a[bad] = 0
                pair.append(a)
            found[name] = (pair[0], pair[1])
        op = np.where(bad, (err >> np.uint32(3)).astype(np.int32), -1)
        return RealBatch(found, op, np.where(bad, err & np.uint32(7), 0).astype(np.int32))

    def evaluate(self, inputs: Mapping[str, Any]) -> RealResult:
        """One input set, as ``evaluate_real_numpy`` takes and returns it."""
        one = {k: v[None] for k, v in _host_inputs(self.case, inputs).items()}
        got = self.run_batch(one)
        outs = {k: (v[0], ok[0]) for k, (v, ok) in got.outputs.items()}
        return _host_result(self.case, outs, got.op[0], got.cause[0])

    def close(self) -> None:
        if self._kernel is not None:
            self._kernel.close()
            self._kernel = None
