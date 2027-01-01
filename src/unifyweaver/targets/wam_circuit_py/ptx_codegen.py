# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Circuit IR -> PTX code generator (opt-in GPU backend, exact mode).

One circuit **step** (one pass over the prepared ops) becomes one fused PTX
kernel. Each GPU thread runs the whole straight-line step for one state of
a batch; there is no inter-thread communication. Values live in virtual
registers (``ptxas`` allocates the real ones); wires are loaded from the
thread's slot block at the start and stored back at the end; tables stay in
global memory because ``index_read`` indexes them at run time.

The lowering produces a flat list of PTX-shaped instructions (``Ir``). Two
consumers read that one list:

* ``emit_ptx`` prints it as PTX text for ``ptxas`` / the CUDA driver;
* ``simulate`` runs it on the CPU with PTX's conversion and comparison rules
  (``cvt.rzi`` truncation and saturation, NaN to 0, ``cvt.rn`` rounding), so
  the lowering itself can be checked against NumPy and the Prolog oracle on
  every fixture without a GPU.

Exact mode (A4/A13) matches the reference evaluator (``evaluator.py``):
affine and ReGLU arithmetic is ``s64``, and the reference's checks are
numbered in op order. A thread records only its **first** failing check
and the offending value, and ``and`` / ``or`` only check operands the
reference would evaluate. The host turns that number back into the
reference's exact ``ValueError`` message.

By default the kernel keeps only the checks that can be the *first* to
fail: affine product and partial sum, ReGLU product, declared grid ranges,
and the plan-time literal, weight, bias, ``param`` and ``slot_assign``
index checks. The reference also re-checks that every value it *reads*
(affine inputs, ReGLU gate and value, boolean operands, the
``index_read`` index and the value read back) is an exact integer. Those
can never fail first: ``state0`` is validated on the host, and every value
an op produces is either guarded by one of the kept checks or is 0/1 or a
validated constant, so by induction every register holds an exact integer
within ±2^24 until a kept check has already failed. Dropping them changes
no result and no message, and roughly halves the kernel.
``paranoid=True`` keeps them all; the tests compare both forms.

The lowering also tracks a sound integer range for every value. A range
check that provably passes is left out, and when every product and partial
sum of an affine (or a ReGLU product) provably stays within ±2^24 the op
runs in plain ``f32`` (exact for such integers) with no ``s64``
conversion at all. Values loaded from state are bounded by ±2^24, or by
their declared grids when ``assume_grids=True``. The reference does not
require ``state0`` to respect the grids, so the host only uses the
grid-assuming kernel after checking ``state0`` against them; later states
keep to the grids because every write is grid-checked. After a check that
is kept, the range is clamped to what the check allows: if the check fails,
it is the first failure and the rest of the step no longer matters.

The affine lowering is the simple one: one ``mul.lo.s64`` / ``add.s64`` per
term, in order. Circuit weights are mostly small and sparse, so this is
fine for now; tiling a dense affine through shared memory (or skipping zero
weights at generation time, which already happens because zero-weight terms
are never exported) is the place to look if large dense layers appear.
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from .backend import FP32_EXACT_INT_MAX, check_exact_int

NO_VIOLATION = 0xFFFFFFFF
KERNEL_NAME = "circuit_step"
DEFAULT_TARGET = "sm_75"  # GTX 1660 SUPER (Turing, no tensor cores)
DEFAULT_PTX_VERSION = "7.0"  # CUDA 11.0+; accepted by every driver that runs sm_75

_EXACT_MSG = (
    "fp32_exact_int({ctx}) violated by {val} (exact mode requires integer in "
    f"[-{FP32_EXACT_INT_MAX}, {FP32_EXACT_INT_MAX}])"
)


# --------------------------------------------------------------------------
# Instruction list
# --------------------------------------------------------------------------
# Register names carry their PTX type: %f (f32), %d (f64), %l (s64), %p (pred).
# Each instruction is a tuple whose first item is the opcode below.
#
#   ("ld_wire", dst_f, k)            dst = slots[k]
#   ("st_wire", k, src_f)            slots[k] = src
#   ("ld_tab", dst_f, off, idx_l)    dst = tables[off + idx]
#   ("ld_tab_if", dst_f, off, idx_l, p)
#                                    the same where p holds, else dst = 0
#                                    and nothing is loaded
#   ("st_tab", pos, src_f)           tables[pos] = src
#   ("mov_f", dst_f, float)          ("mov_l", dst_l, int)   ("mov_p", dst_p, bool)
#   ("cvt_l_f", dst_l, src_f)        cvt.rzi.s64.f32
#   ("cvt_f_l", dst_f, src_l)        cvt.rn.f32.s64
#   ("cvt_d_f", dst_d, src_f)        cvt.f64.f32
#   ("cvt_d_l", dst_d, src_l)        cvt.rn.f64.s64
#   ("setp", cmp, ty, dst_p, a, b)   ty in f32/s64; b a register or immediate
#   ("and_p", d, a, b) ("or_p", d, a, b) ("not_p", d, a)
#   ("selp", ty, dst, a, b, p)       ty in f32/s64; a/b registers or immediates
#   ("add_l", d, a, b) ("mul_l", d, a, b) ("abs_l", d, a)
#   ("add_f", d, a, b) ("mul_f", d, a, b)   add.rn.f32 / mul.rn.f32
#   ("max_l", d, a, b) ("min_l", d, a, b)
#   ("check", k, ok_p, src, ty)      first failing check wins; on failure
#                                    bad = cvt.f64.<ty>(src) (ty f32/s64/None)
#   ("latch", p)                     latch |= p  (index_read set incomplete)
#   ("st_list", name, pos_f, srcs, p)
#                                    if p and pos < M: element pos of the
#                                    row's list output ``name`` = srcs, an
#                                    f32 register per field (row kernels
#                                    only, notes §10.7, §10.9). p implies
#                                    pos >= 0: cvt.rzi.u32 would turn a
#                                    negative pos into 0, so op_list_store
#                                    tests it before the conversion
#
# For the in-kernel loop of a row kernel (note §11, ``loop_program``):
#
#   ("label", name)                  a branch target
#   ("bra", p, name)                 go to ``name`` when p holds
#   ("mov", ty, dst, src)            dst = src (ty f32)
#   ("reset_checks",)                first-check, viol, bad and latch as at
#                                    the start of a thread (a fresh pass)
#   ("viol_none", dst_p)             dst = no check has failed
#   ("get_latch", dst_p)             dst = latch
Ir = Tuple[Any, ...]

Interval = Tuple[int, int]
_FULL: Interval = (-FP32_EXACT_INT_MAX, FP32_EXACT_INT_MAX)


def _within(iv: Interval, lo: float = -FP32_EXACT_INT_MAX, hi: float = FP32_EXACT_INT_MAX) -> bool:
    return lo <= iv[0] and iv[1] <= hi


def _clamp(iv: Interval, lo: float = -FP32_EXACT_INT_MAX, hi: float = FP32_EXACT_INT_MAX) -> Interval:
    a = max(iv[0], math.ceil(lo))
    b = min(iv[1], math.floor(hi))
    return (a, b) if a <= b else (a, a)


def _hull(*ivs: Interval) -> Interval:
    return (min(i[0] for i in ivs), max(i[1] for i in ivs))


def _mul_iv(a: Interval, b: Interval) -> Interval:
    c = [a[0] * b[0], a[0] * b[1], a[1] * b[0], a[1] * b[1]]
    return (min(c), max(c))


@dataclass
class Check:
    """One numbered check. ``kind`` is exact, grid or static.

    A static check raises ``exc`` (ValueError, KeyError or TypeError, as the
    reference would) with ``message``; see ``Check.error``.
    """

    kind: str
    context: str
    lo: float = 0.0
    hi: float = 0.0
    message: str = ""
    exc: str = "ValueError"

    def error(self, bad: float) -> Exception:
        """The exception the reference raises for this check."""
        exc = {"ValueError": ValueError, "KeyError": KeyError, "TypeError": TypeError}[self.exc]
        return exc(self.render(bad))

    def render(self, bad: float) -> str:
        if self.kind == "exact":
            val = str(int(bad)) if bad == int(bad) else str(bad)
            return _EXACT_MSG.format(ctx=self.context, val=val)
        if self.kind == "grid":
            return (
                f"grid({self.context}, {self.lo}, {self.hi}) violated by {bad} "
                f"(FP32 exact-int max ±{FP32_EXACT_INT_MAX})"
            )
        return self.message


@dataclass
class CircuitProgram:
    """A lowered circuit step: instructions plus the host-side layout."""

    ir: List[Ir]
    checks: List[Check]
    wire_names: List[str]
    table_names: List[str]
    table_offset: Dict[str, int]
    table_len: Dict[str, int]
    grids: Dict[str, Tuple[float, float]]
    fail_index: int
    incomplete_index: int
    done_index: Optional[int]
    reg_types: Dict[str, str] = field(default_factory=dict)
    # The sound integer range of each f32 register (see the module
    # docstring); used by ``loop_program`` to find unproved carried values.
    iv: Dict[str, Interval] = field(default_factory=dict)
    paranoid: bool = False
    # List outputs written by ``list_store`` ops (note §10.7): name ->
    # (length wire, element column names).
    lists: Dict[str, Tuple[str, List[str]]] = field(default_factory=dict)
    # Fields per element of a list whose elements are flat terms (note
    # §10.9): its columns are one block of M per field. 1 when absent.
    list_fields: Dict[str, int] = field(default_factory=dict)

    def list_width(self, name: str) -> int:
        """M, the most elements list ``name`` holds."""
        return len(self.lists[name][1]) // self.list_fields.get(name, 1)

    @property
    def n_wires(self) -> int:
        return len(self.wire_names)

    @property
    def table_total(self) -> int:
        return sum(self.table_len.values())


class _Lowerer:
    """Lower a case's ops to ``Ir``, mirroring ``evaluator._eval_one``."""

    def __init__(
        self, case: Mapping[str, Any], *, paranoid: bool = False, assume_grids: bool = False
    ) -> None:
        self.paranoid = paranoid
        self.assume_grids = assume_grids and not paranoid
        # Known integer range of each f32 value register (sound; see docs).
        self.iv: Dict[str, Interval] = {}
        decls = case["decls"]
        state0 = case["state0"]
        self.grids: Dict[str, Tuple[float, float]] = {}
        for t in decls["tables"]:
            self.grids[t["name"]] = (float(t["grid"][0]), float(t["grid"][1]))
        for w in decls["wires"]:
            self.grids[w["name"]] = (float(w["grid"][0]), float(w["grid"][1]))
        self.lists: Dict[str, Tuple[str, List[str]]] = {}
        self.list_fields: Dict[str, int] = {}
        for l in decls.get("lists", []):
            if l["name"] in self.lists:               # not collapsed silently ([dot])
                raise ValueError(f"list {l['name']!r} is declared twice")
            self.lists[l["name"]] = (l["length"], list(l["elements"]))
            n = l.get("fields", 1)
            if type(n) is not int or n < 1 or len(l["elements"]) % n:
                raise ValueError(f"list {l['name']!r}: {len(l['elements'])} element columns "
                                 f"do not make blocks for {n!r} fields")
            self.list_fields[l["name"]] = n
        self.wire_names = list(state0["wires"].keys())
        self.wire_index = {n: i for i, n in enumerate(self.wire_names)}
        self.table_names = list(state0["tables"].keys())
        self.table_len = {n: len(v) for n, v in state0["tables"].items()}
        self.table_offset: Dict[str, int] = {}
        off = 0
        for n in self.table_names:
            self.table_offset[n] = off
            off += self.table_len[n]
        for required in ("fail", "incomplete"):
            if required not in self.wire_index:
                raise KeyError(f"circuit_name: {required}")
        self.ir: List[Ir] = []
        self.checks: List[Check] = []
        self.counter = 0
        self.reg_types: Dict[str, str] = {}
        # name -> current f32 register
        self.cur: Dict[str, str] = {}

    # -- registers --------------------------------------------------------
    def reg(self, ty: str) -> str:
        prefix = {"f32": "%f", "f64": "%d", "s64": "%l", "pred": "%p"}[ty]
        self.counter += 1
        r = f"{prefix}{self.counter}"
        self.reg_types[r] = ty
        return r

    def emit(self, *ins: Any) -> None:
        self.ir.append(tuple(ins))

    def const_f(self, v: float) -> str:
        r = self.reg("f32")
        self.emit("mov_f", r, float(v))
        if float(v) == int(v):
            self.iv[r] = (int(v), int(v))
        return r

    def iv_of(self, r: str) -> Interval:
        return self.iv.get(r, _FULL)

    def grid_iv(self, name: str) -> Interval:
        if self.assume_grids and name in self.grids:
            lo, hi = self.grids[name]
            return _clamp(_FULL, lo, hi)
        return _FULL

    def skip(self, provable: bool) -> bool:
        """Leave a range check out when it provably passes (not paranoid)."""
        return provable and not self.paranoid

    def const_p(self, v: bool) -> str:
        r = self.reg("pred")
        self.emit("mov_p", r, bool(v))
        return r

    # -- checks -----------------------------------------------------------
    def add_check(self, check: Check) -> int:
        self.checks.append(check)
        return len(self.checks) - 1

    def gate(self, ok: str, active: Optional[str]) -> str:
        if active is None:
            return ok
        na = self.reg("pred")
        self.emit("not_p", na, active)
        eff = self.reg("pred")
        self.emit("or_p", eff, ok, na)
        return eff

    def check(
        self, k: int, ok: str, src: Optional[str], ty: Optional[str],
        active: Optional[str] = None,
    ) -> None:
        self.emit("check", k, self.gate(ok, active), src, ty)

    def to_int(self, x: str) -> str:
        xi = self.reg("s64")
        self.emit("cvt_l_f", xi, x)
        return xi

    def exact_ok(self, x: str, xi: str) -> str:
        """Pred: f32 ``x`` (already converted to ``xi``) is an exact ±2^24 int."""
        back = self.reg("f32")
        self.emit("cvt_f_l", back, xi)
        is_int = self.reg("pred")
        self.emit("setp", "eq", "f32", is_int, back, x)
        ok = self.reg("pred")
        self.emit("and_p", ok, is_int, self.within_l(xi))
        return ok

    def read_check(
        self, context: str, x: str, xi: Optional[str] = None,
        active: Optional[str] = None,
    ) -> Optional[str]:
        """Exactness re-check of a value the reference reads.

        Only emitted with ``paranoid=True`` (see the module docstring).
        Returns the s64 conversion when one was made.
        """
        if not self.paranoid:
            return xi
        k = self.add_check(Check("exact", context))
        if xi is None:
            xi = self.to_int(x)
        self.check(k, self.exact_ok(x, xi), x, "f32", active)
        return xi

    def within_l(self, xi: str) -> str:
        a = self.reg("s64")
        self.emit("abs_l", a, xi)
        p = self.reg("pred")
        self.emit("setp", "le", "s64", p, a, FP32_EXACT_INT_MAX)
        return p

    def static_int(self, raw: Any, context: str) -> Tuple[int, Optional[int]]:
        """Validate a plan-time number; a failure becomes an ordered check."""
        try:
            return check_exact_int(raw, context), None
        except ValueError as exc:
            return 0, self.add_check(Check("static", context, message=str(exc)))

    def emit_static_fail(self, k: Optional[int], active: Optional[str] = None) -> None:
        if k is None:
            return
        self.check(k, self.const_p(False), None, None, active)

    # -- operands ---------------------------------------------------------
    def deferred_error(self, exc: str, message: str, active: Optional[str] = None) -> None:
        """An error the reference raises only when it reaches this point.

        A structural problem (a name nothing defines yet, a malformed
        boolean operand or expression, an unsupported op) is an always-failing
        ordered check, gated by ``active``, not a raise while lowering: the
        reference meets it at run time, so ``and(0, missing_wire)`` is 0 and
        an earlier op's error is still the one reported.
        """
        self.emit_static_fail(self.add_check(Check("static", "", message=message, exc=exc)), active)

    def read(self, src: Any, active: Optional[str] = None) -> str:
        if isinstance(src, (int, float)):
            iv, bad = self.static_int(src, f"literal({src})")
            self.emit_static_fail(bad, active)
            return self.const_f(iv)
        if not isinstance(src, str):
            # What the reference's _lookup raises: Python's own TypeError
            # for an unhashable value, otherwise "not a defined name". Make
            # the same dict membership test, so the message is that
            # operation's wording on any Python (3.14 differs from hash()).
            try:
                src in self.wire_index  # noqa: B015 - the lookup is the point
            except TypeError as exc:
                self.deferred_error("TypeError", str(exc), active)
            else:
                self.deferred_error("KeyError", f"circuit_name: {src}", active)
            return self.const_f(0)
        if src not in self.cur:
            self.deferred_error("KeyError", f"circuit_name: {src}", active)
            return self.const_f(0)
        return self.cur[src]

    def bind(self, name: str, value: str) -> None:
        if name in self.wire_index:
            lo, hi = self.grids[name]
            self.read_check(f"grid({name})", value)
            if not self.skip(_within(self.iv_of(value), lo, hi)):
                k2 = self.add_check(Check("grid", name, lo, hi))
                self.check(k2, self.in_range_f(value, lo, hi), value, "f32")
                self.iv[value] = _clamp(self.iv_of(value), lo, hi)
        self.cur[name] = value

    def in_range_f(self, v: str, lo: float, hi: float) -> str:
        p1 = self.reg("pred")
        self.emit("setp", "ge", "f32", p1, v, float(lo))
        p2 = self.reg("pred")
        self.emit("setp", "le", "f32", p2, v, float(hi))
        p = self.reg("pred")
        self.emit("and_p", p, p1, p2)
        return p

    # -- program ----------------------------------------------------------
    def lower(self, ops: Sequence[Mapping[str, Any]]) -> CircuitProgram:
        for name, k in self.wire_index.items():
            r = self.reg("f32")
            self.emit("ld_wire", r, k)
            self.iv[r] = self.grid_iv(name)
            self.cur[name] = r
        for op in ops:
            kind = op["op"]
            fn = getattr(self, f"op_{kind}", None)
            if fn is None:
                self.deferred_error("ValueError", f"unsupported circuit op: {kind!r}")
                continue
            fn(op)
        for name, k in self.wire_index.items():
            self.emit("st_wire", k, self.cur[name])
        return CircuitProgram(
            ir=self.ir,
            checks=self.checks,
            wire_names=self.wire_names,
            table_names=self.table_names,
            table_offset=self.table_offset,
            table_len=self.table_len,
            grids=self.grids,
            fail_index=self.wire_index["fail"],
            incomplete_index=self.wire_index["incomplete"],
            done_index=self.wire_index.get("done"),
            reg_types=self.reg_types,
            iv=self.iv,
            paranoid=self.paranoid,
            lists=self.lists,
            list_fields=self.list_fields,
        )

    def op_affine(self, op: Mapping[str, Any]) -> None:
        out = op["out"]
        bias, bias_bad = self.static_int(op["bias"], f"affine_bias({out})")
        self.emit_static_fail(bias_bad)
        # Reads and plan-time checks keep the reference's order.
        terms = []
        for term in op["terms"]:
            x = self.read(term["x"])
            w, w_bad = self.static_int(term["w"], f"affine_weight({out},{term['x']})")
            self.emit_static_fail(w_bad)
            terms.append((x, int(w), term))
        # Range analysis: which product / partial checks can fail?
        total_iv: Interval = (int(bias), int(bias))
        plan = []
        for x, w, term in terms:
            prod_iv = _mul_iv(self.iv_of(x), (w, w))
            prod_ok = _within(prod_iv)
            prod_iv = _clamp(prod_iv)
            nxt = (total_iv[0] + prod_iv[0], total_iv[1] + prod_iv[1])
            part_ok = _within(nxt)
            total_iv = _clamp(nxt)
            plan.append((x, w, term, self.skip(prod_ok), self.skip(part_ok)))
        if all(p and q for _x, _w, _t, p, q in plan):
            # Every intermediate is an integer within ±2^24: f32 is exact.
            acc = self.const_f(int(bias))
            for x, w, _term, _p, _q in plan:
                if w == 0:
                    continue
                if w == 1:
                    t = x
                else:
                    t = self.reg("f32")
                    self.emit("mul_f", t, x, float(w))
                nxt_r = self.reg("f32")
                self.emit("add_f", nxt_r, acc, t)
                acc = nxt_r
            self.iv[acc] = total_iv
            self.bind(out, acc)
            return
        total = self.reg("s64")
        self.emit("mov_l", total, int(bias))
        for x, w, term, prod_safe, part_safe in plan:
            xi = self.to_int(x)
            self.read_check(f"affine_input({out},{term['x']})", x, xi)
            prod = self.reg("s64")
            self.emit("mul_l", prod, xi, w)
            if not prod_safe:
                k_pr = self.add_check(
                    Check("exact", f"affine_product({out},{term['w']},{term['x']})")
                )
                self.check(k_pr, self.within_l(prod), prod, "s64")
            nxt = self.reg("s64")
            self.emit("add_l", nxt, total, prod)
            total = nxt
            if not part_safe:
                k_pa = self.add_check(Check("exact", f"affine_partial({out})"))
                self.check(k_pa, self.within_l(total), total, "s64")
        out_f = self.reg("f32")
        self.emit("cvt_f_l", out_f, total)
        self.iv[out_f] = total_iv
        self.bind(out, out_f)

    def op_reglu(self, op: Mapping[str, Any]) -> None:
        out = op["out"]
        g = self.read(op["gate"])
        v = self.read(op["val"])
        g_iv = self.iv_of(g)
        v_iv = self.iv_of(v)
        # Prolog: (G > 0 -> R is G * V ; R = 0). The product only matters
        # for G >= 1.
        if g_iv[1] >= 1:
            prod_iv = _mul_iv((max(g_iv[0], 1), g_iv[1]), v_iv)
        else:
            prod_iv = (0, 0)
        prod_safe = self.skip(_within(prod_iv))
        out_iv = _clamp(prod_iv)
        if g_iv[0] <= 0:
            out_iv = _hull(out_iv, (0, 0))
        if prod_safe and not self.paranoid:
            use = self.reg("pred")
            self.emit("setp", "gt", "f32", use, g, 0.0)
            prod_f = self.reg("f32")
            self.emit("mul_f", prod_f, g, v)
            r = self.reg("f32")
            self.emit("selp", "f32", r, prod_f, 0.0, use)
            self.iv[r] = out_iv
            self.bind(out, r)
            return
        gi = self.to_int(g)
        self.read_check(f"reglu_gate({out})", g, gi)
        vi = self.to_int(v)
        self.read_check(f"reglu_val({out})", v, vi)
        use = self.reg("pred")
        self.emit("setp", "gt", "s64", use, gi, 0)
        prod = self.reg("s64")
        self.emit("mul_l", prod, gi, vi)
        if not prod_safe:
            k_p = self.add_check(Check("exact", f"reglu_product({out})"))
            self.check(k_p, self.within_l(prod), prod, "s64", active=use)
        r = self.reg("s64")
        self.emit("selp", "s64", r, prod, 0, use)
        out_f = self.reg("f32")
        self.emit("cvt_f_l", out_f, r)
        self.iv[out_f] = out_iv
        self.bind(out, out_f)

    def op_param(self, op: Mapping[str, Any]) -> None:
        out = op["out"]
        iv, bad = self.static_int(op["init"], f"param({out})")
        self.emit_static_fail(bad)
        self.bind(out, self.const_f(iv))

    def op_index_read(self, op: Mapping[str, Any]) -> None:
        """``out = table[index]``. An optional ``when`` is a 0/1 wire and a
        promise by whoever wrote the op: the cell is 0 wherever ``when`` is
        0 (note §10.7). The value is the same with or without it, so other
        backends may ignore it; here no load runs where it is 0."""
        out = op["out"]
        tname = op["table"]
        i = self.read(op["index"])
        n = self.table_len[tname]
        ii = self.to_int(i)
        self.read_check(f"index_read({op['index']})", i, ii)
        if n == 0:
            inb = self.const_p(False)
            gathered = self.const_f(0.0)
        else:
            p_lo = self.reg("pred")
            self.emit("setp", "ge", "s64", p_lo, ii, 0)
            p_hi = self.reg("pred")
            self.emit("setp", "lt", "s64", p_hi, ii, n)
            inb = self.reg("pred")
            self.emit("and_p", inb, p_lo, p_hi)
            c1 = self.reg("s64")
            self.emit("max_l", c1, ii, 0)
            c2 = self.reg("s64")
            self.emit("min_l", c2, c1, n - 1)
            gathered = self.reg("f32")
            if op.get("when") is None:
                self.emit("ld_tab", gathered, self.table_offset[tname], c2)
            else:
                when = self.reg("pred")
                self.emit("setp", "ne", "f32", when, self.read(op["when"]), 0.0)
                self.emit("ld_tab_if", gathered, self.table_offset[tname], c2, when)
        self.read_check(f"index_read_value({tname})", gathered, active=inb)
        fail0 = self.cur["fail"]
        val = self.reg("f32")
        self.emit("selp", "f32", val, gathered, 0.0, inb)
        self.iv[val] = _hull(self.grid_iv(tname), (0, 0))
        self.bind(out, val)
        # A4: out of range -> incomplete, unless fail was already set.
        not_inb = self.reg("pred")
        self.emit("not_p", not_inb, inb)
        live = self.reg("pred")
        self.emit("setp", "ne", "f32", live, fail0, 1.0)
        set_inc = self.reg("pred")
        self.emit("and_p", set_inc, not_inb, live)
        inc = self.reg("f32")
        self.emit("selp", "f32", inc, 1.0, self.cur["incomplete"], set_inc)
        self.iv[inc] = _hull(self.iv_of(self.cur["incomplete"]), (1, 1))
        self.cur["incomplete"] = inc
        self.emit("latch", set_inc)

    def op_slot_assign(self, op: Mapping[str, Any]) -> None:
        tname = op["table"]
        v = self.read(op["value"])
        lo, hi = self.grids[tname]
        self.read_check(f"grid({tname})", v)
        if not self.skip(_within(self.iv_of(v), lo, hi)):
            k_g = self.add_check(Check("grid", tname, lo, hi))
            self.check(k_g, self.in_range_f(v, lo, hi), v, "f32")
        raw = op["index"]
        msg = ""
        idx: Optional[int] = None
        if type(raw) not in (int, float):
            msg = _EXACT_MSG.format(ctx=f"slot_assign_index({tname})", val=repr(raw))
        else:
            try:
                idx = check_exact_int(raw, f"slot_assign_index({tname})")
            except ValueError as exc:
                msg = str(exc)
            if idx is not None and not (0 <= idx < self.table_len[tname]):
                msg = (
                    f"slot_assign index {idx} out of range for table "
                    f"{tname!r} of length {self.table_len[tname]}"
                )
                idx = None
        if idx is None:
            self.emit_static_fail(self.add_check(Check("static", tname, message=msg)))
            return
        self.emit("st_tab", self.table_offset[tname] + idx, v)

    def op_list_store(self, op: Mapping[str, Any]) -> None:
        """One answer of a list output at its stable position (note §10.7).

        ``when`` is the 0/1 existence of the answer and ``at`` the number of
        answers before it. A position outside ``0 .. M - 1`` is not stored:
        past the width the row ends ``incomplete``, from the length, and a
        negative one is refused here unless the range analysis proves there
        is none, as it does for the lowering's counters ([dot]).

        An answer that is a flat term (note §10.9) has ``values``, one per
        field, stored together: one position, one guard."""
        if op["list"] not in self.lists:
            raise KeyError(f"list_store: no list {op['list']!r}")
        values = op["values"] if "values" in op else [op["value"]]
        if len(values) != self.list_fields[op["list"]]:
            raise ValueError(f"list_store: {len(values)} values for the "
                             f"{self.list_fields[op['list']]} fields of list {op['list']!r}")
        at = self.read(op["at"])
        self.read_check(f"list_store_at({op['list']})", at)
        when = self.read(op["when"])
        p = self.reg("pred")
        self.emit("setp", "ne", "f32", p, when, 0.0)
        if not self.skip(self.iv_of(at)[0] >= 0):
            nonneg = self.reg("pred")
            self.emit("setp", "ge", "f32", nonneg, at, 0.0)     # false for a NaN
            both = self.reg("pred")
            self.emit("and_p", both, p, nonneg)
            p = both
        srcs = []
        for value in values:
            v = self.read(value, p)
            self.read_check(f"list_store_value({op['list']})", v, active=p)
            srcs.append(v)
        self.emit("st_list", op["list"], at, tuple(srcs), p)

    def op_boolean(self, op: Mapping[str, Any]) -> None:
        bit_p = self.bool_expr(op["expr"], None)
        bit = self.reg("f32")
        self.emit("selp", "f32", bit, 1.0, 0.0, bit_p)
        self.iv[bit] = (0, 1)
        self.bind(op["out"], bit)

    _CMP = {"eq": "eq", "eq_round": "eq", "neq": "ne", "ge": "ge",
            "gt": "gt", "le": "le", "lt": "lt"}

    def bool_operand(self, spec: Any, active: Optional[str]) -> str:
        v = self.read(spec, active)
        self.read_check(f"boolean_operand({spec})", v, active=active)
        return v

    def bool_expr(self, expr: Any, active: Optional[str]) -> str:
        """Lower to a predicate; ``active`` gates checks (short circuit)."""
        if isinstance(expr, (int, float)):
            _iv, bad = self.static_int(expr, "boolean_literal")
            self.emit_static_fail(bad, active)
            bit = bool(expr) if isinstance(expr, bool) else float(expr) != 0.0
            return self.const_p(bit)
        if isinstance(expr, str):
            v = self.bool_operand(expr, active)
            p = self.reg("pred")
            self.emit("setp", "ne", "f32", p, v, 0.0)
            return p
        if not isinstance(expr, Mapping):
            self.deferred_error("TypeError", f"bad boolean expr: {expr!r}", active)
            return self.const_p(False)
        op = expr["op"]
        args = expr["args"]
        if op in self._CMP:
            a = self.bool_operand(args[0], active)
            b = self.bool_operand(args[1], active)
            p = self.reg("pred")
            self.emit("setp", self._CMP[op], "f32", p, a, b)
            return p
        if op == "not":
            inner = self.bool_expr(args[0], active)
            p = self.reg("pred")
            self.emit("not_p", p, inner)
            return p
        if op in ("and", "or"):
            if len(args) != 2:
                # Binary only: a third argument would be dropped silently.
                raise ValueError(f"boolean {op!r} takes 2 arguments, not {len(args)}")
            left = self.bool_expr(args[0], active)
            if op == "and":
                right_on = left
            else:
                right_on = self.reg("pred")
                self.emit("not_p", right_on, left)
            if active is not None:
                both = self.reg("pred")
                self.emit("and_p", both, active, right_on)
                right_on = both
            right = self.bool_expr(args[1], right_on)
            p = self.reg("pred")
            self.emit("and_p" if op == "and" else "or_p", p, left, right)
            return p
        self.deferred_error("ValueError", f"unsupported boolean op: {op!r}", active)
        return self.const_p(False)


def lower_circuit(
    case: Mapping[str, Any], *, paranoid: bool = False, assume_grids: bool = False
) -> CircuitProgram:
    """Lower one export case's ops (one step) to ``CircuitProgram``.

    ``paranoid=True`` keeps every check the reference makes, including the
    read-side exactness re-checks that can never fail first.
    ``assume_grids=True`` lets range analysis assume loaded wires and table
    entries lie within their declared grids; only use it for states that
    do (``state_within_grids``).
    """
    return _Lowerer(case, paranoid=paranoid, assume_grids=assume_grids).lower(case["ops"])


def state_within_grids(case: Mapping[str, Any]) -> bool:
    """True when ``state0``'s wires and tables all lie within declared grids."""
    grids = {}
    for t in case["decls"]["tables"]:
        grids[t["name"]] = (float(t["grid"][0]), float(t["grid"][1]))
    for w in case["decls"]["wires"]:
        grids[w["name"]] = (float(w["grid"][0]), float(w["grid"][1]))
    state0 = case["state0"]
    for name, value in state0["wires"].items():
        if name in grids and not (grids[name][0] <= float(value) <= grids[name][1]):
            return False
    for name, values in state0["tables"].items():
        if name in grids:
            lo, hi = grids[name]
            if any(not (lo <= float(v) <= hi) for v in values):
                return False
    return True


# --------------------------------------------------------------------------
# PTX text
# --------------------------------------------------------------------------
def _f32_hex(v: float) -> str:
    return "0f%08X" % struct.unpack("<I", struct.pack("<f", float(v)))[0]


def _f64_hex(v: float) -> str:
    return "0d%016X" % struct.unpack("<Q", struct.pack("<d", float(v)))[0]


def _operand(x: Any, ty: str) -> str:
    if isinstance(x, str):
        return x
    if ty == "f32":
        return _f32_hex(x)
    return str(int(x))


def _emit_body(prog: CircuitProgram, *, ld_wire, st_wire, st_tab, st_list) -> List[str]:
    """PTX for ``prog.ir``. The four callbacks give the wire, table and
    list accesses, which differ between the state kernel and the row kernel."""
    lines: List[str] = []
    cmp_suffix_f = {"eq": "eq", "ne": "neu", "ge": "ge", "gt": "gt", "le": "le", "lt": "lt"}
    for ins in prog.ir:
        op = ins[0]
        if op == "ld_wire":
            lines += ld_wire(ins[1], ins[2])
        elif op == "st_wire":
            lines += st_wire(ins[1], ins[2])
        elif op == "ld_tab":
            _, dst, off, idx = ins
            lines.append(f"    shl.b64 %ix, {idx}, 2;")
            lines.append("    add.u64 %ax, %pt, %ix;")
            lines.append(f"    ld.global.f32 {dst}, [%ax+{4 * off}];")
        elif op == "ld_tab_if":
            _, dst, off, idx, p = ins
            lines.append(f"    mov.f32 {dst}, {_f32_hex(0.0)};")
            lines.append(f"    shl.b64 %ix, {idx}, 2;")
            lines.append("    add.u64 %ax, %pt, %ix;")
            lines.append(f"    @{p} ld.global.f32 {dst}, [%ax+{4 * off}];")
        elif op == "st_tab":
            lines += st_tab(ins[1], ins[2])
        elif op == "st_list":
            lines += st_list(*ins[1:])
        elif op == "mov_f":
            lines.append(f"    mov.f32 {ins[1]}, {_f32_hex(ins[2])};")
        elif op == "mov_d":
            lines.append(f"    mov.f64 {ins[1]}, {_f64_hex(ins[2])};")
        elif op == "mov_l":
            lines.append(f"    mov.s64 {ins[1]}, {int(ins[2])};")
        elif op == "mov_p":
            # No immediate predicate move: compare a register with itself.
            cmp = "eq" if ins[2] else "ne"
            lines.append(f"    setp.{cmp}.u32 {ins[1]}, %rtid, %rtid;")
        elif op == "cvt_l_f":
            lines.append(f"    cvt.rzi.s64.f32 {ins[1]}, {ins[2]};")
        elif op == "cvt_f_l":
            lines.append(f"    cvt.rn.f32.s64 {ins[1]}, {ins[2]};")
        elif op == "cvt_d_f":
            lines.append(f"    cvt.f64.f32 {ins[1]}, {ins[2]};")
        elif op == "cvt_d_l":
            lines.append(f"    cvt.rn.f64.s64 {ins[1]}, {ins[2]};")
        elif op == "setp":
            _, cmp, ty, dst, a, b = ins
            suffix = cmp_suffix_f[cmp] if ty == "f32" else cmp
            lines.append(
                f"    setp.{suffix}.{ty} {dst}, {_operand(a, ty)}, {_operand(b, ty)};"
            )
        elif op == "and_p":
            lines.append(f"    and.pred {ins[1]}, {ins[2]}, {ins[3]};")
        elif op == "or_p":
            lines.append(f"    or.pred {ins[1]}, {ins[2]}, {ins[3]};")
        elif op == "not_p":
            lines.append(f"    not.pred {ins[1]}, {ins[2]};")
        elif op == "selp":
            _, ty, dst, a, b, p = ins
            lines.append(
                f"    selp.{'f32' if ty == 'f32' else 's64'} {dst}, "
                f"{_operand(a, ty)}, {_operand(b, ty)}, {p};"
            )
        elif op == "add_f":
            lines.append(f"    add.rn.f32 {ins[1]}, {ins[2]}, {_operand(ins[3], 'f32')};")
        elif op == "mul_f":
            lines.append(f"    mul.rn.f32 {ins[1]}, {ins[2]}, {_operand(ins[3], 'f32')};")
        elif op == "add_l":
            lines.append(f"    add.s64 {ins[1]}, {ins[2]}, {_operand(ins[3], 's64')};")
        elif op == "mul_l":
            lines.append(f"    mul.lo.s64 {ins[1]}, {ins[2]}, {_operand(ins[3], 's64')};")
        elif op == "abs_l":
            lines.append(f"    abs.s64 {ins[1]}, {ins[2]};")
        elif op == "max_l":
            lines.append(f"    max.s64 {ins[1]}, {ins[2]}, {_operand(ins[3], 's64')};")
        elif op == "min_l":
            lines.append(f"    min.s64 {ins[1]}, {ins[2]}, {_operand(ins[3], 's64')};")
        elif op == "check":
            _, k, ok, src, ty = ins
            # %first stays true until some check fails.
            lines.append(f"    and.pred %fail, %first, !{ok};")
            lines.append(f"    @%fail mov.u32 %viol, {k};")
            if src is not None:
                cvt = "cvt.f64.f32" if ty == "f32" else "cvt.rn.f64.s64"
                lines.append(f"    @%fail {cvt} %bad, {src};")
            lines.append(f"    and.pred %first, %first, {ok};")
        elif op == "latch":
            lines.append(f"    or.pred %latch, %latch, {ins[1]};")
        elif op == "label":
            lines.append(f"{ins[1]}:")
        elif op == "bra":
            lines.append(f"    @{ins[1]} bra {ins[2]};")
        elif op == "mov":
            _, ty, dst, src = ins
            lines.append(f"    mov.{'f32' if ty == 'f32' else 's64'} {dst}, {_operand(src, ty)};")
        elif op == "reset_checks":
            lines.append(f"    mov.u32 %viol, {NO_VIOLATION};")
            lines.append(f"    mov.f64 %bad, {_f64_hex(0.0)};")
            lines.append("    setp.ne.u32 %latch, %rtid, %rtid;")
            lines.append("    setp.eq.u32 %first, %rtid, %rtid;")
        elif op == "viol_none":
            lines.append(f"    setp.eq.u32 {ins[1]}, %viol, {NO_VIOLATION};")
        elif op == "get_latch":
            lines.append(f"    mov.pred {ins[1]}, %latch;")
        else:  # pragma: no cover - guarded by the lowering
            raise ValueError(f"unknown IR op {op!r}")
    return lines


def emit_ptx(
    prog: CircuitProgram,
    *,
    target: str = DEFAULT_TARGET,
    ptx_version: str = DEFAULT_PTX_VERSION,
    kernel_name: str = KERNEL_NAME,
) -> str:
    """Print ``prog`` as one PTX kernel.

    Signature: ``kernel(u64 slots, u64 tables, u64 viol, u64 bad, u64 latch,
    u32 batch)``. Thread ``i`` uses ``slots[i*n_wires : ...]`` (f32),
    ``tables[i*table_total : ...]`` (f32), ``viol[i]`` (u32, first failing
    check or 0xFFFFFFFF), ``bad[i]`` (f64) and ``latch[i]`` (u32: 1 when an
    ``index_read`` set ``incomplete`` this step).
    """
    def st_list(name: str, *_: Any) -> List[str]:
        raise ValueError(f"list_store ({name}) is only for row kernels")

    by_type: Dict[str, List[int]] = {}
    for r, ty in prog.reg_types.items():
        by_type.setdefault(ty, []).append(int(r[2:]))
    decl_prefix = {"f32": ("f32", "%f"), "f64": ("f64", "%d"),
                   "s64": ("s64", "%l"), "pred": ("pred", "%p")}
    lines: List[str] = [
        f".version {ptx_version}",
        f".target {target}",
        ".address_size 64",
        "",
        f".visible .entry {kernel_name}(",
        "    .param .u64 p_slots,",
        "    .param .u64 p_tables,",
        "    .param .u64 p_viol,",
        "    .param .u64 p_bad,",
        "    .param .u64 p_latch,",
        "    .param .u32 p_batch",
        ")",
        "{",
    ]
    for ty, nums in sorted(by_type.items()):
        ptx_ty, prefix = decl_prefix[ty]
        lines.append(f"    .reg .{ptx_ty} {prefix}<{max(nums) + 1}>;")
    lines += [
        "    .reg .u32 %rtid, %rcta, %rntid, %gid, %batch, %viol, %latchu;",
        "    .reg .u64 %ps, %pt, %pv, %pb, %pl, %off;",
        "    .reg .s64 %ix;",
        "    .reg .u64 %ax;",
        "    .reg .f64 %bad;",
        "    .reg .pred %pexit, %latch, %first, %fail;",
        "",
        "    mov.u32 %rtid, %tid.x;",
        "    mov.u32 %rcta, %ctaid.x;",
        "    mov.u32 %rntid, %ntid.x;",
        "    mad.lo.u32 %gid, %rcta, %rntid, %rtid;",
        "    ld.param.u32 %batch, [p_batch];",
        "    setp.ge.u32 %pexit, %gid, %batch;",
        "    @%pexit bra $DONE;",
        "    ld.param.u64 %ps, [p_slots];",
        "    cvta.to.global.u64 %ps, %ps;",
        f"    mul.wide.u32 %off, %gid, {4 * prog.n_wires};",
        "    add.u64 %ps, %ps, %off;",
        "    ld.param.u64 %pt, [p_tables];",
        "    cvta.to.global.u64 %pt, %pt;",
        f"    mul.wide.u32 %off, %gid, {4 * max(prog.table_total, 1)};",
        "    add.u64 %pt, %pt, %off;",
        "    ld.param.u64 %pv, [p_viol];",
        "    cvta.to.global.u64 %pv, %pv;",
        "    mul.wide.u32 %off, %gid, 4;",
        "    add.u64 %pv, %pv, %off;",
        "    ld.param.u64 %pb, [p_bad];",
        "    cvta.to.global.u64 %pb, %pb;",
        "    mul.wide.u32 %off, %gid, 8;",
        "    add.u64 %pb, %pb, %off;",
        "    ld.param.u64 %pl, [p_latch];",
        "    cvta.to.global.u64 %pl, %pl;",
        "    mul.wide.u32 %off, %gid, 4;",
        "    add.u64 %pl, %pl, %off;",
        f"    mov.u32 %viol, {NO_VIOLATION};",
        f"    mov.f64 %bad, {_f64_hex(0.0)};",
        "    setp.ne.u32 %latch, %rtid, %rtid;",
        "    setp.eq.u32 %first, %rtid, %rtid;",
    ]
    lines += _emit_body(
        prog,
        ld_wire=lambda dst, k: [f"    ld.global.f32 {dst}, [%ps+{4 * k}];"],
        st_wire=lambda k, src: [f"    st.global.f32 [%ps+{4 * k}], {src};"],
        st_tab=lambda pos, src: [f"    st.global.f32 [%pt+{4 * pos}], {src};"],
        st_list=st_list,
    )
    lines += [
        "    st.global.u32 [%pv], %viol;",
        "    st.global.f64 [%pb], %bad;",
        "    selp.u32 %latchu, 1, 0, %latch;",
        "    st.global.u32 [%pl], %latchu;",
        "$DONE:",
        "    ret;",
        "}",
        "",
    ]
    return "\n".join(lines)


# --------------------------------------------------------------------------
# CPU interpreter of the same instruction list (PTX semantics)
# --------------------------------------------------------------------------
_S64_MIN = -(1 << 63)
_S64_MAX = (1 << 63) - 1


def _f32(v: float) -> float:
    """Round a Python float to float32 (round to nearest even)."""
    return struct.unpack("<f", struct.pack("<f", v))[0]


def _cvt_rzi_s64_f32(x: float) -> int:
    """``cvt.rzi.s64.f32``: truncate, NaN -> 0, saturate at the s64 range."""
    if math.isnan(x):
        return 0
    if math.isinf(x):
        return _S64_MAX if x > 0 else _S64_MIN
    t = int(x)  # truncation toward zero
    return max(_S64_MIN, min(_S64_MAX, t))


def _cvt_rzi_u32_f32(x: float) -> int:
    """``cvt.rzi.u32.f32``: truncate, NaN -> 0, saturate at the u32 range."""
    return max(0, min((1 << 32) - 1, _cvt_rzi_s64_f32(x)))


def _wrap_s64(v: int) -> int:
    v &= (1 << 64) - 1
    return v - (1 << 64) if v >= (1 << 63) else v


def _f32_cmp(cmp: str, a: float, b: float) -> bool:
    if cmp == "ne":  # setp.neu: true when unordered
        return math.isnan(a) or math.isnan(b) or a != b
    if math.isnan(a) or math.isnan(b):
        return False
    return {"eq": a == b, "ge": a >= b, "gt": a > b, "le": a <= b, "lt": a < b}[cmp]


def simulate(
    prog: CircuitProgram, slots: List[float], tables: List[float],
    lists: Optional[Dict[str, List[float]]] = None,
) -> Tuple[List[float], List[float], int, float, bool]:
    """Run one thread of ``prog`` on the CPU with PTX semantics.

    ``slots`` (wire values) and ``tables`` (all tables, concatenated) are
    float32 values as Python floats; both are updated copies. Returns
    ``(slots, tables, viol, bad, latch)``. ``lists`` holds the element
    columns of each list output, written in place by ``st_list``.
    """
    slots = list(slots)
    tables = list(tables)
    reg: Dict[str, Any] = {}
    viol = NO_VIOLATION
    bad = 0.0
    latch = False

    def val(x: Any, ty: str) -> Any:
        if isinstance(x, str):
            return reg[x]
        return _f32(float(x)) if ty == "f32" else int(x)

    labels = {ins[1]: i for i, ins in enumerate(prog.ir) if ins[0] == "label"}
    pc = 0
    n_ir = len(prog.ir)
    while pc < n_ir:
        ins = prog.ir[pc]
        pc += 1
        op = ins[0]
        if op == "ld_wire":
            reg[ins[1]] = slots[ins[2]]
        elif op == "st_wire":
            slots[ins[1]] = reg[ins[2]]
        elif op == "ld_tab":
            reg[ins[1]] = tables[ins[2] + reg[ins[3]]]
        elif op == "ld_tab_if":
            reg[ins[1]] = tables[ins[2] + reg[ins[3]]] if reg[ins[4]] else 0.0
        elif op == "st_tab":
            tables[ins[1]] = reg[ins[2]]
        elif op == "st_list":
            _, name, pos, srcs, p = ins
            if lists is None:
                raise ValueError(f"list_store ({name}) is only for row kernels")
            at = _cvt_rzi_u32_f32(reg[pos])
            m = len(lists[name]) // len(srcs)
            if reg[p] and at < m:
                for k, src in enumerate(srcs):
                    lists[name][k * m + at] = reg[src]
        elif op == "mov_f":
            reg[ins[1]] = _f32(float(ins[2]))
        elif op == "mov_d":
            reg[ins[1]] = float(ins[2])
        elif op == "mov_l":
            reg[ins[1]] = int(ins[2])
        elif op == "mov_p":
            reg[ins[1]] = bool(ins[2])
        elif op == "cvt_l_f":
            reg[ins[1]] = _cvt_rzi_s64_f32(reg[ins[2]])
        elif op == "cvt_f_l":
            reg[ins[1]] = _f32(float(reg[ins[2]]))
        elif op == "cvt_d_f":
            reg[ins[1]] = float(reg[ins[2]])
        elif op == "cvt_d_l":
            reg[ins[1]] = float(reg[ins[2]])
        elif op == "setp":
            _, cmp, ty, dst, a, b = ins
            av = val(a, ty)
            bv = val(b, ty)
            if ty == "f32":
                reg[dst] = _f32_cmp(cmp, av, bv)
            else:
                reg[dst] = {"eq": av == bv, "ne": av != bv, "ge": av >= bv,
                            "gt": av > bv, "le": av <= bv, "lt": av < bv}[cmp]
        elif op == "and_p":
            reg[ins[1]] = reg[ins[2]] and reg[ins[3]]
        elif op == "or_p":
            reg[ins[1]] = reg[ins[2]] or reg[ins[3]]
        elif op == "not_p":
            reg[ins[1]] = not reg[ins[2]]
        elif op == "selp":
            _, ty, dst, a, b, p = ins
            reg[dst] = val(a, ty) if reg[p] else val(b, ty)
        elif op == "add_f":
            reg[ins[1]] = _f32(reg[ins[2]] + val(ins[3], "f32"))
        elif op == "mul_f":
            reg[ins[1]] = _f32(reg[ins[2]] * val(ins[3], "f32"))
        elif op == "add_l":
            reg[ins[1]] = _wrap_s64(reg[ins[2]] + val(ins[3], "s64"))
        elif op == "mul_l":
            reg[ins[1]] = _wrap_s64(reg[ins[2]] * val(ins[3], "s64"))
        elif op == "abs_l":
            v = reg[ins[2]]
            reg[ins[1]] = _wrap_s64(-v) if v < 0 else v
        elif op == "max_l":
            reg[ins[1]] = max(reg[ins[2]], val(ins[3], "s64"))
        elif op == "min_l":
            reg[ins[1]] = min(reg[ins[2]], val(ins[3], "s64"))
        elif op == "check":
            _, k, ok, src, _ty = ins
            if viol == NO_VIOLATION and not reg[ok]:
                viol = k
                bad = float(reg[src]) if src is not None else 0.0
        elif op == "latch":
            latch = latch or reg[ins[1]]
        elif op == "label":
            pass
        elif op == "bra":
            if reg[ins[1]]:
                pc = labels[ins[2]]
        elif op == "mov":
            reg[ins[2]] = val(ins[3], ins[1])
        elif op == "reset_checks":
            viol, bad, latch = NO_VIOLATION, 0.0, False
        elif op == "viol_none":
            reg[ins[1]] = viol == NO_VIOLATION
        elif op == "get_latch":
            reg[ins[1]] = latch
        else:  # pragma: no cover
            raise ValueError(f"unknown IR op {op!r}")
    return slots, tables, viol, bad, latch


# --------------------------------------------------------------------------
# Row kernel: one call of a declared predicate per row (PTX predicates)
# --------------------------------------------------------------------------
# Status codes written per row by the row kernel (and by simulate_row).
ROW_OK = 0
ROW_FAIL = 1
ROW_INCOMPLETE = 2
ROW_CHECK_FAILED = 3  # an exact-mode check failed; see viol / bad


def emit_row_ptx(
    prog: CircuitProgram,
    *,
    inputs: Sequence[str],
    outputs: Sequence[str],
    init: Mapping[str, float],
    target: str = DEFAULT_TARGET,
    ptx_version: str = DEFAULT_PTX_VERSION,
    kernel_name: str = "ptx_predicate_rows",
) -> str:
    """Print ``prog`` as a row kernel: ``in[i, :]`` -> ``out[i, :]``.

    The same instruction body as ``emit_ptx``, with different edges:

    * the wires named in ``inputs`` are read from row ``i`` of a float32
      ``[batch, len(inputs)]`` array; every other wire starts at its
      ``init`` value (a constant in the kernel);
    * the wires named in ``outputs`` are written to row ``i`` of a float32
      ``[batch, len(outputs)]`` array, a wire named more than once to each
      of its columns;
    * the tables are **shared** by every row and read-only (``slot_assign``
      is refused);
    * row ``i`` gets ``status[i]`` (u32: ``ROW_OK``, ``ROW_FAIL``,
      ``ROW_INCOMPLETE`` or ``ROW_CHECK_FAILED``), ``viol[i]`` (u32, first
      failing check or 0xFFFFFFFF) and ``bad[i]`` (f64);
    * a list output packed by ``list_store`` ops (note §10.7, named in
      ``prog.lists``) has element columns with no wire: each answer is
      stored at its position as the body runs, and once the status is known
      a loop writes 0 from the length to the last column, or over the whole
      list when the row is not ``ROW_OK``. So every column is written, no
      stale store survives, and ``out`` may start uninitialized.

    Signature: ``kernel(u64 in, u64 out, u64 status, u64 viol, u64 bad,
    u64 tables, u32 batch)``. Every pointer is a device pointer the caller
    owns (for example a PyTorch tensor's ``data_ptr()``).
    """
    index = {n: i for i, n in enumerate(prog.wire_names)}
    list_col = _list_columns(prog, outputs)
    in_list = {e for _w, es in prog.lists.values() for e in es}
    for name in list(inputs) + [n for n in outputs if n not in in_list]:
        if name not in index:
            raise KeyError(f"circuit_name: {name}")
    if any(ins[0] == "st_tab" for ins in prog.ir):
        raise ValueError("row kernels share their tables: slot_assign is not allowed")
    in_col = {index[n]: j for j, n in enumerate(inputs)}
    out_cols: Dict[int, List[int]] = {}
    for j, n in enumerate(outputs):
        if n not in in_list:
            out_cols.setdefault(index[n], []).append(j)
    init_by_k = {index[n]: float(init.get(n, 0.0)) for n in prog.wire_names}
    final: Dict[int, str] = {}

    def ld_wire(dst: str, k: int) -> List[str]:
        if k in in_col:
            return [f"    ld.global.f32 {dst}, [%pin+{4 * in_col[k]}];"]
        return [f"    mov.f32 {dst}, {_f32_hex(init_by_k[k])};"]

    def st_wire(k: int, src: str) -> List[str]:
        final[k] = src
        return [f"    st.global.f32 [%pout+{4 * j}], {src};" for j in out_cols.get(k, ())]

    def st_tab(pos: int, src: str) -> List[str]:  # pragma: no cover - refused above
        raise ValueError("slot_assign in a row kernel")

    def st_list(name: str, pos: str, srcs: Sequence[str], p: str) -> List[str]:
        m = prog.list_width(name)
        return [
            f"    cvt.rzi.u32.f32 %lu, {pos};",
            f"    setp.lt.and.u32 %q, %lu, {m}, {p};",
            "    mad.wide.u32 %la, %lu, 4, %pout;",
        ] + [f"    @%q st.global.f32 [%la+{4 * (list_col[name] + k * m)}], {src};"
             for k, src in enumerate(srcs)]

    body = _emit_body(prog, ld_wire=ld_wire, st_wire=st_wire, st_tab=st_tab, st_list=st_list)
    unwritten = [outputs[j] for k, js in out_cols.items() if k not in final for j in js]
    if unwritten:
        raise ValueError(f"the kernel never stores these outputs: {unwritten}")
    by_type: Dict[str, List[int]] = {}
    for r, ty in prog.reg_types.items():
        by_type.setdefault(ty, []).append(int(r[2:]))
    decl_prefix = {"f32": ("f32", "%f"), "f64": ("f64", "%d"),
                   "s64": ("s64", "%l"), "pred": ("pred", "%p")}
    n_in, n_out = len(inputs), len(outputs)
    lines: List[str] = [
        f".version {ptx_version}",
        f".target {target}",
        ".address_size 64",
        "",
        f".visible .entry {kernel_name}(",
        "    .param .u64 p_in,",
        "    .param .u64 p_out,",
        "    .param .u64 p_status,",
        "    .param .u64 p_viol,",
        "    .param .u64 p_bad,",
        "    .param .u64 p_tables,",
        "    .param .u32 p_batch",
        ")",
        "{",
    ]
    for ty, nums in sorted(by_type.items()):
        ptx_ty, prefix = decl_prefix[ty]
        lines.append(f"    .reg .{ptx_ty} {prefix}<{max(nums) + 1}>;")
    lines += [
        "    .reg .u32 %rtid, %rcta, %rntid, %gid, %batch, %viol, %st;",
        "    .reg .u64 %pin, %pout, %pst, %pv, %pb, %pt, %off;",
        "    .reg .s64 %ix;",
        "    .reg .u64 %ax;",
        "    .reg .f64 %bad;",
        "    .reg .pred %pexit, %latch, %first, %fail, %q;",
        *(["    .reg .u32 %lu;", "    .reg .u64 %la;"] if prog.lists else []),
        "",
        "    mov.u32 %rtid, %tid.x;",
        "    mov.u32 %rcta, %ctaid.x;",
        "    mov.u32 %rntid, %ntid.x;",
        "    mad.lo.u32 %gid, %rcta, %rntid, %rtid;",
        "    ld.param.u32 %batch, [p_batch];",
        "    setp.ge.u32 %pexit, %gid, %batch;",
        "    @%pexit bra $DONE;",
        "    ld.param.u64 %pin, [p_in];",
        "    cvta.to.global.u64 %pin, %pin;",
        f"    mul.wide.u32 %off, %gid, {4 * max(n_in, 1)};",
        "    add.u64 %pin, %pin, %off;",
        "    ld.param.u64 %pout, [p_out];",
        "    cvta.to.global.u64 %pout, %pout;",
        f"    mul.wide.u32 %off, %gid, {4 * max(n_out, 1)};",
        "    add.u64 %pout, %pout, %off;",
        "    ld.param.u64 %pst, [p_status];",
        "    cvta.to.global.u64 %pst, %pst;",
        "    mul.wide.u32 %off, %gid, 4;",
        "    add.u64 %pst, %pst, %off;",
        "    ld.param.u64 %pv, [p_viol];",
        "    cvta.to.global.u64 %pv, %pv;",
        "    add.u64 %pv, %pv, %off;",
        "    ld.param.u64 %pb, [p_bad];",
        "    cvta.to.global.u64 %pb, %pb;",
        "    mul.wide.u32 %off, %gid, 8;",
        "    add.u64 %pb, %pb, %off;",
        "    ld.param.u64 %pt, [p_tables];",
        "    cvta.to.global.u64 %pt, %pt;",
        f"    mov.u32 %viol, {NO_VIOLATION};",
        f"    mov.f64 %bad, {_f64_hex(0.0)};",
        "    setp.ne.u32 %latch, %rtid, %rtid;",
        "    setp.eq.u32 %first, %rtid, %rtid;",
    ]
    lines += body
    one = _f32_hex(1.0)
    fail_r = final[prog.fail_index]
    inc_r = final[prog.incomplete_index]
    # Status, lowest priority first; each later test overrides.
    lines += [
        "    mov.u32 %st, 0;",
        f"    setp.eq.f32 %q, {inc_r}, {one};",
        "    or.pred %q, %q, %latch;",
        f"    selp.u32 %st, {ROW_INCOMPLETE}, %st, %q;",
        f"    setp.eq.f32 %q, {fail_r}, {one};",
        f"    selp.u32 %st, {ROW_FAIL}, %st, %q;",
        f"    setp.ne.u32 %q, %viol, {NO_VIOLATION};",
        f"    selp.u32 %st, {ROW_CHECK_FAILED}, %st, %q;",
        "    st.global.u32 [%pst], %st;",
        "    st.global.u32 [%pv], %viol;",
        "    st.global.f64 [%pb], %bad;",
    ]
    for j, (name, (length, elems)) in enumerate(prog.lists.items()):
        # Zero the columns from the length on, or all of them when the row
        # has no answer, in every field's block. An ok row's length is at
        # most m.
        m = prog.list_width(name)
        lines += [
            f"    cvt.rzi.u32.f32 %lu, {final[index[length]]};",
            "    setp.eq.u32 %q, %st, 0;",
            "    selp.u32 %lu, %lu, 0, %q;",
            f"$FILL_{j}:",
            f"    setp.ge.u32 %q, %lu, {m};",
            f"    @%q bra $FILLED_{j};",
            "    mad.wide.u32 %la, %lu, 4, %pout;",
            *[f"    st.global.f32 [%la+{4 * (list_col[name] + c)}], {_f32_hex(0.0)};"
              for c in range(0, len(elems), m)],
            "    add.u32 %lu, %lu, 1;",
            f"    bra $FILL_{j};",
            f"$FILLED_{j}:",
        ]
    lines += [
        "$DONE:",
        "    ret;",
        "}",
        "",
    ]
    return "\n".join(lines)


def _list_columns(prog: CircuitProgram, outputs: Sequence[str]) -> Dict[str, int]:
    """The first output column of each ``list_store`` list. The stores
    address columns by position, so the layout is checked in full ([dot]):
    no output name twice, each list's length a wire and an output of its
    own, and its element columns there in order, side by side, no wire and
    no other list's. With no name twice, no two runs of columns overlap."""
    cols: Dict[str, int] = {}
    if not prog.lists:
        return cols
    outs = list(outputs)
    if len(set(outs)) != len(outs):
        raise ValueError(f"list outputs need distinct output names: {outs}")
    seen: set = set()
    for name, (length, elems) in prog.lists.items():
        if length not in prog.wire_names or length not in outs:
            raise KeyError(f"list output {name}: its length {length!r} is not an output wire")
        if not elems or any(e not in outs for e in elems):
            raise KeyError(f"list output {name}: element columns missing from the outputs")
        mine = [length] + elems
        if len(set(mine)) != len(mine) or seen & set(mine):
            raise ValueError(f"list output {name}: a column belongs to two lists or twice to one")
        if set(elems) & set(prog.wire_names):
            raise ValueError(f"list output {name}: an element column is also a wire")
        seen |= set(mine)
        c = outs.index(elems[0])
        if outs[c:c + len(elems)] != elems:
            raise ValueError(f"list output {name}: element columns are not contiguous")
        cols[name] = c
    return cols


def simulate_row(
    prog: CircuitProgram,
    *,
    inputs: Mapping[str, float],
    outputs: Sequence[str],
    init: Mapping[str, float],
    tables: Sequence[float],
) -> Tuple[List[float], int, int, float]:
    """One row of ``emit_row_ptx`` on the CPU: ``(outputs, status, viol, bad)``.

    A list's element columns start as NaN, as the kernel's buffer may start
    with anything: a column that nothing wrote shows."""
    slots = []
    for name in prog.wire_names:
        slots.append(_f32(float(inputs[name])) if name in inputs else _f32(float(init.get(name, 0.0))))
    _list_columns(prog, outputs)
    lists = {n: [math.nan] * len(es) for n, (_w, es) in prog.lists.items()}
    out_slots, _tables, viol, bad, latch = simulate(prog, slots, list(tables), lists)
    index = {n: i for i, n in enumerate(prog.wire_names)}
    status = ROW_OK
    if out_slots[prog.incomplete_index] == 1.0 or latch:
        status = ROW_INCOMPLETE
    if out_slots[prog.fail_index] == 1.0:
        status = ROW_FAIL
    if viol != NO_VIOLATION:
        status = ROW_CHECK_FAILED
    elem: Dict[str, float] = {}
    for name, (length, elems) in prog.lists.items():
        n = _cvt_rzi_u32_f32(out_slots[index[length]]) if status == ROW_OK else 0
        m = prog.list_width(name)
        for j in range(len(elems)):
            if j % m >= n:
                lists[name][j] = 0.0
        elem.update(zip(elems, lists[name]))
    return [elem[n] if n in elem else out_slots[index[n]] for n in outputs], status, viol, bad


# --------------------------------------------------------------------------
# In-kernel loop (PTX_PREDICATE_BODIES.md §11)
# --------------------------------------------------------------------------
# Both transforms rewrite a lowered row program's instruction list. The
# Circuit IR (the case's ops) is unchanged; ``emit_row_ptx`` and
# ``simulate`` run the result.

LOOP_LABEL = "$LOOP"


def _split_edges(ir: Sequence[Ir]) -> Tuple[List[Ir], List[Ir], List[Ir]]:
    """(leading ld_wire run, body, trailing st_wire run), as ``lower`` emits."""
    i = 0
    while i < len(ir) and ir[i][0] == "ld_wire":
        i += 1
    j = len(ir)
    while j > i and ir[j - 1][0] == "st_wire":
        j -= 1
    return list(ir[:i]), list(ir[i:j]), list(ir[j:])


def _written(ins: Ir) -> Optional[str]:
    """The register an instruction writes, if any."""
    op = ins[0]
    if op in ("st_wire", "st_tab", "st_list", "check", "latch", "label", "bra", "reset_checks"):
        return None
    if op == "setp":
        return ins[3]
    if op in ("selp", "mov"):
        return ins[2]
    return ins[1]


class _Regs:
    """Fresh registers beyond a program's own."""

    _PREFIX = {"f32": "%f", "f64": "%d", "s64": "%l", "pred": "%p"}

    def __init__(self, reg_types: Mapping[str, str]) -> None:
        self.types = dict(reg_types)
        self.n = max([int(r[2:]) for r in self.types] + [0])

    def new(self, ty: str) -> str:
        self.n += 1
        r = f"{self._PREFIX[ty]}{self.n}"
        self.types[r] = ty
        return r


def latch_resumable(prog: CircuitProgram, resumable: str = "resumable") -> CircuitProgram:
    """The ``resumable`` output as ``resumable ∧ ¬latch`` (note §11.2,
    [dot]): a row whose ``index_read`` latched is ``incomplete`` and not
    resumable, whatever its sites say. For host passes and the loop."""
    import dataclasses

    k = prog.wire_names.index(resumable)
    prefix, body, suffix = _split_edges(prog.ir)
    regs = _Regs(prog.reg_types)
    lat = regs.new("pred")
    r2 = regs.new("f32")
    fix: List[Ir] = []
    out: List[Ir] = []
    for ins in suffix:
        if ins[1] == k:
            fix = [("get_latch", lat), ("selp", "f32", r2, 0.0, ins[2], lat)]
            out.append(("st_wire", k, r2))
        else:
            out.append(ins)
    if not fix:  # pragma: no cover - lower() stores every wire
        raise KeyError(f"circuit_name: {resumable}")
    iv = dict(prog.iv)
    iv[r2] = (0, 1)
    return dataclasses.replace(prog, ir=prefix + body + fix + out, reg_types=regs.types, iv=iv)


def loop_program(
    prog: CircuitProgram,
    state_pairs: Sequence[Tuple[str, str]],
    *,
    max_trips: int,
    resumable: str = "resumable",
    go: str = "go",
    trips: Optional[str] = None,
) -> CircuitProgram:
    """Loop a pass kernel's body inside the kernel (note §11.2).

    ``state_pairs`` are (state input wire, state output wire). The state
    inputs start at their init value (0) and, on each back edge, take the
    state outputs by a parallel copy; nothing else carries across trips
    (each trip resets the check state, as a fresh pass). A row goes round
    again while ``status = incomplete ∧ resumable ∧ go ∧ trips < max_trips``
    (``resumable`` should already exclude a latched row, ``latch_resumable``).
    On the rows that go round, a carried value whose range the lowerer
    cannot prove inside its input's declared grid is checked first (every
    pair with ``paranoid``), so a bad state ends ``check_failed`` (§11.3).
    ``go`` is a new input wire (1 = may go round); ``trips``, if named, a
    new output wire with the trips the row ran (the first counts)."""
    import dataclasses

    # The trip counter is f32: exact, and still counting, up to 2^24 ([dot]).
    if type(max_trips) is not int or not 1 <= max_trips <= FP32_EXACT_INT_MAX:
        raise ValueError(f"max_trips must be an integer in 1..{FP32_EXACT_INT_MAX}: {max_trips!r}")
    names = list(prog.wire_names) + [go] + ([trips] if trips else [])
    index = {n: i for i, n in enumerate(names)}
    prefix, body, suffix = _split_edges(prog.ir)
    regs = _Regs(prog.reg_types)
    loaded = {ins[2]: ins[1] for ins in prefix}           # wire index -> register
    final = {ins[1]: ins[2] for ins in suffix}
    pairs = []
    for w_in, w_out in state_pairs:
        r_in, r_out = loaded[index[w_in]], final[index[w_out]]
        pairs.append((w_in, r_in, r_out))
    carried = {r for _w, r, _o in pairs}
    for ins in body + suffix:
        if _written(ins) in carried:  # pragma: no cover - lower() never does
            raise ValueError(f"the body writes a state input register: {ins}")
    iv = dict(prog.iv)
    checks = list(prog.checks)

    go_r = regs.new("f32")
    trip_c = regs.new("f32")
    ir: List[Ir] = prefix + [("ld_wire", go_r, index[go]), ("mov_f", trip_c, 0.0),
                             ("label", LOOP_LABEL), ("reset_checks",)]
    trip = regs.new("f32")
    ir.append(("add_f", trip, trip_c, 1.0))
    ir += body

    def setp(cmp: str, a: str, b: float) -> str:
        p = regs.new("pred")
        ir.append(("setp", cmp, "f32", p, a, b))
        return p

    def and_p(a: str, b: str) -> str:
        p = regs.new("pred")
        ir.append(("and_p", p, a, b))
        return p

    cont = regs.new("pred")
    ir.append(("viol_none", cont))
    for c in (setp("ne", final[prog.fail_index], 1.0),
              setp("eq", final[prog.incomplete_index], 1.0),
              setp("eq", final[index[resumable]], 1.0),
              setp("eq", go_r, 1.0),
              setp("lt", trip, float(max_trips))):
        cont = and_p(cont, c)
    # Back-edge checks (never clamps), on the rows that go round only.
    stop = regs.new("pred")
    ir.append(("not_p", stop, cont))
    any_check = False
    for w_in, r_in, r_out in pairs:
        lo, hi = prog.grids.get(w_in, (-FP32_EXACT_INT_MAX, FP32_EXACT_INT_MAX))
        need = iv.get(r_in, _FULL)
        have = iv.get(r_out, _FULL)
        if not prog.paranoid and need[0] <= have[0] and have[1] <= need[1]:
            continue
        p1 = setp("ge", r_out, float(lo))
        p2 = setp("le", r_out, float(hi))
        inr = and_p(p1, p2)
        ok = regs.new("pred")
        ir.append(("or_p", ok, stop, inr))
        checks.append(Check("grid", w_in, lo, hi))
        ir.append(("check", len(checks) - 1, ok, r_out, "f32"))
        any_check = True
    if any_check:
        vn = regs.new("pred")
        ir.append(("viol_none", vn))
        cont = and_p(cont, vn)
    # Parallel copy, through temporaries, on the back edge only: a row that
    # leaves keeps its state inputs, which an output may read ([dot]).
    tmps = []
    for _w, _r_in, r_out in pairs:
        t = regs.new("f32")
        ir.append(("mov", "f32", t, r_out))
        tmps.append(t)
    for (_w, r_in, _o), t in zip(pairs, tmps):
        ir.append(("selp", "f32", r_in, t, r_in, cont))
    ir.append(("mov", "f32", trip_c, trip))
    ir.append(("bra", cont, LOOP_LABEL))
    ir += suffix
    if trips:
        ir.append(("st_wire", index[trips], trip))
    return dataclasses.replace(prog, ir=ir, wire_names=names, reg_types=regs.types,
                               iv=iv, checks=checks)
