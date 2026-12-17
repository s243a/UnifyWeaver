# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Whole-circuit PyTorch evaluation for exact-mode Circuit IR exports.

The PyTorch counterpart of ``jax_circuit_jit.py``. ``TorchBackend`` runs the
shared evaluator, which reads every intermediate back to Python to check
it; on CUDA that is one host synchronisation per op. This module plans a
circuit once on the host and then runs a whole evaluation on the device
(CPU or CUDA) with **no** host synchronisation until the end:

* every op becomes a small host-side closure over pre-resolved slot
  indices, so the op kinds, slots and literals are fixed at plan time and
  only tensor data stays on the device;
* wires and temporaries share one float32 slot vector; tables are float32
  vectors; affine and ReGLU arithmetic is done in ``int64``;
* every exact-mode check that the reference evaluator makes (±2^24
  integers, declared grids, in-range ``index_read`` values) is recorded as a
  device-side boolean in op order, and boolean ``and`` / ``or`` only check
  the operands the reference would evaluate (short circuit);
* after the last op, one host read finds the first failing check and
  raises the same ``ValueError`` text the reference evaluator raises.

Static problems (a literal, weight, bias or ``param`` init outside the
contract, a bad ``slot_assign`` index) are also entries in that ordered
list rather than early raises, because the reference only reports them
when it reaches them: an earlier op's error wins, and a literal inside an
``and`` / ``or`` branch the reference skips is never reported. The same
holds for structural problems the reference only meets at run time: a name
read before anything defines it (``KeyError``), a malformed boolean operand
or expression (``TypeError``), an unsupported boolean or circuit op
(``ValueError``). Each is an ordered entry that raises the reference's
exception type when reached, so ``and(0, missing_wire)`` evaluates to 0
exactly as in the reference.

Status follows ``evaluator._finalize_status`` exactly, including the case
where ``index_read`` latches ``incomplete`` and a later op sets ``fail``
(the reference keeps ``incomplete``).

There is no ``torch.compile`` here: the plan is already specialised per
circuit, and the remaining per-op cost is kernel launches. See
``docs/WAM_CIRCUIT_STATUS.md`` for what is not done yet.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

from .backend import FP32_EXACT_INT_MAX, check_exact_int
from .evaluator import states_equal
from .torch_backend import HAVE_TORCH, _require_torch, resolve_device

if HAVE_TORCH:
    import torch
else:  # pragma: no cover
    torch = None  # type: ignore


_EXACT_MSG = (
    "fp32_exact_int({ctx}) violated by {val} (exact mode requires integer in "
    f"[-{FP32_EXACT_INT_MAX}, {FP32_EXACT_INT_MAX}])"
)


@dataclass
class _Check:
    """One ordered check. ``kind`` is exact, grid or static.

    A static check raises ``exc`` (ValueError, KeyError or TypeError, as
    the reference would) with ``message``.
    """

    kind: str
    context: str
    lo: float = 0.0
    hi: float = 0.0
    message: str = ""
    exc: str = "ValueError"


_EXC = {"ValueError": ValueError, "KeyError": KeyError, "TypeError": TypeError}


@dataclass
class _Run:
    """Mutable per-evaluation state (all tensors on the plan's device)."""

    slots: Any
    tables: Dict[str, Any]
    oks: List[Any] = field(default_factory=list)
    bads: List[Any] = field(default_factory=list)
    set_incomplete: Any = None


def _format_bad(v: float) -> str:
    """Render a bad value the way ``check_exact_int`` does."""
    if v == int(v):
        return str(int(v))
    return str(v)


class _Planner:
    """Turns a case's ops into closures over resolved slots."""

    def __init__(self, case: Mapping[str, Any], device: Any) -> None:
        self.device = device
        decls = case["decls"]
        state0 = case["state0"]
        self.grids: Dict[str, Tuple[float, float]] = {}
        for t in decls["tables"]:
            self.grids[t["name"]] = (float(t["grid"][0]), float(t["grid"][1]))
        for w in decls["wires"]:
            self.grids[w["name"]] = (float(w["grid"][0]), float(w["grid"][1]))
        # As in the reference, the wires are state0's wires; declared grids
        # only bound them.
        self.wire_names: List[str] = list(state0["wires"].keys())
        self.table_names: List[str] = list(state0["tables"].keys())
        self.table_len: Dict[str, int] = {
            n: len(v) for n, v in state0["tables"].items()
        }
        self.slot_of: Dict[str, int] = {n: i for i, n in enumerate(self.wire_names)}
        self.wire_set = set(self.wire_names)
        self.defined = set(self.wire_names)
        self.checks: List[_Check] = []
        self.steps: List[Callable[[_Run], None]] = []
        self._consts: Dict[float, Any] = {}
        for required in ("fail", "incomplete"):
            if required not in self.slot_of:
                raise KeyError(f"circuit_name: {required}")
        self.fail_slot = self.slot_of["fail"]
        self.incomplete_slot = self.slot_of["incomplete"]

    # -- helpers -----------------------------------------------------------
    def const(self, v: float) -> Any:
        key = float(v)
        if key not in self._consts:
            self._consts[key] = torch.tensor(
                key, dtype=torch.float32, device=self.device
            )
        return self._consts[key]

    def add_check(self, check: _Check) -> int:
        self.checks.append(check)
        return len(self.checks) - 1

    def slot_for_write(self, name: str) -> int:
        if name not in self.slot_of:
            self.slot_of[name] = len(self.slot_of)
        self.defined.add(name)
        return self.slot_of[name]

    def static_int(self, raw: Any, context: str) -> Tuple[int, Callable]:
        """Validate a plan-time number without raising yet.

        Returns ``(value, emit)``. ``emit(run, active)`` records the result
        at the point where the reference would check it: nothing for a
        valid value, a failing check (with the reference's message) for an
        invalid one.
        """
        try:
            return check_exact_int(raw, context), lambda run, active=None: None
        except ValueError as exc:
            self.add_check(_Check("static", context, message=str(exc)))
            dev = self.device

            def emit(run: _Run, active: Any = None) -> None:
                self.note(
                    run,
                    torch.zeros((), dtype=torch.bool, device=dev),
                    torch.zeros((), dtype=torch.float64, device=dev),
                    active=active,
                )

            return 0, emit

    def deferred_error(self, exc: str, message: str) -> Callable[..., None]:
        """An error the reference raises only when it reaches this point.

        Returns ``emit(run, active=None)``, which records an always-failing
        ordered check (gated by ``active``) that raises ``exc(message)``.
        """
        self.add_check(_Check("static", "", message=message, exc=exc))
        dev = self.device

        def emit(run: _Run, active: Any = None) -> None:
            self.note(
                run,
                torch.zeros((), dtype=torch.bool, device=dev),
                torch.zeros((), dtype=torch.float64, device=dev),
                active=active,
            )

        return emit

    def failing_reader(self, exc: str, message: str) -> Callable[..., Any]:
        emit = self.deferred_error(exc, message)
        c = self.const(0)

        def read_bad(run: _Run, active: Any = None) -> Any:
            emit(run, active)
            return c

        return read_bad

    def bad_operand_reader(self, src: Any) -> Callable[..., Any]:
        """What the reference's ``_lookup`` raises for a non-name operand.

        ``name in state.wires`` raises Python's own TypeError for an
        unhashable value (a dict or list); any other value is simply not a
        defined name, so it is a KeyError. The same dict membership test is
        made here, so the message is Python's wording for that operation on
        any version (3.14 words it differently from ``hash()``).
        """
        try:
            src in self.slot_of  # noqa: B015 - the lookup is the point
        except TypeError as exc:
            return self.failing_reader("TypeError", str(exc))
        return self.failing_reader("KeyError", f"circuit_name: {src}")

    def reader(self, src: Any) -> Callable[..., Any]:
        """Closure ``read(run, active=None)`` giving ``src`` as float32."""
        if isinstance(src, (int, float)):
            # _lookup validates literals before casting.
            iv, emit = self.static_int(src, f"literal({src})")
            c = self.const(iv)

            def read_lit(run: _Run, active: Any = None) -> Any:
                emit(run, active)
                return c

            return read_lit
        if not isinstance(src, str):
            return self.bad_operand_reader(src)
        if src not in self.defined:
            # The reference's _lookup raises when (and only if) it gets here.
            return self.failing_reader("KeyError", f"circuit_name: {src}")
        k = self.slot_of[src]
        return lambda run, active=None: run.slots[k]

    # -- check recorders (run time) -----------------------------------------
    @staticmethod
    def note(run: _Run, ok: Any, bad: Any, active: Any = None) -> None:
        if active is not None:
            ok = ok | torch.logical_not(active)
        run.oks.append(ok)
        run.bads.append(bad.to(torch.float64))

    def exact_float_ok(self, x: Any) -> Tuple[Any, Any]:
        """(as int64, ok) for a float32 value under the ±2^24 contract."""
        xi = x.to(torch.int64)
        is_int = xi.to(torch.float32) == x
        ok = is_int & (xi.abs() <= FP32_EXACT_INT_MAX)
        return xi, ok

    @staticmethod
    def exact_int_ok(xi: Any) -> Any:
        return xi.abs() <= FP32_EXACT_INT_MAX

    def bind(self, name: str) -> Callable[[_Run, Any], None]:
        """Closure writing a float32 value to ``name`` (grid-checked wires)."""
        if name in self.wire_set:
            lo, hi = self.grids[name]
            self.add_check(_Check("exact", f"grid({name})"))
            self.add_check(_Check("grid", name, lo, hi))
        k = self.slot_for_write(name)
        is_wire = name in self.wire_set
        lo_hi = self.grids.get(name, (0.0, 0.0))

        def write(run: _Run, value: Any) -> None:
            if is_wire:
                _xi, ok = self.exact_float_ok(value)
                self.note(run, ok, value)
                lo, hi = lo_hi
                self.note(run, (value >= lo) & (value <= hi), value)
            run.slots[k] = value

        return write

    # -- ops ---------------------------------------------------------------
    def plan_op(self, op: Mapping[str, Any]) -> None:
        kind = op["op"]
        handler = getattr(self, f"plan_{kind}", None)
        if handler is None:
            emit = self.deferred_error("ValueError", f"unsupported circuit op: {kind!r}")
            self.steps.append(lambda run: emit(run))
            return
        handler(op)

    def plan_affine(self, op: Mapping[str, Any]) -> None:
        out = op["out"]
        bias, bias_emit = self.static_int(op["bias"], f"affine_bias({out})")
        terms = []
        for term in op["terms"]:
            read = self.reader(term["x"])
            w, w_emit = self.static_int(
                term["w"], f"affine_weight({out},{term['x']})"
            )
            self.add_check(_Check("exact", f"affine_input({out},{term['x']})"))
            self.add_check(
                _Check("exact", f"affine_product({out},{term['w']},{term['x']})")
            )
            self.add_check(_Check("exact", f"affine_partial({out})"))
            terms.append((w, w_emit, read))
        write = self.bind(out)
        dev = self.device

        def step(run: _Run) -> None:
            bias_emit(run)
            total = torch.tensor(bias, dtype=torch.int64, device=dev)
            for w, w_emit, read in terms:
                x = read(run)
                w_emit(run)
                xi, ok = self.exact_float_ok(x)
                self.note(run, ok, x)
                prod = xi * w
                self.note(run, self.exact_int_ok(prod), prod)
                total = total + prod
                self.note(run, self.exact_int_ok(total), total)
            write(run, total.to(torch.float32))

        self.steps.append(step)

    def plan_reglu(self, op: Mapping[str, Any]) -> None:
        out = op["out"]
        read_g = self.reader(op["gate"])
        read_v = self.reader(op["val"])
        self.add_check(_Check("exact", f"reglu_gate({out})"))
        self.add_check(_Check("exact", f"reglu_val({out})"))
        self.add_check(_Check("exact", f"reglu_product({out})"))
        write = self.bind(out)

        def step(run: _Run) -> None:
            g = read_g(run)
            v = read_v(run)
            gi, g_ok = self.exact_float_ok(g)
            self.note(run, g_ok, g)
            vi, v_ok = self.exact_float_ok(v)
            self.note(run, v_ok, v)
            use = gi > 0
            prod = gi * vi
            # Prolog: (G > 0 -> R is G * V ; R = 0)
            self.note(run, self.exact_int_ok(prod), prod, active=use)
            r = torch.where(use, prod, torch.zeros_like(prod))
            write(run, r.to(torch.float32))

        self.steps.append(step)

    def plan_param(self, op: Mapping[str, Any]) -> None:
        out = op["out"]
        iv, emit = self.static_int(op["init"], f"param({out})")
        init = self.const(iv)
        write = self.bind(out)

        def step(run: _Run) -> None:
            emit(run)
            write(run, init.clone())

        self.steps.append(step)

    def plan_index_read(self, op: Mapping[str, Any]) -> None:
        out = op["out"]
        tname = op["table"]
        read_i = self.reader(op["index"])
        n = self.table_len[tname]
        self.add_check(_Check("exact", f"index_read({op['index']})"))
        self.add_check(_Check("exact", f"index_read_value({tname})"))
        write = self.bind(out)
        fail_k = self.fail_slot
        inc_k = self.incomplete_slot
        dev = self.device

        def step(run: _Run) -> None:
            i = read_i(run)
            ii, i_ok = self.exact_float_ok(i)
            self.note(run, i_ok, i)
            if n == 0:
                in_bounds = torch.zeros((), dtype=torch.bool, device=dev)
                gathered = torch.zeros((), dtype=torch.float32, device=dev)
            else:
                in_bounds = (ii >= 0) & (ii < n)
                gathered = run.tables[tname][ii.clamp(0, n - 1)]
            _gi, g_ok = self.exact_float_ok(gathered)
            self.note(run, g_ok, gathered, active=in_bounds)
            # Copy: ``write`` may overwrite the fail slot in place.
            fail0 = run.slots[fail_k].clone()
            val = torch.where(in_bounds, gathered, torch.zeros_like(gathered))
            write(run, val)
            # A4: out of range -> incomplete, unless fail was already set.
            set_inc = torch.logical_not(in_bounds) & (fail0 != 1.0)
            run.slots[inc_k] = torch.where(
                set_inc, torch.ones_like(fail0), run.slots[inc_k]
            )
            run.set_incomplete = run.set_incomplete | set_inc

        self.steps.append(step)

    def plan_slot_assign(self, op: Mapping[str, Any]) -> None:
        tname = op["table"]
        read_v = self.reader(op["value"])
        lo, hi = self.grids[tname]
        self.add_check(_Check("exact", f"grid({tname})"))
        self.add_check(_Check("grid", tname, lo, hi))
        # The reference validates the (static) index after the value's grid,
        # so a bad index is an ordered check here, not an early raise.
        raw = op["index"]
        idx: Optional[int] = None
        msg = ""
        if type(raw) not in (int, float):
            msg = _EXACT_MSG.format(
                ctx=f"slot_assign_index({tname})", val=repr(raw)
            )
        else:
            try:
                idx = check_exact_int(raw, f"slot_assign_index({tname})")
            except ValueError as exc:
                msg = str(exc)
            if idx is not None:
                n = self.table_len[tname]
                if not (0 <= idx < n):
                    msg = (
                        f"slot_assign index {idx} out of range for table "
                        f"{tname!r} of length {n}"
                    )
                    idx = None
        static_ok = idx is not None
        if not static_ok:
            self.add_check(_Check("static", tname, message=msg))
        dev = self.device

        def step(run: _Run) -> None:
            v = read_v(run)
            _vi, ok = self.exact_float_ok(v)
            self.note(run, ok, v)
            self.note(run, (v >= lo) & (v <= hi), v)
            if not static_ok:
                self.note(
                    run,
                    torch.zeros((), dtype=torch.bool, device=dev),
                    torch.zeros((), dtype=torch.float64, device=dev),
                )
                return
            run.tables[tname][idx] = v

        self.steps.append(step)

    def plan_boolean(self, op: Mapping[str, Any]) -> None:
        out = op["out"]
        expr = self.bool_expr(op["expr"])
        write = self.bind(out)
        dev = self.device

        def step(run: _Run) -> None:
            active = torch.ones((), dtype=torch.bool, device=dev)
            bit = expr(run, active)
            write(run, bit.to(torch.float32))

        self.steps.append(step)

    # Boolean expressions compile to closures (run, active) -> bool tensor.
    # ``active`` is False where the reference would not evaluate the
    # sub-expression (``and`` / ``or`` short circuit), so its checks pass.
    _CMP = {
        "eq": lambda a, b: a == b,
        "eq_round": lambda a, b: a == b,  # exact ints: round(a) == a
        "neq": lambda a, b: a != b,
        "ge": lambda a, b: a >= b,
        "gt": lambda a, b: a > b,
        "le": lambda a, b: a <= b,
        "lt": lambda a, b: a < b,
    }

    def bool_operand(self, spec: Any) -> Callable[[_Run, Any], Any]:
        read = self.reader(spec)
        self.add_check(_Check("exact", f"boolean_operand({spec})"))

        def operand(run: _Run, active: Any) -> Any:
            v = read(run, active)
            _vi, ok = self.exact_float_ok(v)
            self.note(run, ok, v, active=active)
            return v

        return operand

    def bool_expr(self, expr: Any) -> Callable[[_Run, Any], Any]:
        dev = self.device
        if isinstance(expr, (int, float)):
            _iv, emit = self.static_int(expr, "boolean_literal")
            bit = float(expr) != 0.0 if not isinstance(expr, bool) else bool(expr)

            def literal(run: _Run, active: Any) -> Any:
                emit(run, active)
                return torch.tensor(bit, dtype=torch.bool, device=dev)

            return literal
        if isinstance(expr, str):
            operand = self.bool_operand(expr)
            return lambda run, active: operand(run, active) != 0.0
        if not isinstance(expr, Mapping):
            return self.failing_expr("TypeError", f"bad boolean expr: {expr!r}")
        op = expr["op"]
        args = expr["args"]
        if op in self._CMP:
            cmp = self._CMP[op]
            a = self.bool_operand(args[0])
            b = self.bool_operand(args[1])
            return lambda run, active: cmp(a(run, active), b(run, active))
        if op == "not":
            inner = self.bool_expr(args[0])
            return lambda run, active: torch.logical_not(inner(run, active))
        if op == "and":
            left = self.bool_expr(args[0])
            right = self.bool_expr(args[1])

            def and_(run: _Run, active: Any) -> Any:
                a = left(run, active)
                return a & right(run, active & a)

            return and_
        if op == "or":
            left = self.bool_expr(args[0])
            right = self.bool_expr(args[1])

            def or_(run: _Run, active: Any) -> Any:
                a = left(run, active)
                return a | right(run, active & torch.logical_not(a))

            return or_
        return self.failing_expr("ValueError", f"unsupported boolean op: {op!r}")

    def failing_expr(self, exc: str, message: str) -> Callable[[_Run, Any], Any]:
        emit = self.deferred_error(exc, message)
        dev = self.device

        def bad(run: _Run, active: Any) -> Any:
            emit(run, active)
            return torch.zeros((), dtype=torch.bool, device=dev)

        return bad


def _finalize_status(status0: str, fail: float, inc: float) -> str:
    """Same decision table as ``evaluator._finalize_status``."""
    if status0 == "fail" and fail == 1.0:
        return "fail"
    if status0 == "incomplete" and inc == 1.0:
        return "incomplete"
    if fail == 1.0:
        return "fail"
    if inc == 1.0:
        return "incomplete"
    if status0 in ("fail", "incomplete"):
        return status0
    return "ok"


@dataclass
class TorchCircuit:
    """A planned circuit; ``run`` / ``run_steps`` evaluate it on ``device``."""

    case: Mapping[str, Any]
    device: Any
    planner: _Planner
    plan_ms: float

    @property
    def table_names(self) -> List[str]:
        return self.planner.table_names

    @property
    def wire_names(self) -> List[str]:
        return self.planner.wire_names

    def _initial(self) -> Tuple[Dict[str, Any], Any, str]:
        """Validated state0 as device tensors (host checks, like the reference)."""
        state0 = self.case["state0"]
        p = self.planner
        tables = {
            name: torch.tensor(
                [
                    float(check_exact_int(v, f"state0_table({name})"))
                    for v in state0["tables"][name]
                ],
                dtype=torch.float32,
                device=self.device,
            )
            for name in p.table_names
        }
        slots = torch.zeros(len(p.slot_of), dtype=torch.float32, device=self.device)
        wire_vals = [
            float(check_exact_int(state0["wires"][n], f"state0_wire({n})"))
            for n in p.wire_names
        ]
        if wire_vals:
            slots[: len(wire_vals)] = torch.tensor(
                wire_vals, dtype=torch.float32, device=self.device
            )
        return tables, slots, str(state0["status"])

    def _eval_once(self, tables: Dict[str, Any], slots: Any) -> Tuple[_Run, Any]:
        """One pass over every op, on the device, with no host reads."""
        run = _Run(
            slots=slots.clone(),
            tables={n: t.clone() for n, t in tables.items()},
            set_incomplete=torch.zeros((), dtype=torch.bool, device=self.device),
        )
        for step in self.planner.steps:
            step(run)
        return run, run.set_incomplete

    def _raise_first_violation(self, run: _Run) -> None:
        """Single host read of all checks; raise the first one that failed."""
        if not run.oks:
            return
        oks = torch.stack([o.reshape(()) for o in run.oks]).cpu()
        if bool(oks.all()):
            return
        i = int(torch.nonzero(torch.logical_not(oks))[0].item())
        chk = self.planner.checks[i]
        bad = float(run.bads[i].cpu().item())
        if chk.kind == "exact":
            raise ValueError(_EXACT_MSG.format(ctx=chk.context, val=_format_bad(bad)))
        if chk.kind == "grid":
            raise ValueError(
                f"grid({chk.context}, {chk.lo}, {chk.hi}) violated by {bad} "
                f"(FP32 exact-int max ±{FP32_EXACT_INT_MAX})"
            )
        raise _EXC[chk.exc](chk.message)

    def _snapshot(self, tables: Dict[str, Any], slots: Any, status: str) -> dict:
        p = self.planner
        host_slots = slots[: len(p.wire_names)].cpu().tolist()
        return {
            "tables": {
                n: [float(x) for x in tables[n].cpu().tolist()] for n in p.table_names
            },
            "wires": {n: float(host_slots[i]) for i, n in enumerate(p.wire_names)},
            "status": status,
        }

    def _step(
        self, tables: Dict[str, Any], slots: Any, status0: str
    ) -> Tuple[Dict[str, Any], Any, str]:
        run, set_inc = self._eval_once(tables, slots)
        self._raise_first_violation(run)
        p = self.planner
        # One host read for the three status inputs.
        fail, inc, latched = torch.stack(
            [
                run.slots[p.fail_slot],
                run.slots[p.incomplete_slot],
                set_inc.to(torch.float32),
            ]
        ).cpu().tolist()
        status = "incomplete" if latched == 1.0 else status0
        return run.tables, run.slots, _finalize_status(status, fail, inc)

    def run(self) -> dict:
        """Evaluate the ops once from ``state0`` (``evaluate_circuit``)."""
        tables, slots, status0 = self._initial()
        tables, slots, status = self._step(tables, slots, status0)
        return self._snapshot(tables, slots, status)

    def run_steps(self) -> Tuple[List[dict], dict]:
        """Step loop with the same halting rules as ``evaluate_steps``."""
        tables, slots, status = self._initial()
        p = self.planner
        done_k = p.slot_of.get("done") if "done" in p.wire_set else None
        max_steps = int(self.case.get("max_steps", 1))
        trace: List[dict] = []
        left = max_steps
        while True:
            fail = float(slots[p.fail_slot].cpu().item())
            inc = float(slots[p.incomplete_slot].cpu().item())
            done = float(slots[done_k].cpu().item()) if done_k is not None else 0.0
            if fail == 1.0 or inc == 1.0 or done == 1.0:
                if fail == 1.0:
                    status = "fail"
                elif inc == 1.0:
                    status = "incomplete"
                else:
                    status = "ok"
                break
            if left <= 0:
                slots = slots.clone()
                slots[p.incomplete_slot] = 1.0
                status = "incomplete"
                break
            tables, slots, status = self._step(tables, slots, status)
            trace.append(self._snapshot(tables, slots, status))
            left -= 1
        return trace, self._snapshot(tables, slots, status)

    def time_warm(self, *, iters: int = 3) -> float:
        """Mean warm ``run`` time in ms (device-synchronised; excludes planning)."""
        times = []
        for _ in range(iters):
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            t0 = time.perf_counter()
            self.run()
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            times.append((time.perf_counter() - t0) * 1000.0)
        return sum(times) / len(times)


def compile_circuit_torch(case: Mapping[str, Any], *, device: Any = None) -> TorchCircuit:
    """Plan a circuit for ``device``; ``plan_ms`` times planning only."""
    _require_torch()
    dev = resolve_device(device)
    t0 = time.perf_counter()
    planner = _Planner(case, dev)
    for op in case["ops"]:
        planner.plan_op(op)
    plan_ms = (time.perf_counter() - t0) * 1000.0
    return TorchCircuit(case=case, device=dev, planner=planner, plan_ms=plan_ms)


def evaluate_circuit_torch(case: Mapping[str, Any], *, device: Any = None) -> dict:
    """Plan and run once; returns a snapshot like ``CircuitState.snapshot``."""
    return compile_circuit_torch(case, device=device).run()


def evaluate_steps_torch(
    case: Mapping[str, Any], *, device: Any = None
) -> Tuple[List[dict], dict]:
    """Plan once and run the step loop; returns ``(trace, final)`` snapshots."""
    return compile_circuit_torch(case, device=device).run_steps()


def parity_circuit_torch(case: Mapping[str, Any], *, device: Any = None) -> bool:
    """Full-state parity vs ``case['expected']`` for one evaluation."""
    return states_equal(evaluate_circuit_torch(case, device=device), case["expected"])
