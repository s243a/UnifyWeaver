# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Exact Circuit IR evaluator over a CircuitBackend (NumPy today, JAX later)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Union

from .backend import FP32_EXACT_INT_MAX, CircuitBackend, check_exact_int
from .numpy_backend import NumpyBackend


JsonNumber = Union[int, float]
NameOrNumber = Union[str, JsonNumber]


@dataclass
class CircuitState:
    """Public circuit state: tables, declared wires, sticky status."""

    tables: Dict[str, Any]
    wires: Dict[str, Any]
    status: str
    grids: Dict[str, tuple]
    env: Dict[str, Any] = field(default_factory=dict)

    def snapshot(self, backend: CircuitBackend) -> dict:
        return {
            "tables": {
                name: backend.as_python_list(vec) for name, vec in self.tables.items()
            },
            "wires": {
                name: backend.as_python_float(val) for name, val in self.wires.items()
            },
            "status": self.status,
        }


def evaluate_circuit(
    case: Mapping[str, Any],
    backend: Optional[CircuitBackend] = None,
) -> CircuitState:
    """Evaluate a JSON export case (decls + state0 + prepared ops).

    Returns the final CircuitState. Compare ``state.snapshot(backend)`` to
    ``case["expected"]`` for exact Prolog parity.
    """
    backend = backend or NumpyBackend()
    state = load_circuit_state(case, backend=backend)
    return evaluate_ops(case["ops"], state, backend=backend)


def load_circuit_state(
    case: Mapping[str, Any],
    backend: Optional[CircuitBackend] = None,
) -> CircuitState:
    """Build a CircuitState from a JSON export case's decls + state0."""
    backend = backend or NumpyBackend()
    decls = case["decls"]
    state0 = case["state0"]

    grids: Dict[str, tuple] = {}
    for t in decls["tables"]:
        grids[t["name"]] = (float(t["grid"][0]), float(t["grid"][1]))
    for w in decls["wires"]:
        grids[w["name"]] = (float(w["grid"][0]), float(w["grid"][1]))

    # Validate raw state values before casting to float32, so a value such
    # as 2^24 + 1 is rejected instead of being rounded to 2^24.
    tables = {
        name: backend.copy_vector(
            [check_exact_int(v, f"state0_table({name})") for v in values]
        )
        for name, values in state0["tables"].items()
    }
    wires = {
        name: backend.scalar(check_exact_int(value, f"state0_wire({name})"))
        for name, value in state0["wires"].items()
    }
    status = str(state0["status"])
    return CircuitState(tables=tables, wires=wires, status=status, grids=grids)


def copy_circuit_state(
    state: CircuitState,
    backend: Optional[CircuitBackend] = None,
    *,
    clear_env: bool = False,
) -> CircuitState:
    """Copy tables/wires/status/env so no container is shared with ``state``.

    Used by the step runner so a later incomplete latch (or halt status
    rewrite) cannot mutate earlier trace entries. ``grids`` are immutable
    bounds tuples; only the dict is copied.
    """
    backend = backend or NumpyBackend()
    if clear_env:
        env: Dict[str, Any] = {}
    else:
        env = {
            name: backend.scalar(backend.as_python_float(val))
            for name, val in state.env.items()
        }
    return CircuitState(
        tables={
            name: backend.copy_vector(backend.as_python_list(vec))
            for name, vec in state.tables.items()
        },
        wires={
            name: backend.scalar(backend.as_python_float(val))
            for name, val in state.wires.items()
        },
        status=str(state.status),
        grids=dict(state.grids),
        env=env,
    )


def evaluate_ops(
    ops: List[Mapping[str, Any]],
    state: CircuitState,
    backend: Optional[CircuitBackend] = None,
) -> CircuitState:
    """Run prepared ops once against ``state`` (clears the SSA env)."""
    backend = backend or NumpyBackend()
    # Per-evaluation SSA env: prior step temps must not shadow wires.
    next_state = copy_circuit_state(state, backend, clear_env=True)
    for op in ops:
        _eval_one(backend, next_state, op)
    _finalize_status(backend, next_state)
    return next_state


def step_halted(backend: CircuitBackend, state: CircuitState) -> bool:
    """True when fail, incomplete, or done is set (step absorbing halt)."""
    fail = backend.as_python_float(state.wires["fail"])
    inc = backend.as_python_float(state.wires["incomplete"])
    done = backend.as_python_float(state.wires.get("done", 0.0))
    return fail == 1.0 or inc == 1.0 or done == 1.0


def evaluate_steps(
    case: Mapping[str, Any],
    backend: Optional[CircuitBackend] = None,
) -> tuple:
    """Run a step-mode export case like Prolog ``cir_run_steps_ops/5``.

    Returns ``(trace, final)`` where ``trace`` is a list of CircuitState
    snapshots after each ``cir_run_step_ops``-equivalent evaluation, and
    ``final`` matches the Prolog runner (including MaxSteps exhaustion →
    incomplete when still live).
    """
    backend = backend or NumpyBackend()
    ops = case["ops"]
    max_steps = int(case.get("max_steps", 1))
    state = load_circuit_state(case, backend=backend)
    trace: List[CircuitState] = []
    left = max_steps
    while True:
        if step_halted(backend, state):
            _latch_halt_status(backend, state)
            break
        if left <= 0:
            _set_incomplete(backend, state)
            break
        state = evaluate_ops(ops, state, backend=backend)
        # Copy before the next iteration: MaxSteps exhaustion calls
        # _set_incomplete on the live state, and halt latching rewrites
        # status — neither must mutate a recorded trace entry.
        trace.append(copy_circuit_state(state, backend))
        left -= 1
    return trace, state


def _latch_halt_status(backend: CircuitBackend, state: CircuitState) -> None:
    """Match ``cir_run_steps_loop_ops`` status latch on entry halt."""
    fail = backend.as_python_float(state.wires["fail"])
    inc = backend.as_python_float(state.wires["incomplete"])
    if fail == 1.0:
        state.status = "fail"
    elif inc == 1.0:
        state.status = "incomplete"
    else:
        # done=1 keeps ok
        state.status = "ok"


def _eval_one(backend: CircuitBackend, state: CircuitState, op: Mapping[str, Any]) -> None:
    kind = op["op"]
    if kind == "affine":
        # Exact integer LTR accumulation, then cast to float32. Checking
        # after float32 add would miss Case B (2^24+1 rounds back to 2^24).
        out = op["out"]
        total_i = check_exact_int(op["bias"], f"affine_bias({out})")
        for term in op["terms"]:
            xv = _lookup(backend, state, term["x"])
            w_i = check_exact_int(term["w"], f"affine_weight({out},{term['x']})")
            x_i = check_exact_int(
                backend.as_python_float(xv), f"affine_input({out},{term['x']})"
            )
            prod_i = w_i * x_i
            check_exact_int(
                prod_i, f"affine_product({out},{term['w']},{term['x']})"
            )
            total_i = total_i + prod_i
            check_exact_int(total_i, f"affine_partial({out})")
        _bind(backend, state, out, backend.scalar(total_i))
    elif kind == "reglu":
        out = op["out"]
        g = _lookup(backend, state, op["gate"])
        v = _lookup(backend, state, op["val"])
        g_i = check_exact_int(
            backend.as_python_float(g), f"reglu_gate({out})"
        )
        v_i = check_exact_int(
            backend.as_python_float(v), f"reglu_val({out})"
        )
        # Prolog: (G > 0 -> R is G * V ; R = 0)
        if g_i > 0:
            r_i = g_i * v_i
            check_exact_int(r_i, f"reglu_product({out})")
            r = backend.scalar(r_i)
        else:
            r = backend.scalar(0.0)
        _bind(backend, state, out, r)
    elif kind == "boolean":
        b = _eval_bool(backend, state, op["expr"])
        bit = backend.scalar(1.0 if b else 0.0)
        _bind(backend, state, op["out"], bit)
    elif kind == "index_read":
        i_raw = _lookup(backend, state, op["index"])
        # Exact mode rejects non-integer indices (Case A). floor(i+0.5)
        # with fractional i is smoothed mode (A3), not claimed for parity.
        # Use the validated integer directly: adding 0.5 in float32 would
        # round large integers up (8388609 + 0.5 -> 8388610).
        idx = check_exact_int(
            backend.as_python_float(i_raw), f"index_read({op['index']})"
        )
        table = state.tables[op["table"]]
        val, in_bounds = backend.index_read(table, idx)
        fail0 = backend.as_python_float(state.wires["fail"])
        incomplete = 0
        if not in_bounds:
            # A4: OOR → incomplete, unless fail already set (absorbing halt).
            val = backend.scalar(0.0)
            if fail0 != 1.0:
                incomplete = 1
        else:
            check_exact_int(
                backend.as_python_float(val),
                f"index_read_value({op['table']})",
            )
        _bind(backend, state, op["out"], val)
        if incomplete == 1:
            _set_incomplete(backend, state)
    elif kind == "param":
        # Validate the raw literal before casting (16777217 must not be
        # accepted as 16777216).
        init = backend.scalar(check_exact_int(op["init"], f"param({op['out']})"))
        _bind(backend, state, op["out"], init)
    elif kind == "slot_assign":
        new_val = _lookup(backend, state, op["value"])
        table_name = op["table"]
        lo, hi = state.grids[table_name]
        backend.check_grid(new_val, lo, hi, table_name)
        table = state.tables[table_name]
        # Exact integer first: ``int(0.4)`` / ``int(-0.4)`` would truncate
        # to slot 0, and ``int(True)`` would write slot 1. Require a real
        # int/float JSON number (not bool/str — ``bool`` subclasses ``int``,
        # and ``check_exact_int`` would accept numeric strings via float()),
        # then enforce the ±2^24 integer contract before bounds / dispatch.
        raw_idx = op["index"]
        if type(raw_idx) not in (int, float):
            raise ValueError(
                f"fp32_exact_int(slot_assign_index({table_name})) "
                f"violated by {raw_idx!r} (exact mode requires integer in "
                f"[-{FP32_EXACT_INT_MAX}, {FP32_EXACT_INT_MAX}])"
            )
        idx = check_exact_int(raw_idx, f"slot_assign_index({table_name})")
        n = int(table.shape[0])
        if not (0 <= idx < n):
            raise ValueError(
                f"slot_assign index {idx} out of range for table "
                f"{table_name!r} of length {n}"
            )
        state.tables[table_name] = backend.slot_assign(table, idx, new_val)
    else:
        raise ValueError(f"unsupported circuit op: {kind!r}")


def _bind(backend: CircuitBackend, state: CircuitState, name: str, value: Any) -> None:
    state.env[name] = value
    if name in state.wires:
        lo, hi = state.grids[name]
        backend.check_grid(value, lo, hi, name)
        state.wires[name] = value


def _lookup(backend: CircuitBackend, state: CircuitState, name: NameOrNumber) -> Any:
    if isinstance(name, (int, float)):
        # Literal: validate before casting to float32.
        return backend.scalar(check_exact_int(name, f"literal({name})"))
    # Declared wires are authoritative (read before the SSA env), so a wire
    # updated outside _bind (e.g. incomplete) is never shadowed by a stale
    # temporary of the same name.
    if name in state.wires:
        return state.wires[name]
    if name in state.env:
        return state.env[name]
    raise KeyError(f"circuit_name: {name}")


def _bool_operand(
    backend: CircuitBackend, state: CircuitState, spec: NameOrNumber
) -> float:
    v = backend.as_python_float(_lookup(backend, state, spec))
    check_exact_int(v, f"boolean_operand({spec})")
    return v


def _eval_bool(backend: CircuitBackend, state: CircuitState, expr: Any) -> bool:
    if isinstance(expr, (int, float)):
        check_exact_int(expr, "boolean_literal")
        return float(expr) != 0.0
    if isinstance(expr, str):
        return _bool_operand(backend, state, expr) != 0.0
    if not isinstance(expr, Mapping):
        raise TypeError(f"bad boolean expr: {expr!r}")
    op = expr["op"]
    args = expr["args"]
    if op == "eq":
        a = _bool_operand(backend, state, args[0])
        b = _bool_operand(backend, state, args[1])
        return a == b
    if op == "eq_round":
        # Exact mode: index must already be an exact integer.
        # Operands are validated exact integers, so round(a) == a: compare
        # directly (float32 a + 0.5 would round 8388609 up to 8388610).
        a = _bool_operand(backend, state, args[0])
        b = _bool_operand(backend, state, args[1])
        return a == b
    if op == "neq":
        a = _bool_operand(backend, state, args[0])
        b = _bool_operand(backend, state, args[1])
        return a != b
    if op == "ge":
        a = _bool_operand(backend, state, args[0])
        b = _bool_operand(backend, state, args[1])
        return a >= b
    if op == "gt":
        a = _bool_operand(backend, state, args[0])
        b = _bool_operand(backend, state, args[1])
        return a > b
    if op == "le":
        a = _bool_operand(backend, state, args[0])
        b = _bool_operand(backend, state, args[1])
        return a <= b
    if op == "lt":
        a = _bool_operand(backend, state, args[0])
        b = _bool_operand(backend, state, args[1])
        return a < b
    if op == "not":
        return not _eval_bool(backend, state, args[0])
    if op == "and":
        return _eval_bool(backend, state, args[0]) and _eval_bool(
            backend, state, args[1]
        )
    if op == "or":
        return _eval_bool(backend, state, args[0]) or _eval_bool(
            backend, state, args[1]
        )
    raise ValueError(f"unsupported boolean op: {op!r}")


def _set_incomplete(backend: CircuitBackend, state: CircuitState) -> None:
    state.wires["incomplete"] = backend.scalar(1.0)
    state.status = "incomplete"


def _finalize_status(backend: CircuitBackend, state: CircuitState) -> None:
    fail = backend.as_python_float(state.wires["fail"])
    inc = backend.as_python_float(state.wires["incomplete"])
    status0 = state.status
    if status0 == "fail" and fail == 1.0:
        status = "fail"
    elif status0 == "incomplete" and inc == 1.0:
        status = "incomplete"
    elif fail == 1.0:
        status = "fail"
    elif inc == 1.0:
        status = "incomplete"
    elif status0 == "fail":
        status = "fail"
    elif status0 == "incomplete":
        status = "incomplete"
    else:
        status = "ok"
    state.status = status


def states_equal(actual: Mapping[str, Any], expected: Mapping[str, Any]) -> bool:
    """Exact equality of public final state (tables, wires, status)."""
    if actual["status"] != expected["status"]:
        return False
    if set(actual["tables"]) != set(expected["tables"]):
        return False
    if set(actual["wires"]) != set(expected["wires"]):
        return False
    for name, vals in expected["tables"].items():
        got = actual["tables"][name]
        if len(got) != len(vals):
            return False
        for a, b in zip(got, vals):
            if float(a) != float(b):
                return False
    for name, val in expected["wires"].items():
        if float(actual["wires"][name]) != float(val):
            return False
    return True
