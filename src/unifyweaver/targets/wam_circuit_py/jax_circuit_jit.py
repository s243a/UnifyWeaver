# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Whole-circuit ``jax.jit`` evaluation for exact-mode Circuit IR exports.

Unlike ``JaxBackend(jit_primitives=True)`` (which still dispatches each op
from Python), this module traces the full op list into one XLA computation
and compiles it with ``jax.jit(...).lower(...).compile()``.

Exact-mode host checks (``check_exact_int`` / grid bounds) run once on
``state0`` before compile; the jitted body assumes float32 values already
satisfy the ±2^24 contract (capacity fixtures and M1/M2 exports do).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from .backend import check_exact_int
from .evaluator import CircuitState, load_circuit_state, states_equal

try:
    import jax
    import jax.numpy as jnp

    HAVE_JAX = True
except ImportError:  # pragma: no cover
    HAVE_JAX = False
    jax = None  # type: ignore
    jnp = None  # type: ignore


def _require_jax() -> None:
    if not HAVE_JAX:
        raise ImportError(
            "jax is required for whole-circuit JIT; install with "
            "`pip install 'jax[cpu]'`"
        )


def _f32(x: Any) -> Any:
    return jnp.asarray(x, dtype=jnp.float32)


def _as_bit(cond: Any) -> Any:
    return jnp.where(cond, jnp.float32(1.0), jnp.float32(0.0))


def _eval_bool_expr(expr: Any, lookup: Callable[[Any], Any]) -> Any:
    """Return float32 0/1 for a boolean expr (trace-friendly)."""
    if isinstance(expr, (int, float)):
        return _as_bit(_f32(expr) != jnp.float32(0.0))
    if isinstance(expr, str):
        return _as_bit(lookup(expr) != jnp.float32(0.0))
    if not isinstance(expr, Mapping):
        raise TypeError(f"bad boolean expr: {expr!r}")
    op = expr["op"]
    args = expr["args"]
    if op in ("eq", "eq_round"):
        return _as_bit(lookup(args[0]) == lookup(args[1]))
    if op == "neq":
        return _as_bit(lookup(args[0]) != lookup(args[1]))
    if op == "ge":
        return _as_bit(lookup(args[0]) >= lookup(args[1]))
    if op == "gt":
        return _as_bit(lookup(args[0]) > lookup(args[1]))
    if op == "le":
        return _as_bit(lookup(args[0]) <= lookup(args[1]))
    if op == "lt":
        return _as_bit(lookup(args[0]) < lookup(args[1]))
    if op == "not":
        return jnp.float32(1.0) - _eval_bool_expr(args[0], lookup)
    if op == "and":
        a = _eval_bool_expr(args[0], lookup)
        b = _eval_bool_expr(args[1], lookup)
        return a * b
    if op == "or":
        a = _eval_bool_expr(args[0], lookup)
        b = _eval_bool_expr(args[1], lookup)
        return jnp.maximum(a, b)
    raise ValueError(f"unsupported boolean op: {op!r}")


def _index_read(table: Any, idx: Any) -> Tuple[Any, Any]:
    arr = jnp.asarray(table, dtype=jnp.float32)
    n = int(arr.shape[0])
    idx_i = jnp.asarray(idx, dtype=jnp.int32)
    if n == 0:
        return jnp.float32(0.0), jnp.bool_(False)
    in_bounds = (idx_i >= jnp.int32(0)) & (idx_i < jnp.int32(n))
    last = jnp.int32(n) - jnp.int32(1)
    safe_idx = jnp.clip(idx_i, jnp.int32(0), last)
    gathered = arr[safe_idx]
    value = jnp.where(in_bounds, gathered, jnp.float32(0.0))
    return value, in_bounds


def build_apply_fn(
    ops: Sequence[Mapping[str, Any]],
    table_names: Sequence[str],
    wire_names: Sequence[str],
) -> Callable[[Tuple[Any, ...], Tuple[Any, ...]], Tuple[Tuple[Any, ...], Tuple[Any, ...]]]:
    """Return a pure state→state function suitable for ``jax.jit``."""
    table_names = list(table_names)
    wire_names = list(wire_names)
    ops = list(ops)

    def apply(
        tables_t: Tuple[Any, ...], wires_t: Tuple[Any, ...]
    ) -> Tuple[Tuple[Any, ...], Tuple[Any, ...]]:
        tables: Dict[str, Any] = {
            name: jnp.asarray(tables_t[i], dtype=jnp.float32)
            for i, name in enumerate(table_names)
        }
        wires: Dict[str, Any] = {
            name: jnp.asarray(wires_t[i], dtype=jnp.float32)
            for i, name in enumerate(wire_names)
        }
        env: Dict[str, Any] = {}

        def lookup(name: Any) -> Any:
            if isinstance(name, (int, float)):
                return jnp.float32(name)
            if name in wires:
                return wires[name]
            return env[name]

        def bind(name: str, value: Any) -> None:
            env[name] = value
            if name in wires:
                wires[name] = value

        for op in ops:
            kind = op["op"]
            if kind == "affine":
                total = jnp.float32(op["bias"])
                for term in op["terms"]:
                    total = total + jnp.float32(term["w"]) * lookup(term["x"])
                bind(op["out"], total)
            elif kind == "reglu":
                g = lookup(op["gate"])
                v = lookup(op["val"])
                bind(op["out"], jnp.where(g > jnp.float32(0.0), g * v, jnp.float32(0.0)))
            elif kind == "boolean":
                bind(op["out"], _eval_bool_expr(op["expr"], lookup))
            elif kind == "index_read":
                idx = lookup(op["index"])
                # Exact mode uses the integer index directly (no floor(i+0.5)).
                idx_i = jnp.asarray(idx, dtype=jnp.int32)
                val, in_bounds = _index_read(tables[op["table"]], idx_i)
                fail0 = wires["fail"]
                # OOR → incomplete unless fail already absorbing.
                wires["incomplete"] = jnp.where(
                    jnp.logical_not(in_bounds) & (fail0 != jnp.float32(1.0)),
                    jnp.float32(1.0),
                    wires["incomplete"],
                )
                bind(op["out"], val)
            elif kind == "param":
                bind(op["out"], jnp.float32(op["init"]))
            elif kind == "slot_assign":
                raw_idx = op["index"]
                idx = int(raw_idx)  # static Python index in exports
                new_val = lookup(op["value"])
                tname = op["table"]
                tables[tname] = tables[tname].at[idx].set(new_val)
            else:
                raise ValueError(f"unsupported circuit op: {kind!r}")

        return (
            tuple(tables[n] for n in table_names),
            tuple(wires[n] for n in wire_names),
        )

    return apply


def _pack_state(
    state: CircuitState, table_names: Sequence[str], wire_names: Sequence[str]
) -> Tuple[Tuple[Any, ...], Tuple[Any, ...]]:
    _require_jax()
    tables = tuple(
        jnp.asarray(state.tables[n], dtype=jnp.float32) for n in table_names
    )
    wires = tuple(
        jnp.asarray(state.wires[n], dtype=jnp.float32) for n in wire_names
    )
    return tables, wires


def _unpack_state(
    case: Mapping[str, Any],
    table_names: Sequence[str],
    wire_names: Sequence[str],
    tables_t: Tuple[Any, ...],
    wires_t: Tuple[Any, ...],
    status0: str,
) -> dict:
    tables = {
        name: [float(x) for x in jnp.asarray(tables_t[i]).tolist()]
        for i, name in enumerate(table_names)
    }
    wires = {
        name: float(jnp.asarray(wires_t[i]).item())
        for i, name in enumerate(wire_names)
    }
    fail = wires.get("fail", 0.0)
    inc = wires.get("incomplete", 0.0)
    if status0 == "fail" and fail == 1.0:
        status = "fail"
    elif status0 == "incomplete" and inc == 1.0:
        status = "incomplete"
    elif fail == 1.0:
        status = "fail"
    elif inc == 1.0:
        status = "incomplete"
    elif status0 in ("fail", "incomplete"):
        status = status0
    else:
        status = "ok"
    return {"tables": tables, "wires": wires, "status": status}


def _validate_state0_exact(case: Mapping[str, Any]) -> None:
    """Host-side exact-int check on state0 before JIT (parity contract)."""
    state0 = case["state0"]
    for name, values in state0["tables"].items():
        for v in values:
            check_exact_int(v, f"state0_table({name})")
    for name, value in state0["wires"].items():
        check_exact_int(value, f"state0_wire({name})")


@dataclass
class WholeCircuitJit:
    """Compiled whole-circuit evaluator with separate compile timing."""

    table_names: List[str]
    wire_names: List[str]
    compiled: Any
    jit_compile_ms: float
    status0: str
    case: Mapping[str, Any]

    def run(self, state: Optional[CircuitState] = None) -> dict:
        """Evaluate once; caller should ``block_until_ready`` when timing."""
        _require_jax()
        if state is None:
            from .jax_backend import JaxBackend

            state = load_circuit_state(self.case, backend=JaxBackend())
        tables_t, wires_t = _pack_state(state, self.table_names, self.wire_names)
        out_tables, out_wires = self.compiled(tables_t, wires_t)
        return _unpack_state(
            self.case,
            self.table_names,
            self.wire_names,
            out_tables,
            out_wires,
            self.status0,
        )

    def run_blocked(self, state: Optional[CircuitState] = None) -> dict:
        snap = self.run(state)
        # Force device completion via packing outputs we already converted;
        # re-run pack from arrays by calling compiled again for timing paths.
        return snap


def compile_whole_circuit(
    case: Mapping[str, Any],
) -> WholeCircuitJit:
    """Lower+compile one export case; ``jit_compile_ms`` is compile-only."""
    _require_jax()
    from .jax_backend import JaxBackend

    _validate_state0_exact(case)
    backend = JaxBackend()
    state0 = load_circuit_state(case, backend=backend)
    # Stable name order from decls (not dict iteration order of state0).
    table_names = [t["name"] for t in case["decls"]["tables"]]
    wire_names = [w["name"] for w in case["decls"]["wires"]]
    apply = build_apply_fn(case["ops"], table_names, wire_names)
    args = _pack_state(state0, table_names, wire_names)

    # Trace + compile only (no warm execution in this timer).
    jitted = jax.jit(apply)
    t0 = time.perf_counter()
    compiled = jitted.lower(*args).compile()
    t1 = time.perf_counter()
    jit_ms = (t1 - t0) * 1000.0

    return WholeCircuitJit(
        table_names=table_names,
        wire_names=wire_names,
        compiled=compiled,
        jit_compile_ms=jit_ms,
        status0=str(state0.status),
        case=case,
    )


def evaluate_circuit_whole_jit(case: Mapping[str, Any]) -> dict:
    """Compile (or reuse ephemeral compile) and run once; returns snapshot."""
    eng = compile_whole_circuit(case)
    from .jax_backend import JaxBackend

    state0 = load_circuit_state(case, backend=JaxBackend())
    tables_t, wires_t = _pack_state(state0, eng.table_names, eng.wire_names)
    out_tables, out_wires = eng.compiled(tables_t, wires_t)
    jax.block_until_ready((out_tables, out_wires))
    return _unpack_state(
        case,
        eng.table_names,
        eng.wire_names,
        out_tables,
        out_wires,
        eng.status0,
    )


def time_whole_circuit_warm(
    eng: WholeCircuitJit, *, iters: int = 3
) -> float:
    """Mean warm run ms with ``block_until_ready`` (excludes compile)."""
    _require_jax()
    from .jax_backend import JaxBackend

    state0 = load_circuit_state(eng.case, backend=JaxBackend())
    args = _pack_state(state0, eng.table_names, eng.wire_names)
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        out = eng.compiled(*args)
        jax.block_until_ready(out)
        t1 = time.perf_counter()
        times.append((t1 - t0) * 1000.0)
    return sum(times) / len(times)


def parity_whole_circuit(case: Mapping[str, Any]) -> bool:
    """Full-state parity vs case['expected'] under whole-circuit JIT."""
    snap = evaluate_circuit_whole_jit(case)
    return states_equal(snap, case["expected"])
