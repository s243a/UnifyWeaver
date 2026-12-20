# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Whole-circuit ``jax.jit`` evaluation for exact-mode Circuit IR exports.

Unlike ``JaxBackend(jit_primitives=True)`` (which still dispatches each op
from Python), this module compiles **one** JAX program per circuit that
evaluates the full op list under ``jax.lax.scan`` (fixed-size op
interpreter). Compile cost stays O(interpreter body), not O(#ops), so
1/2/4/8-tick capacity exports fit in memory; warm runs still use
``jax.block_until_ready``.

Exact ±2^24 contract (A4/A13): raw op constants (weights, biases, literals,
param inits, slot indices) are validated with ``check_exact_int`` *before*
float32 packing during encode; ``state0`` is host-validated before compile;
affine / ReGLU intermediates accumulate in ``int64`` inside the scan and
refuse values outside the exact-integer grid (so ``2^24 + 1`` raises instead
of rounding back to ``2^24`` in float32). Enables ``jax_enable_x64`` so those
int64 partials are not truncated to int32.
"""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Sequence, Tuple

from .backend import FP32_EXACT_INT_MAX, check_exact_int
from .evaluator import CircuitState, load_circuit_state, states_equal

try:
    import jax
    import jax.numpy as jnp
    from jax import lax

    # int64 accumulation for ±2^24 exact checks (products can exceed int32).
    jax.config.update("jax_enable_x64", True)
    HAVE_JAX = True
except ImportError:  # pragma: no cover
    HAVE_JAX = False
    jax = None  # type: ignore
    jnp = None  # type: ignore
    lax = None  # type: ignore

# Op kind tags for the scanned interpreter.
_OP_AFFINE = 0
_OP_REGLU = 1
_OP_BOOLEAN = 2
_OP_INDEX_READ = 3
_OP_PARAM = 4
_OP_SLOT_ASSIGN = 5

# Boolean bytecode opcodes (postfix).
_B_NOP = 0
_B_CONST = 1
_B_LOAD = 2
_B_EQ = 3
_B_NEQ = 4
_B_GE = 5
_B_GT = 6
_B_LE = 7
_B_LT = 8
_B_NOT = 9
_B_AND = 10
_B_OR = 11

_BOOL_CODE_LEN = 64  # padded postfix length (capacity exprs are << this)
_BOOL_STACK = 16


def _require_jax() -> None:
    if not HAVE_JAX:
        raise ImportError(
            "jax is required for whole-circuit JIT; install with "
            "`pip install 'jax[cpu]'`"
        )


def _as_bit(cond: Any) -> Any:
    return jnp.where(cond, jnp.float32(1.0), jnp.float32(0.0))


def _exact_ok_i64(val_i64: Any) -> Any:
    """True iff ``val_i64`` is in ±2^24."""
    return jnp.abs(val_i64) <= jnp.int64(FP32_EXACT_INT_MAX)


def _float_is_exact_int(val_f32: Any) -> Tuple[Any, Any]:
    """Return ``(as_int64, is_exact_integer_float32)``."""
    as_i = jnp.asarray(val_f32, dtype=jnp.int64)
    # Exact ints in ±2^24 survive float32↔int64 round-trip.
    round_trip = jnp.asarray(as_i, dtype=jnp.float32)
    return as_i, round_trip == jnp.asarray(val_f32, dtype=jnp.float32)


def _raise_exact_violation(ok: Any, bad_val: Any) -> None:
    """Host-side refusal mirroring ``check_exact_int`` messaging."""
    if bool(ok):
        return
    iv = int(bad_val)
    raise ValueError(
        f"fp32_exact_int(affine_or_reglu) violated by {iv} "
        f"(exact mode requires integer in "
        f"[-{FP32_EXACT_INT_MAX}, {FP32_EXACT_INT_MAX}])"
    )


def _call_compiled(compiled: Any, *args: Any) -> Any:
    """Invoke a lowered executable; re-raise exact-int refusals as ValueError."""
    try:
        return compiled(*args)
    except Exception as exc:  # noqa: BLE001 — unwrap jax.debug.callback errors
        msg = str(exc)
        if "fp32_exact_int" in msg:
            # Prefer the original ValueError when JAX wrapped the callback.
            cause = exc
            while cause is not None:
                if isinstance(cause, ValueError) and "fp32_exact_int" in str(cause):
                    raise cause from exc
                cause = cause.__cause__ or getattr(cause, "__context__", None)
            raise ValueError(msg) from exc
        raise


def _index_read(table: Any, idx: Any) -> Tuple[Any, Any]:
    arr = jnp.asarray(table, dtype=jnp.float32)
    n = arr.shape[0]
    idx_i = jnp.asarray(idx, dtype=jnp.int32)
    in_bounds = (idx_i >= jnp.int32(0)) & (idx_i < jnp.int32(n))
    last = jnp.int32(n) - jnp.int32(1)
    safe_idx = jnp.clip(idx_i, jnp.int32(0), last)
    gathered = arr[safe_idx]
    value = jnp.where(in_bounds, gathered, jnp.float32(0.0))
    return value, in_bounds


def _compile_bool_expr(
    expr: Any, slot_of: Mapping[str, int]
) -> Tuple[List[int], List[float]]:
    """Lower a boolean expr to padded postfix (opcodes, const payload)."""
    ops: List[int] = []
    consts: List[float] = []

    def emit_op(code: int, const: float = 0.0) -> None:
        ops.append(code)
        consts.append(float(const))

    def emit_const(v: Any) -> None:
        # Validate before float32 packing so 2^24+1 cannot round away.
        iv = check_exact_int(v, "boolean_literal")
        emit_op(_B_CONST, float(iv))

    def emit_load(name: str) -> None:
        emit_op(_B_LOAD, float(slot_of[name]))

    def rec_val(e: Any) -> None:
        """Push a numeric value (wire/temp/literal)."""
        if isinstance(e, (int, float)) and not isinstance(e, bool):
            emit_const(e)
            return
        if isinstance(e, str):
            emit_load(e)
            return
        # Nested boolean used as value: evaluate as bit 0/1.
        rec(e)

    def rec(e: Any) -> None:
        """Push a boolean bit (float32 0/1)."""
        if isinstance(e, (int, float)) and not isinstance(e, bool):
            iv = check_exact_int(e, "boolean_literal")
            emit_const(1 if iv != 0 else 0)
            return
        if isinstance(e, str):
            emit_load(e)
            emit_const(0)
            emit_op(_B_NEQ)
            return
        if not isinstance(e, Mapping):
            raise TypeError(f"bad boolean expr: {e!r}")
        op = e["op"]
        args = e["args"]
        if op in ("eq", "eq_round"):
            rec_val(args[0])
            rec_val(args[1])
            emit_op(_B_EQ)
        elif op == "neq":
            rec_val(args[0])
            rec_val(args[1])
            emit_op(_B_NEQ)
        elif op == "ge":
            rec_val(args[0])
            rec_val(args[1])
            emit_op(_B_GE)
        elif op == "gt":
            rec_val(args[0])
            rec_val(args[1])
            emit_op(_B_GT)
        elif op == "le":
            rec_val(args[0])
            rec_val(args[1])
            emit_op(_B_LE)
        elif op == "lt":
            rec_val(args[0])
            rec_val(args[1])
            emit_op(_B_LT)
        elif op == "not":
            rec(args[0])
            emit_op(_B_NOT)
        elif op == "and":
            rec(args[0])
            rec(args[1])
            emit_op(_B_AND)
        elif op == "or":
            rec(args[0])
            rec(args[1])
            emit_op(_B_OR)
        else:
            raise ValueError(f"unsupported boolean op: {op!r}")

    rec(expr)
    if len(ops) > _BOOL_CODE_LEN:
        raise ValueError(
            f"boolean bytecode length {len(ops)} exceeds pad {_BOOL_CODE_LEN}"
        )
    while len(ops) < _BOOL_CODE_LEN:
        emit_op(_B_NOP)
    return ops, consts


def _eval_bool_bytecode(code: Any, consts: Any, slots: Any) -> Any:
    """Run padded postfix boolean bytecode; return float32 0/1."""
    stack = jnp.zeros((_BOOL_STACK,), dtype=jnp.float32)
    sp = jnp.int32(0)

    def push(st: Any, p: Any, v: Any) -> Tuple[Any, Any]:
        st = st.at[p].set(v)
        return st, p + jnp.int32(1)

    def pop(st: Any, p: Any) -> Tuple[Any, Any, Any]:
        p2 = p - jnp.int32(1)
        return st, p2, st[p2]

    def body(i, carry):
        st, p = carry
        op = code[i]
        c = consts[i]

        def do_nop(st, p):
            return st, p

        def do_const(st, p):
            return push(st, p, c)

        def do_load(st, p):
            return push(st, p, slots[jnp.asarray(c, dtype=jnp.int32)])

        def do_eq(st, p):
            st, p, b = pop(st, p)
            st, p, a = pop(st, p)
            return push(st, p, _as_bit(a == b))

        def do_neq(st, p):
            st, p, b = pop(st, p)
            st, p, a = pop(st, p)
            return push(st, p, _as_bit(a != b))

        def do_ge(st, p):
            st, p, b = pop(st, p)
            st, p, a = pop(st, p)
            return push(st, p, _as_bit(a >= b))

        def do_gt(st, p):
            st, p, b = pop(st, p)
            st, p, a = pop(st, p)
            return push(st, p, _as_bit(a > b))

        def do_le(st, p):
            st, p, b = pop(st, p)
            st, p, a = pop(st, p)
            return push(st, p, _as_bit(a <= b))

        def do_lt(st, p):
            st, p, b = pop(st, p)
            st, p, a = pop(st, p)
            return push(st, p, _as_bit(a < b))

        def do_not(st, p):
            st, p, a = pop(st, p)
            return push(st, p, jnp.float32(1.0) - a)

        def do_and(st, p):
            st, p, b = pop(st, p)
            st, p, a = pop(st, p)
            return push(st, p, a * b)

        def do_or(st, p):
            st, p, b = pop(st, p)
            st, p, a = pop(st, p)
            return push(st, p, jnp.maximum(a, b))

        st, p = lax.switch(
            op,
            [
                do_nop,
                do_const,
                do_load,
                do_eq,
                do_neq,
                do_ge,
                do_gt,
                do_le,
                do_lt,
                do_not,
                do_and,
                do_or,
            ],
            st,
            p,
        )
        return st, p

    stack, sp = lax.fori_loop(0, _BOOL_CODE_LEN, body, (stack, sp))
    # Top of stack is the result.
    return stack[sp - jnp.int32(1)]


@dataclass
class _EncodedCircuit:
    table_names: List[str]
    wire_names: List[str]
    slot_names: List[str]  # index → name; wires first
    wire_count: int
    # Parallel op arrays (length = n_ops):
    kind: Any
    out_slot: Any
    # affine / param / shared scalars
    bias: Any  # affine bias or param init
    w0: Any
    x0: Any  # slot or -1
    w1: Any
    x1: Any
    # reglu
    gate_slot: Any
    val_slot: Any
    # index_read / slot_assign
    table_id: Any
    index_slot: Any  # index_read: slot holding index; slot_assign unused
    static_index: Any  # slot_assign static int index
    value_slot: Any  # slot_assign value slot; index_read unused
    # boolean
    bool_code: Any  # [n_ops, CODE_LEN] int32
    bool_consts: Any  # [n_ops, CODE_LEN] float32
    fail_slot: int
    incomplete_slot: int
    lit_values: Dict[int, float]


def _encode_circuit(case: Mapping[str, Any]) -> _EncodedCircuit:
    table_names = [t["name"] for t in case["decls"]["tables"]]
    wire_names = [w["name"] for w in case["decls"]["wires"]]
    table_id = {n: i for i, n in enumerate(table_names)}

    # Collect every name that is written; literals get interned slots below.
    names: List[str] = list(wire_names)
    seen = set(names)
    for op in case["ops"]:
        if "out" in op and op["out"] not in seen:
            names.append(op["out"])
            seen.add(op["out"])
    slot_of = {n: i for i, n in enumerate(names)}
    lit_slots: Dict[int, int] = {}  # exact int → slot index
    lit_values: Dict[int, float] = {}

    def slot_or_lit(src: Any, context: str) -> int:
        if isinstance(src, (int, float)) and not isinstance(src, bool):
            # Validate before float32 packing so 2^24+1 cannot round away.
            iv = check_exact_int(src, context)
            if iv not in lit_slots:
                name = f"__lit_{len(lit_slots)}"
                idx = len(names)
                names.append(name)
                slot_of[name] = idx
                lit_slots[iv] = idx
                lit_values[idx] = float(iv)
            return lit_slots[iv]
        return slot_of[src]

    def slot(name: Any) -> int:
        if isinstance(name, (int, float)):
            raise KeyError(name)
        return slot_of[name]

    def exact_f32(raw: Any, context: str) -> float:
        """Validate ±2^24 exact int, then return a float32-safe Python float."""
        return float(check_exact_int(raw, context))

    n = len(case["ops"])
    kind = []
    out_slot = []
    bias = []
    w0 = []
    x0 = []
    w1 = []
    x1 = []
    gate_slot = []
    val_slot = []
    tid = []
    index_slot = []
    static_index = []
    value_slot = []
    bool_code = []
    bool_consts = []

    for op in case["ops"]:
        k = op["op"]
        if k == "affine":
            out = op["out"]
            kind.append(_OP_AFFINE)
            out_slot.append(slot(out))
            bias.append(exact_f32(op["bias"], f"affine_bias({out})"))
            terms = op["terms"]
            if len(terms) > 2:
                raise ValueError("affine term count > 2 not supported in scan JIT")
            if len(terms) >= 1:
                w0.append(
                    exact_f32(
                        terms[0]["w"], f"affine_weight({out},{terms[0]['x']})"
                    )
                )
                x0.append(
                    slot_or_lit(
                        terms[0]["x"], f"affine_input({out},{terms[0]['x']})"
                    )
                )
            else:
                w0.append(0.0)
                x0.append(-1)
            if len(terms) >= 2:
                w1.append(
                    exact_f32(
                        terms[1]["w"], f"affine_weight({out},{terms[1]['x']})"
                    )
                )
                x1.append(
                    slot_or_lit(
                        terms[1]["x"], f"affine_input({out},{terms[1]['x']})"
                    )
                )
            else:
                w1.append(0.0)
                x1.append(-1)
            gate_slot.append(-1)
            val_slot.append(-1)
            tid.append(-1)
            index_slot.append(-1)
            static_index.append(-1)
            value_slot.append(-1)
            bool_code.append([_B_NOP] * _BOOL_CODE_LEN)
            bool_consts.append([0.0] * _BOOL_CODE_LEN)
        elif k == "reglu":
            out = op["out"]
            kind.append(_OP_REGLU)
            out_slot.append(slot(out))
            bias.append(0.0)
            w0.append(0.0)
            x0.append(-1)
            w1.append(0.0)
            x1.append(-1)
            gate_slot.append(slot_or_lit(op["gate"], f"reglu_gate({out})"))
            val_slot.append(slot_or_lit(op["val"], f"reglu_val({out})"))
            tid.append(-1)
            index_slot.append(-1)
            static_index.append(-1)
            value_slot.append(-1)
            bool_code.append([_B_NOP] * _BOOL_CODE_LEN)
            bool_consts.append([0.0] * _BOOL_CODE_LEN)
        elif k == "boolean":
            kind.append(_OP_BOOLEAN)
            out_slot.append(slot(op["out"]))
            bias.append(0.0)
            w0.append(0.0)
            x0.append(-1)
            w1.append(0.0)
            x1.append(-1)
            gate_slot.append(-1)
            val_slot.append(-1)
            tid.append(-1)
            index_slot.append(-1)
            static_index.append(-1)
            value_slot.append(-1)
            code, consts = _compile_bool_expr(op["expr"], slot_of)
            bool_code.append(code)
            bool_consts.append(consts)
        elif k == "index_read":
            out = op["out"]
            kind.append(_OP_INDEX_READ)
            out_slot.append(slot(out))
            bias.append(0.0)
            w0.append(0.0)
            x0.append(-1)
            w1.append(0.0)
            x1.append(-1)
            gate_slot.append(-1)
            val_slot.append(-1)
            tid.append(table_id[op["table"]])
            index_slot.append(
                slot_or_lit(op["index"], f"index_read_index({op['table']})")
            )
            static_index.append(-1)
            value_slot.append(-1)
            bool_code.append([_B_NOP] * _BOOL_CODE_LEN)
            bool_consts.append([0.0] * _BOOL_CODE_LEN)
        elif k == "param":
            out = op["out"]
            kind.append(_OP_PARAM)
            out_slot.append(slot(out))
            bias.append(exact_f32(op["init"], f"param({out})"))
            w0.append(0.0)
            x0.append(-1)
            w1.append(0.0)
            x1.append(-1)
            gate_slot.append(-1)
            val_slot.append(-1)
            tid.append(-1)
            index_slot.append(-1)
            static_index.append(-1)
            value_slot.append(-1)
            bool_code.append([_B_NOP] * _BOOL_CODE_LEN)
            bool_consts.append([0.0] * _BOOL_CODE_LEN)
        elif k == "slot_assign":
            tname = op["table"]
            kind.append(_OP_SLOT_ASSIGN)
            out_slot.append(-1)
            bias.append(0.0)
            w0.append(0.0)
            x0.append(-1)
            w1.append(0.0)
            x1.append(-1)
            gate_slot.append(-1)
            val_slot.append(-1)
            tid.append(table_id[tname])
            index_slot.append(-1)
            static_index.append(
                check_exact_int(op["index"], f"slot_assign_index({tname})")
            )
            value_slot.append(
                slot_or_lit(op["value"], f"slot_assign_value({tname})")
            )
            bool_code.append([_B_NOP] * _BOOL_CODE_LEN)
            bool_consts.append([0.0] * _BOOL_CODE_LEN)
        else:
            raise ValueError(f"unsupported circuit op: {k!r}")

    assert len(kind) == n
    enc = _EncodedCircuit(
        table_names=table_names,
        wire_names=wire_names,
        slot_names=names,
        wire_count=len(wire_names),
        kind=jnp.asarray(kind, dtype=jnp.int32),
        out_slot=jnp.asarray(out_slot, dtype=jnp.int32),
        bias=jnp.asarray(bias, dtype=jnp.float32),
        w0=jnp.asarray(w0, dtype=jnp.float32),
        x0=jnp.asarray(x0, dtype=jnp.int32),
        w1=jnp.asarray(w1, dtype=jnp.float32),
        x1=jnp.asarray(x1, dtype=jnp.int32),
        gate_slot=jnp.asarray(gate_slot, dtype=jnp.int32),
        val_slot=jnp.asarray(val_slot, dtype=jnp.int32),
        table_id=jnp.asarray(tid, dtype=jnp.int32),
        index_slot=jnp.asarray(index_slot, dtype=jnp.int32),
        static_index=jnp.asarray(static_index, dtype=jnp.int32),
        value_slot=jnp.asarray(value_slot, dtype=jnp.int32),
        bool_code=jnp.asarray(bool_code, dtype=jnp.int32),
        bool_consts=jnp.asarray(bool_consts, dtype=jnp.float32),
        fail_slot=slot_of["fail"],
        incomplete_slot=slot_of["incomplete"],
        lit_values=lit_values,
    )
    return enc


def _build_scan_apply(enc: _EncodedCircuit, n_tables: int, n_slots: int):
    """Return a pure (tables_tuple, slots) → (tables_tuple, slots) fn."""
    n_ops = int(enc.kind.shape[0])
    fail_slot = enc.fail_slot
    incomplete_slot = enc.incomplete_slot

    kind = enc.kind
    out_slot = enc.out_slot
    bias = enc.bias
    w0 = enc.w0
    x0 = enc.x0
    w1 = enc.w1
    x1 = enc.x1
    gate_slot = enc.gate_slot
    val_slot = enc.val_slot
    table_id = enc.table_id
    index_slot = enc.index_slot
    static_index = enc.static_index
    value_slot = enc.value_slot
    bool_code = enc.bool_code
    bool_consts = enc.bool_consts

    def read_slot(slots, idx):
        # idx may be -1 for unused; guard with select.
        safe = jnp.clip(idx, 0, n_slots - 1)
        return jnp.where(idx < 0, jnp.float32(0.0), slots[safe])

    def apply(tables_t: Tuple[Any, ...], slots0: Any) -> Tuple[Tuple[Any, ...], Any]:
        # Stack tables into a padded rectangular array for scan updates.
        # At least 1 column: when every table is empty (an A7 quantifier over
        # an empty domain), a [n_tables, 0] stack can't be traced through the
        # index_read branch. Reads past a table's own length are masked by
        # ``lengths_a`` and the padding is sliced off on the way out.
        max_len = max([1] + [int(t.shape[0]) for t in tables_t])
        mats = []
        lengths = []
        for t in tables_t:
            lengths.append(int(t.shape[0]))
            pad = max_len - int(t.shape[0])
            if pad:
                mats.append(
                    jnp.pad(jnp.asarray(t, dtype=jnp.float32), (0, pad))
                )
            else:
                mats.append(jnp.asarray(t, dtype=jnp.float32))
        tables = jnp.stack(mats, axis=0)  # [n_tables, max_len]
        lengths_a = jnp.asarray(lengths, dtype=jnp.int32)

        def body(carry, i):
            tables, slots, exact_ok, bad_val = carry
            k = kind[i]

            def note(ok_flag, candidate, cur_ok, cur_bad):
                # Keep the first violating value for the host-side message.
                first_bad = jnp.where(cur_ok & jnp.logical_not(ok_flag), candidate, cur_bad)
                return cur_ok & ok_flag, first_bad

            def do_affine(tables, slots, exact_ok, bad_val):
                # LTR exact accumulation in int64 (matches shared evaluator;
                # avoids float32 rounding of 2^24+1 without needing x64 floats).
                total = jnp.asarray(bias[i], dtype=jnp.int64)
                exact_ok, bad_val = note(
                    _exact_ok_i64(total), total, exact_ok, bad_val
                )

                def add_term(total, w, x_idx, exact_ok, bad_val):
                    # Unused term slots use x_idx < 0 with w == 0.
                    active = x_idx >= 0
                    xf = read_slot(slots, x_idx)
                    xi, x_ok = _float_is_exact_int(xf)
                    wi = jnp.asarray(w, dtype=jnp.int64)
                    exact_ok, bad_val = note(
                        jnp.where(active, x_ok & _exact_ok_i64(xi), True),
                        xi,
                        exact_ok,
                        bad_val,
                    )
                    prod = wi * xi
                    exact_ok, bad_val = note(
                        jnp.where(active, _exact_ok_i64(prod), True),
                        prod,
                        exact_ok,
                        bad_val,
                    )
                    total2 = total + jnp.where(active, prod, jnp.int64(0))
                    exact_ok, bad_val = note(
                        jnp.where(active, _exact_ok_i64(total2), True),
                        total2,
                        exact_ok,
                        bad_val,
                    )
                    return total2, exact_ok, bad_val

                total, exact_ok, bad_val = add_term(
                    total, w0[i], x0[i], exact_ok, bad_val
                )
                total, exact_ok, bad_val = add_term(
                    total, w1[i], x1[i], exact_ok, bad_val
                )
                slots = slots.at[out_slot[i]].set(jnp.asarray(total, dtype=jnp.float32))
                return tables, slots, exact_ok, bad_val

            def do_reglu(tables, slots, exact_ok, bad_val):
                gf = slots[gate_slot[i]]
                vf = slots[val_slot[i]]
                gi, g_ok = _float_is_exact_int(gf)
                vi, v_ok = _float_is_exact_int(vf)
                exact_ok, bad_val = note(g_ok & _exact_ok_i64(gi), gi, exact_ok, bad_val)
                exact_ok, bad_val = note(v_ok & _exact_ok_i64(vi), vi, exact_ok, bad_val)
                prod = gi * vi
                # Prolog: (G > 0 -> R is G * V ; R = 0)
                use_prod = gi > jnp.int64(0)
                exact_ok, bad_val = note(
                    jnp.where(use_prod, _exact_ok_i64(prod), True),
                    prod,
                    exact_ok,
                    bad_val,
                )
                out_i = jnp.where(use_prod, prod, jnp.int64(0))
                slots = slots.at[out_slot[i]].set(jnp.asarray(out_i, dtype=jnp.float32))
                return tables, slots, exact_ok, bad_val

            def do_boolean(tables, slots, exact_ok, bad_val):
                bit = _eval_bool_bytecode(bool_code[i], bool_consts[i], slots)
                slots = slots.at[out_slot[i]].set(bit)
                return tables, slots, exact_ok, bad_val

            def do_index_read(tables, slots, exact_ok, bad_val):
                tid = table_id[i]
                idx = slots[index_slot[i]]
                row = tables[tid]
                # Mask OOR using per-table length.
                n = lengths_a[tid]
                idx_i = jnp.asarray(idx, dtype=jnp.int32)
                in_bounds = (idx_i >= jnp.int32(0)) & (idx_i < n)
                last = jnp.maximum(n - jnp.int32(1), jnp.int32(0))
                safe_idx = jnp.clip(idx_i, jnp.int32(0), last)
                gathered = row[safe_idx]
                val = jnp.where(in_bounds, gathered, jnp.float32(0.0))
                fail0 = slots[fail_slot]
                slots = slots.at[incomplete_slot].set(
                    jnp.where(
                        jnp.logical_not(in_bounds) & (fail0 != jnp.float32(1.0)),
                        jnp.float32(1.0),
                        slots[incomplete_slot],
                    )
                )
                slots = slots.at[out_slot[i]].set(val)
                return tables, slots, exact_ok, bad_val

            def do_param(tables, slots, exact_ok, bad_val):
                # ``init`` was host-validated at encode/load time.
                slots = slots.at[out_slot[i]].set(bias[i])
                return tables, slots, exact_ok, bad_val

            def do_slot_assign(tables, slots, exact_ok, bad_val):
                tid = table_id[i]
                idx = static_index[i]
                new_val = slots[value_slot[i]]
                row = tables[tid]
                row = row.at[idx].set(new_val)
                tables = tables.at[tid].set(row)
                return tables, slots, exact_ok, bad_val

            tables, slots, exact_ok, bad_val = lax.switch(
                k,
                [
                    do_affine,
                    do_reglu,
                    do_boolean,
                    do_index_read,
                    do_param,
                    do_slot_assign,
                ],
                tables,
                slots,
                exact_ok,
                bad_val,
            )
            return (tables, slots, exact_ok, bad_val), None

        init_ok = jnp.bool_(True)
        init_bad = jnp.int64(0)
        (tables, slots, exact_ok, bad_val), _ = lax.scan(
            body,
            (tables, slots0, init_ok, init_bad),
            jnp.arange(n_ops, dtype=jnp.int32),
        )
        # One host callback per evaluation (not per op) — keeps warm runs fast.
        jax.debug.callback(_raise_exact_violation, exact_ok, bad_val)
        # Unstack tables back to the original per-table lengths.
        out_tables = tuple(tables[i, : lengths[i]] for i in range(n_tables))
        return out_tables, slots

    return apply


def _pack_state(
    state: CircuitState, enc: _EncodedCircuit
) -> Tuple[Tuple[Any, ...], Any]:
    _require_jax()
    tables = tuple(
        jnp.asarray(state.tables[n], dtype=jnp.float32) for n in enc.table_names
    )
    slots = jnp.zeros((len(enc.slot_names),), dtype=jnp.float32)
    for i, name in enumerate(enc.wire_names):
        slots = slots.at[i].set(jnp.asarray(state.wires[name], dtype=jnp.float32))
    for idx, val in enc.lit_values.items():
        slots = slots.at[int(idx)].set(jnp.float32(val))
    return tables, slots


def _unpack_state(
    enc: _EncodedCircuit,
    tables_t: Tuple[Any, ...],
    slots: Any,
    status0: str,
) -> dict:
    tables = {
        name: [float(x) for x in jnp.asarray(tables_t[i]).tolist()]
        for i, name in enumerate(enc.table_names)
    }
    wires = {
        name: float(jnp.asarray(slots[i]).item())
        for i, name in enumerate(enc.wire_names)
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
    state0 = case["state0"]
    for name, values in state0["tables"].items():
        for v in values:
            check_exact_int(v, f"state0_table({name})")
    for name, value in state0["wires"].items():
        check_exact_int(value, f"state0_wire({name})")


@dataclass
class WholeCircuitJit:
    """Compiled whole-circuit evaluator with separate compile timing."""

    enc: _EncodedCircuit
    compiled: Any
    jit_compile_ms: float
    status0: str
    # A private deep copy of the case taken at compile time, after state0 was
    # validated, so later edits to the caller's dict can't change what ``run``
    # evaluates or what ``run_state0`` accepts.
    case: Mapping[str, Any]
    # Compiled state0 schema: table name -> length, and the wire names.
    table_lengths: Dict[str, int] = field(default_factory=dict)
    wire_set: frozenset = field(default_factory=frozenset)

    @property
    def table_names(self) -> List[str]:
        return self.enc.table_names

    @property
    def wire_names(self) -> List[str]:
        return self.enc.wire_names

    def run(self) -> dict:
        """Evaluate the compiled fixture from its validated ``state0`` only."""
        _require_jax()
        from .jax_backend import JaxBackend

        # Always reload the case fixture — no alternate-state override, so the
        # timed path stays tied to host-validated exact-integer state0.
        state = load_circuit_state(self.case, backend=JaxBackend())
        tables_t, slots = _pack_state(state, self.enc)
        out_tables, out_slots = _call_compiled(self.compiled, tables_t, slots)
        return _unpack_state(self.enc, out_tables, out_slots, self.status0)

    def run_state0(self, state0: Mapping[str, Any]) -> dict:
        """Evaluate the compiled circuit from another ``state0``.

        For one circuit (same decls and ops) run on many inputs, such as the
        A7 quantifier trees over every assignment of member values: compile
        once, then call this per input. ``state0`` must have the same table
        names and lengths and the same wire names as the compiled case; its
        values are host-validated as exact integers, as in ``run``.
        """
        _require_jax()
        from .jax_backend import JaxBackend

        tables = state0["tables"]
        same_tables = set(tables) == set(self.table_lengths) and all(
            len(tables[n]) == k for n, k in self.table_lengths.items()
        )
        if not same_tables or frozenset(state0["wires"]) != self.wire_set:
            raise ValueError(
                "run_state0: state0 shape differs from the compiled schema "
                f"({self.case.get('name')})"
            )
        case = dict(self.case)
        case["state0"] = state0
        _validate_state0_exact(case)
        state = load_circuit_state(case, backend=JaxBackend())
        tables_t, slots = _pack_state(state, self.enc)
        out_tables, out_slots = _call_compiled(self.compiled, tables_t, slots)
        return _unpack_state(self.enc, out_tables, out_slots, str(state.status))


def compile_whole_circuit(case: Mapping[str, Any]) -> WholeCircuitJit:
    """Lower+compile one export case; ``jit_compile_ms`` is compile-only."""
    _require_jax()
    from .jax_backend import JaxBackend

    case = copy.deepcopy(dict(case))
    _validate_state0_exact(case)
    backend = JaxBackend()
    state0 = load_circuit_state(case, backend=backend)
    enc = _encode_circuit(case)
    apply = _build_scan_apply(enc, len(enc.table_names), len(enc.slot_names))
    args = _pack_state(state0, enc)

    jitted = jax.jit(apply)
    t0 = time.perf_counter()
    compiled = jitted.lower(*args).compile()
    t1 = time.perf_counter()
    jit_ms = (t1 - t0) * 1000.0

    return WholeCircuitJit(
        enc=enc,
        compiled=compiled,
        jit_compile_ms=jit_ms,
        status0=str(state0.status),
        case=case,
        table_lengths={n: len(v) for n, v in case["state0"]["tables"].items()},
        wire_set=frozenset(case["state0"]["wires"]),
    )


def evaluate_circuit_whole_jit(case: Mapping[str, Any]) -> dict:
    """Compile and run once; returns snapshot."""
    eng = compile_whole_circuit(case)
    from .jax_backend import JaxBackend

    state0 = load_circuit_state(case, backend=JaxBackend())
    tables_t, slots = _pack_state(state0, eng.enc)
    out_tables, out_slots = _call_compiled(eng.compiled, tables_t, slots)
    jax.block_until_ready((out_tables, out_slots))
    return _unpack_state(eng.enc, out_tables, out_slots, eng.status0)


def time_whole_circuit_warm(eng: WholeCircuitJit, *, iters: int = 3) -> float:
    """Mean warm run ms with ``block_until_ready`` (excludes compile)."""
    _require_jax()
    from .jax_backend import JaxBackend

    state0 = load_circuit_state(eng.case, backend=JaxBackend())
    args = _pack_state(state0, eng.enc)
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        out = _call_compiled(eng.compiled, *args)
        jax.block_until_ready(out)
        t1 = time.perf_counter()
        times.append((t1 - t0) * 1000.0)
    return sum(times) / len(times)


def parity_whole_circuit(case: Mapping[str, Any]) -> bool:
    """Full-state parity vs case['expected'] under whole-circuit JIT."""
    snap = evaluate_circuit_whole_jit(case)
    return states_equal(snap, case["expected"])
