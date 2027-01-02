# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""``ptx_codegen.simulate_row`` for many rows at once, on NumPy arrays.

It runs the same instruction list that ``emit_row_ptx`` prints, one
instruction at a time over a whole batch, with PTX's conversion and
comparison rules. A kernel of 40,000 instructions takes seconds for tens of
thousands of rows, where the row-at-a-time simulator takes minutes. Only
straight-line row kernels without list outputs are taken. The tests hold it
against ``simulate_row``.
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np

from .ptx_codegen import (
    NO_VIOLATION,
    ROW_CHECK_FAILED,
    ROW_FAIL,
    ROW_INCOMPLETE,
    ROW_OK,
    CircuitProgram,
)

_I64_MIN, _I64_MAX = -(2 ** 63), 2 ** 63 - 1
_CMP = {"eq": np.equal, "ne": np.not_equal, "ge": np.greater_equal,
        "gt": np.greater, "le": np.less_equal, "lt": np.less}


def _rzi_s64(x: np.ndarray) -> np.ndarray:
    """``cvt.rzi.s64.f32``: truncate, saturate, NaN to 0."""
    t = np.trunc(np.nan_to_num(x.astype(np.float64), nan=0.0, posinf=2.0 ** 70, neginf=-(2.0 ** 70)))
    out = np.where(np.abs(t) < 2.0 ** 63, t, 0.0).astype(np.int64)
    out = np.where(t >= 2.0 ** 63, _I64_MAX, out)
    return np.where(t <= -(2.0 ** 63), _I64_MIN, out)


def _compare(cmp: str, ty: str, a: Any, b: Any) -> np.ndarray:
    r = _CMP[cmp](a, b)
    if ty == "f32" and cmp == "ne":             # setp.ne is ordered: false for a NaN
        r = r & ~(np.isnan(a) | np.isnan(b))
    return r


def simulate_rows(prog: CircuitProgram, *, inputs: Sequence[str], rows: np.ndarray,
                  outputs: Sequence[str], init: Mapping[str, float],
                  tables: Sequence[float]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``rows`` is ``[batch, len(inputs)]``. Returns ``(outputs, status, viol)``."""
    if prog.lists:
        raise ValueError("list outputs are not supported here")
    rows = np.asarray(rows, dtype=np.float32)
    n = rows.shape[0]
    tab = np.asarray(list(tables) or [0.0], dtype=np.float32)
    column = {name: rows[:, j] for j, name in enumerate(inputs)}
    slots: Dict[int, np.ndarray] = {}
    for k, name in enumerate(prog.wire_names):
        slots[k] = column[name] if name in column else np.full(n, init.get(name, 0.0), np.float32)
    viol = np.full(n, NO_VIOLATION, dtype=np.uint32)
    latch = np.zeros(n, dtype=bool)
    last: Dict[str, int] = {}
    for at, ins in enumerate(prog.ir):
        for x in ins[1:]:
            if isinstance(x, str) and x.startswith("%"):
                last[x] = at
    ends: Dict[int, List[str]] = {}
    for r, at in last.items():
        ends.setdefault(at, []).append(r)
    reg: Dict[str, Any] = {}

    def val(x: Any, ty: str) -> Any:
        if isinstance(x, str):
            return reg[x]
        return np.float32(x) if ty == "f32" else np.int64(x)

    with np.errstate(all="ignore"):
        for at, ins in enumerate(prog.ir):
            op, a = ins[0], ins[1:]
            if op == "ld_wire":
                reg[a[0]] = slots[a[1]]
            elif op == "st_wire":
                slots[a[0]] = np.broadcast_to(reg[a[1]], (n,))
            elif op == "ld_tab":
                reg[a[0]] = tab[a[1] + reg[a[2]]]
            elif op == "ld_tab_if":
                reg[a[0]] = np.where(reg[a[3]], tab[a[1] + reg[a[2]]], np.float32(0))
            elif op == "mov_f":
                reg[a[0]] = np.full(n, a[1], np.float32)
            elif op == "mov_l":
                reg[a[0]] = np.full(n, a[1], np.int64)
            elif op == "mov_p":
                reg[a[0]] = np.full(n, bool(a[1]))
            elif op == "cvt_l_f":
                reg[a[0]] = _rzi_s64(reg[a[1]])
            elif op == "cvt_f_l":
                reg[a[0]] = reg[a[1]].astype(np.float32)
            elif op == "setp":
                cmp, ty, dst, x, y = a
                reg[dst] = _compare(cmp, ty, val(x, ty), val(y, ty))
            elif op == "and_p":
                reg[a[0]] = reg[a[1]] & reg[a[2]]
            elif op == "or_p":
                reg[a[0]] = reg[a[1]] | reg[a[2]]
            elif op == "not_p":
                reg[a[0]] = ~reg[a[1]]
            elif op == "selp":
                ty, dst, x, y, p = a
                reg[dst] = np.where(reg[p], val(x, ty), val(y, ty))
            elif op in ("add_f", "add_l"):
                reg[a[0]] = reg[a[1]] + val(a[2], "f32" if op == "add_f" else "s64")
            elif op in ("mul_f", "mul_l"):
                reg[a[0]] = reg[a[1]] * val(a[2], "f32" if op == "mul_f" else "s64")
            elif op == "abs_l":
                reg[a[0]] = np.abs(reg[a[1]])
            elif op == "max_l":
                reg[a[0]] = np.maximum(reg[a[1]], val(a[2], "s64"))
            elif op == "min_l":
                reg[a[0]] = np.minimum(reg[a[1]], val(a[2], "s64"))
            elif op == "check":
                failed = (viol == NO_VIOLATION) & ~reg[a[1]]
                viol = np.where(failed, np.uint32(a[0]), viol)
            elif op == "latch":
                latch = latch | reg[a[0]]
            else:
                raise ValueError(f"not a straight-line row instruction: {op!r}")
            for r in ends.get(at, ()):
                reg.pop(r, None)
    status = np.full(n, ROW_OK, np.int32)
    status[(slots[prog.incomplete_index] == 1.0) | latch] = ROW_INCOMPLETE
    status[slots[prog.fail_index] == 1.0] = ROW_FAIL
    status[viol != NO_VIOLATION] = ROW_CHECK_FAILED
    index = {name: k for k, name in enumerate(prog.wire_names)}
    return np.stack([slots[index[o]] for o in outputs], axis=1), status, viol
