# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""The printed PTX of a straight-line row kernel, run on a CPU.

``simulate_row``, ``simulate_rows`` and ``CRows`` run the instruction list that
``emit_row_ptx`` prints. A mistake in the printing itself, such as an output
that is never stored, shows in none of them and was first seen on a card.
``PtxText`` starts from the text instead: every line of it becomes one line of
C, which writes into the caller's buffers as the kernel does.

It is for tests, and no general interpreter. It knows the signature and the
instructions of the row kernels without loops or list outputs, and refuses any
other one, and a register that is read before it is written. It is no CUDA
either: how a driver passes the arguments and translates the text only shows on
a card.
"""

from __future__ import annotations

import ctypes
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, List, Optional, Set

BLOCK = 128         # threads in a block
PIECE = 300         # statements in one C function: compilers take long over a big one
_TYPES = {"f32": "float", "f64": "double", "s64": "int64_t", "b64": "int64_t", "u32": "uint32_t",
          "u64": "uint64_t", "pred": "int"}
_PARAMS = (("u64", "p_in"), ("u64", "p_out"), ("u64", "p_status"), ("u64", "p_viol"), ("u64", "p_bad"),
           ("u64", "p_tables"), ("u32", "p_batch"))
_SPECIAL = {"%tid.x": "r->tid", "%ctaid.x": "r->ctaid", "%ntid.x": f"{BLOCK}u"}
# Every instruction this knows, with its result in C. {0}, {1}, ... are its sources.
_OPS = {"mov.f32": "{0}", "mov.f64": "{0}", "mov.u32": "{0}", "cvta.to.global.u64": "{0}",
        "add.rn.f32": "{0} + {1}", "mul.rn.f32": "{0} * {1}", "add.u64": "{0} + (uint64_t){1}",
        "mul.wide.u32": "(uint64_t)(uint32_t){0} * (uint32_t){1}", "mad.lo.u32": "{0} * {1} + {2}",
        "and.pred": "{0} && {1}", "or.pred": "{0} || {1}", "not.pred": "!{0}",
        "max.s64": "{0} > {1} ? {0} : {1}", "min.s64": "{0} < {1} ? {0} : {1}",
        "shl.b64": "(int64_t)((uint64_t){0} << {1})",       # bits, so a negative number is one too
        "cvt.f64.f32": "{0}", "cvt.rzi.s64.f32": "rzi({0})",
        "selp.f32": "{2} ? {0} : {1}", "selp.u32": "{2} ? {0} : {1}",
        "setp.ne.f32": "{0} < {1} || {0} > {1}", "setp.neu.f32": "!({0} == {1})",    # ne: false for a NaN
        **{f"setp.{name}.{kind}": f"{{0}} {sign} {{1}}" for kind in ("f32", "s64", "u32") for name, sign in
           (("eq", "=="), ("ge", ">="), ("gt", ">"), ("le", "<="), ("lt", "<"))},
        "setp.ne.s64": "{0} != {1}", "setp.ne.u32": "{0} != {1}"}
_STORES = ("st.global.f32", "st.global.u32", "st.global.f64")
_HEAD = """#include <stdint.h>
#include <string.h>
static inline float f_of(uint32_t x) { float y; memcpy(&y, &x, 4); return y; }
static inline double d_of(uint64_t x) { double y; memcpy(&y, &x, 8); return y; }
/* cvt.rzi.s64.f32: truncate, the last integer past either end, and 0 for a NaN. */
static inline int64_t rzi(float x) {
    return x != x ? 0 : x >= 0x1p63f ? INT64_MAX : x < -0x1p63f ? INT64_MIN : (int64_t)x;
}
"""
_LAUNCH = """
void launch(uint64_t p_in, uint64_t p_out, uint64_t p_status, uint64_t p_viol, uint64_t p_bad,
            uint64_t p_tables, uint32_t p_batch) {
    static _Thread_local struct registers r;
    r.p_in = p_in; r.p_out = p_out; r.p_status = p_status; r.p_viol = p_viol; r.p_bad = p_bad;
    r.p_tables = p_tables; r.p_batch = p_batch;
    for (r.ctaid = 0; r.ctaid * %(block)du < p_batch; r.ctaid++)
        for (r.tid = 0; r.tid < %(block)d; r.tid++)
            (void)(%(pieces)s);
}
"""


def _signature(name: str) -> str:
    """How the text starts, as a pattern: what a caller of the kernel relies on."""
    params = r",\s*".join(rf"\.param \.{kind} {p}" for kind, p in _PARAMS)
    return (r"\.version \d+\.\d+\s+\.target sm_\d+\s+\.address_size 64\s+"
            rf"\.visible \.entry {re.escape(name)}\(\s*{params}\s*\)\s*")


def to_c(ptx: str, name: str = "ptx_predicate_rows") -> str:
    """The kernel as C, one statement for each of its lines. The registers are
    a thread's own, in memory, so the statements can be cut into functions."""
    if not re.fullmatch(_signature(name), ptx[:ptx.index("{")]):
        raise ValueError(f"not the signature of a row kernel: {ptx[:ptx.index('{')]}")
    if ptx[ptx.rindex("}") + 1:].strip():
        raise ValueError("text after the kernel")
    lines = [s.strip() for s in re.split(r"[;\n]", ptx[ptx.index("{") + 1:ptx.rindex("}")])]
    lines = [s for s in lines if s]
    if lines[-2:] != ["$DONE:", "ret"]:
        raise ValueError("the kernel doesn't end with its one label")
    out: List[str] = []
    fields = [f"{'uint32_t' if p == 'p_batch' else 'uint64_t'} {p};" for _, p in _PARAMS] + ["uint32_t tid, ctaid;"]
    ranges: Set[str] = set()
    written: Set[str] = set()

    def register(x: str) -> str:
        m = re.fullmatch(r"%([a-z]+)(\d+)", x)
        return f"r->{m[1]}[{m[2]}]" if m and m[1] in ranges else f"r->{x[1:]}"

    def value(x: str) -> str:
        if x in _SPECIAL:
            return _SPECIAL[x]
        if x.startswith("!"):
            return "!" + value(x[1:])
        if x.startswith("%"):
            if x not in written:
                raise ValueError(f"{x} is read before it is written")
            return register(x)
        if re.fullmatch(r"0f[0-9A-Fa-f]{8}", x):
            return f"f_of(0x{x[2:]}u)"
        if re.fullmatch(r"0d[0-9A-Fa-f]{16}", x):
            return f"d_of(0x{x[2:]}ull)"
        if re.fullmatch(r"-?\d+", x):
            return x if len(x) < 10 else f"{x}ll"
        raise ValueError(f"not an operand this knows: {x}")

    def place(x: str, kind: str) -> str:
        m = re.fullmatch(r"\[(%\w+)(?:\+(\d+))?\]", x)
        if m is None:
            raise ValueError(f"not an address this knows: {x}")
        return f"*({_TYPES[kind]} *)({value(m[1])} + {m[2] or 0})"

    for line in lines[:-2]:
        if line.startswith(".reg "):
            _, kind, names = line.split(None, 2)
            for r in names.split(", "):
                m = re.fullmatch(r"%(\w+?)(?:<(\d+)>)?", r)
                fields.append(f"{_TYPES[kind[1:]]} {m[1]}{f'[{m[2]}]' if m[2] else ''};")
                ranges.update([m[1]] if m[2] else [])
            continue
        m = re.fullmatch(r"(?:@(!?%\w+) )?([a-z][\w.]*) (.+)", line)
        if m is None:
            raise ValueError(f"not a line this knows: {line}")
        guard = f"if ({value(m[1])}) " if m[1] else ""
        op, a = m[2], m[3].split(", ")
        kind, sources = op.split(".")[-1], len(set(re.findall(r"\{\d\}", _OPS.get(op, ""))))
        if op == "bra" and a == ["$DONE"]:
            out.append(f"{guard}return 1;")
            continue
        if op in _STORES and len(a) == 2:
            out.append(f"{guard}{place(a[0], kind)} = {value(a[1])};")
            continue
        if op in ("ld.param.u64", "ld.param.u32") and (kind, a[1][1:-1]) in _PARAMS and a[1] == f"[{a[1][1:-1]}]":
            e = f"r->{a[1][1:-1]}"
        elif op == "ld.global.f32" and len(a) == 2:
            e = place(a[1], kind)
        elif op in _OPS and len(a) == 1 + sources:
            if op == "shl.b64" and not (a[2].isdigit() and int(a[2]) < 64):
                raise ValueError(f"a shift by something else than 0 .. 63: {line}")
            e = _OPS[op].format(*map(value, a[1:]))
        else:
            raise ValueError(f"not a line this knows: {line}")
        # A write under a guard is no first write.
        if guard and a[0] not in written:
            raise ValueError(f"{a[0]} is written only under a guard")
        written.add(a[0])
        out.append(f"{guard}{register(a[0])} = {e};")
    pieces = [out[i:i + PIECE] for i in range(0, len(out), PIECE)]
    return "\n".join([
        _HEAD, "struct registers {", *fields, "};",
        *(f"static int piece_{k}(struct registers *restrict r) {{\n" + "\n".join(p) + "\nreturn 0;\n}"
          for k, p in enumerate(pieces)),
        _LAUNCH % {"block": BLOCK, "pieces": " || ".join(f"piece_{k}(&r)" for k in range(len(pieces)))}])


class PtxText:
    """The kernel in ``ptx``. ``launch`` takes what the kernel takes: the
    addresses of its six arrays and the number of rows."""

    def __init__(self, ptx: str, cc: Optional[str] = None, name: str = "ptx_predicate_rows") -> None:
        cc = cc or os.environ.get("CC") or shutil.which("gcc") or shutil.which("clang")
        if cc is None:
            raise RuntimeError("no C compiler (gcc or clang) on PATH")
        source = to_c(ptx, name)
        with tempfile.TemporaryDirectory(prefix="ptx_text_") as folder:
            src, lib = Path(folder) / "text.c", Path(folder) / "text.so"
            src.write_text(source)
            # Not optimized: a long kernel then compiles in seconds, line by line as it stands.
            done = subprocess.run([cc, "-O0", "-ffp-contract=off", "-fno-strict-aliasing", "-w", "-shared", "-fPIC",
                                   str(src), "-o", str(lib)], capture_output=True, text=True)
            if done.returncode != 0:
                raise RuntimeError(f"{cc} failed: {done.stderr[-2000:]}")
            self._launch = ctypes.CDLL(str(lib)).launch
        self._launch.argtypes = [ctypes.c_uint64] * 6 + [ctypes.c_uint32]
        self._launch.restype = None

    def launch(self, x: int, out: int, status: int, viol: int, bad: int, tables: int, batch: int) -> Any:
        self._launch(x, out, status, viol, bad, tables, batch)
