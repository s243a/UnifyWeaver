# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""A straight-line row kernel as C, for a CPU with SIMD.

``emit_c`` prints the instruction list that ``emit_row_ptx`` prints as PTX and
``ptx_batch_sim.simulate_rows`` interprets. Every register holds several rows
at once (GCC and Clang vector types), so one pass through the code does that
many rows. ``CRows`` compiles it with the machine's C compiler and calls it,
on one thread or several.

It exists for a like-for-like comparison: the same instructions on the same
rows, on a CPU. Conversions to integers use 32 bits, where PTX uses 64, so a
program with an integer constant past 32 bits is refused. A number past 32
bits, or a NaN, that reaches a table index still fails the row's index check.
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import re
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .ptx_codegen import (
    NO_VIOLATION,
    ROW_CHECK_FAILED,
    ROW_FAIL,
    ROW_INCOMPLETE,
    ROW_OK,
    CircuitProgram,
)

PIECE = 400     # statements in one C function
FLAGS = ("-O2", "-fno-math-errno", "-ffp-contract=off")
# Lanes, as wide as the machine's registers. Wider ones compile very slowly.
MACHINES = {16: "-mavx512f", 8: "-mavx2", 4: ""}


def own_lanes() -> int:
    try:
        flags = Path("/proc/cpuinfo").read_text().split()
    except OSError:
        return 4
    return 16 if "avx512f" in flags else 8 if "avx2" in flags else 4

# A mask is an int vector of 0 and -1, as a vector comparison gives it.
_PRELUDE = """#include <stdint.h>
#include <string.h>
#if defined(__AVX2__)
#include <immintrin.h>
#endif
#define L %(lanes)d
typedef float F __attribute__((vector_size(4 * L)));
typedef int32_t I __attribute__((vector_size(4 * L)));
#define FF(x) ((F){0} + (x))
#define II(x) ((I){0} + (x))
#define SELF(m, a, b) ((F)(((m) & (I)(a)) | (~(m) & (I)(b))))
#define SELI(m, a, b) (((m) & (a)) | (~(m) & (b)))
static const float T[] = {%(table)s};

/* Truncate. Outside 32 bits and for a NaN: the least integer, on every CPU. */
static inline I trunc_i(F x) {
    I in = (x > -2147483648.0f) & (x < 2147483648.0f);
    I y = __builtin_convertvector(SELF(in, x, FF(0.0f)), I);
    return SELI(in, y, II(INT32_MIN));
}
static inline F look(int base, I at) {
#if defined(__AVX512F__) && L == 16
    return (F)_mm512_i32gather_ps((__m512i)at, T + base, 4);
#elif defined(__AVX2__) && L == 8
    return (F)_mm256_i32gather_ps(T + base, (__m256i)at, 4);
#else
    F y;
    for (int k = 0; k < L; k++) y[k] = T[base + at[k]];
    return y;
#endif
}
"""

_CMP = {"eq": "==", "ne": "!=", "ge": ">=", "gt": ">", "le": "<=", "lt": "<"}


def _f(x: Any) -> str:
    return f"{float(np.float32(x)).hex()}f"


def _i(x: Any) -> str:
    if not -(2 ** 31) < int(x) < 2 ** 31:
        raise ValueError(f"an integer constant past 32 bits: {x}")
    return str(int(x))


def emit_c(prog: CircuitProgram, *, inputs: Sequence[str], outputs: Sequence[str],
           init: Mapping[str, float], tables: Sequence[float], lanes: int) -> str:
    """C with one function, ``rows(x, out, status, blocks)``: ``x`` and ``out`` are
    ``[blocks, inputs or outputs, lanes]`` floats."""
    if prog.lists:
        raise ValueError("list outputs are not supported here")
    column = {name: j for j, name in enumerate(inputs)}
    slot: List[str] = []
    for name in prog.wire_names:
        slot.append(f"in[{column[name]}]" if name in column else f"FF({_f(init.get(name, 0.0))})")
    body: List[str] = []
    reg = {}

    def name(r: str) -> str:
        return r.replace("%", "r_")

    def put(r: str, kind: str, value: str) -> None:
        reg[r] = kind
        body.append(f"const {kind} {name(r)} = {value};")

    def val(x: Any, ty: str) -> str:
        if isinstance(x, str):
            return name(x)
        return f"FF({_f(x)})" if ty == "f32" else f"II({_i(x)})"

    for ins in prog.ir:
        op, a = ins[0], ins[1:]
        if op == "ld_wire":
            put(a[0], "F", slot[a[1]])
        elif op == "st_wire":
            slot[a[0]] = name(a[1])
        elif op == "ld_tab":
            put(a[0], "F", f"look({a[1]}, {name(a[2])})")
        elif op == "ld_tab_if":
            put(a[0], "F", f"SELF({name(a[3])}, look({a[1]}, SELI({name(a[3])}, {name(a[2])}, "
                           "II(0))), FF(0.0f))")
        elif op == "mov_f":
            put(a[0], "F", val(a[1], "f32"))
        elif op == "mov_l":
            put(a[0], "I", val(a[1], "s64"))
        elif op == "mov_p":
            put(a[0], "I", f"II({-1 if a[1] else 0})")
        elif op == "cvt_l_f":
            put(a[0], "I", f"trunc_i({name(a[1])})")
        elif op == "cvt_f_l":
            put(a[0], "F", f"__builtin_convertvector({name(a[1])}, F)")
        elif op == "setp":
            cmp, ty, dst, x, y = a
            put(dst, "I", f"(I)({val(x, ty)} {_CMP[cmp]} {val(y, ty)})")
            if ty == "f32" and cmp == "ne":     # setp.ne is ordered: false for a NaN
                body[-1] = (f"const I {name(dst)} = (I)({val(x, ty)} < {val(y, ty)}) | "
                            f"(I)({val(x, ty)} > {val(y, ty)});")
        elif op in ("and_p", "or_p"):
            put(a[0], "I", f"{name(a[1])} {'&' if op == 'and_p' else '|'} {name(a[2])}")
        elif op == "not_p":
            put(a[0], "I", f"~{name(a[1])}")
        elif op == "selp":
            ty, dst, x, y, p = a
            kind = "F" if ty == "f32" else "I"
            put(dst, kind, f"SEL{kind}({name(p)}, {val(x, ty)}, {val(y, ty)})")
        elif op in ("add_f", "mul_f", "add_l", "mul_l"):
            kind, ty = ("F", "f32") if op.endswith("f") else ("I", "s64")
            put(a[0], kind, f"{name(a[1])} {'+' if op.startswith('add') else '*'} {val(a[2], ty)}")
        elif op in ("max_l", "min_l"):
            x, y = name(a[1]), val(a[2], "s64")
            put(a[0], "I", f"SELI((I)({x} {'>' if op == 'max_l' else '<'} {y}), {x}, {y})")
        elif op == "check":
            body.append(f"held &= {name(a[1])};")
        elif op == "latch":
            body.append(f"latch |= {name(a[0])};")
        else:
            raise ValueError(f"not an instruction this knows: {op!r}")
    index = {w: k for k, w in enumerate(prog.wire_names)}
    body += [f"out[{j}] = {slot[index[o]]};" for j, o in enumerate(outputs)]
    fail, incomplete = slot[prog.fail_index], slot[prog.incomplete_index]
    body += [f"I s = SELI((I)({incomplete} == FF(1.0f)) | latch, II({ROW_INCOMPLETE}), II({ROW_OK}));"
             f" s = SELI((I)({fail} == FF(1.0f)), II({ROW_FAIL}), s);"
             f" *status = SELI(held, s, II({ROW_CHECK_FAILED}));"]
    pieces, frame = _pieces(body, {name(r): kind for r, kind in reg.items()})
    calls = "\n".join(f"piece_{k}(in, out, status, f);" for k in range(len(pieces)))
    return (_PRELUDE % {"lanes": lanes, "table": ", ".join(_f(t) for t in (list(tables) or [0.0]))}
            + "\n".join(pieces) + f"""
static void block(const F *restrict in, F *restrict out, I *restrict status) {{
F f[{frame + 2}];
f[0] = (F)II(-1); f[1] = (F)II(0);
{calls}
}}
void rows(const float *x, float *out, int32_t *status, int64_t blocks) {{
    for (int64_t b = 0; b < blocks; b++)
        block((const F *)x + b * {len(inputs)}, (F *)out + b * {len(outputs)}, (I *)status + b);
}}
""")


def _pieces(body: Sequence[str], kinds: Mapping[str, str]) -> Tuple[List[str], int]:
    """The statements as functions of ``PIECE`` each, since compilers take very
    long over one with tens of thousands. A value that a later function needs
    goes through ``f``, whose places are used again once a value is done with."""
    word = re.compile(r"r_\w+")
    last = {}
    for at, line in enumerate(body):
        for r in word.findall(line):
            last[r] = at // PIECE
    place, free, top = {}, [], 2
    pieces: List[str] = []
    for k in range(0, len(body), PIECE):
        lines, here = body[k:k + PIECE], set()
        text = []
        for line in lines:
            new = re.match(r"const [FI] (r_\w+) =", line)
            for r in word.findall(line):
                if r not in here and not (new and r == new[1]):
                    text.append(f"const {kinds[r]} {r} = ({kinds[r]})f[{place[r]}];")
                    here.add(r)
            text.append(line)
            if new:
                here.add(new[1])
        # Places freed here are free from the next function on.
        done = [r for r in place if last[r] == k // PIECE]
        for r in sorted(here):
            if r not in place and last[r] > k // PIECE:
                if not free:
                    free.append(top)
                    top += 1
                place[r] = free.pop()
                text.append(f"f[{place[r]}] = (F){r};")
        for r in done:
            free.append(place.pop(r))
        pieces.append(f"static __attribute__((noinline)) void piece_{k // PIECE}(const F *restrict in, "
                      "F *restrict out, I *restrict status, F *restrict f) {\n"
                      "I held = (I)f[0], latch = (I)f[1];\n" + "\n".join(text)
                      + "\nf[0] = (F)held; f[1] = (F)latch;\n}")
    return pieces, top


def _aligned(shape: Sequence[int], dtype: Any) -> np.ndarray:
    size = int(np.prod(shape)) * 4
    raw = np.empty(size + 64, np.uint8)
    start = -raw.ctypes.data % 64
    return raw[start:start + size].view(dtype).reshape(shape)


class CRows:
    """``run(rows)`` gives ``(outputs, status)`` like ``simulate_rows``."""

    def __init__(self, prog: CircuitProgram, *, inputs: Sequence[str], outputs: Sequence[str],
                 init: Mapping[str, float], tables: Sequence[float], cc: Optional[str] = None,
                 lanes: Optional[int] = None):
        self.lanes = lanes = lanes or own_lanes()
        cc = cc or os.environ.get("CC") or shutil.which("gcc") or shutil.which("clang")
        if cc is None:
            raise RuntimeError("no C compiler (gcc or clang) on PATH")
        self.source = emit_c(prog, inputs=inputs, outputs=outputs, init=init, tables=tables,
                             lanes=lanes)
        self.sha256 = hashlib.sha256(self.source.encode()).hexdigest()
        with tempfile.TemporaryDirectory(prefix="c_rows_") as folder:
            src, lib = Path(folder) / "rows.c", Path(folder) / "rows.so"
            src.write_text(self.source)
            flags = [*FLAGS, *MACHINES[lanes].split()]
            done = subprocess.run([cc, *flags, "-shared", "-fPIC", "-w", str(src), "-o", str(lib)],
                                  capture_output=True, text=True)
            if done.returncode != 0:
                raise RuntimeError(f"{cc} failed: {done.stderr[-2000:]}")
            self._rows = ctypes.CDLL(str(lib)).rows
        self._rows.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]
        self._rows.restype = None
        self.n_in, self.n_out = len(inputs), len(outputs)

    def pack(self, rows: np.ndarray) -> np.ndarray:
        """Rows as ``[blocks, inputs, lanes]``. The last block is filled up with
        copies of the last row."""
        rows = np.asarray(rows)
        blocks = -(-len(rows) // self.lanes)
        x = _aligned((blocks, self.n_in, self.lanes), np.float32)
        full = len(rows) // self.lanes
        x[:full] = rows[:full * self.lanes].reshape(full, self.lanes, self.n_in).transpose(0, 2, 1)
        if blocks > full:
            rest = rows[np.minimum(np.arange(full * self.lanes, blocks * self.lanes), len(rows) - 1)]
            x[full] = rest.T
        return x

    def launch(self, x: np.ndarray, out: np.ndarray, status: np.ndarray,
               pool: Optional[ThreadPoolExecutor] = None, parts: int = 1) -> None:
        """The compiled function alone, on packed buffers. The call lets go of
        Python's lock, so the parts run at the same time."""
        cuts = [len(x) * p // parts for p in range(parts + 1)]

        def one(p: int) -> None:
            a, b = cuts[p], cuts[p + 1]
            if b > a:
                self._rows(x[a:].ctypes.data, out[a:].ctypes.data, status[a:].ctypes.data, b - a)

        if pool is None:
            for p in range(parts):
                one(p)
        else:
            list(pool.map(one, range(parts)))

    def buffers(self, blocks: int) -> Tuple[np.ndarray, np.ndarray]:
        return (_aligned((blocks, self.n_out, self.lanes), np.float32),
                _aligned((blocks, self.lanes), np.int32))

    def run(self, rows: np.ndarray, pool: Optional[ThreadPoolExecutor] = None,
            parts: int = 1) -> Tuple[np.ndarray, np.ndarray]:
        x = self.pack(rows)
        out, status = self.buffers(len(x))
        self.launch(x, out, status, pool, parts)
        n = len(rows)
        return (out.transpose(0, 2, 1).reshape(-1, self.n_out)[:n],
                status.reshape(-1)[:n].copy())
