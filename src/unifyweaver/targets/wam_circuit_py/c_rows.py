# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""A straight-line row kernel as C, for a CPU with SIMD.

``emit_c`` prints the instruction list that ``emit_row_ptx`` prints as PTX and
``ptx_batch_sim.simulate_rows`` interprets. Every register holds several rows
at once (GCC and Clang vector types), so one pass through the code does that
many rows. ``CRows`` compiles it with the machine's C compiler and calls it,
on one thread or several.

It exists for a like-for-like comparison: the same instructions on the same
rows, on a CPU. It is not a runtime for any circuit. It knows only the
instructions of the grammar's kernels, and refuses a program with another one.
Integers have 32 bits here and 64 in PTX. That can't show, because an integer
may only be a truncated float that is compared with a constant or held between
two of them, and a table is read only at a number held inside it. ``emit_c``
refuses anything else.
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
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

/* Truncate. Past 32 bits: the last integer on that side. A NaN: 0. */
static inline I trunc_i(F x) {
    I low = x <= -2147483648.0f, high = x >= 2147483648.0f, in = (x == x) & ~low & ~high;
    I y = __builtin_convertvector(SELF(in, x, FF(0.0f)), I);
    return SELI(low, II(INT32_MIN), SELI(high, II(INT32_MAX), y));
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
    if isinstance(x, str) or abs(int(x)) >= 2 ** 31 - 1:
        raise ValueError(f"not a constant that fits in 32 bits: {x}")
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
    low, held = set(), {}       # registers known to be >= 0, and in 0 .. a number

    def name(r: str) -> str:
        return r.replace("%", "r_")

    def put(r: str, kind: str, value: str) -> None:
        reg[r] = kind
        body.append(f"const {kind} {name(r)} = {value};")

    def val(x: Any) -> str:
        return name(x) if isinstance(x, str) else f"FF({_f(x)})"

    for ins in prog.ir:
        op, a = ins[0], ins[1:]
        if op == "ld_wire":
            put(a[0], "F", slot[a[1]])
        elif op == "st_wire":
            slot[a[0]] = name(a[1])
        elif op == "ld_tab":
            if a[1] < 0 or a[1] + held.get(a[2], len(tables)) >= len(tables):
                raise ValueError("a table read that is not held inside the tables")
            put(a[0], "F", f"look({a[1]}, {name(a[2])})")
        elif op == "mov_f":
            put(a[0], "F", val(a[1]))
        elif op == "cvt_l_f":
            put(a[0], "I", f"trunc_i({name(a[1])})")
        elif op == "setp" and a[1] == "f32":
            cmp, _, dst, x, y = a
            x, y = val(x), val(y)
            # setp.ne is ordered: false for a NaN.
            put(dst, "I", f"(I)({x} {_CMP[cmp]} {y})" if cmp != "ne" else f"(I)({x} < {y}) | (I)({x} > {y})")
        elif op == "setp" and a[1] == "s64":
            put(a[2], "I", f"(I)({name(a[3])} {_CMP[a[0]]} II({_i(a[4])}))")
        elif op in ("and_p", "or_p"):
            put(a[0], "I", f"{name(a[1])} {'&' if op == 'and_p' else '|'} {name(a[2])}")
        elif op == "not_p":
            put(a[0], "I", f"~{name(a[1])}")
        elif op == "selp" and a[0] == "f32":
            put(a[1], "F", f"SELF({name(a[4])}, {val(a[2])}, {val(a[3])})")
        elif op in ("add_f", "mul_f"):
            put(a[0], "F", f"{name(a[1])} {'+' if op == 'add_f' else '*'} {val(a[2])}")
        elif op in ("max_l", "min_l"):
            x, y = name(a[1]), f"II({_i(a[2])})"
            put(a[0], "I", f"SELI((I)({x} {'>' if op == 'max_l' else '<'} {y}), {x}, {y})")
            if op == "max_l" and a[2] >= 0:
                low.add(a[0])
            elif op == "min_l" and a[1] in low and a[2] >= 0:
                held[a[0]] = int(a[2])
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
            self.compiler = [cc, *flags]
            began = time.perf_counter()
            done = subprocess.run([cc, *flags, "-shared", "-fPIC", "-w", str(src), "-o", str(lib)],
                                  capture_output=True, text=True)
            if done.returncode != 0:
                raise RuntimeError(f"{cc} failed: {done.stderr[-2000:]}")
            self._rows = ctypes.CDLL(str(lib)).rows
            self.compile_s = time.perf_counter() - began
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
               pool: Optional[ThreadPoolExecutor] = None, parts: int = 1) -> int:
        """The compiled function alone, on packed buffers. The call lets go of
        Python's lock, so the parts run at the same time. Returns how many
        threads ran a part of the rows."""
        cuts = [len(x) * p // parts for p in range(parts + 1)]
        spans = [(a, b) for a, b in zip(cuts, cuts[1:]) if b > a]

        def one(span: Tuple[int, int]) -> int:
            a, b = span
            self._rows(x[a:].ctypes.data, out[a:].ctypes.data, status[a:].ctypes.data, b - a)
            return threading.get_ident()

        return len(set(map(one, spans) if pool is None else pool.map(one, spans)))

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
