#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""The error of every full-accuracy function over all of its float32 operands.

    python3 benchmarks/wam_circuit_real_ptx/exhaustive.py [fn ...] [--stride 1] [--jobs 4]

The full functions of ``ptx_real.py`` use only operations whose results
IEEE 754 fixes, so a CPU gives the bits that a GPU must give. This prints each
function's instruction list as C, with ``fmaf`` for ``fma.rn.f32``, compiles
it with gcc and runs it on every operand in the function's domain (up to 2^31
of them). The reference is glibc in double precision, rounded to float32.

It reports the largest error in ulps and the operand it was at, checks it
against the limit in ``wam_circuit_real.pl`` and checks that no result is
subnormal. Every 65,537th operand also goes through the NumPy simulator, which
must agree bit for bit. Needs gcc and a CPU with FMA, but no GPU. All nine
functions take a few minutes on 4 cores; ``--stride 257`` takes seconds.
"""

from __future__ import annotations

import argparse
import ctypes
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "unifyweaver" / "targets"))

from wam_circuit_py import ptx_real as P  # noqa: E402

# Limits in ulps (real_fn/4) and the reference as C. The last three follow the
# definitions in wam_circuit_real.pl.
FUNCTIONS = {
    "exp": (4, "exp(x)"), "expm1": (4, "expm1(x)"), "exp2": (4, "exp2(x)"),
    "log": (4, "log(x)"), "log2": (4, "log2(x)"), "log1p": (4, "log1p(x)"),
    "sigmoid": (12, "x >= 0 ? 1 / (1 + exp(-x)) : exp(x) / (1 + exp(x))"),
    "softplus": (16, "fmax(x, 0) + log1p(exp(-fabs(x)))"),
    "logit": (8, "x >= 0.5 ? log1p((2 * x - 1) / (1 - x)) : -log1p((1 - 2 * x) / x)"),
}  # fmt: skip


def domain(fn: str) -> list:
    """Bit ranges [lo, hi) of the finite, normal or zero operands in the domain."""
    inf, tiny, one = 0x7F800000, 0x00800000, 0x3F800000
    top = {f: int(np.float32(v).view(np.uint32)) + 1 for f, v in P.LIMITS.items()}.get(fn, inf)
    if fn in ("log", "log2"):
        return [(tiny, inf)]
    if fn == "logit":
        return [(tiny, one)]
    minus = 0x80000000
    return [(0, 1), (tiny, top), (minus + tiny, minus + (one if fn == "log1p" else inf))]


def c_source(fn: str) -> str:
    """The instruction list as a C function, and the loop around it."""
    body, (arg,), result = P.function_program(fn)

    def val(x):
        return x if isinstance(x, str) else (float(x).hex() + "f" if isinstance(x, float) else f"{x}u")

    two = {"add": "+", "sub": "-", "mul": "*", "div": "/", "iadd": "+", "isub": "-", "iand": "&"}
    rel = {"lt": "<", "le": "<=", "gt": ">", "ge": ">=", "eq": "=="}
    lines = []
    for ins in body:
        op, d, a = ins[0], ins[1], [val(x) for x in ins[2:]]
        if op == "set":
            e = f"{a[1]} {rel[ins[2]]} {a[2]}"
        elif op in two:
            e = f"{a[0]} {two[op]} {a[1]}"
        else:
            e = {
                "add_z": lambda: f"ftz(ftz({a[0]}) + ftz({a[1]}))",
                "fma": lambda: f"fmaf({', '.join(a)})", "sel": lambda: f"{a[2]} ? {a[0]} : {a[1]}",
                "min": lambda: f"fminf({a[0]}, {a[1]})", "max": lambda: f"fmaxf({a[0]}, {a[1]})",
                "neg": lambda: f"-{a[0]}", "abs": lambda: f"fabsf({a[0]})", "mov": lambda: a[0],
                "as_f": lambda: f"as_f({a[0]})", "as_u": lambda: f"as_u({a[0]})",
                "shl23": lambda: f"{a[0]} << 23", "cvt": lambda: f"(float)(int32_t){a[0]}",
            }[op]()  # fmt: skip
        lines.append(f"    {dict(f='float', u='uint32_t', p='int')[d[0]]} {d} = {e};")
    return f"""
#include <math.h>
#include <stdint.h>
#include <string.h>
static float as_f(uint32_t u) {{ float f; memcpy(&f, &u, 4); return f; }}
static uint32_t as_u(float f) {{ uint32_t u; memcpy(&u, &f, 4); return u; }}
static float ftz(float f) {{ return fabsf(f) < 0x1p-126f ? 0.0f : f; }}
static float run({'float ' + arg}) {{
{chr(10).join(lines)}
    return {result};
}}
/* Largest error in ulps of the reference over bits lo, lo + step, ... below hi. */
double worst(uint64_t lo, uint64_t hi, uint64_t step, uint32_t *at, uint64_t *subnormal) {{
    double most = -1;
    for (uint64_t u = lo; u < hi; u += step) {{
        float y = run(as_f((uint32_t)u));
        double x = as_f((uint32_t)u), want = (float)({FUNCTIONS[fn][1]});
        if (fabs(want) < 0x1p-126) want = 0;
        if (y != 0 && fabsf(y) < 0x1p-126f) ++*subnormal;
        double e = fabs((double)y - want);
        if (e == 0 && most >= 0) continue;
        /* One smallest normal number is free: a result may flush or not. */
        e = fmax(e - 0x1p-126, 0);
        double ulp = ldexp(1, (want == 0 ? -126 : ilogb(want)) - 23);
        if (!(e / ulp <= most)) {{ most = isnan(y) ? INFINITY : e / ulp; *at = (uint32_t)u; }}
    }}
    return most;
}}
void many(const float *x, float *y, long n) {{ for (long i = 0; i < n; i++) y[i] = run(x[i]); }}
/* For results y from elsewhere: the largest error in ulps, and the largest share
   of the limit "a + b |x| ulps, or near absolute on [1/2, 2] if near > 0". */
void compare(const float *x, const float *y, long n, double a, double b, double near_1, double *out) {{
    for (long i = 0; i < n; i++) {{
        double x_ = x[i], want;
        {{ double x = x_; want = (float)({FUNCTIONS[fn][1]}); }}
        if (fabs(want) < 0x1p-126) want = 0;
        double ulp = ldexp(1, (want == 0 ? -126 : ilogb(want)) - 23);
        double e = fmax(fabs((double)y[i] - want) - 0x1p-126, 0);
        double lim = near_1 > 0 && x_ >= 0.5 && x_ <= 2 ? near_1 : (a + b * fabs(x_)) * ulp;
        if (isnan(y[i])) e = INFINITY;
        if (e / ulp > out[0]) {{ out[0] = e / ulp; out[1] = x_; }}
        if (e / lim > out[2]) {{ out[2] = e / lim; out[3] = x_; }}
        if (y[i] != 0 && fabsf(y[i]) < 0x1p-126f) out[4]++;
    }}
}}
"""


def compile_c(source: str, folder: Path) -> ctypes.CDLL:
    src, lib = folder / "f.c", folder / "f.so"
    src.write_text(source)
    subprocess.run(["gcc", "-O2", "-mfma", "-ffp-contract=off", "-shared", "-fPIC",
                    str(src), "-o", str(lib), "-lm"], check=True)  # fmt: skip
    c = ctypes.CDLL(str(lib))
    c.worst.restype = ctypes.c_double
    c.worst.argtypes = [ctypes.c_uint64] * 3 + [ctypes.c_void_p] * 2
    c.many.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_long]
    c.many.restype = c.compare.restype = None
    c.compare.argtypes = c.many.argtypes + [ctypes.c_double] * 3 + [ctypes.c_void_p]
    return c


def check(fn: str, stride: int, jobs: int) -> dict:
    with tempfile.TemporaryDirectory() as folder:
        c = compile_c(c_source(fn), Path(folder))
        parts = [(lo + k * stride, min(lo + k * stride + (1 << 24) * stride, hi))
                 for lo, hi in domain(fn)
                 for k in range(0, (hi - lo + stride - 1) // stride, 1 << 24)]  # fmt: skip

        def part(span):
            at, sub = np.zeros(1, np.uint32), np.zeros(1, np.uint64)
            e = c.worst(*span, stride, at.ctypes.data, sub.ctypes.data)
            return e, float(at.view(np.float32)[0]), int(sub[0])

        with ThreadPoolExecutor(jobs) as pool:
            found = list(pool.map(part, parts))
        bits = np.concatenate([np.arange(lo, hi, 65537, dtype=np.uint64) for lo, hi in domain(fn)])
        x = bits.astype(np.uint32).view(np.float32)
        y = np.zeros_like(x)
        c.many(x.ctypes.data, y.ctypes.data, len(x))
        body, (arg,), result = P.function_program(fn)
        regs = {arg: x}
        with np.errstate(all="ignore"):
            P.run_body(body, regs)
    ulp, at, _ = max(found)
    return {
        "fn": fn, "operands": sum((hi - lo + stride - 1) // stride for lo, hi in domain(fn)),
        "ulp": ulp, "at": at, "limit": FUNCTIONS[fn][0], "subnormal": sum(f[2] for f in found),
        "simulator differs": int(np.sum(regs[result] != y)),
    }  # fmt: skip


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("fns", nargs="*", default=list(FUNCTIONS))
    ap.add_argument("--stride", type=int, default=1, help="take every n-th operand")
    ap.add_argument("--jobs", type=int, default=4)
    args = ap.parse_args()
    ok = True
    print("| function | operands | largest error (ulp) | at | limit |\n|---|---:|---:|---:|---:|")
    for fn in args.fns or list(FUNCTIONS):
        r = check(fn, args.stride, args.jobs)
        fine = r["ulp"] <= r["limit"] and not r["subnormal"] and not r["simulator differs"]
        ok &= fine
        note = "" if fine else f"  FAIL {r}"
        print(f"| `{fn}` | {r['operands']:,} | {r['ulp']:.0f} | {r['at']:.9g} | {r['limit']} |{note}",
              flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
