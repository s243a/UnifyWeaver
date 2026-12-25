#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Real circuits (exp, log and friends) as PTX kernels, against the reference.

Without a GPU the kernel's instruction list runs in ``ptx_real.py``'s CPU
simulator. With ``WAM_CIRCUIT_PTX_ENGINE=cuda`` and a CUDA device the same
tests run on the GPU, and every kernel without a hardware approximation must
also give the simulator's bits. Checks:

1. the simulator's ``fma`` rounds once, the flush of a product and a quotient
   is the one of ``real_circuit.py``, and each function keeps the limit of
   ``wam_circuit_real.pl`` over its domain, with no subnormal result
   (``benchmarks/wam_circuit_real_ptx/exhaustive.py`` takes every operand);
2. on every circuit of the two dumps, in both layouts, status, op and cause
   are the Prolog reference's, and values are within the declared limits;
3. random circuits have the status and the validity bits of the NumPy
   evaluator;
4. the elements of a batch don't touch each other, whatever fails;
5. every kernel assembles with ``ptxas``, if there is one.

Usage (from repo root):
  python3 -m unittest tests.test_wam_circuit_real_ptx -v
"""

from __future__ import annotations

import functools
import hashlib
import json
import os
import sys
import unittest
from fractions import Fraction
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
TARGETS = REPO_ROOT / "src" / "unifyweaver" / "targets"
TESTS = REPO_ROOT / "tests"
sys.path.insert(0, str(TARGETS))
sys.path.insert(0, str(TESTS))

import test_wam_circuit_real_parity as base  # noqa: E402
from wam_circuit_fixture_cache import cache_path, load_fixtures  # noqa: E402

try:
    import numpy as np

    from wam_circuit_py import ptx_real as P
    from wam_circuit_py import real_circuit as rc
    from wam_circuit_py.ptx_backend import assemble_ptx, cuda_available, find_ptxas

    HAVE_NUMPY = True
    HAVE_PTXAS = find_ptxas() is not None
except ImportError:
    HAVE_NUMPY = HAVE_PTXAS = False

ENGINE = os.environ.get("WAM_CIRCUIT_PTX_ENGINE", "sim")
if ENGINE == "cuda" and not (HAVE_NUMPY and cuda_available()):
    raise SystemExit("WAM_CIRCUIT_PTX_ENGINE=cuda, but no CUDA device is visible")
TINY = 2.0**-126


def _relaxed() -> list:
    cached = cache_path("relaxed")
    if not base.shutil.which("swipl") and not (cached and cached.is_file()):
        return []
    return load_fixtures("relaxed", label="relaxed rules")


@functools.lru_cache(maxsize=None)
def _circuits() -> list:
    """(label, circuit, cases, fn or None) of both dumps."""
    out = []
    for kind in ("sweep", "status", "composed"):
        for d in base._lines(kind):
            out.append((f"{kind} {d['name']}", d["circuit"], d["cases"], kind))
    rules = json.loads((TARGETS / "wam_circuit_py" / "relaxed_rules.json").read_text(encoding="utf-8"))
    for d in _relaxed():
        if d["kind"] == "rule":
            out.append((d["name"], rules[d["name"]], d["cases"], "rule"))
        else:
            out.append((f"{d['encoding']} {d['quant']} {d['body']}", d["circuit"], d["cases"], "rule"))
    return out


def _layouts(circuit: dict) -> list:
    return ["row"] + (["lane"] if P.default_layout(circuit) == "lane" else [])


class _Both:
    """The engine under test; on a GPU the simulator runs beside it."""

    def __init__(self, circuit: dict, layout: str) -> None:
        self.main = P.RealPtx(circuit, layout=layout, engine=ENGINE)
        self.sim = None
        if ENGINE == "cuda" and not self.main.prog.approx:
            self.sim = P.RealPtx(circuit, layout=layout)

    def run_batch(self, inputs: dict) -> "P.RealBatch":
        got = self.main.run_batch(inputs)
        if self.sim is not None:
            want = self.sim.run_batch(inputs)
            same = np.array_equal(got.op, want.op) and np.array_equal(got.cause, want.cause)
            for name, (v, ok) in want.outputs.items():
                g, g_ok = got.outputs[name]
                if v.dtype == np.float32:  # the bits, a zero's sign included
                    g, v = g.view(np.uint32), v.view(np.uint32)
                same &= np.array_equal(g, v) and np.array_equal(g_ok, ok)
            if not same:
                raise AssertionError("the GPU and the simulator differ")
        return got

    def evaluate(self, inputs: dict):
        got = self.main.evaluate(inputs)
        # repr, because -0.0 == 0.0.
        if self.sim is not None and repr(got) != repr(self.sim.evaluate(inputs)):
            raise AssertionError(f"the GPU and the simulator differ: {inputs}")
        return got

    def __enter__(self) -> "_Both":
        return self

    def __exit__(self, *_exc) -> None:
        self.main.close()


def _unary(fn: str, fast: bool = False, arity: int = 1) -> dict:
    op = {"op": "real", "out": "y", "fn": fn, "args": ["a", "b"][:arity], "active": 1}
    if fast:
        op["accuracy"] = "fast"
    return {
        "mode": "real", "arithmetic": "float32_ftz",
        "inputs": [{"name": n, "kind": "real", "size": None} for n in op["args"]],
        "ops": [op], "outputs": [{"name": "y", "abs": 0, "rel": 0}],
    }  # fmt: skip


def _fast_limit(spec: dict, x, want, operands):
    """The limit of real_fast/2, absolute, for each operand x."""
    size = np.abs(want)
    if spec["scale"] == "operands":
        size = np.maximum(size, 1.0)
        for a in operands:
            size = np.maximum(size, np.abs(a))
    lim = (spec["ulp"] + spec["per_x"] * np.abs(x)) * base._ulp(size)
    if spec["near_1"] is not None:
        lim = np.where((x >= 0.5) & (x <= 2), spec["near_1"], lim)
    return lim + TINY


def _operands(rng, fn: str, n: int):
    """float32 operands over a function's whole domain."""
    bits = rng.integers(0, 2**32, n, dtype=np.uint32).view(np.float32)
    lo, hi = {"exp": (-90, 88.7), "expm1": (-90, 88.7), "exp2": (-127, 127.9), "log": (0.4, 2.1),
              "log2": (0.4, 2.1), "log1p": (-1, 1), "sigmoid": (-90, 90), "softplus": (-90, 90),
              "logit": (0, 1)}[fn]  # fmt: skip
    x = np.concatenate([bits, rng.uniform(lo, hi, n).astype(np.float32)])
    x = x[np.isfinite(x)]
    x = np.where(np.abs(x) < rc.TINY, np.float32(0), x)
    ok = np.broadcast_to(rc._domain_ok(np, fn, [x]), x.shape)
    return x[ok & (x <= rc.LIMITS.get(fn, np.float32(np.inf)))]


def _float64(fn: str, x):
    x = x.astype(np.float64)
    if fn == "sigmoid":
        t = np.exp(-np.abs(x))
        return np.where(x >= 0, 1 / (1 + t), t / (1 + t))
    if fn == "softplus":
        return np.maximum(x, 0) + np.log1p(np.exp(-np.abs(x)))
    if fn == "logit":
        up = x >= 0.5
        z = np.log1p(np.where(up, 2 * x - 1, 1 - 2 * x) / np.where(up, 1 - x, x))
        return np.where(up, z, -z)
    return getattr(np, fn)(x)


@unittest.skipUnless(HAVE_NUMPY, "numpy required")
class TestArithmetic(unittest.TestCase):
    def test_fma_rounds_once(self):
        rng = np.random.default_rng(1)
        n = 4000
        a, b = (rng.integers(0x3F000000, 0x40800000, n, dtype=np.uint32).view(np.float32) for _ in "ab")
        # Cancelling sums, far smaller addends (double rounding), subnormals.
        c = np.concatenate([
            -np.float32(a[:1000] * b[:1000]), np.ldexp(a[1000:2000], -30), np.ldexp(b[2000:3000], 24),
            np.ldexp(a[3000:], -int(140)),
        ]).astype(np.float32)  # fmt: skip
        a[3000:] = np.ldexp(a[3000:], -130)
        # A tie of the product alone, tipped by the least addend.
        a[:2], b[:2], c[:2] = 1 + 2.0**-12, 1 + 2.0**-12, [2.0**-149, -(2.0**-149)]
        got = P._fma(a, b, c)
        for x, y, z, g in zip(a, b, c, got):
            exact = Fraction(float(x)) * Fraction(float(y)) + Fraction(float(z))
            near = [np.nextafter(g, np.float32(s * np.inf)) for s in (-1, 1)]
            err = abs(Fraction(float(g)) - exact)
            for other in near:
                d = abs(Fraction(float(other)) - exact)
                self.assertTrue(err < d or (err == d and not int(g.view(np.uint32)) & 1), (x, y, z, g))

    def test_flush_of_products_and_quotients(self):
        """The bits of the NumPy evaluator's kernels, over all magnitudes and
        next to 2^-126, where the rounding and the flush meet."""
        rng = np.random.default_rng(2)
        n = 60_000

        def f32(lo, hi):
            b = rng.integers(lo << 23, hi << 23, n, dtype=np.uint32)
            return (b | rng.integers(0, 2, n, dtype=np.uint32) << np.uint32(31)).view(np.float32)

        def with_exponent(like, e):
            return ((like.view(np.uint32) & 0x807FFFFF) | (e.astype(np.uint32) << 23)).view(np.float32)

        a, other = f32(2, 125), f32(1, 255)
        ea = a.view(np.uint32) >> 23 & 0xFF
        shift = rng.integers(0, 3, n)
        pairs = {
            "mul": [(f32(1, 255), other), (a, with_exponent(other, np.clip(126 + shift - ea, 1, 254)))],
            "div": [(f32(1, 255), other), (a, with_exponent(other, np.clip(124 + shift + ea, 1, 254)))],
            "add": [(f32(1, 3), f32(1, 3))], "sub": [(f32(1, 3), f32(1, 3))],
        }  # fmt: skip
        tiny = np.float32(TINY)
        edge = tiny * (1 + np.arange(200, dtype=np.float32) * np.float32(2.0**-23))
        for fn, sets in pairs.items():
            sets = sets + [(edge, np.full(200, 1 - 2.0**-24, np.float32)), (edge[::-1], edge)]
            for x, y in sets:
                with np.errstate(all="ignore"):
                    want = rc._flush(np, rc._kernel(np, fn, [x, y]))
                with _Both(_unary(fn, arity=2), "row") as k:
                    got = k.run_batch({"a": x, "b": y})
                over = ~np.isfinite(want)
                np.testing.assert_array_equal(got.op >= 0, over, fn)
                np.testing.assert_array_equal(got.outputs["y"][0][~over], want[~over], fn)
                # The same with a constant for either operand.
                for c in (float(y[0]), 0.75, 1.0, 3.0, 0.0):
                    for args in (["a", c], [c, "a"]):
                        case = _unary(fn)
                        case["ops"][0]["args"] = args
                        full = [np.full_like(x, c) if v == c else x for v in args]
                        with np.errstate(all="ignore"):
                            want = rc._flush(np, rc._kernel(np, fn, full))
                        fine = np.isfinite(want)
                        if fn == "div":
                            fine &= full[1] != 0
                        case_in = {"a": x}
                        with _Both(case, "row") as k:
                            got = k.run_batch(case_in)
                        np.testing.assert_array_equal(got.op < 0, fine, (fn, args))
                        np.testing.assert_array_equal(got.outputs["y"][0][fine], want[fine], (fn, args))
                    if ENGINE == "cuda":
                        break  # each case is a kernel to load

    def bits(self, fn, inputs, fast=False):
        """The result's bits for float32 bit patterns, each input a list."""
        x = {k: np.array(v, dtype=np.uint32).view(np.float32) for k, v in inputs.items()}
        with _Both(_unary(fn, fast, arity=len(x)), "row") as k:
            got = k.run_batch(x)
        self.assertTrue(np.all(got.op == -1), fn)
        return [int(b) for b in got.outputs["y"][0].view(np.uint32)]

    def test_zeros_have_one_sign(self):
        zero, minus, tiny = 0, 0x80000000, 0x00800000
        # Normal operands whose exact sum is -2^-149; signed zeros; a negative
        # product and quotient that underflow; a subnormal operand.
        self.assertEqual(self.bits("add", {"a": [tiny, minus, zero], "b": [minus + tiny + 1, minus, minus]}), [0] * 3)
        self.assertEqual(self.bits("sub", {"a": [tiny, minus], "b": [tiny + 1, zero]}), [0, 0])
        self.assertEqual(self.bits("mul", {"a": [tiny, minus], "b": [0xBF000000, 0x3F800000]}), [0, 0])
        self.assertEqual(self.bits("div", {"a": [tiny, minus], "b": [0xC0000000, 0x3F800000]}), [0, 0])
        for fn in ("neg", "abs", "floor", "expm1", "log1p"):
            self.assertEqual(self.bits(fn, {"a": [zero, minus, minus + 1]}), [0] * 3, fn)
        for fn in ("min", "max"):
            self.assertEqual(self.bits(fn, {"a": [zero, minus], "b": [minus, zero]}), [0, 0], fn)

    def test_where_exp_becomes_zero(self):
        """0 exactly below the boundary, at either accuracy: the absolute 2^-126
        in the limits would let either side pass as the other."""
        exp, exp2 = (np.float32(v).view(np.uint32) for v in (P.EXP_LOW, P.EXP2_LOW))
        for fn, low, fast in [(f, v, q) for f, v in (("exp", exp), ("exp2", exp2), ("sigmoid", exp),
                                                     ("softplus", exp)) for q in (False, True)]:  # fmt: skip
            near = [int(low) + d for d in (2, 1, 0, -1, -2)]  # upwards in value
            got = self.bits(fn, {"a": near}, fast)
            self.assertEqual([b != 0 for b in got], [False, False, True, True, True], (fn, fast))
            self.assertTrue(all(b == 0 or b >= 0x00800000 for b in got), (fn, fast))
            if not fast:
                x = np.array(near, dtype=np.uint32).view(np.float32)
                for v, b in zip(x, got):
                    want = rc.evaluate_real_numpy(_unary(fn), {"a": float(v)}).outputs["y"]
                    self.assertEqual(want != 0, b != 0, (fn, float(v)))

    @unittest.skipUnless(ENGINE == "sim", "a stand-in for the hardware")
    def test_a_fast_operand_can_change_a_status(self):
        """The caveat of section 2.6, shown with a perfect ex2: T - exp(2) is 0 at
        full accuracy and one ulp of T at fast, and log only takes the latter."""
        t = float(np.array(0x40EC7326, dtype=np.uint32).view(np.float32))
        for fast, want in ((False, ("eval_error", 2, "domain")), (True, ("ok", None, None))):
            c = _unary("exp", fast)
            c["ops"] += [{"op": "real", "out": "d", "fn": "sub", "args": [t, "y"], "active": 1},
                         {"op": "real", "out": "z", "fn": "log", "args": ["d"], "active": 1}]
            got = P.RealPtx(c).evaluate({"a": 2.0})
            self.assertEqual((got.status, got.op, got.cause), want)

    @unittest.skipUnless(base.HAVE_FIXTURES, "swipl required")
    def test_functions_over_their_domains(self):
        """Full: the limit and, on a GPU, the simulator's bits. Fast: the wider
        limit, which only a GPU puts to the test."""
        spec = base._spec()
        rng = np.random.default_rng(3)
        for fn in ("exp", "expm1", "exp2", "log", "log2", "log1p", "sigmoid", "softplus", "logit"):
            x = _operands(rng, fn, 300_000)
            with np.errstate(all="ignore"):
                want = _float64(fn, x).astype(np.float32).astype(np.float64)
            want = np.where(np.abs(want) < TINY, 0.0, want)
            for fast in [False] + [True] * (spec[fn]["fast"] is not None):
                with _Both(_unary(fn, fast), "row") as k:
                    self.assertEqual(k.main.prog.approx, fast)
                    got = k.run_batch({"a": x})
                self.assertTrue(np.all(got.op == -1), fn)
                y = got.outputs["y"][0]
                self.assertTrue(np.all((y == 0) | (np.abs(y) >= rc.TINY)), (fn, "subnormal"))
                err = np.abs(y.astype(np.float64) - want)
                if fast:
                    lim = _fast_limit(spec[fn]["fast"], x.astype(np.float64), want, [])
                else:
                    lim = base._limit(spec[fn], want, [])
                i = int(np.argmax(err / lim))
                self.assertLessEqual(err[i], lim[i], (fn, fast, float(x[i])))
                if base.REPORT:
                    ulp = err[i] / base._ulp(want[i])
                    print(f"REAL_PTX {ENGINE} {fn:9s} {'fast' if fast else 'full'} "
                          f"{100 * err[i] / lim[i]:5.1f}% of the limit, {ulp:.1f} ulp at {x[i]!r}")


@unittest.skipUnless(HAVE_NUMPY and base.HAVE_FIXTURES, "numpy+swipl required")
class TestAgainstReference(unittest.TestCase):
    def test_status_and_values(self):
        spec = base._spec()
        causes = set()
        for label, circuit, cases, kind in _circuits():
            for layout in _layouts(circuit):
                lanes = [w["size"] for w in circuit["inputs"] if isinstance(w["size"], int)]
                if layout == "row" and max(lanes, default=0) > 1000:
                    continue  # an op alone: the lane layout has it
                with _Both(circuit, layout) as k:
                    for case in cases:
                        want = case["expected"]
                        causes.add(want["cause"])
                        msg = (label, layout, case["inputs"] if len(str(case)) < 2000 else "")
                        got = k.evaluate(case["inputs"])
                        self.assertEqual((got.status, got.op, got.cause),
                                         (want["status"], want["op"], want["cause"]), msg)  # fmt: skip
                        if got.status == "ok":
                            self.values(circuit, case, got, kind, spec, msg)
        self.assertEqual(
            causes, {None, "invalid_operand", "non_finite", "domain", "overflow", "empty"})

    def values(self, circuit, case, got, kind, spec, msg):
        for o in circuit["outputs"]:
            g, w = got.outputs[o["name"]], case["expected"]["outputs"][o["name"]]
            g, w = (v if isinstance(v, list) else [v] for v in (g, w))
            self.assertEqual(len(g), len(w), msg)
            if kind in ("sweep", "status"):
                op = circuit["ops"][0]
                self.one_op(spec[op.get("fn", op["op"])], circuit, case, g, w, msg)
                continue
            for a, b in zip(g, w):
                if a is None or b is None:
                    self.assertIs(a, b, msg)
                elif b == "neg_inf":
                    self.assertEqual(a, float("-inf"), msg)
                elif "band" in o:
                    if abs(b["margin"]) > o["band"]:
                        self.assertEqual(a, b["bit"], msg)
                else:
                    self.assertLessEqual(abs(a - b), o["abs"] + o["rel"] * abs(b), (o["name"], *msg))

    def one_op(self, spec, circuit, case, g, w, msg):
        n = 0
        if spec["kind"] == "reduction":
            n = circuit["inputs"][0]["size"]
            size = sum if spec["fn"] == "sum" else max
            ops = [size(abs(x) for x, m in zip(case["inputs"]["x"], case["inputs"]["m"]) if m)]
        else:
            ops = [np.asarray(v, dtype=np.float64) for v in case["inputs"].values()]
        w = np.asarray(w, dtype=np.float64)
        err = np.abs(np.asarray(g, dtype=np.float64) - w)
        self.assertTrue(np.all(err <= base._limit(spec, w, ops, n)), msg)

    def test_fast_forms_of_every_op(self):
        """Each dumped circuit with all that can be fast marked fast: the
        single ops within real_fast/2, and the status of the rest unchanged
        wherever no op reads what a fast op computed."""
        spec = base._spec()
        seen = set()
        for label, circuit, cases, kind in _circuits():
            if kind not in ("sweep", "status"):
                continue
            op = circuit["ops"][0]
            fn = op.get("fn", op["op"])
            if spec[fn]["fast"] is None:
                continue
            seen.add(fn)
            fast = {**circuit, "ops": [{**op, "accuracy": "fast"}]}
            with _Both(fast, _layouts(circuit)[-1]) as k:
                self.assertTrue(k.main.prog.approx, label)
                for case in cases:
                    got, want = k.evaluate(case["inputs"]), case["expected"]
                    self.assertEqual((got.status, got.op, got.cause),
                                     (want["status"], want["op"], want["cause"]), label)  # fmt: skip
                    if got.status != "ok":
                        continue
                    f = spec[fn]["fast"]
                    g, w = (np.asarray(v["y"], dtype=np.float64) for v in (got.outputs, want["outputs"]))
                    if fn == "logsumexp":
                        xs = case["inputs"]
                        ops = [max(abs(x) for x, m in zip(xs["x"], xs["m"]) if m)]
                        lim = base._limit({**spec[fn], **f}, w, ops, len(xs["x"]))
                    else:
                        ops = [np.asarray(v, dtype=np.float64) for v in case["inputs"].values()]
                        lim = _fast_limit(f, ops[0], w, ops)
                    self.assertTrue(np.all(np.abs(g - w) <= lim), (label, float(np.max(np.abs(g - w) / lim))))
        self.assertEqual(seen, {f for f, s in spec.items() if s["fast"] is not None})

    def test_benchmark_limits_are_the_spec(self):
        sys.path.insert(0, str(REPO_ROOT / "benchmarks" / "wam_circuit_real_ptx"))
        import exhaustive
        import gpu_check

        spec = base._spec()
        unary = {f for f, s in spec.items() if s["arity"] == 1 and s["kind"] in ("primitive", "composite")}
        self.assertEqual({f: v[0] for f, v in exhaustive.FUNCTIONS.items()},
                         {f: spec[f]["ulp"] for f in unary})  # fmt: skip
        want = {f: spec[f]["fast"] for f in unary if spec[f]["fast"]}
        self.assertEqual(gpu_check.FAST, {f: (s["ulp"], s["per_x"], s["near_1"] or 0) for f, s in want.items()})

    def test_reference_backends_run_fast_ops(self):
        c = {**_unary("exp", fast=True)}
        got = rc.evaluate_real_numpy(c, {"a": 1.0})
        self.assertEqual(got.outputs, rc.evaluate_real_numpy(_unary("exp"), {"a": 1.0}).outputs)
        for fn, accuracy in (("log1p", "fast"), ("exp", "full"), ("exp", None), ("add", "fast")):
            bad = _unary(fn, arity=rc.ARITY[fn])
            bad["ops"][0]["accuracy"] = accuracy
            with self.assertRaisesRegex(ValueError, "accuracy"):
                rc.check_real_circuit(bad)

    @unittest.skipUnless(HAVE_PTXAS, "ptxas required")
    def test_kernels_assemble(self):
        seen = set()
        rng = np.random.default_rng(6)
        more = [("random", random_circuit(rng), None, None) for _ in range(40)]
        for label, circuit, _, _ in _circuits() + more:
            for layout in _layouts(circuit):
                ptx = P.RealPtx(circuit, layout=layout).ptx
                key = hashlib.sha256(ptx.encode()).hexdigest()
                if key in seen:
                    continue
                seen.add(key)
                ok, err = assemble_ptx(ptx)
                self.assertTrue(ok, (label, layout, err))
        newer = P.RealPtx(_unary("logit"), target="sm_86", ptx_version="7.1").ptx
        ok, err = assemble_ptx(newer, target="sm_86")
        self.assertTrue(ok, err)


def random_circuit(rng) -> dict:
    """Ops at random over scalars and vectors of one named size."""
    reals = {"x": None, "z": None, "v": "n", "w": "n"}
    bits = {"g": None, "m": "n"}
    inputs = [{"name": k, "kind": "real", "size": s} for k, s in reals.items()]
    inputs += [{"name": k, "kind": "bit", "size": s} for k, s in bits.items()]
    ops, outs = [], []

    def real():
        if rng.random() < 0.15:
            return float(rng.choice([0.0, 1.0, -1.0, 0.5, 3.0]))
        return str(rng.choice(list(reals)))

    def bit(scalar=False):
        if rng.random() < 0.4:
            return 1
        return str(rng.choice([k for k, s in bits.items() if s is None or not scalar]))

    def size(*refs):
        named = {**reals, **bits}
        return "n" if any(named.get(r) for r in refs if isinstance(r, str)) else None

    for i in range(int(rng.integers(2, 9))):
        out, kind = f"o{i}", rng.random()
        if kind < 0.45:
            fn = str(rng.choice(list(rc.ARITY)))
            args, on = [real() for _ in range(rc.ARITY[fn])], bit()
            ops.append({"op": "real", "out": out, "fn": fn, "args": args, "active": on})
            reals[out] = size(*args, on)
        elif kind < 0.6:
            args, on = [real(), real()], bit()
            ops.append({"op": "compare", "out": out, "rel": str(rng.choice(["lt", "le", "gt", "ge"])),
                        "args": args, "active": on})  # fmt: skip
            bits[out] = size(*args, on)
        elif kind < 0.72:
            fn = str(rng.choice(["and", "or", "not"]))
            args = [bit() for _ in range(1 if fn == "not" else 2)]
            ops.append({"op": "bit_op", "out": out, "fn": fn, "args": args})
            bits[out] = size(*args)
            continue
        elif kind < 0.84:
            args, cond, on = [real(), real()], bit(), bit()
            ops.append({"op": "real_select", "out": out, "cond": cond, "args": args, "active": on})
            reals[out] = size(*args, cond, on)
        else:
            x = str(rng.choice([k for k, s in reals.items() if s]))
            mask = 1 if rng.random() < 0.3 else str(rng.choice([k for k, s in bits.items() if s]))
            op = {"op": "sum", "out": out, "x": x, "mask": mask, "active": bit(scalar=True)}
            if rng.random() < 0.5:
                op.update(op="logsumexp", extended=False)
            ops.append(op)
            reals[out] = None
        outs.append({"name": out, "band": 0} if out in bits else {"name": out, "abs": 0, "rel": 0})
    if not outs:
        return random_circuit(rng)
    return {"mode": "real", "arithmetic": "float32_ftz", "inputs": inputs, "ops": ops, "outputs": outs}


def random_batch(rng, batch: int, n: int) -> dict:
    special = np.array([0, 1, -1, 0.5, 200, np.nan, np.inf, 1e-40, 3e38], dtype=np.float32)

    def real(shape):
        v = rng.normal(0, 3, shape).astype(np.float32)
        return np.where(rng.random(shape) < 0.04, rng.choice(special, shape), v)

    return {"x": real(batch), "z": real(batch), "v": real((batch, n)), "w": real((batch, n)),
            "g": rng.random(batch) < 0.6, "m": rng.random((batch, n)) < 0.7}  # fmt: skip


@unittest.skipUnless(HAVE_NUMPY, "numpy required")
class TestRandomCircuits(unittest.TestCase):
    COUNT = int(os.environ.get("WAM_REAL_PTX_RANDOM", "250"))

    def test_against_the_numpy_evaluator(self):
        """Computed operands differ in their last bits between the two, so a
        status may too, where one of them lands on a boundary. Those cases
        are few, and their first difference must come from such an operand:
        the test allows them only after a computed operand, and counts them."""
        rng = np.random.default_rng(int(os.environ.get("WAM_REAL_PTX_SEED", "4602")))
        failed = lanes = differ = total = 0
        for _ in range(self.COUNT):
            c = random_circuit(rng)
            n, batch = int(rng.choice([0, 1, 2, 5])), 6
            inputs = random_batch(rng, batch, n)
            results = []
            for layout in _layouts(c):
                with _Both(c, layout) as k:
                    results.append(k.run_batch(inputs))
            got = results[0]
            for other in results[1:]:  # the two layouts compute the same bits
                np.testing.assert_array_equal(got.op, other.op)
                np.testing.assert_array_equal(got.cause, other.cause)
                for name in got.outputs:
                    for a, b in zip(got.outputs[name], other.outputs[name]):
                        np.testing.assert_array_equal(a, b)
                lanes += 1
            for b in range(batch):
                with np.errstate(all="ignore"):
                    outs, op, cause = rc.trace(c, {k: v[b] for k, v in inputs.items()}, np)
                total += 1
                same = (int(op), int(cause)) == (got.op[b], got.cause[b])
                if not same:
                    first = min(o for o in (int(op), int(got.op[b])) if o >= 0)
                    made = {o["out"] for o in c["ops"]}
                    refs = c["ops"][first].get("args", [c["ops"][first].get("x")])
                    self.assertTrue(made & {r for r in refs if isinstance(r, str)}, (c, b))
                    differ += 1
                    continue
                failed += int(op) >= 0
                for name, (v, ok) in outs.items():
                    g, g_ok = (a[b] for a in got.outputs[name])
                    np.testing.assert_array_equal(g_ok, ok, (name, b))
                    self.assertTrue(np.all(np.isfinite(g)), (c, name))
        if base.REPORT:
            print(f"REAL_PTX_RANDOM {total} runs, {failed} failing alike, {differ} at a boundary")
        self.assertGreater(failed, total / 10)
        self.assertGreater(total - failed, total / 10)
        self.assertGreater(lanes, 0)
        self.assertLess(differ, total / 100)

    def test_elements_of_a_batch_are_apart(self):
        rng = np.random.default_rng(5)
        rules = json.loads((TARGETS / "wam_circuit_py" / "relaxed_rules.json").read_text(encoding="utf-8"))
        for name in ("gate", "soft_max", "context_mix"):
            c = rules[name]
            batch, n = 37, 6
            inputs = {}
            for w in c["inputs"]:
                shape = (batch,) if w["size"] is None else (batch, n)
                u = rng.random(shape)
                inputs[w["name"]] = u < 0.7 if w["kind"] == "bit" else (u + 0.1).astype(np.float32)
            with _Both(c, "row") as k:
                clean = k.run_batch(inputs)
                self.assertTrue(np.all(clean.op == -1), name)
                inputs["tau"][5] = 0  # a division by zero in element 5
                got = k.run_batch(inputs)
                one = k.run_batch({key: v[7:8] for key, v in inputs.items()})
            self.assertEqual(np.flatnonzero(got.op >= 0).tolist(), [5], name)
            self.assertEqual(rc.CAUSES[int(got.cause[5])], "domain")
            others = np.arange(batch) != 5
            for key, (v, ok) in got.outputs.items():
                np.testing.assert_array_equal(v[others], clean.outputs[key][0][others], (name, key))
                np.testing.assert_array_equal(one.outputs[key][0][0], v[7], (name, key))
                self.assertFalse(np.any(ok[5]) or np.any(v[5]), (name, key))

    def test_refusals(self):
        lse = {
            "mode": "real", "arithmetic": "float32_ftz",
            "inputs": [{"name": "x", "kind": "real", "size": "n"}],
            "ops": [{"op": "logsumexp", "out": "y", "x": "x", "mask": 1, "active": 1, "extended": False}],
            "outputs": [{"name": "y", "abs": 0, "rel": 0}],
        }  # fmt: skip
        self.assertEqual(P.default_layout(lse), "row")
        with self.assertRaisesRegex(ValueError, "lane layout"):
            P.lower_real(lse, layout="lane")
        with self.assertRaisesRegex(ValueError, "layout must be"):
            P.lower_real(lse, layout="column")
        with self.assertRaisesRegex(ValueError, "not a real circuit"):
            P.lower_real({**lse, "mode": "exact"})
        k = P.RealPtx(lse)
        with self.assertRaisesRegex(ValueError, "has shape"):
            k.run_batch({"x": np.zeros(3)})
        with self.assertRaisesRegex(ValueError, "empty batch"):
            k.run_batch({"x": np.zeros((0, 3))})
        # No float32: a cast would take the first past the flush and the second
        # out of logit's domain. Representable values of any type are fine.
        for fn, x in (("log", TINY * (1 - 2.0**-30)), ("logit", 1 - 2.0**-30), ("exp", 0.1), ("exp", 1e300)):
            with self.assertRaisesRegex(ValueError, "is not float32"):
                P.RealPtx(_unary(fn)).run_batch({"a": np.array([0.5, x])})
        with self.assertRaisesRegex(ValueError, "is not float32"):
            P.RealPtx(_unary("exp")).run_batch({"a": np.array([2**24 + 1])})
        for x in (np.array([0.5, np.nan, np.inf]), np.array([1, 2, 3]), np.zeros(3, np.float16)):
            P.RealPtx(_unary("exp")).run_batch({"a": x})
        gate = _unary("exp")
        gate["inputs"].append({"name": "g", "kind": "bit", "size": None})
        gate["ops"][0]["active"] = "g"
        with self.assertRaisesRegex(TypeError, "Boolean"):
            P.RealPtx(gate).run_batch({"a": np.zeros(1), "g": np.ones(1)})


if __name__ == "__main__":
    unittest.main()
