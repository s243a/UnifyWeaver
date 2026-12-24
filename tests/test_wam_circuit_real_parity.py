#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Real circuits (exp, log and friends): NumPy and JAX against the reference.

Dumped by ``tests/wam_circuit_real_parity_dump.pl``. Checks, in order:

1. the Prolog float64 reference is right, against ``decimal`` at 60 digits,
   and so are the pinned overflow boundaries;
2. each op on each backend stays within the tolerance declared in
   ``wam_circuit_real.pl``, on the dumped operands and on a denser sweep;
3. status, failing op and cause match exactly at every boundary, in every
   composed circuit and under every mask. No status is excused by a band;
4. composed outputs stay within their own declared tolerance, and a decision
   may differ only where the reference lies inside its band;
5. gradients are finite, and right at the points where a select meets;
6. the exact evaluators refuse real ops and this one refuses exact ops.

Set ``WAM_REAL_REPORT=1`` to print the measured errors beside the limits.

Usage (from repo root):
  python3 -m unittest tests.test_wam_circuit_real_parity -v
"""

from __future__ import annotations

import copy
import os
import shutil
import sys
import unittest
from decimal import ROUND_FLOOR, Decimal, localcontext
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
TARGETS = REPO_ROOT / "src" / "unifyweaver" / "targets"
TESTS = REPO_ROOT / "tests"

sys.path.insert(0, str(TARGETS))
sys.path.insert(0, str(TESTS))

from wam_circuit_fixture_cache import cache_path, load_fixtures  # noqa: E402

try:
    import numpy as np

    HAVE_NUMPY = True
except ImportError:
    HAVE_NUMPY = False

try:
    import jax
    import jax.numpy as jnp

    HAVE_JAX = True
except ImportError:
    HAVE_JAX = False

if HAVE_NUMPY:
    from wam_circuit_py import real_circuit as rc
    from wam_circuit_py.evaluator import evaluate_circuit

_cached = cache_path("real")
HAVE_FIXTURES = shutil.which("swipl") is not None or (
    _cached is not None and _cached.is_file()
)
REPORT = os.environ.get("WAM_REAL_REPORT") == "1"
TINY = 2.0**-126

_LINES = None


def _lines(kind: str) -> list:
    global _LINES
    if _LINES is None:
        _LINES = load_fixtures("real", label="real circuits")
    return [d for d in _LINES if d["kind"] == kind]


def _spec() -> dict:
    return {f["fn"]: f for f in _lines("spec")[0]["fns"]}


def _runners(circuit: dict) -> list:
    """(name, run) for every backend available."""
    out = [("numpy", lambda i: rc.evaluate_real_numpy(circuit, i))]
    if HAVE_JAX:
        out.append(("jax", rc.compile_real_jax(circuit, jit=False)))
        out.append(("jax.jit", rc.compile_real_jax(circuit)))
    return out


def _ulp(x):
    """Size of a float32 ulp at |x| (x is float64), at least that at 2^-126."""
    x = np.maximum(np.abs(np.asarray(x, dtype=np.float64)), TINY)
    return 2.0 ** (np.floor(np.log2(x)) - 23)


def _limit(spec: dict, want, operands, n: int = 0):
    """Allowed absolute error per lane: none at all for plain arithmetic, or
    a wrong decision at the flush would pass as an error below 2^-126."""
    if spec["scale"] == "members":  # the operand is the sum of their sizes
        return n * (_ulp(operands[0]) + TINY)
    if spec["ulp"] == 0:
        return np.zeros(np.shape(want))
    size = np.abs(want)
    if spec["scale"] == "operands":
        size = np.maximum(size, 1.0)
        for a in operands:
            size = np.maximum(size, np.abs(a))
    return (spec["ulp"] + spec["per_member"] * n) * _ulp(size) + TINY


def _true_value(fn: str, a: list) -> Decimal:
    x = Decimal(a[0])
    one = Decimal(1)
    if fn == "exp":
        return x.exp()
    if fn == "log":
        return x.ln()
    if fn == "exp2":
        return (x * Decimal(2).ln()).exp()
    if fn == "log2":
        return x.ln() / Decimal(2).ln()
    if fn == "log1p":
        return (one + x).ln()
    if fn == "expm1":
        return x.exp() - one
    if fn == "sigmoid":
        return one / (one + (-x).exp()) if x > 0 else x.exp() / (one + x.exp())
    if fn == "softplus":
        return x + (one + (-x).exp()).ln() if x > 0 else (one + x.exp()).ln()
    if fn == "logit":
        return (x / (one - x)).ln()
    if fn == "logaddexp":
        y = Decimal(a[1])
        return max(x, y) + (one + (-abs(x - y)).exp()).ln()
    return {
        "add": lambda: x + Decimal(a[1]), "sub": lambda: x - Decimal(a[1]),
        "mul": lambda: x * Decimal(a[1]), "div": lambda: x / Decimal(a[1]),
        "min": lambda: min(x, Decimal(a[1])), "max": lambda: max(x, Decimal(a[1])),
        "neg": lambda: -x, "abs": lambda: abs(x),
        "floor": lambda: x.to_integral_value(ROUND_FLOOR),
    }[fn]()  # fmt: skip


@unittest.skipUnless(HAVE_NUMPY and HAVE_FIXTURES, "numpy+swipl required")
class TestReference(unittest.TestCase):
    def test_tables_agree(self):
        spec = _spec()
        elementwise = {f: s["arity"] for f, s in spec.items() if s["kind"] != "reduction"}
        self.assertEqual(elementwise, rc.ARITY)
        limits = {f: s["limit"] for f, s in spec.items() if s["limit"] is not None}
        self.assertEqual(limits, {f: float(v) for f, v in rc.LIMITS.items()})

    def test_coverage(self):
        fns = set(_spec())
        self.assertEqual({d["name"] for d in _lines("sweep")}, fns)
        self.assertEqual({d["name"] for d in _lines("status")}, fns - {"logsumexp", "sum"})
        causes = {
            c["expected"]["cause"]
            for k in ("status", "composed")
            for d in _lines(k)
            for c in d["cases"]
        }
        self.assertEqual(
            causes,
            {None, "invalid_operand", "non_finite", "domain", "overflow", "empty"},
        )

    def test_float64_reference(self):
        # 1e-13 relative is about a million times finer than a float32 ulp.
        # Below 2^-126 everything flushes, so nothing finer is asked there.
        # logaddexp goes through 0, so it is measured against its operands.
        with localcontext() as ctx:
            ctx.prec = 60
            for d in _lines("sweep"):
                if d["name"] in ("logsumexp", "sum"):
                    continue
                case = d["cases"][0]
                cols = [case["inputs"][w["name"]] for w in d["circuit"]["inputs"]]
                rows = list(zip(*cols, case["raw"]))
                for *args, raw in rows[:: 1 if len(cols) == 1 else 3]:
                    want = _true_value(d["name"], args)
                    size = abs(want)
                    if d["name"] == "logaddexp":
                        size = max([size, Decimal(1)] + [abs(Decimal(a)) for a in args])
                    err = abs(Decimal(raw) - want)
                    lim = (size + Decimal(TINY)) * Decimal("1e-13")
                    self.assertLessEqual(err, lim, (d["name"], args))

    def test_overflow_boundaries(self):
        # Halfway between the largest float32 and 2^128 rounds to infinity.
        edge = Decimal(2) ** 128 - Decimal(2) ** 103
        with localcontext() as ctx:
            ctx.prec = 60
            for fn, top in rc.LIMITS.items():
                above = np.nextafter(top, np.float32(np.inf))
                self.assertLess(_true_value(fn, [float(top)]), edge, fn)
                self.assertGreaterEqual(_true_value(fn, [float(above)]), edge, fn)


@unittest.skipUnless(HAVE_NUMPY and HAVE_FIXTURES, "numpy+swipl required")
class TestOps(unittest.TestCase):
    def test_dumped_operands_within_limits(self):
        spec, worst = _spec(), {}
        for d in _lines("sweep"):
            fn, circuit = d["name"], d["circuit"]
            members = spec[fn]["kind"] == "reduction"
            n = circuit["inputs"][0]["size"] if members else 0
            for name, run in _runners(circuit):
                for case in d["cases"]:
                    got = run(case["inputs"])
                    self.assertEqual(got.status, "ok", (fn, name))
                    g = np.asarray(got.outputs["y"], dtype=np.float64)
                    w = np.asarray(case["expected"]["outputs"]["y"], dtype=np.float64)
                    if members:
                        xs, ms = case["inputs"]["x"], case["inputs"]["m"]
                        size = sum if fn == "sum" else max
                        ops = [size(abs(x) for x, m in zip(xs, ms) if m)]
                    else:
                        ops = [np.asarray(case["inputs"][i["name"]]) for i in circuit["inputs"]]
                    lim = _limit(spec[fn], w, ops, n)
                    err = np.abs(g - w)
                    self.assertTrue(np.all(err <= lim), (fn, name, n, float(np.max(err - lim))))
                    unit = _limit({**spec[fn], "ulp": 1, "per_member": 0}, w, ops, 1)
                    key = (fn, name)
                    worst[key] = max(worst.get(key, 0.0), float(np.max(err / unit, initial=0)))
        if REPORT:
            for (fn, name), e in sorted(worst.items()):
                print(f"REAL_DUMP {fn:10s} {name:8s} {e:6.2f} ulp, limit {spec[fn]['ulp']}"
                      + " + N" * spec[fn]["per_member"])

    def test_dense_sweep_within_limits(self):
        # 200,000 more operands per function, against NumPy's float64, which
        # test_float64_reference's bound makes interchangeable here.
        spec = _spec()
        rng = np.random.default_rng(4569)
        n = 200_000

        def uni(lo, hi):
            return rng.uniform(lo, hi, n).astype(np.float32)

        def bits(lo, hi):  # exponent fields lo .. hi, positive
            b = rng.integers(lo << 23, (hi + 1) << 23, n, dtype=np.uint32)
            return b.view(np.float32)

        def f64(fn, x):
            if fn == "sigmoid":
                return np.where(x >= 0, 1 / (1 + np.exp(-np.abs(x))),
                                np.exp(-np.abs(x)) / (1 + np.exp(-np.abs(x))))  # fmt: skip
            if fn == "softplus":
                return np.maximum(x, 0) + np.log1p(np.exp(-np.abs(x)))
            if fn == "logit":
                up = x >= 0.5
                z = np.log1p(np.where(up, 2 * x - 1, 1 - 2 * x) / np.where(up, 1 - x, x))
                return np.where(up, z, -z)
            return getattr(np, fn)(x)

        small = bits(1, 126) * rng.choice(np.float32([-1, 1]), n)
        below_one = np.minimum(uni(0, 1), np.float32(1 - 2**-24))
        operands = {
            "exp": [uni(-104, 88.722), small], "expm1": [uni(-104, 88.722), small],
            "exp2": [uni(-130, 127.99), small],
            "log": [bits(1, 254), uni(0.5, 2)], "log2": [bits(1, 254), uni(0.5, 2)],
            "log1p": [bits(1, 254), np.maximum(uni(-1, 1), np.float32(-1 + 2**-24)), small],
            "sigmoid": [uni(-104, 104), small], "softplus": [uni(-104, 104), small],
            "logit": [np.maximum(below_one, np.float32(TINY)), bits(1, 125)],
        }  # fmt: skip
        for fn, sets in operands.items():
            circuit = {
                "mode": "real", "arithmetic": "float32_ftz",
                "inputs": [{"name": "a", "kind": "real", "size": n}],
                "ops": [{"op": "real", "out": "y", "fn": fn, "args": ["a"], "active": 1}],
                "outputs": [{"name": "y", "abs": 0, "rel": 0}],
            }
            for x in sets:
                with np.errstate(all="ignore"):
                    want = f64(fn, x.astype(np.float64)).astype(np.float32).astype(np.float64)
                want = np.where(np.abs(want) < TINY, 0.0, want)
                for name, xp in [("numpy", np)] + ([("jax.jit", jnp)] if HAVE_JAX else []):
                    run = lambda i, xp=xp: rc.trace(circuit, i, xp)  # noqa: E731
                    with np.errstate(all="ignore"):
                        out, op, _ = (jax.jit(run) if xp is not np else run)({"a": x})
                    self.assertEqual(int(op), -1, (fn, name))
                    err = np.abs(np.asarray(out["y"][0], dtype=np.float64) - want)
                    lim = _limit(spec[fn], want, [])
                    k = int(np.argmax(err / lim))
                    if REPORT:
                        e = err[k] / _limit({**spec[fn], "ulp": 1}, want, [])[k]
                        print(f"REAL_DENSE {fn:10s} {name:8s} {e:6.2f} ulp at {x[k]!r}, "
                              f"limit {spec[fn]['ulp']}")  # fmt: skip
                    self.assertLessEqual(err[k], lim[k], (fn, name, float(x[k])))


@unittest.skipUnless(HAVE_NUMPY and HAVE_FIXTURES, "numpy+swipl required")
class TestStatusAndComposed(unittest.TestCase):
    def same_status(self, got, want, msg):
        self.assertEqual(
            (got.status, got.op, got.cause),
            (want["status"], want["op"], want["cause"]),
            msg,
        )

    def test_status_at_every_boundary(self):
        spec = _spec()
        for d in _lines("status"):
            for name, run in _runners(d["circuit"]):
                for case in d["cases"]:
                    msg = (d["name"], name, case["inputs"])
                    got = run(case["inputs"])
                    self.same_status(got, case["expected"], msg)
                    if got.status == "ok":
                        w = case["expected"]["outputs"]["y"]
                        ops = [abs(x) for x in case["inputs"].values()]
                        err = abs(got.outputs["y"] - w)
                        self.assertLessEqual(err, _limit(spec[d["name"]], w, ops), msg)

    def test_composed(self):
        ambiguous = 0
        for d in _lines("composed"):
            for name, run in _runners(d["circuit"]):
                for case in d["cases"]:
                    msg = (d["name"], name, case["inputs"])
                    got = run(case["inputs"])
                    self.same_status(got, case["expected"], msg)
                    if got.status != "ok":
                        self.assertIsNone(got.outputs, msg)
                        continue
                    for o in d["circuit"]["outputs"]:
                        g, w = got.outputs[o["name"]], case["expected"]["outputs"][o["name"]]
                        pairs = zip(g, w, strict=True) if isinstance(w, list) else [(g, w)]
                        for a, b in pairs:
                            if b is None or a is None:
                                self.assertIs(a, b, msg)
                            elif b == "neg_inf":
                                self.assertEqual(a, float("-inf"), msg)
                            elif "band" in o:
                                if abs(b["margin"]) <= o["band"]:
                                    ambiguous += 1
                                else:
                                    self.assertEqual(a, b["bit"], msg)
                            else:
                                self.assertLessEqual(abs(a - b), o["abs"] + o["rel"] * abs(b), msg)
        # Only x = 0 in "decision" and the band(0) of "invalid_guard" qualify.
        self.assertEqual(ambiguous, 3 if HAVE_JAX else 1)

    @unittest.skipUnless(HAVE_JAX, "jax required")
    def test_vmap_keeps_statuses_apart(self):
        d = next(x for x in _lines("composed") if x["name"] == "log_of_flushed_sigmoid")
        xs = jnp.asarray([c["inputs"]["x"] for c in d["cases"]], dtype=jnp.float32)
        rc.check_real_circuit(d["circuit"])
        _, op, cause = jax.jit(jax.vmap(lambda x: rc.trace(d["circuit"], {"x": x}, jnp)))(xs)
        want = [c["expected"]["op"] for c in d["cases"]]
        self.assertEqual([None if o < 0 else int(o) for o in op], want)
        self.assertEqual([rc.CAUSES.get(int(c)) for c in cause],
                         [c["expected"]["cause"] for c in d["cases"]])  # fmt: skip


def _unary(fn: str) -> dict:
    return {
        "mode": "real", "arithmetic": "float32_ftz",
        "inputs": [{"name": "x", "kind": "real", "size": None},
                   {"name": "g", "kind": "bit", "size": None}],
        "ops": [{"op": "real", "out": "y", "fn": fn, "args": ["x"], "active": "g"}],
        "outputs": [{"name": "y", "abs": 0, "rel": 0}],
    }  # fmt: skip


@unittest.skipUnless(HAVE_JAX, "jax required")
class TestGradients(unittest.TestCase):
    """Only what the guards and selects could break; the full derivative
    check belongs to step 4, before relaxed mode moves onto these ops."""

    def grad(self, circuit, inputs, wrt="x"):
        def f(v):
            outs, _, _ = rc.trace(circuit, {**inputs, wrt: v}, jnp)
            return jnp.sum(outs["y"][0])

        return np.asarray(jax.jit(jax.grad(f))(jnp.asarray(inputs[wrt], dtype=jnp.float32)))

    def test_at_the_select_points(self):
        for fn, x, want in [
            ("sigmoid", 0.0, 0.25), ("softplus", 0.0, 0.5), ("logit", 0.5, 4.0),
            ("logit", 0.25, 16 / 3), ("expm1", 0.0, 1.0), ("log1p", 0.0, 1.0),
        ]:  # fmt: skip
            got = self.grad(_unary(fn), {"x": x, "g": True})
            self.assertAlmostEqual(float(got), want, places=5, msg=fn)

    def test_near_the_ends_of_each_domain(self):
        tiny, top = float(rc.TINY), 1 - 2.0**-24
        emax, e2max = float(rc.LIMITS["exp"]), float(rc.LIMITS["exp2"])
        near_minus_1 = -1 + 2.0**-24
        for fn, x, want in [
            ("logit", tiny, 1 / tiny), ("logit", top, 2.0**24), ("logit", 2.0**-60, 2.0**60),
            ("log", tiny, 1 / tiny), ("log", 3e38, 1 / 3e38 if 1 / 3e38 >= tiny else 0.0),
            ("log2", tiny, 1 / tiny / np.log(2)), ("log1p", near_minus_1, 2.0**24),
            ("exp", emax, np.exp(emax)), ("expm1", emax, np.exp(emax)),
            ("exp2", e2max, 2**e2max * np.log(2)), ("exp", -1000.0, 0.0),
            ("sigmoid", -3e38, 0.0), ("sigmoid", 3e38, 0.0), ("sigmoid", -80.0, np.exp(-80.0)),
            ("softplus", -3e38, 0.0), ("softplus", 3e38, 1.0),
        ]:  # fmt: skip
            x = float(np.float32(x))
            got = float(self.grad(_unary(fn), {"x": x, "g": True}))
            self.assertTrue(np.isfinite(got), (fn, x))
            self.assertLessEqual(abs(got - want), 2e-6 * want + tiny, (fn, x, got, want))
        c = _unary("div")
        c["ops"][0]["args"] = [tiny, "x"]
        self.assertEqual(float(self.grad(c, {"x": tiny, "g": True})), -1 / tiny)

    def test_flush_passes_the_gradient_through(self):
        got = float(self.grad(_unary("neg"), {"x": 0.0, "g": True}))
        self.assertEqual(got, -1.0)
        c = _unary("mul")
        c["ops"][0]["args"] = ["x", 0.5]
        for x in (1.0, 2.0**-125, 2.0**-126):  # the last product flushes
            self.assertEqual(float(self.grad(c, {"x": x, "g": True})), 0.5, x)

    def test_logaddexp_tie(self):
        c = _unary("logaddexp")
        c["inputs"].append({"name": "z", "kind": "real", "size": None})
        c["ops"][0]["args"] = ["x", "z"]
        for wrt in ("x", "z"):
            got = self.grad(c, {"x": 1.5, "z": 1.5, "g": True}, wrt)
            self.assertAlmostEqual(float(got), 0.5, places=6)
            top = float(np.finfo(np.float32).max)
            got = self.grad(c, {"x": top, "z": -top, "g": True}, wrt)
            self.assertEqual(float(got), 1.0 if wrt == "x" else 0.0)

    def test_inactive_lanes_have_zero_gradient(self):
        for fn, x in [("log", 0.0), ("log", -1.0), ("logit", 1.0), ("exp", 1e30),
                      ("log1p", -1.0), ("log", float("nan")), ("logit", 0.0),
                      ("logit", -3e38), ("logit", 3e38), ("log", -3e38), ("log2", 0.0),
                      ("exp", float("inf")), ("expm1", 3e38), ("exp2", 128.0),
                      ("softplus", float("-inf"))]:  # fmt: skip
            x = float(np.float32(x))
            got = self.grad(_unary(fn), {"x": x, "g": False})
            self.assertEqual(float(got), 0.0, (fn, x))

    def test_sum_and_floor(self):
        c = {
            "mode": "real", "arithmetic": "float32_ftz",
            "inputs": [{"name": "x", "kind": "real", "size": "n"},
                       {"name": "m", "kind": "bit", "size": "n"}],
            "ops": [{"op": "sum", "out": "s", "x": "x", "mask": "m", "active": 1},
                    {"op": "real", "out": "f", "fn": "floor", "args": ["s"], "active": 1},
                    {"op": "real", "out": "y", "fn": "add", "args": ["s", "f"], "active": 1}],
            "outputs": [{"name": "y", "abs": 0, "rel": 0}],
        }  # fmt: skip
        x, m = [0.0, float("nan"), 2.5], np.array([1, 0, 1], bool)
        np.testing.assert_array_equal(self.grad(c, {"x": x, "m": m}), [1, 0, 1])
        self.assertEqual(rc.evaluate_real_numpy(c, {"x": x, "m": m}).outputs, {"y": 4.5})
        # Two inputs that name the same size must agree on it.
        with self.assertRaisesRegex(ValueError, "has shape"):
            rc.evaluate_real_numpy(c, {"x": x, "m": [1, 0]})
        # The same names as in tests/test_wam_circuit_real.pl.
        for name in ("3", "_n", "N", "", "n-1", "n m", "é", "nN"):
            bad = copy.deepcopy(c)
            for w in bad["inputs"]:
                w["size"] = name
            with self.assertRaisesRegex(ValueError, "bad size"):
                rc.check_real_circuit(bad)
        # More members than float32 can count, declared or only met when run.
        big = copy.deepcopy(c)
        for w in big["inputs"]:
            w["size"] = rc.MAX_MEMBERS + 1
        with self.assertRaisesRegex(ValueError, "members"):
            rc.check_real_circuit(big)
        shape = jax.ShapeDtypeStruct((rc.MAX_MEMBERS + 1,), np.float32)
        bits = jax.ShapeDtypeStruct((rc.MAX_MEMBERS + 1,), bool)
        with self.assertRaisesRegex(ValueError, "members"):
            jax.eval_shape(lambda i: rc.trace(c, i, jnp), {"x": shape, "m": bits})

    def test_logsumexp_is_softmax(self):
        c = {
            "mode": "real", "arithmetic": "float32_ftz",
            "inputs": [{"name": "x", "kind": "real", "size": 4},
                       {"name": "m", "kind": "bit", "size": 4}],
            "ops": [{"op": "logsumexp", "out": "y", "x": "x", "mask": "m",
                     "active": 1, "extended": True}],
            "outputs": [{"name": "y", "abs": 0, "rel": 0}],
        }  # fmt: skip
        x = [1.0, 2.0, float("nan"), 2.0]
        got = self.grad(c, {"x": x, "m": np.array([1, 1, 0, 1], bool)})
        p = np.exp([1.0, 2.0, -np.inf, 2.0])
        np.testing.assert_allclose(got, p / p.sum(), rtol=1e-6)
        got = self.grad(c, {"x": x, "m": np.zeros(4, bool)})
        np.testing.assert_array_equal(got, np.zeros(4))


@unittest.skipUnless(HAVE_NUMPY, "numpy required")
class TestSeparation(unittest.TestCase):
    EXACT = {
        "name": "exact",
        "decls": {"tables": [], "wires": [
            {"name": "fail", "grid": [0, 1]}, {"name": "incomplete", "grid": [0, 1]}]},
        "state0": {"tables": {}, "wires": {"fail": 0, "incomplete": 0}, "status": "ok"},
        "ops": [{"op": "real", "out": "y", "fn": "exp", "args": ["fail"], "active": 1}],
    }  # fmt: skip

    def test_exact_backends_refuse_real_ops(self):
        from wam_circuit_py.ptx_backend import evaluate_circuit_ptx

        runs = [evaluate_circuit, lambda c: evaluate_circuit_ptx(c, engine="sim")]
        if HAVE_JAX:
            from wam_circuit_py.jax_circuit_jit import evaluate_circuit_whole_jit

            runs.append(evaluate_circuit_whole_jit)
        for run in runs:
            with self.assertRaisesRegex(ValueError, "unsupported circuit op"):
                run(copy.deepcopy(self.EXACT))

    def test_real_circuit_refuses(self):
        def broken(**change):
            c = copy.deepcopy(_unary("exp"))
            c["ops"][0].update(change)
            return c

        affine = {"op": "affine", "out": "y", "bias": 0, "terms": []}
        lse = {"op": "logsumexp", "out": "e", "x": "x", "mask": 1, "active": 1, "extended": True}
        vec = [{"name": "x", "kind": "real", "size": 2}]
        use = {"op": "real", "out": "y", "fn": "neg", "args": ["e"], "active": 1}
        bad = {
            "not a real circuit": {**_unary("exp"), "mode": "exact"},
            "unsupported real circuit op": {**_unary("exp"), "ops": [affine]},
            "unsupported real fn": broken(fn="sin"),
            "unknown wire": broken(args=["q"]),
            "is bit, not real": broken(args=["g"]),
            "is not a float32": broken(args=[0.1]),
            # -inf may not flow into other arithmetic.
            "is extended, not real": {**_unary("neg"), "inputs": vec, "ops": [lse, use]},
        }
        for msg, circuit in bad.items():
            with self.assertRaisesRegex(ValueError, msg):
                rc.check_real_circuit(circuit)
        with self.assertRaisesRegex(ValueError, "is not float32"):
            rc.evaluate_real_numpy(_unary("exp"), {"x": 0.1, "g": 1})
        # Just below 2^-126 and no float32: the cast would round it up to it.
        with self.assertRaisesRegex(ValueError, "is not float32"):
            rc.evaluate_real_numpy(_unary("log"), {"x": TINY * (1 - 2.0**-30), "g": 1})
        got = rc.evaluate_real_numpy(_unary("log"), {"x": TINY - 2.0**-149, "g": 1})
        self.assertEqual((got.status, got.cause), ("eval_error", "domain"))
        self.assertEqual(got.arithmetic, "float32_ftz")
        with self.assertRaisesRegex(ValueError, "must hold bits"):
            rc.evaluate_real_numpy(_unary("exp"), {"x": 0.0, "g": 0.5})

    def test_malformed_json_is_refused_before_tracing(self):
        good = {
            "mode": "real",
            "arithmetic": "float32_ftz",
            "inputs": [{"name": "x", "kind": "real", "size": 3},
                       {"name": "m", "kind": "bit", "size": 3}],
            "ops": [
                {"op": "compare", "out": "c", "rel": "gt", "args": ["x", 0.0], "active": 1},
                {"op": "bit_op", "out": "n", "fn": "not", "args": ["c"]},
                {"op": "real_select", "out": "s", "cond": "c", "args": ["x", 1.0], "active": 1},
                {"op": "logsumexp", "out": "e", "x": "x", "mask": "m", "active": 1,
                 "extended": True},
            ],
            "outputs": [{"name": "c", "band": 0}, {"name": "s", "abs": 0, "rel": 1e-6},
                        {"name": "e", "abs": 0, "rel": 0}],
        }  # fmt: skip
        rc.check_real_circuit(good)
        nan, inf = float("nan"), float("inf")
        out = {"name": "s", "abs": 0, "rel": 0}
        edits = [
            (["arithmetic"], "float32"), (["arithmetic"], None),
            (["inputs", 0, "size"], -1), (["inputs", 0, "size"], 3.0),
            (["inputs", 0, "size"], True), (["inputs", 0, "size"], "3"),
            (["inputs", 0, "kind"], "extended"), (["inputs", 0, "name"], ["x"]),
            (["inputs", 1, "name"], "x"), (["inputs", 0], "x"),
            (["ops", 0, "rel"], "eq"), (["ops", 0, "args"], ["x"]),
            (["ops", 0, "args"], ["x", nan]), (["ops", 0, "args"], ["x", None]),
            (["ops", 0, "active"], 0), (["ops", 0, "active"], True),
            (["ops", 0, "active"], "x"), (["ops", 1, "args"], ["c", "m"]),
            (["ops", 1, "fn"], "xor"), (["ops", 2, "args"], ["x"]),
            (["ops", 2, "args"], ["x", 1.0, 2.0]), (["ops", 2, "cond"], "x"),
            (["ops", 2, "out"], "c"), (["ops", 2, "out"], None),
            (["ops", 3, "extended"], 1), (["ops", 3, "extended"], "false"),
            (["ops", 3, "mask"], "x"), (["ops", 3, "active"], "m"),
            (["ops", 3], {"op": "logsumexp", "out": "e"}), (["ops"], None),
            (["outputs", 0, "band"], -1), (["outputs", 0, "band"], nan),
            (["outputs", 0], {"name": "n", "band": 0}), (["outputs", 0], {"name": "c"}),
            (["outputs", 1], {"name": "x", "abs": 0, "rel": 0}),
            (["outputs", 1], {"name": "s", "band": 0}), (["outputs", 1, "rel"], inf),
            (["outputs", 1, "abs"], "0"), (["outputs", 1, "abs"], True),
            (["outputs", 2], out), (["outputs"], None),
        ]  # fmt: skip
        for path, value in edits:
            bad = copy.deepcopy(good)
            at = bad
            for key in path[:-1]:
                at = at[key]
            at[path[-1]] = value
            with self.assertRaises(ValueError, msg=(path, value)):
                rc.check_real_circuit(bad)
        for path in (["arithmetic"], ["inputs"], ["outputs"]):
            bad = copy.deepcopy(good)
            del bad[path[0]]
            with self.assertRaises(ValueError, msg=path):
                rc.check_real_circuit(bad)


if __name__ == "__main__":
    unittest.main()
