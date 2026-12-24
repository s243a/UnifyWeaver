#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""NumPy, JAX and PTX-simulator parity for the table gate on hit counts.

Dumped by ``tests/wam_circuit_count_gate_parity_dump.pl``: one claim on a
small table with every count around its edges (malformed and above-cap counts
included), 64 candidates on the default table with cap 2,000, on both sides
of every threshold, seeded random rows on a second policy, and an empty mask.

Three independent checks:

1. the dumped thresholds and reference verdicts equal a separate exact
   computation here, in Python integers (``math.comb``);
2. the Prolog evaluator's final state decodes to the reference answers;
3. every backend run equals the Prolog final state exactly.

Backends: NumPy, JAX eager, whole-circuit ``jax.jit``, and the PTX lowering
run by its CPU simulator (no GPU). Skips cleanly when swipl, numpy or jax is
missing.

Usage (from repo root):
  python3 -m unittest tests.test_wam_circuit_count_gate_parity -v
"""

from __future__ import annotations

import shutil
import sys
import unittest
from math import comb
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
TARGETS = REPO_ROOT / "src" / "unifyweaver" / "targets"
TESTS = REPO_ROOT / "tests"

sys.path.insert(0, str(TARGETS))
sys.path.insert(0, str(TESTS))

from wam_circuit_fixture_cache import cache_path, load_fixtures  # noqa: E402

try:
    import numpy as np  # noqa: F401

    HAVE_NUMPY = True
except ImportError:
    HAVE_NUMPY = False

try:
    import jax  # noqa: F401

    HAVE_JAX = True
except ImportError:
    HAVE_JAX = False

_cached = cache_path("count_gate")
HAVE_FIXTURES = shutil.which("swipl") is not None or (
    _cached is not None and _cached.is_file()
)

if HAVE_NUMPY:
    from wam_circuit_py.evaluator import evaluate_circuit, states_equal
    from wam_circuit_py.numpy_backend import NumpyBackend
    from wam_circuit_py.ptx_backend import evaluate_circuit_ptx

if HAVE_JAX:
    from wam_circuit_py.jax_backend import JaxBackend
    from wam_circuit_py.jax_circuit_jit import compile_whole_circuit

_CIRCUITS = None


def _circuits() -> list:
    global _CIRCUITS
    if _CIRCUITS is None:
        _CIRCUITS = load_fixtures("count_gate", label="count gate")
    return _CIRCUITS


def _case(circuit: dict, assignment: dict) -> dict:
    return {
        "name": circuit["name"],
        "decls": circuit["decls"],
        "ops": circuit["ops"],
        "state0": assignment["state0"],
        "expected": assignment["expected"],
    }


def exact_verdict(policy: dict, k: int, n: int) -> str:
    """Strict rational soft verdict, one term at a time."""
    a0, b0 = policy["prior"]
    mp, mq = policy["mass"]
    bn = n + a0 + b0 - 1
    c = k + a0 - 1

    def upper(p: int, q: int) -> int:  # Pr(theta >= p/q) * q**bn
        return sum(comb(bn, j) * p**j * (q - p) ** (bn - j) for j in range(c + 1))

    p, q = policy["high"]
    if upper(p, q) * mq > mp * q**bn:
        return "likely"
    p, q = policy["low"]
    if (q**bn - upper(p, q)) * mq > mp * q**bn:
        return "unlikely"
    return "unknown"


def exact_answer(circuit: dict, k: int, n: int) -> str:
    if not 0 <= k <= n:
        return "bad"
    if n > circuit["cap"]:
        return "incomplete"
    return exact_verdict(circuit["policy"], k, n)


def _verdict(f: float, a: float, bad: float, over: float) -> str:
    return {
        (1, 0, 0, 0): "likely",
        (0, 1, 0, 0): "unlikely",
        (0, 0, 0, 0): "unknown",
        (0, 0, 1, 0): "bad",
        (0, 0, 0, 1): "incomplete",
    }[(int(f), int(a), int(bad), int(over))]


def _decode(circuit: dict, snap: dict):
    w, t = snap["wires"], snap["tables"]
    if circuit["kind"] == "verdict":
        return _verdict(w["cg_for"], w["cg_against"], w["cg_bad"], w["cg_over"])
    m = sum(1 for k in w if k.startswith("kp_"))
    return {
        "verdicts": [
            _verdict(t["sf"][i], t["sa"][i], t["cg_bad"][i], t["cg_over"][i])
            for i in range(m)
        ],
        "keep": [int(w[f"kp_{i}"]) for i in range(m)],
        "gated": [int(w[f"gs_{i}"]) for i in range(m)],
        "shown": int(w["shown"]),
    }


def _any_over(reference) -> bool:
    if isinstance(reference, str):
        return reference == "incomplete"
    return "incomplete" in reference["verdicts"]


@unittest.skipUnless(HAVE_FIXTURES, "swipl (or a cached count_gate.jsonl) required")
class TestCountGateDump(unittest.TestCase):
    def test_coverage(self):
        self.assertEqual(
            [c["name"] for c in _circuits()],
            ["verdict_cap4", "mask_default_64", "mask_prior_17", "mask_empty"],
        )
        default = _circuits()[1]
        self.assertEqual(default["cap"], 2000)
        seen = set()
        for a in default["assignments"]:
            seen |= set(a["reference"]["verdicts"])
        self.assertEqual(seen, {"likely", "unlikely", "unknown", "bad", "incomplete"})

    def test_thresholds_match_python(self):
        # Both sides of both thresholds, for every N up to 60 and a few more.
        for c in _circuits():
            cap = c["cap"]
            self.assertEqual((len(c["kmin"]), len(c["kmax"])), (cap + 1, cap + 1))
            ns = [n for n in range(cap + 1) if n <= 60 or n in (500, 1999, 2000)]
            for n in ns:
                kmin, kmax = c["kmin"][n], c["kmax"][n]
                for k in {kmin - 1, kmin, kmax, kmax + 1}:
                    if not 0 <= k <= n:
                        continue
                    want = (
                        "likely" if k >= kmin else "unlikely" if k <= kmax else "unknown"
                    )
                    self.assertEqual(exact_verdict(c["policy"], k, n), want, (n, k))

    def test_references_match_python(self):
        for c in _circuits():
            for a in c["assignments"]:
                s0, ref = a["state0"], a["reference"]
                if c["kind"] == "verdict":
                    k, n = s0["wires"]["cg_k"], s0["wires"]["cg_n"]
                    self.assertEqual(exact_answer(c, k, n), ref, (k, n))
                    continue
                ks, ns = s0["tables"]["cg_k"], s0["tables"]["cg_n"]
                for k, n, v in zip(ks, ns, ref["verdicts"]):
                    self.assertEqual(exact_answer(c, k, n), v, (k, n))

    def test_prolog_state_matches_reference(self):
        for c in _circuits():
            for a in c["assignments"]:
                self.assertEqual(_decode(c, a["expected"]), a["reference"], c["name"])
                want = "incomplete" if _any_over(a["reference"]) else "ok"
                self.assertEqual(a["expected"]["status"], want, c["name"])


class _Mixin:
    def check(self, circuit: dict, assignment: dict, snap: dict) -> None:
        self.assertTrue(states_equal(snap, assignment["expected"]), msg=circuit["name"])
        self.assertEqual(_decode(circuit, snap), assignment["reference"], circuit["name"])

    def run_backend(self, backend) -> None:
        for c in _circuits():
            for a in c["assignments"]:
                got = evaluate_circuit(_case(c, a), backend=backend)
                self.check(c, a, got.snapshot(backend))


@unittest.skipUnless(HAVE_NUMPY and HAVE_FIXTURES, "numpy+swipl required")
class TestCountGateNumpy(_Mixin, unittest.TestCase):
    def test_every_assignment(self):
        self.run_backend(NumpyBackend())


@unittest.skipUnless(HAVE_NUMPY and HAVE_FIXTURES, "numpy+swipl required")
class TestCountGatePtxSimulator(_Mixin, unittest.TestCase):
    def test_every_assignment(self):
        for c in _circuits():
            for a in c["assignments"]:
                self.check(c, a, evaluate_circuit_ptx(_case(c, a), engine="sim"))


@unittest.skipUnless(HAVE_JAX and HAVE_FIXTURES, "jax+swipl required")
class TestCountGateJax(_Mixin, unittest.TestCase):
    def test_eager(self):
        self.run_backend(JaxBackend())

    def test_whole_jit(self):
        for c in _circuits():
            eng = compile_whole_circuit(_case(c, c["assignments"][0]))
            for a in c["assignments"]:
                self.check(c, a, eng.run_state0(a["state0"]))


if __name__ == "__main__":
    unittest.main()
