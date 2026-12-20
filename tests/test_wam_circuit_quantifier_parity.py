#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""NumPy and JAX parity for the A7 three-valued quantifier trees.

The circuits come from ``wam_circuit_quantifiers`` (K3 and two-channel
Belnap encodings of for-all and exists as min/max trees), dumped by
``tests/wam_circuit_quantifier_parity_dump.pl``. Each dumped circuit is
lowered once and carries many assignments of member values; for each one
the dump records the Prolog exact evaluator's final state, the answer of
the reference fold (no circuit), and, for the stated-answer fixtures, the
answer the fixture states.

Every backend run must
  * match the Prolog final state exactly (tables, declared wires, status),
  * decode to the reference fold's answer, and
  * for a fixture, decode to the stated answer.

Backends: NumPy (every assignment), JAX eager (every assignment on
domains of up to 2 members and the fixtures, two assignments of every
other circuit), and whole-circuit ``jax.jit`` (every assignment; each
circuit is compiled once and run on each input with ``run_state0``).
All CPU. Skips cleanly when swipl, numpy or jax is missing.

Usage (from repo root):
  python3 -m unittest tests.test_wam_circuit_quantifier_parity -v
"""

from __future__ import annotations

import copy
import sys
import unittest
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
TARGETS = REPO_ROOT / "src" / "unifyweaver" / "targets"
TESTS = REPO_ROOT / "tests"

sys.path.insert(0, str(TARGETS))
sys.path.insert(0, str(TESTS))

import shutil  # noqa: E402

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

_cached = cache_path("quant")
HAVE_FIXTURES = shutil.which("swipl") is not None or (
    _cached is not None and _cached.is_file()
)

if HAVE_NUMPY:
    from wam_circuit_py.evaluator import evaluate_circuit, states_equal
    from wam_circuit_py.numpy_backend import NumpyBackend

if HAVE_JAX:
    from wam_circuit_py.jax_backend import JaxBackend
    from wam_circuit_py.jax_circuit_jit import compile_whole_circuit

# K3 scaled by 2 (A7 / A13): false 0, unknown 1, true 2.
K3_DECODE = {0.0: "false", 1.0: "unknown", 2.0: "true"}
# Belnap (for, against).
BELNAP_DECODE = {
    (1.0, 0.0): "true",
    (0.0, 1.0): "false",
    (0.0, 0.0): "unknown",
    (1.0, 1.0): "both",
}

_CIRCUITS = None


def _circuits() -> list:
    global _CIRCUITS
    if _CIRCUITS is None:
        _CIRCUITS = load_fixtures("quant", label="A7 quantifiers")
    return _CIRCUITS


def _case(circuit: dict, assignment: dict) -> dict:
    """An export-shaped eval case for one assignment of one circuit."""
    return {
        "name": circuit["name"],
        "decls": circuit["decls"],
        "ops": circuit["ops"],
        "state0": assignment["state0"],
        "expected": assignment["expected"],
    }


def _decode(circuit: dict, wires: dict) -> str:
    if circuit["encoding"] == "k3":
        return K3_DECODE[float(wires["q_out"])]
    return BELNAP_DECODE[(float(wires["q_for"]), float(wires["q_against"]))]


class _ParityMixin:
    def check(self, circuit: dict, assignment: dict, snap: dict) -> None:
        label = f"{circuit['name']}: {assignment['state0']['tables']}"
        self.assertTrue(states_equal(snap, assignment["expected"]), msg=label)
        got = _decode(circuit, snap["wires"])
        self.assertEqual(got, assignment["reference"], msg=label)
        if "stated" in assignment:
            self.assertEqual(got, assignment["stated"], msg=label)


@unittest.skipUnless(HAVE_FIXTURES, "swipl (or a cached quant.jsonl) required")
class TestQuantifierDump(unittest.TestCase):
    """The dump itself: coverage, and Prolog circuit = reference fold."""

    def test_coverage(self):
        circuits = _circuits()
        groups = Counter(c["group"] for c in circuits)
        self.assertEqual(
            set(groups), {"exhaustive", "single_atom", "conflicts", "fixture", "deep"}
        )
        encodings = {c["encoding"] for c in circuits}
        self.assertEqual(encodings, {"k3", "belnap"})
        self.assertEqual({c["quant"] for c in circuits}, {"forall", "exists"})
        # Deep trees really are deep: 128 members is 7 layers.
        self.assertEqual(max(c["depth"] for c in circuits), 7)
        # Belnap conflict inputs reach the "both" answer.
        refs = {
            a["reference"]
            for c in circuits
            if c["group"] == "conflicts"
            for a in c["assignments"]
        }
        self.assertEqual(refs, {"true", "false", "unknown", "both"})

    def test_prolog_circuit_matches_reference(self):
        for c in _circuits():
            for a in c["assignments"]:
                self.assertEqual(a["circuit"], a["reference"], msg=c["name"])
                self.assertEqual(a["expected"]["status"], "ok", msg=c["name"])


@unittest.skipUnless(HAVE_NUMPY and HAVE_FIXTURES, "numpy+swipl required")
class TestQuantifierNumpy(_ParityMixin, unittest.TestCase):
    def test_every_assignment(self):
        backend = NumpyBackend()
        n = 0
        for c in _circuits():
            for a in c["assignments"]:
                got = evaluate_circuit(_case(c, a), backend=backend)
                self.check(c, a, got.snapshot(backend))
                n += 1
        self.assertGreater(n, 20000)


@unittest.skipUnless(HAVE_JAX and HAVE_FIXTURES, "jax+swipl required")
class TestQuantifierJaxEager(_ParityMixin, unittest.TestCase):
    def test_eager(self):
        backend = JaxBackend()
        for c in _circuits():
            every = c["group"] == "fixture" or c["n"] <= 2
            picked = c["assignments"] if every else c["assignments"][:2]
            for a in picked:
                got = evaluate_circuit(_case(c, a), backend=backend)
                self.check(c, a, got.snapshot(backend))


@unittest.skipUnless(HAVE_JAX and HAVE_FIXTURES, "jax+swipl required")
class TestQuantifierJaxWholeJit(_ParityMixin, unittest.TestCase):
    def test_compile_once_run_every_assignment(self):
        n = 0
        for c in _circuits():
            first = c["assignments"][0]
            eng = compile_whole_circuit(_case(c, first))
            for a in c["assignments"]:
                self.check(c, a, eng.run_state0(a["state0"]))
                n += 1
        self.assertGreater(n, 20000)

    def test_run_state0_rejects_other_shape(self):
        c = next(c for c in _circuits() if c["n"] == 3)
        other = next(
            x for x in _circuits() if x["n"] == 2 and x["encoding"] == c["encoding"]
        )
        eng = compile_whole_circuit(_case(c, c["assignments"][0]))
        with self.assertRaises(ValueError):
            eng.run_state0(other["assignments"][0]["state0"])

    def _k3_circuit(self):
        return next(
            c
            for c in _circuits()
            if c["group"] == "exhaustive" and c["encoding"] == "k3" and c["n"] == 3
        )

    def test_run_state0_pins_compiled_schema(self):
        # The shape check uses the schema snapshotted at compile time, not
        # the caller's dict: growing a table there after compile must not
        # let a reshaped state0 through, nor change what run() evaluates.
        c = self._k3_circuit()
        a = c["assignments"][-1]
        case = copy.deepcopy(_case(c, a))
        eng = compile_whole_circuit(case)
        table = next(iter(case["state0"]["tables"]))
        case["state0"]["tables"][table].append(0)
        case["state0"]["wires"]["extra"] = 0
        self.assertTrue(states_equal(eng.run(), a["expected"]))
        with self.assertRaises(ValueError):
            eng.run_state0(case["state0"])
        self.check(c, a, eng.run_state0(a["state0"]))

    def test_run_state0_rejects_non_exact_value(self):
        # Same shape, but a value off the exact-integer grid.
        c = self._k3_circuit()
        eng = compile_whole_circuit(_case(c, c["assignments"][0]))
        for bad in (0.5, 2**24 + 1):
            state0 = copy.deepcopy(c["assignments"][0]["state0"])
            table = next(iter(state0["tables"]))
            state0["tables"][table][0] = bad
            with self.assertRaises(ValueError, msg=repr(bad)):
                eng.run_state0(state0)


if __name__ == "__main__":
    unittest.main()
