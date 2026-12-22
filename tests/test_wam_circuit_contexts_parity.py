#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""NumPy and JAX parity for the A7 context-gating circuits (``wam_circuit_contexts``).

Dumped by ``tests/wam_circuit_contexts_parity_dump.pl``: the per-context
circuit (every cell pair on one context with two rule rows, and seeded
random tables), the route by a context-id wire (every id in range, plus
out-of-range ids that must be incomplete), the margin pick (every score
list in [-2, 2]^C for C = 1..3, and the ends of the score grid), and the
pick + route inference circuit (random tables, the flying penguin and the
mistaken witness).

Every backend run must match the Prolog exact evaluator's final state and
decode to the reference answer (``context_ref/3`` or
``context_pick_ref/3``, computed without the circuit). Backends: NumPy,
JAX eager and whole-circuit ``jax.jit``, all on CPU. Skips cleanly when
swipl, numpy or jax is missing.

Usage (from repo root):
  python3 -m unittest tests.test_wam_circuit_contexts_parity -v
"""

from __future__ import annotations

import shutil
import sys
import unittest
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

_cached = cache_path("contexts")
HAVE_FIXTURES = shutil.which("swipl") is not None or (
    _cached is not None and _cached.is_file()
)

if HAVE_NUMPY:
    from wam_circuit_py.evaluator import evaluate_circuit, states_equal
    from wam_circuit_py.numpy_backend import NumpyBackend

if HAVE_JAX:
    from wam_circuit_py.jax_backend import JaxBackend
    from wam_circuit_py.jax_circuit_jit import compile_whole_circuit

BELNAP = {(1, 0): "true", (0, 1): "false", (0, 0): "unknown", (1, 1): "both"}

_CIRCUITS = None


def _circuits() -> list:
    global _CIRCUITS
    if _CIRCUITS is None:
        _CIRCUITS = load_fixtures("contexts", label="A7 contexts")
    return _CIRCUITS


def _case(circuit: dict, assignment: dict) -> dict:
    return {
        "name": circuit["name"],
        "decls": circuit["decls"],
        "ops": circuit["ops"],
        "state0": assignment["state0"],
        "expected": assignment["expected"],
    }


def _bit(w: dict, name: str) -> int:
    v = float(w[name])
    assert v in (0.0, 1.0), (name, v)
    return int(v)


def _answer(w: dict, f: str, a: str, h: str, hc: str, sc: str) -> str:
    truth = BELNAP[(_bit(w, f), _bit(w, a))]
    if _bit(w, hc):
        basis = "hard_conflict"
    elif _bit(w, h):
        basis = "hard"
    elif _bit(w, sc):
        basis = "soft_conflict"
    elif truth == "unknown":
        basis = "none"
    else:
        basis = "soft"
    return f"{truth}/{basis}"


def _pick(w: dict) -> str:
    if _bit(w, "cx_picked"):
        return f"picked({int(float(w['cx_id']))})"
    assert float(w["cx_id"]) == 0.0
    return "report"


def _decode(circuit: dict, state: dict):
    w = state["wires"]
    kind = circuit["kind"]
    if kind == "all":
        return [
            _answer(w, f"cx_for_{c}", f"cx_against_{c}", f"cx_hard_{c}",
                    f"cx_hard_conflict_{c}", f"cx_soft_conflict_{c}")
            for c in range(circuit["contexts"])
        ]
    if kind == "route":
        if state["status"] != "ok":
            return state["status"]
        return _answer(w, "rt_for", "rt_against", "rt_hard",
                       "rt_hard_conflict", "rt_soft_conflict")
    if kind == "pick":
        return _pick(w)
    return {"pick": _pick(w), "answer": BELNAP[(_bit(w, "ans_for"), _bit(w, "ans_against"))]}


class _Mixin:
    def check(self, circuit: dict, assignment: dict, snap: dict) -> None:
        label = circuit["name"]
        self.assertTrue(states_equal(snap, assignment["expected"]), msg=label)
        self.assertEqual(_decode(circuit, snap), assignment["reference"], msg=label)


@unittest.skipUnless(HAVE_FIXTURES, "swipl (or a cached contexts.jsonl) required")
class TestContextsDump(unittest.TestCase):
    def test_coverage(self):
        cs = _circuits()
        kinds = {c["kind"] for c in cs}
        self.assertEqual(kinds, {"all", "route", "pick", "infer"})
        exh = next(c for c in cs if c["name"] == "all_exhaustive_1x2")
        self.assertEqual(len(exh["assignments"]), 256)
        answers = {r for c in cs if c["kind"] == "all" for a in c["assignments"]
                   for r in a["reference"]}
        self.assertEqual(answers, {"true/hard", "false/hard", "both/hard_conflict",
                                   "true/soft", "false/soft", "both/soft_conflict",
                                   "unknown/none"})
        routes = [a["reference"] for c in cs if c["kind"] == "route" for a in c["assignments"]]
        self.assertIn("incomplete", routes)
        self.assertTrue(any(r != "incomplete" for r in routes))
        picks = {a["reference"] for c in cs if c["kind"] == "pick" for a in c["assignments"]}
        self.assertTrue({"report", "picked(0)", "picked(1)", "picked(2)"} <= picks)
        penguin = next(c for c in cs if c["name"] == "infer_penguin")
        self.assertEqual([a["reference"] for a in penguin["assignments"]],
                         [{"pick": "picked(1)", "answer": "true"},
                          {"pick": "picked(0)", "answer": "false"},
                          {"pick": "report", "answer": "unknown"},
                          {"pick": "picked(2)", "answer": "both"}])

    def test_prolog_state_matches_reference(self):
        # The Prolog circuit itself decodes to the reference answer.
        for c in _circuits():
            for a in c["assignments"]:
                if c["kind"] != "route":
                    self.assertEqual(a["expected"]["status"], "ok", msg=c["name"])
                self.assertEqual(_decode(c, a["expected"]), a["reference"], msg=c["name"])


@unittest.skipUnless(HAVE_NUMPY and HAVE_FIXTURES, "numpy+swipl required")
class TestContextsNumpy(_Mixin, unittest.TestCase):
    def test_every_assignment(self):
        backend = NumpyBackend()
        for c in _circuits():
            for a in c["assignments"]:
                got = evaluate_circuit(_case(c, a), backend=backend)
                self.check(c, a, got.snapshot(backend))


@unittest.skipUnless(HAVE_JAX and HAVE_FIXTURES, "jax+swipl required")
class TestContextsJaxEager(_Mixin, unittest.TestCase):
    def test_every_assignment(self):
        backend = JaxBackend()
        for c in _circuits():
            for a in c["assignments"]:
                got = evaluate_circuit(_case(c, a), backend=backend)
                self.check(c, a, got.snapshot(backend))


@unittest.skipUnless(HAVE_JAX and HAVE_FIXTURES, "jax+swipl required")
class TestContextsJaxWholeJit(_Mixin, unittest.TestCase):
    def test_compile_once_run_every_assignment(self):
        # Every context circuit declares state tables, so each compiles once
        # and runs all its assignments, out-of-range route ids included.
        for c in _circuits():
            eng = compile_whole_circuit(_case(c, c["assignments"][0]))
            for a in c["assignments"]:
                self.check(c, a, eng.run_state0(a["state0"]))


if __name__ == "__main__":
    unittest.main()
