#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""NumPy and JAX parity for the A7 gate circuits (``wam_circuit_gates``).

Dumped by ``tests/wam_circuit_gates_parity_dump.pl``: the two-channel
connectives on every Belnap input, the staged hard-then-soft gate on all
16 hard/soft pairs, and the keep mask on an empty table, on one table
holding all 16 pairs (zero and negative scores included), and on seeded
random tables of 3, 17 and 64 candidates.

Every backend run must match the Prolog exact evaluator's final state and
decode to the reference answer (``gate_ref/3`` or ``connective_ref/4``,
computed without the circuit). Backends: NumPy, JAX eager and
whole-circuit ``jax.jit`` (keep-mask circuits, which need state
tables), all on CPU. Skips cleanly when swipl, numpy or
jax is missing.

Usage (from repo root):
  python3 -m unittest tests.test_wam_circuit_gates_parity -v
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

_cached = cache_path("gates")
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
        _CIRCUITS = load_fixtures("gates", label="A7 gates")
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


def _decode(circuit: dict, w: dict):
    kind = circuit["kind"]
    if kind == "connective":
        return BELNAP[(_bit(w, "fo"), _bit(w, "ao"))]
    if kind == "gate":
        if _bit(w, "g_show"):
            action = "show"
        elif _bit(w, "g_keep"):
            action = "keep"
        else:
            action = "prune"
        if _bit(w, "g_hard_conflict"):
            basis = "hard_conflict"
        elif _bit(w, "g_soft_conflict"):
            basis = "soft_conflict"
        elif _bit(w, "h_for") or _bit(w, "h_against"):
            basis = "hard"
        elif action == "keep" and not _bit(w, "g_for"):
            basis = "unknown"
        else:
            basis = "soft"
        return f"{action}/{basis}"
    n = sum(1 for k in w if k.startswith("gs_") and k[3:].isdigit())
    return {
        "kept": int(float(w["kept"])),
        "shown": int(float(w["shown"])),
        "hard_conflicts": int(float(w["hard_conflicts"])),
        "soft_conflicts": int(float(w["soft_conflicts"])),
        "keep": [_bit(w, f"kp_{i}") for i in range(n)],
        "gated": [int(float(w[f"gs_{i}"])) for i in range(n)],
    }


class _Mixin:
    def check(self, circuit: dict, assignment: dict, snap: dict) -> None:
        label = circuit["name"]
        self.assertTrue(states_equal(snap, assignment["expected"]), msg=label)
        self.assertEqual(_decode(circuit, snap["wires"]), assignment["reference"], msg=label)


@unittest.skipUnless(HAVE_FIXTURES, "swipl (or a cached gates.jsonl) required")
class TestGatesDump(unittest.TestCase):
    def test_coverage(self):
        names = {c["name"] for c in _circuits()}
        self.assertTrue({"connective_and", "connective_or", "connective_not", "gate",
                         "mask_empty", "mask_all_pairs", "mask_random_64"} <= names)
        gate = next(c for c in _circuits() if c["name"] == "gate")
        self.assertEqual(len(gate["assignments"]), 16)
        refs = {a["reference"] for a in gate["assignments"]}
        self.assertEqual(refs, {"show/hard", "prune/hard", "keep/hard_conflict",
                                "show/soft", "prune/soft", "keep/unknown",
                                "keep/soft_conflict"})
        pairs = next(c for c in _circuits() if c["name"] == "mask_all_pairs")
        ref = pairs["assignments"][0]["reference"]
        self.assertIn(0, ref["gated"])
        self.assertTrue(any(g < 0 for g in ref["gated"]))

    def test_prolog_state_matches_reference(self):
        # The Prolog circuit itself decodes to the reference answer.
        for c in _circuits():
            for a in c["assignments"]:
                self.assertEqual(a["expected"]["status"], "ok", msg=c["name"])
                self.assertEqual(_decode(c, a["expected"]["wires"]), a["reference"],
                                 msg=c["name"])


@unittest.skipUnless(HAVE_NUMPY and HAVE_FIXTURES, "numpy+swipl required")
class TestGatesNumpy(_Mixin, unittest.TestCase):
    def test_every_assignment(self):
        backend = NumpyBackend()
        for c in _circuits():
            for a in c["assignments"]:
                got = evaluate_circuit(_case(c, a), backend=backend)
                self.check(c, a, got.snapshot(backend))


@unittest.skipUnless(HAVE_JAX and HAVE_FIXTURES, "jax+swipl required")
class TestGatesJaxEager(_Mixin, unittest.TestCase):
    def test_every_assignment(self):
        backend = JaxBackend()
        for c in _circuits():
            for a in c["assignments"]:
                got = evaluate_circuit(_case(c, a), backend=backend)
                self.check(c, a, got.snapshot(backend))


@unittest.skipUnless(HAVE_JAX and HAVE_FIXTURES, "jax+swipl required")
class TestGatesJaxWholeJit(_Mixin, unittest.TestCase):
    def test_compile_once_run_every_assignment(self):
        # The whole-circuit compiler needs at least one state table, so it
        # runs the keep-mask circuits, whose members each contain the full
        # staged gate; the table-free connective and single-gate circuits are
        # covered by NumPy and JAX eager above.
        masks = [c for c in _circuits() if c["kind"] == "keep_mask"]
        self.assertGreaterEqual(len(masks), 5)
        for c in masks:
            eng = compile_whole_circuit(_case(c, c["assignments"][0]))
            for a in c["assignments"]:
                self.check(c, a, eng.run_state0(a["state0"]))


if __name__ == "__main__":
    unittest.main()
