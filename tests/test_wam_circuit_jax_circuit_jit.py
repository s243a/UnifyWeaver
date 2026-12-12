#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Whole-circuit jax.jit exact-mode regressions (scan interpreter)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
TARGETS = REPO_ROOT / "src" / "unifyweaver" / "targets"
sys.path.insert(0, str(TARGETS))

try:
    import jax  # noqa: F401
    import numpy as np

    HAVE_JAX = True
except ImportError:
    HAVE_JAX = False

if HAVE_JAX:
    from wam_circuit_py.backend import FP32_EXACT_INT_MAX
    from wam_circuit_py.jax_circuit_jit import evaluate_circuit_whole_jit


def _minimal_case(ops):
    return {
        "name": "exact_reg",
        "decls": {
            "tables": [
                {"name": "heap_val", "size": 2, "grid": [0, 1_000_000]},
            ],
            "wires": [
                {"name": "fail", "grid": [0, 1]},
                {"name": "incomplete", "grid": [0, 1]},
                {"name": "out", "grid": [0, 1_000_000]},
            ],
        },
        "state0": {
            "tables": {"heap_val": [0, 0]},
            "wires": {"fail": 0.0, "incomplete": 0.0, "out": 0.0},
            "status": "ok",
        },
        "ops": ops,
        "expected": {
            "tables": {"heap_val": [0.0, 0.0]},
            "wires": {"fail": 0.0, "incomplete": 0.0, "out": 0.0},
            "status": "ok",
        },
    }


@unittest.skipUnless(HAVE_JAX, "jax not installed")
class TestWholeCircuitJitExactInt(unittest.TestCase):
    def test_affine_two_pow_24_plus_one_rejected(self):
        """2^24 is representable; affine +1 must refuse (not round to 2^24)."""
        max_i = FP32_EXACT_INT_MAX
        # Float32 path silently rounds; exact path must raise.
        self.assertEqual(float(np.float32(max_i) + np.float32(1)), float(max_i))
        self.assertEqual(float(np.float64(max_i) + np.float64(1)), float(max_i + 1))

        case = _minimal_case(
            [
                {"op": "affine", "out": "x", "bias": max_i, "terms": []},
                {
                    "op": "affine",
                    "out": "out",
                    "bias": 1,
                    "terms": [{"w": 1, "x": "x"}],
                },
            ]
        )
        with self.assertRaises(ValueError) as ctx:
            evaluate_circuit_whole_jit(case)
        msg = str(ctx.exception)
        self.assertIn("fp32_exact_int", msg)
        self.assertIn("16777217", msg)

    def test_affine_at_exact_max_accepted(self):
        max_i = FP32_EXACT_INT_MAX
        case = _minimal_case(
            [{"op": "affine", "out": "out", "bias": max_i, "terms": []}]
        )
        snap = evaluate_circuit_whole_jit(case)
        self.assertEqual(float(snap["wires"]["out"]), float(max_i))


if __name__ == "__main__":
    unittest.main()
