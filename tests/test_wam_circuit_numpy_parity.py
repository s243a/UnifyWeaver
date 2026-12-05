#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Exact NumPy parity against the Prolog Circuit IR evaluator (M1).

Loads JSONL fixtures dumped by tests/wam_circuit_numpy_parity_dump.pl and
checks that the NumPy evaluator's final state (all tables, all wires,
status) matches the Prolog expected state exactly.

Also pins the exact-mode FP32 integer contract (A4/A13) with native
reproductions of Case A (index near 0.5) and Case B (affine past 2^24).

Locally, skips cleanly when numpy is unavailable. CI installs numpy in the
Circuit IR step so the suite always runs there.
"""

from __future__ import annotations

import json
import subprocess
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
TARGETS = REPO_ROOT / "src" / "unifyweaver" / "targets"
DUMP_PL = REPO_ROOT / "tests" / "wam_circuit_numpy_parity_dump.pl"

sys.path.insert(0, str(TARGETS))

try:
    import numpy as np

    HAVE_NUMPY = True
except ImportError:
    HAVE_NUMPY = False

if HAVE_NUMPY:
    from wam_circuit_py.backend import FP32_EXACT_INT_MAX, check_exact_int
    from wam_circuit_py.evaluator import evaluate_circuit, states_equal
    from wam_circuit_py.numpy_backend import NumpyBackend


def _dump_fixtures() -> list:
    """Run the Prolog dumper and return parsed JSON objects."""
    cmd = [
        "swipl",
        "-q",
        "-g",
        "main",
        "-t",
        "halt",
        str(DUMP_PL),
    ]
    proc = subprocess.run(
        cmd,
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            "fixture dump failed\n"
            f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
        )
    cases = []
    for line_no, line in enumerate(proc.stdout.splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        try:
            cases.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise RuntimeError(
                f"bad JSON on dump line {line_no}: {exc}\n{line[:200]}"
            ) from exc
    if not cases:
        raise RuntimeError("fixture dump produced no cases")
    return cases


def _minimal_case(ops, tables=None):
    """Build a tiny export-shaped case for native contract tests."""
    heap = tables or {"heap_tag": [0, 0, 0, 0], "heap_val": [10, 20, 30, 40]}
    return {
        "name": "native",
        "decls": {
            "tables": [
                {"name": "heap_tag", "size": 4, "grid": [0, 3]},
                {"name": "heap_val", "size": 4, "grid": [0, 1_000_000]},
                {"name": "reg_tag", "size": 2, "grid": [0, 3]},
                {"name": "reg_val", "size": 2, "grid": [0, 1_000_000]},
            ],
            "wires": [
                {"name": "fail", "grid": [0, 1]},
                {"name": "incomplete", "grid": [0, 1]},
                {"name": "heap_top", "grid": [0, 4]},
                {"name": "struct_ptr", "grid": [0, 4]},
                {"name": "mode_read", "grid": [0, 1]},
            ],
        },
        "state0": {
            "tables": {
                **heap,
                "reg_tag": [0, 0],
                "reg_val": [0, 0],
            },
            "wires": {
                "fail": 0.0,
                "incomplete": 0.0,
                "heap_top": 0.0,
                "struct_ptr": 0.0,
                "mode_read": 1.0,
            },
            "status": "ok",
        },
        "ops": ops,
    }


@unittest.skipUnless(HAVE_NUMPY, "numpy not installed; skipping Circuit IR NumPy parity")
class TestWamCircuitNumpyParity(unittest.TestCase):
    """Exact parity: NumPy final state == Prolog expected for every M1 case."""

    cases = None
    backend = None

    @classmethod
    def setUpClass(cls):
        cls.cases = _dump_fixtures()
        cls.backend = NumpyBackend()
        if len(cls.cases) < 300:
            raise AssertionError(
                f"expected >=300 fixtures (M1 + randomized), got {len(cls.cases)}"
            )
        names = [c["name"] for c in cls.cases]
        if not any(n.startswith("index_read_") for n in names):
            raise AssertionError("missing M1 index_read fixtures")
        if not any(n.startswith("random_") for n in names):
            raise AssertionError("missing seeded randomized fixtures")

    def test_all_fixtures_exact_parity(self):
        for case in self.cases:
            name = case["name"]
            with self.subTest(name=name):
                state = evaluate_circuit(case, backend=self.backend)
                actual = state.snapshot(self.backend)
                expected = case["expected"]
                if not states_equal(actual, expected):
                    self.fail(
                        f"parity mismatch for {name}\n"
                        f"actual={json.dumps(actual, sort_keys=True)}\n"
                        f"expected={json.dumps(expected, sort_keys=True)}"
                    )

    def test_round_index_helper_matches_a3(self):
        # A3 smoothed-mode math (not claimed for exact-mode parity).
        b = self.backend
        self.assertEqual(b.floor_add_half(3.0), 3)
        self.assertEqual(b.floor_add_half(3.4), 3)
        self.assertEqual(b.floor_add_half(3.5), 4)
        self.assertEqual(b.floor_add_half(3.7), 4)
        self.assertEqual(b.floor_add_half(-0.4), 0)
        self.assertEqual(b.floor_add_half(-0.6), -1)

    def test_case_a_fp32_vs_fp64_divergence_and_exact_reject(self):
        # Native reproduction: nextafter(0.5, 0) rounds differently.
        x = np.nextafter(np.float32(0.5), np.float32(0.0))
        self.assertEqual(float(x), 0.4999999701976776)
        fp32_idx = int(np.floor(np.float32(x) + np.float32(0.5)))
        fp64_idx = int(np.floor(float(x) + 0.5))
        self.assertEqual(fp32_idx, 1)
        self.assertEqual(fp64_idx, 0)
        case = _minimal_case(
            [{"op": "index_read", "out": "out", "table": "heap_val", "index": float(x)}]
        )
        with self.assertRaises(ValueError) as ctx:
            evaluate_circuit(case, backend=self.backend)
        self.assertIn("fp32_exact_int", str(ctx.exception))

    def test_case_b_affine_overflow_rejected(self):
        max_i = FP32_EXACT_INT_MAX  # 2^24
        # FP32 LTR sum silently yields 0; exact mode must reject at 2^24+1.
        s = np.float32(0)
        for w in (max_i, 1, -max_i):
            s = np.float32(s + np.float32(w) * np.float32(1))
        self.assertEqual(float(s), 0.0)
        self.assertEqual(max_i + 1 + (-max_i), 1)
        case = _minimal_case(
            [
                {
                    "op": "affine",
                    "out": "out",
                    "bias": 0,
                    "terms": [
                        {"w": max_i, "x": 1},
                        {"w": 1, "x": 1},
                        {"w": -max_i, "x": 1},
                    ],
                }
            ]
        )
        with self.assertRaises(ValueError) as ctx:
            evaluate_circuit(case, backend=self.backend)
        self.assertIn("fp32_exact_int", str(ctx.exception))
        self.assertIn("16777217", str(ctx.exception))

    def test_eq_round_large_integer_is_exact(self):
        # float32(8388609) + 0.5 rounds to 8388610; exact mode compares the
        # validated integers directly.
        self.assertEqual(
            int(np.floor(np.float32(8388609) + np.float32(0.5))), 8388610
        )
        case = _minimal_case(
            [{"op": "boolean", "out": "out",
              "expr": {"op": "eq_round", "args": [8388609, 8388609]}}]
        )
        state = evaluate_circuit(case, backend=self.backend)
        self.assertEqual(float(state.env["out"]), 1.0)

    def test_param_literal_validated_before_cast(self):
        self.assertEqual(int(np.float32(16777217)), 16777216)
        case = _minimal_case(
            [{"op": "param", "out": "out", "init": 16777217, "frozen": True}]
        )
        with self.assertRaises(ValueError) as ctx:
            evaluate_circuit(case, backend=self.backend)
        self.assertIn("16777217", str(ctx.exception))

    def test_state_values_validated_before_cast(self):
        case = _minimal_case([])
        case["state0"]["tables"]["heap_val"] = [16777217, 0, 0, 0]
        with self.assertRaises(ValueError) as ctx:
            evaluate_circuit(case, backend=self.backend)
        self.assertIn("16777217", str(ctx.exception))

    def test_literal_operand_validated_before_cast(self):
        case = _minimal_case(
            [{"op": "affine", "out": "out", "bias": 0,
              "terms": [{"w": 1, "x": 16777217}]}]
        )
        with self.assertRaises(ValueError):
            evaluate_circuit(case, backend=self.backend)

    def test_exact_int_helper_bounds(self):
        self.assertEqual(check_exact_int(0, "t"), 0)
        self.assertEqual(check_exact_int(FP32_EXACT_INT_MAX, "t"), FP32_EXACT_INT_MAX)
        with self.assertRaises(ValueError):
            check_exact_int(0.5, "t")
        with self.assertRaises(ValueError):
            check_exact_int(FP32_EXACT_INT_MAX + 1, "t")


if __name__ == "__main__":
    if not HAVE_NUMPY:
        print("SKIP: numpy not installed", file=sys.stderr)
        sys.exit(0)
    unittest.main(verbosity=2)
