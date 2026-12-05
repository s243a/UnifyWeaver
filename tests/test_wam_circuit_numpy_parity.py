#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Exact NumPy parity against the Prolog Circuit IR evaluator (M1).

Loads JSONL fixtures dumped by tests/wam_circuit_numpy_parity_dump.pl and
checks that the NumPy evaluator's final state (all tables, all wires,
status) matches the Prolog expected state exactly.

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
    import numpy  # noqa: F401

    HAVE_NUMPY = True
except ImportError:
    HAVE_NUMPY = False

if HAVE_NUMPY:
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
        b = self.backend
        self.assertEqual(b.floor_add_half(3.0), 3)
        self.assertEqual(b.floor_add_half(3.4), 3)
        self.assertEqual(b.floor_add_half(3.5), 4)
        self.assertEqual(b.floor_add_half(3.7), 4)
        self.assertEqual(b.floor_add_half(-0.4), 0)
        self.assertEqual(b.floor_add_half(-0.6), -1)


if __name__ == "__main__":
    if not HAVE_NUMPY:
        print("SKIP: numpy not installed", file=sys.stderr)
        sys.exit(0)
    unittest.main(verbosity=2)
