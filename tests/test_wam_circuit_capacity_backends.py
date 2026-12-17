#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Backend full-state parity for 1/2/4/8-tick serial capacity cases.

Loads JSONL from tests/wam_circuit_capacity_dump.pl and checks NumPy,
JAX and PyTorch (when installed), and Handwired JS (when node is
available) against the Prolog oracle embedded as ``expected``.

Optional / local — not added as a new required CI step. Skips cleanly
when a backend dependency is missing.

Usage (from repo root):
  python3 -m unittest tests.test_wam_circuit_capacity_backends -v
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
TARGETS = REPO_ROOT / "src" / "unifyweaver" / "targets"
DUMP_PL = REPO_ROOT / "tests" / "wam_circuit_capacity_dump.pl"

sys.path.insert(0, str(TARGETS))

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

try:
    import torch  # noqa: F401

    HAVE_TORCH = True
except ImportError:
    HAVE_TORCH = False

HAVE_NODE = shutil.which("node") is not None
HAVE_SWIPL = shutil.which("swipl") is not None

if HAVE_NUMPY:
    from wam_circuit_py.evaluator import evaluate_circuit, states_equal
    from wam_circuit_py.numpy_backend import NumpyBackend

if HAVE_TORCH:
    import os as _os

    from wam_circuit_py.evaluator import evaluate_circuit as torch_evaluate_circuit
    from wam_circuit_py.evaluator import states_equal as torch_states_equal
    from wam_circuit_py.torch_backend import TorchBackend
    from wam_circuit_py.torch_circuit import evaluate_circuit_torch

    TORCH_DEVICE = _os.environ.get("WAM_CIRCUIT_TORCH_DEVICE", "cpu")

if HAVE_JAX:
    from wam_circuit_py.evaluator import evaluate_circuit as jax_evaluate_circuit
    from wam_circuit_py.evaluator import states_equal as jax_states_equal
    from wam_circuit_py.jax_backend import JaxBackend
    from wam_circuit_py.jax_circuit_jit import parity_whole_circuit


def _dump_cases() -> list:
    if not HAVE_SWIPL:
        raise unittest.SkipTest("swipl not available")
    proc = subprocess.run(
        ["swipl", "-q", "-g", "main", "-t", "halt", str(DUMP_PL)],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"capacity dump failed ({proc.returncode}):\n{proc.stderr[-4000:]}"
        )
    cases = []
    for line in proc.stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        cases.append(json.loads(line))
    if not cases:
        raise RuntimeError("capacity dump produced no cases")
    return cases


def _handwired_eval(case: dict) -> dict:
    """Evaluate one export case via Handwired JS ExactBuilder."""
    eval_mjs = REPO_ROOT / "scripts" / "wam_circuit_capacity_handwired_eval.mjs"
    with tempfile.TemporaryDirectory() as td:
        case_path = Path(td) / "case.json"
        case_path.write_text(json.dumps(case), encoding="utf-8")
        proc = subprocess.run(
            ["node", str(eval_mjs), str(case_path)],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"handwired eval failed for {case.get('name')}:\n{proc.stderr[-2000:]}"
            )
        return json.loads(proc.stdout)


@unittest.skipUnless(HAVE_NUMPY and HAVE_SWIPL, "numpy+swipl required")
class TestCapacitySerialNumpy(unittest.TestCase):
    cases = None
    backend = None

    @classmethod
    def setUpClass(cls):
        cls.cases = _dump_cases()
        cls.backend = NumpyBackend()

    def test_numpy_full_state_parity(self):
        for case in self.cases:
            with self.subTest(name=case["name"]):
                got = evaluate_circuit(case, backend=self.backend)
                self.assertTrue(
                    states_equal(got.snapshot(self.backend), case["expected"]),
                    msg=case["name"],
                )
                self.assertEqual(case.get("bundling"), "unsupported")
                self.assertIn(int(case["budget"]), (1, 2, 4, 8))


@unittest.skipUnless(HAVE_JAX and HAVE_SWIPL, "jax+swipl required")
class TestCapacitySerialJax(unittest.TestCase):
    cases = None
    backend = None

    @classmethod
    def setUpClass(cls):
        # Reuse dump when NumPy class already ran in the same process.
        cls.cases = _dump_cases()
        cls.backend = JaxBackend()

    def test_jax_full_state_parity(self):
        for case in self.cases:
            with self.subTest(name=case["name"]):
                got = jax_evaluate_circuit(case, backend=self.backend)
                self.assertTrue(
                    jax_states_equal(got.snapshot(self.backend), case["expected"]),
                    msg=case["name"],
                )

    def test_jax_whole_circuit_jit_full_state_parity(self):
        """Whole-circuit jax.jit parity at budgets 1/2/4/8 (primary cases).

        Opt-in: set ``WAM_CIRCUIT_WHOLE_JIT_PARITY=1``. Compile is expensive
        (tens of minutes for budget-8); the capacity benchmark script also
        asserts this parity when regenerating
        ``benchmarks/wam_circuit_capacity_1_2_4_8.md``.
        """
        import os

        if os.environ.get("WAM_CIRCUIT_WHOLE_JIT_PARITY") != "1":
            self.skipTest(
                "set WAM_CIRCUIT_WHOLE_JIT_PARITY=1 to run whole-circuit "
                "JIT parity (slow; also covered by capacity benchmark)"
            )
        primary = [
            c
            for c in self.cases
            if "_serial_" in c["name"]
            and not c["name"].startswith(("early_halt", "guard_reject"))
            and int(c["budget"]) in (1, 2, 4, 8)
        ]
        self.assertEqual(len(primary), 12, msg="expected 3 workloads × 4 budgets")
        for case in primary:
            with self.subTest(name=case["name"]):
                self.assertTrue(
                    parity_whole_circuit(case),
                    msg=f"whole-circuit JIT mismatch: {case['name']}",
                )


@unittest.skipUnless(HAVE_TORCH and HAVE_SWIPL, "torch+swipl required")
class TestCapacitySerialTorch(unittest.TestCase):
    """PyTorch eager and whole-circuit device pass at budgets 1/2/4/8.

    ``WAM_CIRCUIT_TORCH_DEVICE=cuda`` runs both on a GPU.
    """

    cases = None
    backend = None

    @classmethod
    def setUpClass(cls):
        cls.cases = _dump_cases()
        cls.backend = TorchBackend(device=TORCH_DEVICE)

    def test_torch_eager_full_state_parity(self):
        for case in self.cases:
            with self.subTest(name=case["name"]):
                got = torch_evaluate_circuit(case, backend=self.backend)
                self.assertTrue(
                    torch_states_equal(got.snapshot(self.backend), case["expected"]),
                    msg=case["name"],
                )

    def test_torch_whole_circuit_full_state_parity(self):
        for case in self.cases:
            with self.subTest(name=case["name"]):
                got = evaluate_circuit_torch(case, device=TORCH_DEVICE)
                self.assertTrue(
                    torch_states_equal(got, case["expected"]), msg=case["name"]
                )


@unittest.skipUnless(HAVE_NODE and HAVE_SWIPL, "node+swipl required")
class TestCapacitySerialHandwired(unittest.TestCase):
    cases = None

    @classmethod
    def setUpClass(cls):
        cls.cases = _dump_cases()

    def test_handwired_full_state_parity(self):
        # Handwired compile of large serial-8 circuits is slow; still required
        # for parity coverage of every dumped budget.
        for case in self.cases:
            with self.subTest(name=case["name"]):
                result = _handwired_eval(case)
                self.assertTrue(result["ok"], msg=case["name"])


if __name__ == "__main__":
    unittest.main()
