#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Exact NumPy per-step parity against the Prolog M2a step runner.

Loads JSONL fixtures from tests/wam_circuit_numpy_step_parity_dump.pl and
compares status, control wires (p, done, fail, incomplete), bindings, and
every table after EVERY step against the Prolog expected_trace.

Coverage: successful steps, failure, incomplete (state sticky / unchanged
writes), absorbing halt on entry, same/2 + M1 facts in step mode, seeded
random programs including exact K and K+1 REF chains at deref_k 4 and 8.

Locally skips cleanly when numpy is unavailable. CI installs numpy in the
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
DUMP_PL = REPO_ROOT / "tests" / "wam_circuit_numpy_step_parity_dump.pl"

sys.path.insert(0, str(TARGETS))

try:
    import numpy as np  # noqa: F401

    HAVE_NUMPY = True
except ImportError:
    HAVE_NUMPY = False

if HAVE_NUMPY:
    from wam_circuit_py.evaluator import evaluate_steps, states_equal
    from wam_circuit_py.numpy_backend import NumpyBackend


def _dump_fixtures() -> list:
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
            "step fixture dump failed\n"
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
        raise RuntimeError("step fixture dump produced no cases")
    return cases


def _wire(state: dict, name: str) -> float:
    return float(state["wires"][name])


@unittest.skipUnless(
    HAVE_NUMPY, "numpy not installed; skipping Circuit IR NumPy step parity"
)
class TestWamCircuitNumpyStepParity(unittest.TestCase):
    """Per-step exact parity: NumPy trace == Prolog expected_trace."""

    cases = None
    backend = None
    per_step_comparisons = 0

    @classmethod
    def setUpClass(cls):
        cls.cases = _dump_fixtures()
        cls.backend = NumpyBackend()
        names = [c["name"] for c in cls.cases]
        if not any(n.startswith("step_success_") for n in names):
            raise AssertionError("missing successful step fixtures")
        if not any(n.startswith("step_fail_") for n in names):
            raise AssertionError("missing failure fixtures")
        if not any(n.startswith("step_absorbing_halt_") for n in names):
            raise AssertionError("missing absorbing-halt fixtures")
        if not any(n.startswith("step_prog_") for n in names):
            raise AssertionError("missing same/2 / M1 program fixtures")
        if not any(n.startswith("step_deref_k_4_") for n in names):
            raise AssertionError("missing deref_k=4 REF-chain fixtures")
        if not any(n.startswith("step_deref_k_8_") for n in names):
            raise AssertionError("missing deref_k=8 REF-chain fixtures")
        rand4 = [n for n in names if n.startswith("step_random_k4_")]
        rand8 = [n for n in names if n.startswith("step_random_k8_")]
        if len(rand4) != 80:
            raise AssertionError(f"expected 80 random k=4 trials, got {len(rand4)}")
        if len(rand8) != 80:
            raise AssertionError(f"expected 80 random k=8 trials, got {len(rand8)}")
        cls.random_trials_k4 = len(rand4)
        cls.random_trials_k8 = len(rand8)

    def test_all_step_fixtures_per_step_parity(self):
        comparisons = 0
        for case in self.cases:
            name = case["name"]
            with self.subTest(name=name):
                self.assertEqual(case.get("mode"), "step")
                self.assertIn("code_op", case["state0"]["tables"])
                self.assertIn("p", case["state0"]["wires"])
                self.assertIn("done", case["state0"]["wires"])
                decl_names = {t["name"] for t in case["decls"]["tables"]}
                self.assertIn("code_op", decl_names)
                wire_decl = {w["name"] for w in case["decls"]["wires"]}
                self.assertIn("p", wire_decl)
                self.assertIn("done", wire_decl)

                trace, final = evaluate_steps(case, backend=self.backend)
                expected_trace = case["expected_trace"]
                self.assertEqual(
                    len(trace),
                    len(expected_trace),
                    f"{name}: trace length {len(trace)} != {len(expected_trace)}",
                )
                for i, (got_state, exp) in enumerate(zip(trace, expected_trace)):
                    got = got_state.snapshot(self.backend)
                    comparisons += 1
                    if not states_equal(got, exp):
                        self.fail(
                            f"parity mismatch for {name} after step {i + 1}\n"
                            f"actual={json.dumps(got, sort_keys=True)}\n"
                            f"expected={json.dumps(exp, sort_keys=True)}"
                        )
                    # Explicit control + binding surface (also covered by
                    # states_equal over all tables/wires).
                    for key in ("p", "done", "fail", "incomplete"):
                        self.assertEqual(
                            _wire(got, key),
                            _wire(exp, key),
                            f"{name} step {i + 1} wire {key}",
                        )
                    self.assertEqual(got["status"], exp["status"])
                    for table in (
                        "heap_tag",
                        "heap_val",
                        "reg_tag",
                        "reg_val",
                        "code_op",
                        "code_a1",
                        "code_a2",
                    ):
                        self.assertEqual(
                            got["tables"][table],
                            exp["tables"][table],
                            f"{name} step {i + 1} table {table}",
                        )

                final_snap = final.snapshot(self.backend)
                if not states_equal(final_snap, case["expected"]):
                    self.fail(
                        f"final parity mismatch for {name}\n"
                        f"actual={json.dumps(final_snap, sort_keys=True)}\n"
                        f"expected={json.dumps(case['expected'], sort_keys=True)}"
                    )

        type(self).per_step_comparisons = comparisons
        # Deterministic + program + 160 random cases (multi-step when live).
        self.assertGreaterEqual(comparisons, 80)

    def test_absorbing_halt_leaves_tables_and_control_unchanged(self):
        for case in self.cases:
            if not case["name"].startswith("step_absorbing_halt_"):
                continue
            with self.subTest(name=case["name"]):
                s0 = case["state0"]
                exp = case["expected"]
                self.assertEqual(len(case["expected_trace"]), 0)
                for table, vals in s0["tables"].items():
                    self.assertEqual(exp["tables"][table], vals)
                for wire, val in s0["wires"].items():
                    self.assertEqual(float(exp["wires"][wire]), float(val))
                # Status is latched to the halt reason.
                if float(s0["wires"]["fail"]) == 1.0:
                    self.assertEqual(exp["status"], "fail")
                elif float(s0["wires"]["incomplete"]) == 1.0:
                    self.assertEqual(exp["status"], "incomplete")
                else:
                    self.assertEqual(exp["status"], "ok")
                    self.assertEqual(float(exp["wires"]["done"]), 1.0)

    def test_incomplete_deref_past_k_does_not_bind(self):
        for case in self.cases:
            if "hops_" not in case["name"] or not case["name"].endswith(
                "_incomplete"
            ):
                continue
            with self.subTest(name=case["name"]):
                self.assertTrue(case["expected_trace"])
                first = case["expected_trace"][0]
                self.assertEqual(first["status"], "incomplete")
                self.assertEqual(float(first["wires"]["incomplete"]), 1.0)
                # Unbound chain head must not become CON (no bind on incomplete).
                self.assertEqual(float(first["tables"]["heap_tag"][0]), 0.0)

    def test_fixture_counts_reported(self):
        # Anchors the report numbers: 80 trials per deref_k.
        self.assertEqual(self.random_trials_k4, 80)
        self.assertEqual(self.random_trials_k8, 80)
        n_det = sum(
            1
            for c in self.cases
            if not c["name"].startswith("step_random_")
            and not c["name"].startswith("step_prog_")
        )
        n_prog = sum(1 for c in self.cases if c["name"].startswith("step_prog_"))
        self.assertGreaterEqual(n_det, 10)
        self.assertEqual(n_prog, 11)


if __name__ == "__main__":
    if not HAVE_NUMPY:
        print("SKIP: numpy not installed", file=sys.stderr)
        sys.exit(0)
    unittest.main(verbosity=2)
