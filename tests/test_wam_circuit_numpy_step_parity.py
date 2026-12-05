#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Exact NumPy per-step parity against the Prolog M2a step runner.

Loads JSONL fixtures from tests/wam_circuit_numpy_step_parity_dump.pl and
compares status, control wires (p, done, fail, incomplete), bindings, and
every table after EVERY step against the Prolog expected_trace.

Halted-on-entry cases also compare evaluate_ops (runner bypass) against
Prolog cir_eval_compiled via expected_direct — the compiled circuit has
no early return.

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
    from wam_circuit_py.evaluator import (
        evaluate_ops,
        evaluate_steps,
        load_circuit_state,
        states_equal,
        step_halted,
    )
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


def _state0_halted(case: dict) -> bool:
    w = case["state0"]["wires"]
    return (
        float(w["fail"]) == 1.0
        or float(w["incomplete"]) == 1.0
        or float(w.get("done", 0.0)) == 1.0
    )


@unittest.skipUnless(
    HAVE_NUMPY, "numpy not installed; skipping Circuit IR NumPy step parity"
)
class TestWamCircuitNumpyStepParity(unittest.TestCase):
    """Per-step exact parity: NumPy trace == Prolog expected_trace."""

    cases = None
    backend = None
    per_step_comparisons = 0
    direct_eval_halted_comparisons = 0
    random_stepped_k4 = 0
    random_stepped_k8 = 0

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
        rand4 = [c for c in cls.cases if c["name"].startswith("step_random_k4_")]
        rand8 = [c for c in cls.cases if c["name"].startswith("step_random_k8_")]
        if len(rand4) != 80:
            raise AssertionError(f"expected 80 random k=4 trials, got {len(rand4)}")
        if len(rand8) != 80:
            raise AssertionError(f"expected 80 random k=8 trials, got {len(rand8)}")
        cls.random_trials_k4 = len(rand4)
        cls.random_trials_k8 = len(rand8)
        # Most random trials should be live (halted ~1/4).
        live4 = sum(1 for c in rand4 if not _state0_halted(c))
        live8 = sum(1 for c in rand8 if not _state0_halted(c))
        if live4 < 40:
            raise AssertionError(
                f"expected most k=4 random trials live, got live={live4}/80"
            )
        if live8 < 40:
            raise AssertionError(
                f"expected most k=8 random trials live, got live={live8}/80"
            )
        halted = [c for c in cls.cases if _state0_halted(c)]
        if not all("expected_direct" in c for c in halted):
            raise AssertionError(
                "halted-on-entry cases must export expected_direct "
                "(cir_eval_compiled bypass)"
            )

    def test_all_step_fixtures_per_step_parity(self):
        comparisons = 0
        stepped_k4 = 0
        stepped_k8 = 0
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
                if name.startswith("step_random_k4_") and len(trace) >= 1:
                    stepped_k4 += 1
                if name.startswith("step_random_k8_") and len(trace) >= 1:
                    stepped_k8 += 1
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
        type(self).random_stepped_k4 = stepped_k4
        type(self).random_stepped_k8 = stepped_k8
        # Deterministic + program + mostly-live random cases.
        self.assertGreaterEqual(comparisons, 80)
        self.assertGreaterEqual(stepped_k4, 40)
        self.assertGreaterEqual(stepped_k8, 40)

    def test_halted_on_entry_direct_eval_parity(self):
        """Bypass both runners: evaluate_ops vs Prolog cir_eval_compiled."""
        comparisons = 0
        for case in self.cases:
            if not _state0_halted(case):
                continue
            name = case["name"]
            with self.subTest(name=name):
                self.assertIn("expected_direct", case)
                self.assertEqual(
                    len(case["expected_trace"]),
                    0,
                    f"{name}: runner should not step a halted entry",
                )
                state0 = load_circuit_state(case, backend=self.backend)
                self.assertTrue(step_halted(self.backend, state0))
                got_state = evaluate_ops(
                    case["ops"], state0, backend=self.backend
                )
                got = got_state.snapshot(self.backend)
                exp = case["expected_direct"]
                comparisons += 1
                if not states_equal(got, exp):
                    self.fail(
                        f"direct-eval parity mismatch for halted {name}\n"
                        f"actual={json.dumps(got, sort_keys=True)}\n"
                        f"expected={json.dumps(exp, sort_keys=True)}"
                    )
                for key in ("p", "done", "fail", "incomplete"):
                    self.assertEqual(
                        _wire(got, key),
                        _wire(exp, key),
                        f"{name} direct-eval wire {key}",
                    )
                self.assertEqual(got["status"], exp["status"])
                for table, vals in exp["tables"].items():
                    self.assertEqual(
                        got["tables"][table],
                        vals,
                        f"{name} direct-eval table {table}",
                    )
        type(self).direct_eval_halted_comparisons = comparisons
        # Deterministic absorbing fixtures + ~1/4 of 160 random trials.
        self.assertGreaterEqual(comparisons, 4)

    def test_absorbing_halt_direct_eval_matches_and_unchanged(self):
        for case in self.cases:
            if not case["name"].startswith("step_absorbing_halt_"):
                continue
            with self.subTest(name=case["name"]):
                s0 = case["state0"]
                self.assertIn("expected_direct", case)
                exp = case["expected_direct"]
                state0 = load_circuit_state(case, backend=self.backend)
                got = evaluate_ops(
                    case["ops"], state0, backend=self.backend
                ).snapshot(self.backend)
                self.assertTrue(states_equal(got, exp))
                # Direct eval of the compiled circuit must leave tables and
                # control wires unchanged when already halted on entry.
                for table, vals in s0["tables"].items():
                    self.assertEqual(got["tables"][table], vals)
                for wire, val in s0["wires"].items():
                    self.assertEqual(float(got["wires"][wire]), float(val))
                if float(s0["wires"]["fail"]) == 1.0:
                    self.assertEqual(got["status"], "fail")
                elif float(s0["wires"]["incomplete"]) == 1.0:
                    self.assertEqual(got["status"], "incomplete")
                else:
                    self.assertEqual(got["status"], "ok")
                    self.assertEqual(float(got["wires"]["done"]), 1.0)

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
