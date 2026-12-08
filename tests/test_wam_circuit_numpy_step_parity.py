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
random programs including exact K and K+1 REF chains at deref_k 4 and 8,
plus MaxSteps 0/1/2 budget-trace aliasing regression against Prolog.

Locally skips cleanly when numpy is unavailable. CI installs numpy in the
Circuit IR step so the suite always runs there.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
TARGETS = REPO_ROOT / "src" / "unifyweaver" / "targets"
TESTS = REPO_ROOT / "tests"
DUMP_PL = REPO_ROOT / "tests" / "wam_circuit_numpy_step_parity_dump.pl"

sys.path.insert(0, str(TARGETS))
sys.path.insert(0, str(TESTS))

try:
    import numpy as np  # noqa: F401

    HAVE_NUMPY = True
except ImportError:
    HAVE_NUMPY = False

from wam_circuit_fixture_cache import load_fixtures, parse_jsonl  # noqa: E402

if HAVE_NUMPY:
    from wam_circuit_py.evaluator import (
        evaluate_ops,
        evaluate_steps,
        load_circuit_state,
        states_equal,
        step_halted,
    )
    from wam_circuit_py.numpy_backend import NumpyBackend


def _parse_jsonl(stdout: str, *, label: str) -> list:
    return parse_jsonl(stdout, label=label)


def _dump_fixtures() -> list:
    return load_fixtures("m2a", label="M2a step")


def _dump_m2bc_fixtures() -> list:
    return load_fixtures("m2bc", label="M2b/M2c step")


def _dump_budget_regression_cases(budgets=(0, 1, 2)) -> list:
    """Export get_constant_proceed + one live random fixture at each budget.

    Prolog is the source of expected_trace / expected at MaxSteps 0/1/2.
    The random pick must stay live after one step so budget exhaustion
    latches incomplete without that latch belonging in the trace.

    The exporter is a temp .pl file (not ``-g``) so dict field dots are
    safe; ``get_dict/3`` is used for the same reason.
    """
    budget_list = ", ".join(str(b) for b in budgets)
    dump_path = DUMP_PL.as_posix().replace("\\", "/")
    pl_source = f"""
:- encoding(utf8).
:- use_module('src/unifyweaver/targets/wam_circuit_ir').
:- use_module('src/unifyweaver/targets/wam_circuit_json').
:- use_module('src/unifyweaver/targets/wam_circuit_target').
:- consult('{dump_path}').

go :-
    deterministic_fixture(step_success_get_constant_proceed, Decls, State0, Ops, _),
    forall(member(B, [{budget_list}]), (
        format(atom(Name), 'step_success_get_constant_proceed_budget_~w', [B]),
        cir_export_step_case(Name, Decls, State0, Ops, B, Case),
        cir_write_json_line(current_output, Case)
    )),
    set_random(seed(7026)),
    between(1, 80, I),
    random_step_fixture(4, I, RandName, DeclsR, State0R, OpsR, _),
    cir_export_step_case(tmp, DeclsR, State0R, OpsR, 1, Case1),
    get_dict(expected_trace, Case1, Trace1),
    get_dict(expected, Case1, Final1),
    length(Trace1, 1),
    nth0(0, Trace1, T0),
    get_dict(status, T0, TStatus0),
    atom_string(ok, TStatus0),
    get_dict(wires, T0, TWires),
    get_dict(incomplete, TWires, TInc),
    TInc =:= 0,
    get_dict(status, Final1, FStatus0),
    atom_string(incomplete, FStatus0),
    get_dict(wires, Final1, FWires),
    get_dict(incomplete, FWires, FInc),
    FInc =:= 1,
    forall(member(B, [{budget_list}]), (
        format(atom(Name), '~w_budget_~w', [RandName, B]),
        cir_export_step_case(Name, DeclsR, State0R, OpsR, B, Case),
        cir_write_json_line(current_output, Case)
    )),
    !.
"""
    with tempfile.NamedTemporaryFile(
        mode="w",
        suffix="_budget_regression.pl",
        encoding="utf-8",
        delete=False,
    ) as tmp:
        tmp.write(pl_source)
        tmp_path = tmp.name
    try:
        proc = subprocess.run(
            [
                "swipl",
                "-q",
                "-g",
                f"consult('{Path(tmp_path).as_posix()}'), go, halt.",
                "-t",
                "halt",
            ],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
    finally:
        Path(tmp_path).unlink(missing_ok=True)
    if proc.returncode != 0:
        raise RuntimeError(
            "budget regression dump failed\n"
            f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
        )
    cases = _parse_jsonl(proc.stdout, label="budget regression dump")
    expected = 2 * len(budgets)
    if len(cases) != expected:
        raise RuntimeError(
            f"budget regression dump expected {expected} cases, got {len(cases)}"
        )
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
    """Per-step exact parity: NumPy trace == Prolog expected_trace.

    Covers M2a (existing) plus M2b/M2c fixtures from
    ``wam_circuit_m2bc_parity_dump.pl`` (control + compound/PDL).
    """

    cases = None
    m2bc_cases = None
    backend = None
    per_step_comparisons = 0
    direct_eval_halted_comparisons = 0
    random_stepped_k4 = 0
    random_stepped_k8 = 0
    m2bc_per_step_comparisons = 0
    m2bc_m2b_count = 0
    m2bc_m2c_count = 0
    m2bc_prog_count = 0

    @classmethod
    def setUpClass(cls):
        cls.cases = _dump_fixtures()
        cls.m2bc_cases = _dump_m2bc_fixtures()
        cls.backend = NumpyBackend()
        names = [c["name"] for c in cls.cases]
        m2bc_names = [c["name"] for c in cls.m2bc_cases]
        if not any(n.startswith("ctrl_") for n in m2bc_names):
            raise AssertionError("missing M2b control fixtures")
        if not any(n.startswith("cmp_") for n in m2bc_names):
            raise AssertionError("missing M2c compound fixtures")
        if not any(n.startswith("m2bc_prog_") for n in m2bc_names):
            raise AssertionError("missing M2b/M2c program fixtures")
        if not any(n.startswith("m2b_random_") for n in m2bc_names):
            raise AssertionError("missing M2b random fixtures")
        if not any(n.startswith("m2c_random_") for n in m2bc_names):
            raise AssertionError("missing M2c random fixtures")
        if not any(
            float(c["state0"]["wires"].get("pdl_top", 0)) > 0 for c in cls.m2bc_cases
        ):
            raise AssertionError("expected at least one fixture with pdl_top > 0")
        cls.m2bc_m2b_count = sum(
            1
            for n in m2bc_names
            if n.startswith("ctrl_") or n.startswith("m2b_random_")
        )
        cls.m2bc_m2c_count = sum(
            1
            for n in m2bc_names
            if n.startswith("cmp_") or n.startswith("m2c_random_")
        )
        cls.m2bc_prog_count = sum(1 for n in m2bc_names if n.startswith("m2bc_prog_"))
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

    def test_step_budget_trace_not_aliased_by_incomplete_latch(self):
        """Regression: MaxSteps exhaustion must not mutate recorded steps.

        At budget 1, get_constant_proceed (and a live random fixture) record
        an ok step, then the runner latches incomplete on the live state.
        Trace entries must stay independent copies of that post-step state.
        """
        budgets = (0, 1, 2)
        cases = _dump_budget_regression_cases(budgets)
        names = [c["name"] for c in cases]
        self.assertTrue(
            any(n.startswith("step_success_get_constant_proceed_budget_") for n in names)
        )
        self.assertTrue(any(n.startswith("step_random_k4_") for n in names))

        saw_budget1_ok_then_incomplete = False
        for case in cases:
            name = case["name"]
            budget = int(case["max_steps"])
            with self.subTest(name=name, budget=budget):
                self.assertIn(budget, budgets)
                trace, final = evaluate_steps(case, backend=self.backend)
                expected_trace = case["expected_trace"]
                self.assertEqual(len(trace), len(expected_trace))
                for i, (got_state, exp) in enumerate(zip(trace, expected_trace)):
                    got = got_state.snapshot(self.backend)
                    if not states_equal(got, exp):
                        self.fail(
                            f"budget-trace mismatch for {name} after step {i + 1}\n"
                            f"actual={json.dumps(got, sort_keys=True)}\n"
                            f"expected={json.dumps(exp, sort_keys=True)}"
                        )
                    # Explicit control surface for the aliasing bug.
                    for key in ("p", "done", "fail", "incomplete"):
                        self.assertEqual(
                            _wire(got, key),
                            _wire(exp, key),
                            f"{name} step {i + 1} wire {key}",
                        )
                    self.assertEqual(got["status"], exp["status"])

                final_snap = final.snapshot(self.backend)
                if not states_equal(final_snap, case["expected"]):
                    self.fail(
                        f"budget-final mismatch for {name}\n"
                        f"actual={json.dumps(final_snap, sort_keys=True)}\n"
                        f"expected={json.dumps(case['expected'], sort_keys=True)}"
                    )

                if (
                    budget == 1
                    and expected_trace
                    and expected_trace[0]["status"] == "ok"
                    and float(expected_trace[0]["wires"]["incomplete"]) == 0.0
                    and case["expected"]["status"] == "incomplete"
                ):
                    saw_budget1_ok_then_incomplete = True
                    # Live final may be incomplete while the recorded step is ok.
                    self.assertEqual(trace[0].snapshot(self.backend)["status"], "ok")
                    self.assertEqual(
                        float(trace[0].snapshot(self.backend)["wires"]["incomplete"]),
                        0.0,
                    )
                    self.assertEqual(final_snap["status"], "incomplete")
                    self.assertIsNot(trace[0], final)

        self.assertTrue(
            saw_budget1_ok_then_incomplete,
            "expected at least one budget=1 case with ok trace then incomplete final",
        )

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
        self.assertGreaterEqual(len(self.m2bc_cases), 40)
        self.assertGreaterEqual(self.m2bc_m2b_count, 20)
        self.assertGreaterEqual(self.m2bc_m2c_count, 15)
        self.assertEqual(self.m2bc_prog_count, 9)

    def test_m2bc_step_fixtures_full_state_parity(self):
        """Exact full-state parity for M2b control + M2c compound/PDL."""
        comparisons = 0
        control_wires = (
            "p",
            "cp",
            "e",
            "env_top",
            "pdl_top",
            "fail",
            "incomplete",
            "done",
        )
        control_tables = (
            "env_ce",
            "env_cp",
            "env_y_tag",
            "env_y_val",
            "functor_arity",
            "pdl_a1",
            "pdl_a2",
            "pdl_rem",
        )
        for case in self.m2bc_cases:
            name = case["name"]
            with self.subTest(name=name):
                self.assertEqual(case.get("mode"), "step")
                trace, final = evaluate_steps(case, backend=self.backend)
                expected_trace = case["expected_trace"]
                self.assertEqual(len(trace), len(expected_trace), name)
                for i, (got_state, exp) in enumerate(zip(trace, expected_trace)):
                    got = got_state.snapshot(self.backend)
                    comparisons += 1
                    if not states_equal(got, exp):
                        self.fail(
                            f"M2bc parity mismatch for {name} after step {i + 1}\n"
                            f"actual={json.dumps(got, sort_keys=True)}\n"
                            f"expected={json.dumps(exp, sort_keys=True)}"
                        )
                    for key in control_wires:
                        if key in exp["wires"] or key in got["wires"]:
                            self.assertEqual(
                                float(got["wires"].get(key, 0)),
                                float(exp["wires"].get(key, 0)),
                                f"{name} step {i + 1} wire {key}",
                            )
                    for table in control_tables:
                        if table in exp["tables"] or table in got["tables"]:
                            self.assertEqual(
                                got["tables"].get(table),
                                exp["tables"].get(table),
                                f"{name} step {i + 1} table {table}",
                            )
                final_snap = final.snapshot(self.backend)
                if not states_equal(final_snap, case["expected"]):
                    self.fail(
                        f"M2bc final parity mismatch for {name}\n"
                        f"actual={json.dumps(final_snap, sort_keys=True)}\n"
                        f"expected={json.dumps(case['expected'], sort_keys=True)}"
                    )
                if _state0_halted(case):
                    self.assertIn("expected_direct", case, name)
                    state0 = load_circuit_state(case, backend=self.backend)
                    self.assertTrue(step_halted(self.backend, state0), name)
                    direct = evaluate_ops(
                        case["ops"], state0, backend=self.backend
                    ).snapshot(self.backend)
                    self.assertTrue(
                        states_equal(direct, case["expected_direct"]), name
                    )
        type(self).m2bc_per_step_comparisons = comparisons
        self.assertGreaterEqual(comparisons, 20)


if __name__ == "__main__":
    if not HAVE_NUMPY:
        print("SKIP: numpy not installed", file=sys.stderr)
        sys.exit(0)
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(
        TestWamCircuitNumpyStepParity
    )
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    cls = TestWamCircuitNumpyStepParity
    print(
        "NUMPY_STEP_PARITY_COUNTS "
        f"m2a={len(cls.cases) if cls.cases else 0} "
        f"m2bc={len(cls.m2bc_cases) if cls.m2bc_cases else 0} "
        f"m2bc_m2b={cls.m2bc_m2b_count} m2bc_m2c={cls.m2bc_m2c_count} "
        f"m2bc_prog={cls.m2bc_prog_count} "
        f"m2bc_steps={cls.m2bc_per_step_comparisons}"
    )
    sys.exit(0 if result.wasSuccessful() else 1)
