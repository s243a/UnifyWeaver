#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Exact JAX parity against Prolog/NumPy Circuit IR (M1 + M2a, A13).

Runs the same JSONL fixtures as the NumPy suites through JaxBackend in
both eager and jax.jit-primitive modes. Skips cleanly when jax is not
installed; CI installs a CPU-only jax wheel.
"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
TARGETS = REPO_ROOT / "src" / "unifyweaver" / "targets"
TESTS = REPO_ROOT / "tests"

sys.path.insert(0, str(TARGETS))
sys.path.insert(0, str(TESTS))

try:
    import jax  # noqa: F401
    import jax.numpy as jnp
    import numpy as np

    HAVE_JAX = True
except ImportError:
    HAVE_JAX = False

from wam_circuit_fixture_cache import load_fixtures  # noqa: E402

if HAVE_JAX:
    from wam_circuit_py.backend import FP32_EXACT_INT_MAX, check_exact_int
    from wam_circuit_py.evaluator import (
        evaluate_circuit,
        evaluate_ops,
        evaluate_steps,
        load_circuit_state,
        states_equal,
        step_halted,
    )
    from wam_circuit_py.jax_backend import (
        JaxBackend,
        floor_add_half_traceable,
        index_read_traceable,
    )
    from wam_circuit_py.numpy_backend import NumpyBackend


def _dump(kind: str, *, label: str) -> list:
    return load_fixtures(kind, label=label)


def _minimal_case(ops, tables=None):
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


def _state0_halted(case: dict) -> bool:
    w = case["state0"]["wires"]
    return (
        float(w["fail"]) == 1.0
        or float(w["incomplete"]) == 1.0
        or float(w.get("done", 0.0)) == 1.0
    )


@unittest.skipUnless(HAVE_JAX, "jax not installed; skipping Circuit IR JAX parity")
class TestWamCircuitJaxParity(unittest.TestCase):
    """Exact full-state parity: JAX eager + jit primitives vs Prolog/NumPy."""

    m1_cases = None
    m2a_cases = None
    m2bc_cases = None
    eager = None
    jitted = None
    numpy_backend = None

    # Populated by tests for the final report.
    m1_eager_checked = 0
    m1_jit_checked = 0
    m2a_eager_states = 0
    m2a_jit_states = 0
    m2a_eager_finals = 0
    m2a_jit_finals = 0
    m2bc_eager_states = 0
    m2bc_jit_states = 0
    m2bc_eager_finals = 0
    m2bc_jit_finals = 0
    boundary_checks = 0

    @classmethod
    def setUpClass(cls):
        cls.m1_cases = _dump("m1", label="M1")
        cls.m2a_cases = _dump("m2a", label="M2a")
        cls.m2bc_cases = _dump("m2bc", label="M2b/M2c")
        cls.eager = JaxBackend(jit_primitives=False)
        cls.jitted = JaxBackend(jit_primitives=True)
        cls.numpy_backend = NumpyBackend()
        if len(cls.m1_cases) < 300:
            raise AssertionError(
                f"expected >=300 M1 fixtures, got {len(cls.m1_cases)}"
            )
        if len(cls.m2a_cases) < 80:
            raise AssertionError(
                f"expected >=80 M2a fixtures, got {len(cls.m2a_cases)}"
            )
        if len(cls.m2bc_cases) < 40:
            raise AssertionError(
                f"expected >=40 M2b/M2c fixtures, got {len(cls.m2bc_cases)}"
            )
        names = [c["name"] for c in cls.m2bc_cases]
        if not any(n.startswith("ctrl_") for n in names):
            raise AssertionError("missing M2b control fixtures")
        if not any(n.startswith("cmp_") for n in names):
            raise AssertionError("missing M2c compound fixtures")
        if not any(
            float(c["state0"]["wires"].get("pdl_top", 0)) > 0 for c in cls.m2bc_cases
        ):
            raise AssertionError("expected at least one fixture with pdl_top > 0")

    def test_m1_fixtures_eager_and_jit_parity(self):
        eager_n = 0
        jit_n = 0
        for case in self.m1_cases:
            name = case["name"]
            expected = case["expected"]
            with self.subTest(name=name, mode="eager"):
                state = evaluate_circuit(case, backend=self.eager)
                actual = state.snapshot(self.eager)
                if not states_equal(actual, expected):
                    self.fail(
                        f"JAX eager parity mismatch for {name}\n"
                        f"actual={json.dumps(actual, sort_keys=True)}\n"
                        f"expected={json.dumps(expected, sort_keys=True)}"
                    )
                eager_n += 1
            with self.subTest(name=name, mode="jit"):
                state = evaluate_circuit(case, backend=self.jitted)
                actual = state.snapshot(self.jitted)
                if not states_equal(actual, expected):
                    self.fail(
                        f"JAX jit parity mismatch for {name}\n"
                        f"actual={json.dumps(actual, sort_keys=True)}\n"
                        f"expected={json.dumps(expected, sort_keys=True)}"
                    )
                jit_n += 1
        # Spot-check NumPy ↔ JAX agreement on a few named M1 fixtures
        # (full Prolog expected already covers every case above).
        for spot in (
            "index_read_exact_integer",
            "get_constant_match_succeeds",
            "unify_value_match_constants",
        ):
            case = next(c for c in self.m1_cases if c["name"] == spot)
            np_snap = evaluate_circuit(
                case, backend=self.numpy_backend
            ).snapshot(self.numpy_backend)
            jax_snap = evaluate_circuit(
                case, backend=self.eager
            ).snapshot(self.eager)
            self.assertTrue(states_equal(np_snap, jax_snap), spot)
        type(self).m1_eager_checked = eager_n
        type(self).m1_jit_checked = jit_n
        self.assertEqual(eager_n, len(self.m1_cases))
        self.assertEqual(jit_n, len(self.m1_cases))

    def test_m2a_step_fixtures_eager_and_jit_parity(self):
        eager_states = 0
        jit_states = 0
        eager_finals = 0
        jit_finals = 0
        for case in self.m2a_cases:
            name = case["name"]
            expected_trace = case["expected_trace"]
            expected_final = case["expected"]
            for mode, backend in (("eager", self.eager), ("jit", self.jitted)):
                with self.subTest(name=name, mode=mode):
                    trace, final = evaluate_steps(case, backend=backend)
                    self.assertEqual(len(trace), len(expected_trace), name)
                    for i, (got_state, exp) in enumerate(
                        zip(trace, expected_trace)
                    ):
                        got = got_state.snapshot(backend)
                        if not states_equal(got, exp):
                            self.fail(
                                f"JAX {mode} step parity mismatch for "
                                f"{name} after step {i + 1}"
                            )
                        if mode == "eager":
                            eager_states += 1
                        else:
                            jit_states += 1
                    final_snap = final.snapshot(backend)
                    if not states_equal(final_snap, expected_final):
                        self.fail(
                            f"JAX {mode} final parity mismatch for {name}"
                        )
                    if mode == "eager":
                        eager_finals += 1
                    else:
                        jit_finals += 1
        type(self).m2a_eager_states = eager_states
        type(self).m2a_jit_states = jit_states
        type(self).m2a_eager_finals = eager_finals
        type(self).m2a_jit_finals = jit_finals
        self.assertGreaterEqual(eager_states, 80)
        self.assertGreaterEqual(jit_states, 80)
        self.assertEqual(eager_finals, len(self.m2a_cases))
        self.assertEqual(jit_finals, len(self.m2a_cases))

    def test_m2a_halted_direct_eval_parity(self):
        for case in self.m2a_cases:
            if not _state0_halted(case):
                continue
            name = case["name"]
            for mode, backend in (("eager", self.eager), ("jit", self.jitted)):
                with self.subTest(name=name, mode=mode):
                    state0 = load_circuit_state(case, backend=backend)
                    self.assertTrue(step_halted(backend, state0))
                    got = evaluate_ops(
                        case["ops"], state0, backend=backend
                    ).snapshot(backend)
                    self.assertTrue(
                        states_equal(got, case["expected_direct"]), name
                    )

    def test_m2bc_step_fixtures_eager_and_jit_parity(self):
        """Exact full-state M2b/M2c parity (control + compound/PDL)."""
        eager_states = 0
        jit_states = 0
        eager_finals = 0
        jit_finals = 0
        for case in self.m2bc_cases:
            name = case["name"]
            expected_trace = case["expected_trace"]
            expected_final = case["expected"]
            for mode, backend in (("eager", self.eager), ("jit", self.jitted)):
                with self.subTest(name=name, mode=mode):
                    trace, final = evaluate_steps(case, backend=backend)
                    self.assertEqual(len(trace), len(expected_trace), name)
                    for i, (got_state, exp) in enumerate(
                        zip(trace, expected_trace)
                    ):
                        got = got_state.snapshot(backend)
                        if not states_equal(got, exp):
                            self.fail(
                                f"JAX {mode} M2bc step parity mismatch for "
                                f"{name} after step {i + 1}"
                            )
                        if mode == "eager":
                            eager_states += 1
                        else:
                            jit_states += 1
                    final_snap = final.snapshot(backend)
                    if not states_equal(final_snap, expected_final):
                        self.fail(
                            f"JAX {mode} M2bc final parity mismatch for {name}"
                        )
                    if mode == "eager":
                        eager_finals += 1
                    else:
                        jit_finals += 1
                    if _state0_halted(case):
                        state0 = load_circuit_state(case, backend=backend)
                        self.assertTrue(step_halted(backend, state0), name)
                        got = evaluate_ops(
                            case["ops"], state0, backend=backend
                        ).snapshot(backend)
                        self.assertTrue(
                            states_equal(got, case["expected_direct"]), name
                        )
        type(self).m2bc_eager_states = eager_states
        type(self).m2bc_jit_states = jit_states
        type(self).m2bc_eager_finals = eager_finals
        type(self).m2bc_jit_finals = jit_finals
        self.assertEqual(eager_finals, len(self.m2bc_cases))
        self.assertEqual(jit_finals, len(self.m2bc_cases))
        self.assertGreaterEqual(eager_states, 20)
        self.assertGreaterEqual(jit_states, 20)

    def test_round_index_helper_matches_a3(self):
        for backend in (self.eager, self.jitted):
            self.assertEqual(backend.floor_add_half(3.0), 3)
            self.assertEqual(backend.floor_add_half(3.4), 3)
            self.assertEqual(backend.floor_add_half(3.5), 4)
            self.assertEqual(backend.floor_add_half(3.7), 4)
            self.assertEqual(backend.floor_add_half(-0.4), 0)
            self.assertEqual(backend.floor_add_half(-0.6), -1)
        # jit-traceable helper agrees.
        jitted = jax.jit(floor_add_half_traceable)
        self.assertEqual(int(jitted(jnp.float32(3.5)).item()), 4)

    def test_index_read_traceable_oor(self):
        table = jnp.asarray([10.0, 20.0, 30.0], dtype=jnp.float32)
        fn = jax.jit(index_read_traceable)
        v, ok = fn(table, jnp.int32(1))
        self.assertEqual(float(v), 20.0)
        self.assertTrue(bool(ok))
        v, ok = fn(table, jnp.int32(9))
        self.assertEqual(float(v), 0.0)
        self.assertFalse(bool(ok))
        v, ok = fn(table, jnp.int32(-1))
        self.assertEqual(float(v), 0.0)
        self.assertFalse(bool(ok))

    def test_case_a_fp32_vs_fp64_divergence_and_exact_reject(self):
        x = np.nextafter(np.float32(0.5), np.float32(0.0))
        self.assertEqual(float(x), 0.4999999701976776)
        fp32_idx = int(np.floor(np.float32(x) + np.float32(0.5)))
        fp64_idx = int(np.floor(float(x) + 0.5))
        self.assertEqual(fp32_idx, 1)
        self.assertEqual(fp64_idx, 0)
        case = _minimal_case(
            [
                {
                    "op": "index_read",
                    "out": "out",
                    "table": "heap_val",
                    "index": float(x),
                }
            ]
        )
        for backend in (self.eager, self.jitted):
            with self.assertRaises(ValueError) as ctx:
                evaluate_circuit(case, backend=backend)
            self.assertIn("fp32_exact_int", str(ctx.exception))

    def test_case_b_affine_overflow_rejected(self):
        max_i = FP32_EXACT_INT_MAX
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
        for backend in (self.eager, self.jitted):
            with self.assertRaises(ValueError) as ctx:
                evaluate_circuit(case, backend=backend)
            self.assertIn("fp32_exact_int", str(ctx.exception))
            self.assertIn("16777217", str(ctx.exception))

    def test_eq_round_large_integer_is_exact(self):
        self.assertEqual(
            int(np.floor(np.float32(8388609) + np.float32(0.5))), 8388610
        )
        case = _minimal_case(
            [
                {
                    "op": "boolean",
                    "out": "out",
                    "expr": {"op": "eq_round", "args": [8388609, 8388609]},
                }
            ]
        )
        for backend in (self.eager, self.jitted):
            state = evaluate_circuit(case, backend=backend)
            self.assertEqual(float(state.env["out"]), 1.0)

    def test_param_literal_validated_before_cast(self):
        self.assertEqual(int(np.float32(16777217)), 16777216)
        case = _minimal_case(
            [{"op": "param", "out": "out", "init": 16777217, "frozen": True}]
        )
        for backend in (self.eager, self.jitted):
            with self.assertRaises(ValueError) as ctx:
                evaluate_circuit(case, backend=backend)
            self.assertIn("16777217", str(ctx.exception))

    def test_state_values_validated_before_cast(self):
        case = _minimal_case([])
        case["state0"]["tables"]["heap_val"] = [16777217, 0, 0, 0]
        for backend in (self.eager, self.jitted):
            with self.assertRaises(ValueError) as ctx:
                evaluate_circuit(case, backend=backend)
            self.assertIn("16777217", str(ctx.exception))

    def test_exact_int_helper_bounds(self):
        self.assertEqual(check_exact_int(0, "t"), 0)
        self.assertEqual(check_exact_int(FP32_EXACT_INT_MAX, "t"), FP32_EXACT_INT_MAX)
        with self.assertRaises(ValueError):
            check_exact_int(0.5, "t")
        with self.assertRaises(ValueError):
            check_exact_int(FP32_EXACT_INT_MAX + 1, "t")

    def test_slot_assign_oob_rejected_like_numpy(self):
        """Shared evaluator rejects OOB writes before backend dispatch.

        JAX's ``.at[idx].set`` would otherwise silently leave the table
        unchanged; NumPy would raise IndexError (or wrap on negatives).
        """
        checks = 0
        for idx in (9, -1, 4):
            case = _minimal_case(
                [
                    {
                        "op": "param",
                        "out": "v",
                        "init": 2,
                        "frozen": True,
                    },
                    {
                        "op": "slot_assign",
                        "table": "heap_tag",
                        "index": idx,
                        "value": "v",
                    },
                ]
            )
            for mode, backend in (
                ("numpy", self.numpy_backend),
                ("eager", self.eager),
                ("jit", self.jitted),
            ):
                with self.subTest(idx=idx, mode=mode):
                    with self.assertRaises(ValueError) as ctx:
                        evaluate_circuit(case, backend=backend)
                    msg = str(ctx.exception)
                    self.assertIn("slot_assign", msg)
                    self.assertIn("out of range", msg)
                    checks += 1
        # In-range write still works and matches NumPy.
        ok_case = _minimal_case(
            [
                {"op": "param", "out": "v", "init": 2, "frozen": True},
                {
                    "op": "slot_assign",
                    "table": "heap_tag",
                    "index": 1,
                    "value": "v",
                },
            ]
        )
        np_snap = evaluate_circuit(
            ok_case, backend=self.numpy_backend
        ).snapshot(self.numpy_backend)
        for mode, backend in (("eager", self.eager), ("jit", self.jitted)):
            with self.subTest(mode=mode, path="in_range"):
                got = evaluate_circuit(ok_case, backend=backend).snapshot(backend)
                self.assertTrue(states_equal(got, np_snap))
                self.assertEqual(got["tables"]["heap_tag"][1], 2.0)
                checks += 1
        type(self).boundary_checks += checks

    def test_slot_assign_fractional_index_rejected(self):
        """Fractional indices must not truncate via ``int()`` into a write.

        Historically ``int(0.4)`` / ``int(-0.4)`` wrote slot 0 on both
        NumPy and JAX; exact mode rejects them via ``check_exact_int``.
        """
        checks = 0
        for idx in (0.4, -0.4):
            case = _minimal_case(
                [
                    {"op": "param", "out": "v", "init": 2, "frozen": True},
                    {
                        "op": "slot_assign",
                        "table": "heap_tag",
                        "index": idx,
                        "value": "v",
                    },
                ]
            )
            for mode, backend in (
                ("numpy", self.numpy_backend),
                ("eager", self.eager),
                ("jit", self.jitted),
            ):
                with self.subTest(idx=idx, mode=mode):
                    with self.assertRaises(ValueError) as ctx:
                        evaluate_circuit(case, backend=backend)
                    self.assertIn("fp32_exact_int", str(ctx.exception))
                    self.assertIn("slot_assign_index", str(ctx.exception))
                    checks += 1
        # Non-numeric / bool indices are also rejected (not coerced).
        for idx in (True, "0"):
            case = _minimal_case(
                [
                    {"op": "param", "out": "v", "init": 2, "frozen": True},
                    {
                        "op": "slot_assign",
                        "table": "heap_tag",
                        "index": idx,
                        "value": "v",
                    },
                ]
            )
            for mode, backend in (
                ("numpy", self.numpy_backend),
                ("eager", self.eager),
                ("jit", self.jitted),
            ):
                with self.subTest(idx=repr(idx), mode=mode):
                    with self.assertRaises(ValueError) as ctx:
                        evaluate_circuit(case, backend=backend)
                    self.assertIn("fp32_exact_int", str(ctx.exception))
                    checks += 1
        type(self).boundary_checks += checks

    def test_empty_table_index_read_matches_numpy(self):
        """Empty-table ``index_read`` → (0, incomplete), eager + jit = NumPy."""
        checks = 0
        case = _minimal_case(
            [
                {
                    "op": "index_read",
                    "out": "out",
                    "table": "empty_tab",
                    "index": 0,
                }
            ],
            tables={
                "heap_tag": [0, 0, 0, 0],
                "heap_val": [10, 20, 30, 40],
            },
        )
        # Inject a length-0 table into decls/state0.
        case["decls"]["tables"].append(
            {"name": "empty_tab", "size": 0, "grid": [0, 3]}
        )
        case["state0"]["tables"]["empty_tab"] = []

        np_state = evaluate_circuit(case, backend=self.numpy_backend)
        np_snap = np_state.snapshot(self.numpy_backend)
        self.assertEqual(np_snap["status"], "incomplete")
        self.assertEqual(float(np_snap["wires"]["incomplete"]), 1.0)
        self.assertEqual(float(np_state.env["out"]), 0.0)
        checks += 1

        for mode, backend in (("eager", self.eager), ("jit", self.jitted)):
            with self.subTest(mode=mode):
                state = evaluate_circuit(case, backend=backend)
                snap = state.snapshot(backend)
                self.assertTrue(states_equal(snap, np_snap), mode)
                self.assertEqual(float(state.env["out"]), 0.0)
                # Direct traceable helper also returns (0, False).
                empty = backend.zeros(0)
                val, ok = backend.index_read(empty, 0)
                self.assertEqual(float(val), 0.0)
                self.assertFalse(ok)
                checks += 1
        type(self).boundary_checks += checks


if __name__ == "__main__":
    if not HAVE_JAX:
        print("SKIP: jax not installed", file=sys.stderr)
        sys.exit(0)
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestWamCircuitJaxParity)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    # Emit counts for the agent report / CI logs.
    cls = TestWamCircuitJaxParity
    print(
        "JAX_PARITY_COUNTS "
        f"m1_eager={cls.m1_eager_checked} m1_jit={cls.m1_jit_checked} "
        f"m2a_eager_states={cls.m2a_eager_states} m2a_jit_states={cls.m2a_jit_states} "
        f"m2a_eager_finals={cls.m2a_eager_finals} m2a_jit_finals={cls.m2a_jit_finals} "
        f"m2bc={len(cls.m2bc_cases) if cls.m2bc_cases else 0} "
        f"m2bc_eager_states={cls.m2bc_eager_states} m2bc_jit_states={cls.m2bc_jit_states} "
        f"m2bc_eager_finals={cls.m2bc_eager_finals} m2bc_jit_finals={cls.m2bc_jit_finals} "
        f"boundary_checks={cls.boundary_checks}"
    )
    sys.exit(0 if result.wasSuccessful() else 1)
