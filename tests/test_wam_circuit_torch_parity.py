#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Exact PyTorch parity against Prolog / NumPy / JAX Circuit IR (A13).

Runs the M1, M2a and M2b/M2c JSONL fixtures (M2b/M2c includes the
call/execute argument-conflict fuzz shapes) through:

* ``TorchBackend`` driving the shared evaluator (eager), and
* ``torch_circuit`` whole-circuit evaluation (one device pass per step),

and requires every final state and every step of every trace to equal the
Prolog ``expected`` data **and** the NumPy backend's result exactly. When
JAX is installed, every M1 final state is also compared with
``JaxBackend`` directly. For the M2a and M2b/M2c step traces the JAX
comparison is transitive by default: ``test_wam_circuit_jax_parity.py``
checks JAX against the same ``expected`` traces, and JAX eager is slow
(minutes per fixture set). Set ``WAM_CIRCUIT_TORCH_VS_JAX_STEPS=1`` to
also compare every step with JAX directly. The exact-mode regressions (±2^24, Case A/B, ``eq_round``,
``param``, ``slot_assign`` bounds, empty tables) run on both PyTorch paths,
and the whole-circuit path must raise the same message as NumPy.

Runs on CPU. Set ``WAM_CIRCUIT_TORCH_DEVICE=cuda`` to run everything on a
GPU instead. Skips cleanly when torch is not installed.
"""

from __future__ import annotations

import json
import os
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
TARGETS = REPO_ROOT / "src" / "unifyweaver" / "targets"
TESTS = REPO_ROOT / "tests"

sys.path.insert(0, str(TARGETS))
sys.path.insert(0, str(TESTS))

try:
    import numpy as np
    import torch

    HAVE_TORCH = True
except ImportError:
    HAVE_TORCH = False

try:
    import jax  # noqa: F401

    HAVE_JAX = True
except ImportError:
    HAVE_JAX = False

from wam_circuit_fixture_cache import load_fixtures  # noqa: E402

DEVICE = os.environ.get("WAM_CIRCUIT_TORCH_DEVICE", "cpu")
JAX_STEPS = os.environ.get("WAM_CIRCUIT_TORCH_VS_JAX_STEPS") == "1"

if HAVE_TORCH:
    from wam_circuit_py.backend import FP32_EXACT_INT_MAX
    from wam_circuit_py.evaluator import (
        evaluate_circuit,
        evaluate_ops,
        evaluate_steps,
        load_circuit_state,
        states_equal,
        step_halted,
    )
    from wam_circuit_py.numpy_backend import NumpyBackend
    from wam_circuit_py.torch_backend import (
        TorchBackend,
        index_read_tensor,
        resolve_device,
    )
    from wam_circuit_py.torch_circuit import (
        compile_circuit_torch,
        evaluate_circuit_torch,
        evaluate_steps_torch,
    )

if HAVE_TORCH and HAVE_JAX:
    from wam_circuit_py.jax_backend import JaxBackend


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
            "tables": {**heap, "reg_tag": [0, 0], "reg_val": [0, 0]},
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


def _numpy_error(case):
    """The reference message (NumPy), or None if NumPy evaluates the case."""
    try:
        evaluate_circuit(case, backend=NumpyBackend())
    except ValueError as exc:
        return str(exc)
    return None


@unittest.skipUnless(HAVE_TORCH, "torch not installed; skipping Circuit IR PyTorch parity")
class TestWamCircuitTorchParity(unittest.TestCase):
    """Exact full-state parity: PyTorch eager + whole-circuit vs Prolog/NumPy/JAX."""

    counts: dict = {}

    @classmethod
    def setUpClass(cls):
        cls.m1_cases = load_fixtures("m1", label="M1")
        cls.m2a_cases = load_fixtures("m2a", label="M2a")
        cls.m2bc_cases = load_fixtures("m2bc", label="M2b/M2c")
        cls.torch_backend = TorchBackend(device=DEVICE)
        cls.numpy_backend = NumpyBackend()
        cls.jax_backend = JaxBackend() if HAVE_JAX else None
        if len(cls.m1_cases) < 300:
            raise AssertionError(f"expected >=300 M1 fixtures, got {len(cls.m1_cases)}")
        if len(cls.m2a_cases) < 80:
            raise AssertionError(f"expected >=80 M2a fixtures, got {len(cls.m2a_cases)}")
        if len(cls.m2bc_cases) < 40:
            raise AssertionError(
                f"expected >=40 M2b/M2c fixtures, got {len(cls.m2bc_cases)}"
            )

    def _snap(self, backend, state):
        return state.snapshot(backend)

    # -- single-evaluation fixtures (M1) -----------------------------------
    def test_m1_fixtures_eager_and_whole_circuit_parity(self):
        n = 0
        for case in self.m1_cases:
            name = case["name"]
            expected = case["expected"]
            np_snap = self._snap(
                self.numpy_backend, evaluate_circuit(case, backend=self.numpy_backend)
            )
            eager = self._snap(
                self.torch_backend, evaluate_circuit(case, backend=self.torch_backend)
            )
            whole = evaluate_circuit_torch(case, device=DEVICE)
            refs = [("expected", expected), ("numpy", np_snap)]
            if self.jax_backend is not None:
                refs.append(
                    (
                        "jax",
                        self._snap(
                            self.jax_backend,
                            evaluate_circuit(case, backend=self.jax_backend),
                        ),
                    )
                )
            for mode, got in (("eager", eager), ("whole", whole)):
                for ref_name, ref in refs:
                    with self.subTest(name=name, mode=mode, ref=ref_name):
                        if not states_equal(got, ref):
                            self.fail(
                                f"torch {mode} != {ref_name} for {name}\n"
                                f"got={json.dumps(got, sort_keys=True)}\n"
                                f"ref={json.dumps(ref, sort_keys=True)}"
                            )
            n += 1
        type(self).counts["m1"] = n
        self.assertEqual(n, len(self.m1_cases))

    # -- step fixtures (M2a, M2b/M2c) -------------------------------------
    def _check_steps(self, cases, label):
        states = 0
        finals = 0
        for case in cases:
            name = case["name"]
            expected_trace = case["expected_trace"]
            expected_final = case["expected"]
            np_trace, np_final = evaluate_steps(case, backend=self.numpy_backend)
            np_trace = [s.snapshot(self.numpy_backend) for s in np_trace]
            np_final = np_final.snapshot(self.numpy_backend)
            e_trace, e_final = evaluate_steps(case, backend=self.torch_backend)
            runs = {
                "eager": (
                    [s.snapshot(self.torch_backend) for s in e_trace],
                    e_final.snapshot(self.torch_backend),
                ),
                "whole": evaluate_steps_torch(case, device=DEVICE),
            }
            if self.jax_backend is not None and JAX_STEPS:
                j_trace, j_final = evaluate_steps(case, backend=self.jax_backend)
                jax_ref = (
                    [s.snapshot(self.jax_backend) for s in j_trace],
                    j_final.snapshot(self.jax_backend),
                )
            else:
                jax_ref = None
            for mode, (trace, final) in runs.items():
                with self.subTest(name=name, mode=mode):
                    self.assertEqual(len(trace), len(expected_trace), name)
                    self.assertEqual(len(trace), len(np_trace), name)
                    for i, got in enumerate(trace):
                        refs = [expected_trace[i], np_trace[i]]
                        if jax_ref is not None:
                            refs.append(jax_ref[0][i])
                        for ref in refs:
                            if not states_equal(got, ref):
                                self.fail(
                                    f"torch {mode} {label} step parity mismatch "
                                    f"for {name} after step {i + 1}"
                                )
                        states += 1
                    refs = [expected_final, np_final]
                    if jax_ref is not None:
                        refs.append(jax_ref[1])
                    for ref in refs:
                        if not states_equal(final, ref):
                            self.fail(f"torch {mode} {label} final mismatch for {name}")
                    finals += 1
            if _state0_halted(case) and "expected_direct" in case:
                state0 = load_circuit_state(case, backend=self.torch_backend)
                self.assertTrue(step_halted(self.torch_backend, state0), name)
                got = evaluate_ops(
                    case["ops"], state0, backend=self.torch_backend
                ).snapshot(self.torch_backend)
                self.assertTrue(states_equal(got, case["expected_direct"]), name)
                whole = compile_circuit_torch(case, device=DEVICE).run()
                self.assertTrue(states_equal(whole, case["expected_direct"]), name)
        return states, finals

    def test_m2a_step_fixtures_parity(self):
        states, finals = self._check_steps(self.m2a_cases, "M2a")
        type(self).counts["m2a_states"] = states
        type(self).counts["m2a_finals"] = finals
        self.assertEqual(finals, 2 * len(self.m2a_cases))
        self.assertGreaterEqual(states, 160)

    def test_m2bc_step_fixtures_parity(self):
        states, finals = self._check_steps(self.m2bc_cases, "M2b/M2c")
        type(self).counts["m2bc_states"] = states
        type(self).counts["m2bc_finals"] = finals
        self.assertEqual(finals, 2 * len(self.m2bc_cases))
        self.assertGreaterEqual(states, 40)

    # -- exact-mode regressions -------------------------------------------
    def _both_raise_like_numpy(self, case, *must_contain):
        ref = _numpy_error(case)
        self.assertIsNotNone(ref, "NumPy accepted a case expected to fail")
        for s in must_contain:
            self.assertIn(s, ref)
        with self.assertRaises(ValueError) as ctx:
            evaluate_circuit(case, backend=self.torch_backend)
        self.assertEqual(str(ctx.exception), ref, "eager message")
        with self.assertRaises(ValueError) as ctx:
            evaluate_circuit_torch(case, device=DEVICE)
        self.assertEqual(str(ctx.exception), ref, "whole-circuit message")

    def test_case_a_fractional_index_rejected(self):
        x = np.nextafter(np.float32(0.5), np.float32(0.0))
        self.assertEqual(int(np.floor(np.float32(x) + np.float32(0.5))), 1)
        case = _minimal_case(
            [{"op": "index_read", "out": "out", "table": "heap_val", "index": float(x)}]
        )
        self._both_raise_like_numpy(case, "fp32_exact_int")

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
        self._both_raise_like_numpy(case, "fp32_exact_int", "16777217")

    def test_affine_temp_plus_one_rejected(self):
        """2^24 is representable; +1 on a temp must refuse, not round."""
        max_i = FP32_EXACT_INT_MAX
        self.assertEqual(float(np.float32(max_i) + np.float32(1)), float(max_i))
        case = _minimal_case(
            [
                {"op": "affine", "out": "x", "bias": max_i, "terms": []},
                {"op": "affine", "out": "out", "bias": 1, "terms": [{"w": 1, "x": "x"}]},
            ]
        )
        self._both_raise_like_numpy(case, "16777217")

    def test_affine_weight_too_large_with_zero_input_rejected(self):
        max_i = FP32_EXACT_INT_MAX
        case = _minimal_case(
            [{"op": "affine", "out": "out", "bias": 0, "terms": [{"w": max_i + 1, "x": 0}]}]
        )
        self._both_raise_like_numpy(case, "16777217")

    def test_affine_more_than_two_terms_supported(self):
        """The JAX scan JIT stops at 2 terms; the torch plan has no limit."""
        case = _minimal_case(
            [
                {
                    "op": "affine",
                    "out": "heap_top",
                    "bias": 1,
                    "terms": [{"w": 1, "x": 1}, {"w": 1, "x": 1}, {"w": -1, "x": 1}],
                }
            ]
        )
        ref = evaluate_circuit(case, backend=self.numpy_backend).snapshot(
            self.numpy_backend
        )
        self.assertEqual(ref["wires"]["heap_top"], 2.0)
        self.assertTrue(states_equal(evaluate_circuit_torch(case, device=DEVICE), ref))

    def test_eq_round_large_integer_is_exact(self):
        case = _minimal_case(
            [
                {
                    "op": "boolean",
                    "out": "out",
                    "expr": {"op": "eq_round", "args": [8388609, 8388609]},
                },
                {"op": "affine", "out": "mode_read", "bias": 0,
                 "terms": [{"w": 1, "x": "out"}]},
            ]
        )
        state = evaluate_circuit(case, backend=self.torch_backend)
        self.assertEqual(float(state.env["out"]), 1.0)
        self.assertEqual(evaluate_circuit_torch(case, device=DEVICE)["wires"]["mode_read"], 1.0)

    def test_param_literal_validated_before_cast(self):
        self.assertEqual(int(np.float32(16777217)), 16777216)
        case = _minimal_case([{"op": "param", "out": "out", "init": 16777217, "frozen": True}])
        self._both_raise_like_numpy(case, "16777217")

    def test_state_values_validated_before_cast(self):
        case = _minimal_case([])
        case["state0"]["tables"]["heap_val"] = [16777217, 0, 0, 0]
        self._both_raise_like_numpy(case, "16777217")

    def test_wire_grid_violation_rejected(self):
        case = _minimal_case([{"op": "param", "out": "heap_top", "init": 9, "frozen": True}])
        self._both_raise_like_numpy(case, "grid(heap_top")

    def test_slot_assign_value_grid_violation_rejected(self):
        case = _minimal_case(
            [
                {"op": "param", "out": "v", "init": 7, "frozen": True},
                {"op": "slot_assign", "table": "heap_tag", "index": 1, "value": "v"},
            ]
        )
        self._both_raise_like_numpy(case, "grid(heap_tag")

    def test_slot_assign_bad_indices_rejected(self):
        for idx in (9, -1, 4, 0.4, -0.4, True, "0"):
            with self.subTest(idx=repr(idx)):
                case = _minimal_case(
                    [
                        {"op": "param", "out": "v", "init": 2, "frozen": True},
                        {"op": "slot_assign", "table": "heap_tag", "index": idx, "value": "v"},
                    ]
                )
                self._both_raise_like_numpy(case)

    def test_slot_assign_in_range_matches_numpy(self):
        case = _minimal_case(
            [
                {"op": "param", "out": "v", "init": 2, "frozen": True},
                {"op": "slot_assign", "table": "heap_tag", "index": 1, "value": "v"},
            ]
        )
        ref = evaluate_circuit(case, backend=self.numpy_backend).snapshot(self.numpy_backend)
        eager = evaluate_circuit(case, backend=self.torch_backend).snapshot(self.torch_backend)
        whole = evaluate_circuit_torch(case, device=DEVICE)
        for got in (eager, whole):
            self.assertTrue(states_equal(got, ref))
            self.assertEqual(got["tables"]["heap_tag"][1], 2.0)

    def test_first_violation_reported_in_op_order(self):
        """Grid of the value is checked before a bad static index, as in NumPy."""
        case = _minimal_case(
            [
                {"op": "param", "out": "v", "init": 7, "frozen": True},
                {"op": "slot_assign", "table": "heap_tag", "index": 99, "value": "v"},
            ]
        )
        self._both_raise_like_numpy(case, "grid(heap_tag")

    def test_short_circuit_skips_operand_checks(self):
        """``and``/``or`` must not check an operand the reference never reads.

        The skipped branch holds a literal outside the ±2^24 contract: the
        reference never looks at it, so neither PyTorch path may refuse.
        When the branch is evaluated, both must refuse with NumPy's message.
        """
        bad = {"op": "eq", "args": [16777217, 0]}
        for expr in (
            {"op": "and", "args": [0, bad]},
            {"op": "or", "args": [1, bad]},
        ):
            with self.subTest(op=expr["op"], branch="skipped"):
                case = _minimal_case(
                    [
                        {"op": "boolean", "out": "b", "expr": expr},
                        {"op": "affine", "out": "mode_read", "bias": 0,
                         "terms": [{"w": 1, "x": "b"}]},
                    ]
                )
                self.assertIsNone(_numpy_error(case))
                ref = evaluate_circuit(case, backend=self.numpy_backend).snapshot(
                    self.numpy_backend
                )
                eager = evaluate_circuit(case, backend=self.torch_backend).snapshot(
                    self.torch_backend
                )
                self.assertTrue(states_equal(eager, ref))
                self.assertTrue(states_equal(evaluate_circuit_torch(case, device=DEVICE), ref))
        for expr in (
            {"op": "and", "args": [1, bad]},
            {"op": "or", "args": [0, bad]},
        ):
            with self.subTest(op=expr["op"], branch="evaluated"):
                case = _minimal_case([{"op": "boolean", "out": "b", "expr": expr}])
                self._both_raise_like_numpy(case, "16777217")

    def _reference_outcome(self, case):
        """("ok", snapshot) or (exception type name, message) from NumPy."""
        try:
            snap = evaluate_circuit(case, backend=self.numpy_backend).snapshot(
                self.numpy_backend
            )
            return "ok", snap
        except (ValueError, KeyError, TypeError) as exc:
            return type(exc).__name__, str(exc)

    def _torch_outcomes(self, case):
        out = {}
        for mode, fn in (
            ("eager", lambda: evaluate_circuit(case, backend=self.torch_backend).snapshot(
                self.torch_backend)),
            ("whole", lambda: evaluate_circuit_torch(case, device=DEVICE)),
        ):
            try:
                out[mode] = ("ok", fn())
            except (ValueError, KeyError, TypeError) as exc:
                out[mode] = (type(exc).__name__, str(exc))
        return out

    def _same_as_reference(self, case):
        kind, ref = self._reference_outcome(case)
        for mode, (got_kind, got) in self._torch_outcomes(case).items():
            with self.subTest(mode=mode):
                self.assertEqual(got_kind, kind, f"{mode}: {got}")
                if kind == "ok":
                    self.assertTrue(states_equal(got, ref))
                else:
                    self.assertEqual(got, ref)
        return kind, ref

    def test_short_circuit_skips_missing_and_malformed_operands(self):
        """``and(0, missing_wire)`` is 0 in the reference, not a KeyError.

        The reference evaluates ``and``/``or`` lazily, so a name nothing
        defines, a malformed operand, or an unknown boolean op in the skipped
        branch is never looked at. When the branch is evaluated, the
        reference raises, and both PyTorch paths must raise the same type
        with the same message.
        """
        skipped_bad = [
            "missing_wire",
            {"op": "eq", "args": ["missing_wire", 0]},
            {"op": "eq", "args": [{"op": "eq", "args": [1, 1]}, 0]},
            {"op": "no_such_op", "args": [1, 1]},
            [1, 2],
        ]
        for bad in skipped_bad:
            for expr, evaluated in (
                ({"op": "and", "args": [0, bad]}, False),
                ({"op": "or", "args": [1, bad]}, False),
                ({"op": "and", "args": [1, bad]}, True),
                ({"op": "or", "args": [0, bad]}, True),
            ):
                with self.subTest(expr=json.dumps(expr)):
                    case = _minimal_case(
                        [
                            {"op": "boolean", "out": "b", "expr": expr},
                            {"op": "affine", "out": "mode_read", "bias": 0,
                             "terms": [{"w": 1, "x": "b"}]},
                        ]
                    )
                    kind, _ref = self._same_as_reference(case)
                    if evaluated:
                        self.assertNotEqual(kind, "ok")
                    else:
                        self.assertEqual(kind, "ok")

    def test_missing_name_outside_boolean(self):
        """A read of an undefined name raises KeyError when reached."""
        case = _minimal_case(
            [{"op": "affine", "out": "x", "bias": 0, "terms": [{"w": 1, "x": "nowhere"}]}]
        )
        kind, msg = self._same_as_reference(case)
        self.assertEqual(kind, "KeyError")
        self.assertIn("circuit_name: nowhere", msg)
        # An earlier op's error is still reported first.
        case = _minimal_case(
            [
                {"op": "param", "out": "heap_top", "init": 9, "frozen": True},
                {"op": "affine", "out": "x", "bias": 0, "terms": [{"w": 1, "x": "nowhere"}]},
            ]
        )
        kind, msg = self._same_as_reference(case)
        self.assertEqual(kind, "ValueError")
        self.assertIn("grid(heap_top", msg)

    def test_earlier_runtime_error_beats_later_bad_literal(self):
        """A bad literal in a later op must not pre-empt an earlier op's error."""
        case = _minimal_case(
            [
                {"op": "param", "out": "heap_top", "init": 9, "frozen": True},
                {"op": "param", "out": "x", "init": 16777217, "frozen": True},
            ]
        )
        self._both_raise_like_numpy(case, "grid(heap_top")

    def test_incomplete_then_fail_keeps_incomplete_status(self):
        """index_read OOR latches incomplete; a later fail keeps it (reference)."""
        case = _minimal_case(
            [
                {"op": "index_read", "out": "o", "table": "heap_val", "index": 9},
                {"op": "param", "out": "fail", "init": 1, "frozen": True},
            ]
        )
        ref = evaluate_circuit(case, backend=self.numpy_backend).snapshot(self.numpy_backend)
        self.assertEqual(ref["status"], "incomplete")
        self.assertTrue(states_equal(evaluate_circuit_torch(case, device=DEVICE), ref))

    def test_empty_table_index_read_matches_numpy(self):
        case = _minimal_case(
            [{"op": "index_read", "out": "out", "table": "empty_tab", "index": 0}]
        )
        case["decls"]["tables"].append({"name": "empty_tab", "size": 0, "grid": [0, 3]})
        case["state0"]["tables"]["empty_tab"] = []
        ref = evaluate_circuit(case, backend=self.numpy_backend).snapshot(self.numpy_backend)
        self.assertEqual(ref["status"], "incomplete")
        eager = evaluate_circuit(case, backend=self.torch_backend).snapshot(self.torch_backend)
        whole = evaluate_circuit_torch(case, device=DEVICE)
        self.assertTrue(states_equal(eager, ref))
        self.assertTrue(states_equal(whole, ref))
        val, ok = index_read_tensor(self.torch_backend.zeros(0), 0)
        self.assertEqual(float(val), 0.0)
        self.assertFalse(bool(ok))

    def test_index_read_tensor_out_of_range(self):
        table = self.torch_backend.copy_vector([10.0, 20.0, 30.0])
        for idx, want, inb in ((1, 20.0, True), (9, 0.0, False), (-1, 0.0, False)):
            v, ok = index_read_tensor(table, idx)
            self.assertEqual(float(v), want)
            self.assertEqual(bool(ok), inb)

    def test_round_index_helper_matches_a3(self):
        b = self.torch_backend
        for value, want in ((3.0, 3), (3.4, 3), (3.5, 4), (3.7, 4), (-0.4, 0), (-0.6, -1)):
            self.assertEqual(b.floor_add_half(value), want)
            self.assertEqual(self.numpy_backend.floor_add_half(value), want)

    def test_missing_cuda_is_reported(self):
        if torch.cuda.is_available():
            self.skipTest("CUDA present; nothing to refuse")
        with self.assertRaises(RuntimeError):
            resolve_device("cuda")
        with self.assertRaises(RuntimeError):
            TorchBackend(device="cuda")


if __name__ == "__main__":
    if not HAVE_TORCH:
        print("SKIP: torch not installed", file=sys.stderr)
        sys.exit(0)
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestWamCircuitTorchParity)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    print(f"TORCH_PARITY_COUNTS device={DEVICE} jax_m1={HAVE_JAX} "
          f"jax_steps={HAVE_JAX and JAX_STEPS} "
          + " ".join(f"{k}={v}" for k, v in sorted(TestWamCircuitTorchParity.counts.items())))
    sys.exit(0 if result.wasSuccessful() else 1)
