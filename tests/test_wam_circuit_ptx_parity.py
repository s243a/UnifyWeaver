#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""PTX backend: exact parity of the lowering, and kernels that assemble.

Three layers, each skipped cleanly when its tool is missing:

1. **Lowering parity (no GPU).** Every M1 final state and every step of
   every M2a and M2b/M2c trace (M2b/M2c includes the call/execute
   argument-conflict fuzz shapes) is run through the generated instruction
   list by the PTX-semantics CPU interpreter (``engine="sim"``) and must
   equal the Prolog ``expected`` data and NumPy exactly. The exact-mode
   regressions must raise NumPy's exact message.
2. **Assembly (no GPU).** Every distinct generated kernel must assemble
   with ``ptxas`` for ``sm_75`` (and a newer target), using ``ptxas`` from
   PATH or the ``nvidia-cuda-nvcc-cu12`` wheel.
3. **GPU parity.** With ``WAM_CIRCUIT_PTX_ENGINE=cuda`` and a CUDA device
   visible to ``cuda-python``, layer 1 runs on the GPU instead, plus a
   batched launch check.
"""

from __future__ import annotations

import hashlib
import json
import math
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
    import numpy as np  # noqa: F401

    HAVE_NUMPY = True
except ImportError:
    HAVE_NUMPY = False

from wam_circuit_fixture_cache import load_fixtures  # noqa: E402

ENGINE = os.environ.get("WAM_CIRCUIT_PTX_ENGINE", "sim")

if HAVE_NUMPY:
    from wam_circuit_py.backend import FP32_EXACT_INT_MAX
    from wam_circuit_py.evaluator import evaluate_circuit, evaluate_steps, states_equal
    from wam_circuit_py.numpy_backend import NumpyBackend
    from wam_circuit_py.ptx_backend import (
        PtxCircuit,
        assemble_ptx,
        cuda_available,
        evaluate_circuit_ptx,
        evaluate_steps_ptx,
        find_ptxas,
    )
    from wam_circuit_py.ptx_codegen import (
        _cvt_rzi_s64_f32,
        emit_ptx,
        lower_circuit,
        state_within_grids,
    )

    HAVE_PTXAS = find_ptxas() is not None
else:  # pragma: no cover
    HAVE_PTXAS = False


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


def _numpy_error(case):
    try:
        evaluate_circuit(case, backend=NumpyBackend())
    except ValueError as exc:
        return str(exc)
    return None


def _engine_ready() -> bool:
    return ENGINE == "sim" or (ENGINE == "cuda" and cuda_available())


@unittest.skipUnless(HAVE_NUMPY, "numpy not installed")
@unittest.skipUnless(
    ENGINE == "sim" or not HAVE_NUMPY or _engine_ready(),
    "WAM_CIRCUIT_PTX_ENGINE=cuda but no CUDA device visible to cuda-python",
)
class TestPtxLoweringParity(unittest.TestCase):
    counts: dict = {}

    @classmethod
    def setUpClass(cls):
        cls.m1 = load_fixtures("m1", label="M1")
        cls.m2a = load_fixtures("m2a", label="M2a")
        cls.m2bc = load_fixtures("m2bc", label="M2b/M2c")
        cls.nb = NumpyBackend()

    # The three forms of the lowering: the default (grid-assuming when
    # state0 allows, provable checks left out, f32 fast paths), the general
    # kernel that assumes only ±2^24, and paranoid (every reference check).
    VARIANTS = (
        ("default", {}),
        ("no_grid_assumption", {"assume_grids": False}),
        ("paranoid", {"paranoid": True}),
    )

    def test_m1_final_states(self):
        for case in self.m1:
            ref = evaluate_circuit(case, backend=self.nb).snapshot(self.nb)
            for label, kw in self.VARIANTS:
                with self.subTest(name=case["name"], variant=label):
                    got = evaluate_circuit_ptx(case, engine=ENGINE, **kw)
                    self.assertTrue(states_equal(got, case["expected"]), case["name"])
                    self.assertTrue(states_equal(got, ref), case["name"])
        type(self).counts["m1"] = len(self.m1)

    def _steps(self, cases, label, engine=ENGINE, **kw):
        n = 0
        for case in cases:
            name = case["name"]
            with self.subTest(name=name, variant=json.dumps(kw)):
                trace, final = evaluate_steps_ptx(case, engine=engine, **kw)
                np_trace, np_final = evaluate_steps(case, backend=self.nb)
                np_trace = [s.snapshot(self.nb) for s in np_trace]
                exp = case["expected_trace"]
                self.assertEqual(len(trace), len(exp), name)
                self.assertEqual(len(trace), len(np_trace), name)
                for i, got in enumerate(trace):
                    if not (states_equal(got, exp[i]) and states_equal(got, np_trace[i])):
                        self.fail(f"PTX {label} step {i + 1} mismatch for {name}")
                    n += 1
                self.assertTrue(states_equal(final, case["expected"]), name)
                self.assertTrue(states_equal(final, np_final.snapshot(self.nb)), name)
        return n

    def test_m2a_step_traces(self):
        type(self).counts["m2a_steps"] = self._steps(self.m2a, "M2a")

    def test_m2bc_step_traces(self):
        type(self).counts["m2bc_steps"] = self._steps(self.m2bc, "M2b/M2c")

    def test_step_traces_other_variants(self):
        """The general and paranoid kernels on a slice of the step fixtures."""
        sample = self.m2a[:15] + self.m2bc[:10]
        n = 0
        for _label, kw in self.VARIANTS[1:]:
            # A paranoid machine step keeps every check (12,000 or more), and
            # the CUDA driver needs minutes and many GB of RAM to compile it.
            engine = "sim" if _label == "paranoid" else ENGINE
            n += self._steps(sample, "variant", engine=engine, **kw)
        type(self).counts["variant_steps"] = n

    def test_state0_outside_grid_uses_general_kernel(self):
        """state0 may break its grid (the reference allows it); no assumption then.

        heap_val[0] = 5,000,000 is outside its [0, 1,000,000] grid. Times 4
        it is 20,000,000 > 2^24, which the reference rejects. A kernel that
        assumed the grid would drop that check.
        """
        case = _minimal_case(
            [{"op": "index_read", "out": "x", "table": "heap_val", "index": 0},
             {"op": "affine", "out": "y", "bias": 0, "terms": [{"w": 4, "x": "x"}]}],
            tables={"heap_tag": [0, 0, 0, 0], "heap_val": [5_000_000, 20, 30, 40]},
        )
        self.assertFalse(PtxCircuit(case).assume_grids)
        self._raises_like_numpy(case, "affine_product", "20000000")
        with self.assertRaises(ValueError):
            PtxCircuit(case, assume_grids=True)

    # -- exact-mode regressions -------------------------------------------
    def _raises_like_numpy(self, case, *must_contain):
        ref = _numpy_error(case)
        self.assertIsNotNone(ref)
        for s in must_contain:
            self.assertIn(s, ref)
        with self.assertRaises(ValueError) as ctx:
            evaluate_circuit_ptx(case, engine=ENGINE)
        self.assertEqual(str(ctx.exception), ref)

    def _matches_numpy(self, case):
        ref = evaluate_circuit(case, backend=self.nb).snapshot(self.nb)
        got = evaluate_circuit_ptx(case, engine=ENGINE)
        self.assertTrue(states_equal(got, ref), json.dumps([got, ref]))
        return got

    def test_case_a_fractional_index(self):
        x = float(np.nextafter(np.float32(0.5), np.float32(0.0)))
        self._raises_like_numpy(
            _minimal_case([{"op": "index_read", "out": "o", "table": "heap_val", "index": x}]),
            "fp32_exact_int",
        )

    def test_case_b_affine_overflow(self):
        m = FP32_EXACT_INT_MAX
        self._raises_like_numpy(
            _minimal_case(
                [{"op": "affine", "out": "o", "bias": 0,
                  "terms": [{"w": m, "x": 1}, {"w": 1, "x": 1}, {"w": -m, "x": 1}]}]
            ),
            "16777217",
        )

    def test_affine_temp_plus_one(self):
        m = FP32_EXACT_INT_MAX
        self._raises_like_numpy(
            _minimal_case(
                [{"op": "affine", "out": "x", "bias": m, "terms": []},
                 {"op": "affine", "out": "o", "bias": 1, "terms": [{"w": 1, "x": "x"}]}]
            ),
            "16777217",
        )

    def test_weight_too_large_with_zero_input(self):
        self._raises_like_numpy(
            _minimal_case(
                [{"op": "affine", "out": "o", "bias": 0,
                  "terms": [{"w": FP32_EXACT_INT_MAX + 1, "x": 0}]}]
            ),
            "16777217",
        )

    def test_reglu_negative_gate_and_product(self):
        case = _minimal_case(
            [{"op": "param", "out": "g", "init": -3, "frozen": True},
             {"op": "param", "out": "v", "init": 5, "frozen": True},
             {"op": "reglu", "out": "r", "gate": "g", "val": "v"},
             {"op": "affine", "out": "heap_top", "bias": 2, "terms": [{"w": 1, "x": "r"}]},
             {"op": "reglu", "out": "r2", "gate": 4096, "val": 4097}]
        )
        self._raises_like_numpy(case, "reglu_product")
        case["ops"].pop()
        self.assertEqual(self._matches_numpy(case)["wires"]["heap_top"], 2.0)

    def test_param_and_state_validated_before_cast(self):
        self._raises_like_numpy(
            _minimal_case([{"op": "param", "out": "o", "init": 16777217, "frozen": True}]),
            "16777217",
        )
        case = _minimal_case([])
        case["state0"]["tables"]["heap_val"] = [16777217, 0, 0, 0]
        self._raises_like_numpy(case, "16777217")

    def test_eq_round_large_integer(self):
        case = _minimal_case(
            [{"op": "boolean", "out": "b",
              "expr": {"op": "eq_round", "args": [8388609, 8388609]}},
             {"op": "affine", "out": "mode_read", "bias": 0, "terms": [{"w": 1, "x": "b"}]}]
        )
        self.assertEqual(self._matches_numpy(case)["wires"]["mode_read"], 1.0)

    def test_grid_violations(self):
        self._raises_like_numpy(
            _minimal_case([{"op": "param", "out": "heap_top", "init": 9, "frozen": True}]),
            "grid(heap_top",
        )
        self._raises_like_numpy(
            _minimal_case(
                [{"op": "param", "out": "v", "init": 7, "frozen": True},
                 {"op": "slot_assign", "table": "heap_tag", "index": 1, "value": "v"}]
            ),
            "grid(heap_tag",
        )

    def test_slot_assign_indices(self):
        for idx in (9, -1, 4, 0.4, -0.4, True, "0"):
            with self.subTest(idx=repr(idx)):
                self._raises_like_numpy(
                    _minimal_case(
                        [{"op": "param", "out": "v", "init": 2, "frozen": True},
                         {"op": "slot_assign", "table": "heap_tag", "index": idx, "value": "v"}]
                    )
                )
        got = self._matches_numpy(
            _minimal_case(
                [{"op": "param", "out": "v", "init": 2, "frozen": True},
                 {"op": "slot_assign", "table": "heap_tag", "index": 3, "value": "v"},
                 {"op": "index_read", "out": "r", "table": "heap_tag", "index": 3},
                 {"op": "affine", "out": "heap_top", "bias": 0, "terms": [{"w": 1, "x": "r"}]}]
            )
        )
        self.assertEqual(got["wires"]["heap_top"], 2.0)

    def test_first_violation_in_op_order(self):
        self._raises_like_numpy(
            _minimal_case(
                [{"op": "param", "out": "heap_top", "init": 9, "frozen": True},
                 {"op": "param", "out": "x", "init": 16777217, "frozen": True}]
            ),
            "grid(heap_top",
        )

    def test_short_circuit(self):
        bad = {"op": "eq", "args": [16777217, 0]}
        for expr in ({"op": "and", "args": [0, bad]}, {"op": "or", "args": [1, bad]},
                     {"op": "not", "args": [{"op": "and", "args": [0, bad]}]}):
            with self.subTest(expr=json.dumps(expr)):
                self._matches_numpy(
                    _minimal_case(
                        [{"op": "boolean", "out": "b", "expr": expr},
                         {"op": "affine", "out": "mode_read", "bias": 0,
                          "terms": [{"w": 1, "x": "b"}]}]
                    )
                )
        for expr in ({"op": "and", "args": [1, bad]}, {"op": "or", "args": [0, bad]}):
            with self.subTest(expr=json.dumps(expr)):
                self._raises_like_numpy(
                    _minimal_case([{"op": "boolean", "out": "b", "expr": expr}]), "16777217"
                )

    def _try_outcome(self, fn):
        try:
            return "ok", fn()
        except (ValueError, KeyError, TypeError) as exc:
            return type(exc).__name__, str(exc)

    def _same_as_reference(self, case):
        kind, ref = self._try_outcome(
            lambda: evaluate_circuit(case, backend=self.nb).snapshot(self.nb)
        )
        got_kind, got = self._try_outcome(lambda: evaluate_circuit_ptx(case, engine=ENGINE))
        self.assertEqual(got_kind, kind, got)
        if kind == "ok":
            self.assertTrue(states_equal(got, ref))
        else:
            self.assertEqual(got, ref)
        return kind, ref

    def test_short_circuit_skips_missing_and_malformed_operands(self):
        """``and(0, missing_wire)`` is 0 in the reference, not a KeyError."""
        for bad in (
            "missing_wire",
            {"op": "eq", "args": ["missing_wire", 0]},
            {"op": "eq", "args": [{"op": "eq", "args": [1, 1]}, 0]},
            {"op": "no_such_op", "args": [1, 1]},
            [1, 2],
        ):
            for expr, evaluated in (
                ({"op": "and", "args": [0, bad]}, False),
                ({"op": "or", "args": [1, bad]}, False),
                ({"op": "and", "args": [1, bad]}, True),
                ({"op": "or", "args": [0, bad]}, True),
            ):
                with self.subTest(expr=json.dumps(expr)):
                    kind, _ = self._same_as_reference(
                        _minimal_case(
                            [{"op": "boolean", "out": "b", "expr": expr},
                             {"op": "affine", "out": "mode_read", "bias": 0,
                              "terms": [{"w": 1, "x": "b"}]}]
                        )
                    )
                    self.assertEqual(kind != "ok", evaluated)

    def test_missing_name_and_unknown_op(self):
        kind, msg = self._same_as_reference(
            _minimal_case([{"op": "affine", "out": "x", "bias": 0,
                            "terms": [{"w": 1, "x": "nowhere"}]}])
        )
        self.assertEqual(kind, "KeyError")
        self.assertIn("circuit_name: nowhere", msg)
        kind, msg = self._same_as_reference(
            _minimal_case([{"op": "param", "out": "heap_top", "init": 9, "frozen": True},
                           {"op": "affine", "out": "x", "bias": 0,
                            "terms": [{"w": 1, "x": "nowhere"}]}])
        )
        self.assertEqual(kind, "ValueError")
        self.assertIn("grid(heap_top", msg)
        kind, msg = self._same_as_reference(_minimal_case([{"op": "teleport", "out": "x"}]))
        self.assertEqual(kind, "ValueError")
        self.assertIn("unsupported circuit op", msg)

    def test_out_of_range_reads_and_status(self):
        for idx in (9, -1):
            self.assertEqual(
                self._matches_numpy(
                    _minimal_case([{"op": "index_read", "out": "o", "table": "heap_val", "index": idx}])
                )["status"],
                "incomplete",
            )
        got = self._matches_numpy(
            _minimal_case(
                [{"op": "index_read", "out": "o", "table": "heap_val", "index": 9},
                 {"op": "param", "out": "fail", "init": 1, "frozen": True}]
            )
        )
        self.assertEqual(got["status"], "incomplete")
        case = _minimal_case([{"op": "index_read", "out": "o", "table": "empty", "index": 0}])
        case["decls"]["tables"].append({"name": "empty", "size": 0, "grid": [0, 3]})
        case["state0"]["tables"]["empty"] = []
        self.assertEqual(self._matches_numpy(case)["status"], "incomplete")

    def test_cvt_rzi_semantics(self):
        self.assertEqual(_cvt_rzi_s64_f32(float("nan")), 0)
        self.assertEqual(_cvt_rzi_s64_f32(-0.9), 0)
        self.assertEqual(_cvt_rzi_s64_f32(2.9), 2)
        self.assertEqual(_cvt_rzi_s64_f32(float("inf")), (1 << 63) - 1)
        self.assertEqual(_cvt_rzi_s64_f32(-1e30), -(1 << 63))
        self.assertTrue(math.isfinite(float(_cvt_rzi_s64_f32(3e20))))


@unittest.skipUnless(HAVE_NUMPY and HAVE_PTXAS, "ptxas not found (pip install nvidia-cuda-nvcc-cu12)")
class TestPtxAssembles(unittest.TestCase):
    """Every distinct generated kernel assembles with ptxas (no GPU needed)."""

    def test_all_fixture_kernels_assemble(self):
        """The kernels PtxCircuit runs (grid-assuming where state0 allows).

        The general (no grid assumption) kernels are also assembled for the
        small M1 set; for the step sets they are several times larger and
        would take far longer, and their lowering is covered by the
        simulator variants above.
        """
        seen = {}
        for kind, label in (("m1", "M1"), ("m2a", "M2a"), ("m2bc", "M2b/M2c")):
            for case in load_fixtures(kind, label=label):
                variants = [state_within_grids(case)]
                if kind == "m1":
                    variants.append(False)
                for assume in set(variants):
                    ptx = emit_ptx(lower_circuit(case, assume_grids=assume))
                    key = hashlib.sha256(ptx.encode()).hexdigest()
                    seen.setdefault(key, (case["name"], ptx))
        # ptxas runs out of process, so a thread pool assembles in parallel.
        from concurrent.futures import ThreadPoolExecutor

        def one(item):
            name, ptx = item
            ok, err = assemble_ptx(ptx, target="sm_75")
            return None if ok else (name, err[:500])

        workers = max(1, min(8, os.cpu_count() or 1))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            failures = [f for f in pool.map(one, seen.values()) if f is not None]
        TestPtxLoweringParity.counts["distinct_kernels_sm_75"] = len(seen)
        self.assertEqual(failures, [], f"{len(failures)} of {len(seen)} kernels failed")

    def test_target_is_a_parameter(self):
        case = _minimal_case(
            [{"op": "index_read", "out": "o", "table": "heap_val", "index": 2},
             {"op": "boolean", "out": "b", "expr": {"op": "and", "args": ["o", 1]}},
             {"op": "reglu", "out": "r", "gate": "b", "val": "o"}]
        )
        for target, version in (("sm_75", "7.0"), ("sm_86", "7.1"), ("sm_89", "7.8")):
            with self.subTest(target=target):
                ptx = emit_ptx(lower_circuit(case), target=target, ptx_version=version)
                self.assertIn(f".target {target}", ptx)
                ok, err = assemble_ptx(ptx, target=target)
                self.assertTrue(ok, err)


@unittest.skipUnless(
    HAVE_NUMPY and ENGINE == "cuda" and cuda_available(), "needs WAM_CIRCUIT_PTX_ENGINE=cuda and a GPU"
)
class TestPtxGpuBatch(unittest.TestCase):
    """A batched launch gives every thread the single-state answer."""

    def test_batch_matches_single(self):
        case = load_fixtures("m2bc", label="M2b/M2c")[0]
        c = PtxCircuit(case, engine="cuda")
        try:
            slots, tables, _ = c.initial_state()
            k = c._kernel
            batch = 257
            k.upload("slots", np.tile(np.asarray(slots, dtype=np.float32), batch))
            k.upload("tables", np.tile(np.asarray(tables or [0.0], dtype=np.float32), batch))
            k.upload("viol", np.zeros(batch, dtype=np.uint32))
            k.upload("bad", np.zeros(batch, dtype=np.float64))
            k.upload("latch", np.zeros(batch, dtype=np.uint32))
            k.launch(batch)
            k.synchronize()
            out = k.download("slots", np.zeros(batch * len(slots), dtype=np.float32))
            single, _t, _v, _b, _l = c._raw_step(list(slots), list(tables))
            rows = out.reshape(batch, len(slots))
            for row in rows:
                self.assertEqual([float(x) for x in row], single)
        finally:
            c.close()


if __name__ == "__main__":
    loader = unittest.defaultTestLoader
    suite = unittest.TestSuite(
        [
            loader.loadTestsFromTestCase(TestPtxLoweringParity),
            loader.loadTestsFromTestCase(TestPtxAssembles),
            loader.loadTestsFromTestCase(TestPtxGpuBatch),
        ]
    )
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    print(
        f"PTX_PARITY_COUNTS engine={ENGINE} ptxas={HAVE_PTXAS} "
        + " ".join(f"{k}={v}" for k, v in sorted(TestPtxLoweringParity.counts.items()))
    )
    sys.exit(0 if result.wasSuccessful() else 1)
