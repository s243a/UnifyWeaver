#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Rotating-counter first slice (WAM_CIRCUIT_NUMBERS_PROPOSAL.md).

Standalone NumPy prototype under prototypes/wam_circuit_numbers/. No Circuit IR
imports. CI installs numpy in the Circuit IR step; local runs skip if missing.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

try:
    import numpy as np

    HAVE_NUMPY = True
except ImportError:  # pragma: no cover
    HAVE_NUMPY = False

if HAVE_NUMPY:
    from prototypes.wam_circuit_numbers.benchmark import (
        SEED,
        measure_L,
        run_benchmark,
        run_carry_case,
        run_decision_cases,
        run_sweep,
    )
    from prototypes.wam_circuit_numbers.layouts import LAYOUTS, RANGE_N, decide_overflow_step
    from prototypes.wam_circuit_numbers.precision import PRECISIONS, store


@unittest.skipUnless(HAVE_NUMPY, "numpy not installed")
class TestPrecisionStorage(unittest.TestCase):
    def test_precisions_roundtrip_unit_circle(self):
        angle = np.linspace(0, 2 * np.pi, 64, endpoint=False).astype(np.float32)
        pairs = np.stack([np.cos(angle), np.sin(angle)], axis=-1)
        for precision in PRECISIONS:
            stored = store(pairs, precision)
            self.assertEqual(stored.dtype, np.float32)
            self.assertEqual(stored.shape, pairs.shape)
            # int8 is coarse but must stay in [-1, 1]
            self.assertTrue(np.all(stored <= 1.0 + 1e-5))
            self.assertTrue(np.all(stored >= -1.0 - 1e-5))

    def test_bf16_ties_to_even(self):
        # Construct a float32 whose lower 16 bits are exactly 0x8000 (tie).
        # bits = (upper_16 << 16) | 0x8000
        # When bit 16 of the original is 0, tie stays (even); when 1, round up.
        even_keep = np.array([np.uint32(0x3F800000 | 0x8000)], dtype=np.uint32).view(
            np.float32
        )
        odd_keep = np.array([np.uint32(0x3F810000 | 0x8000)], dtype=np.uint32).view(
            np.float32
        )
        e = store(even_keep, "bf16").view(np.uint32)[0]
        o = store(odd_keep, "bf16").view(np.uint32)[0]
        self.assertEqual(e & np.uint32(0xFFFF), np.uint32(0))
        self.assertEqual(o & np.uint32(0xFFFF), np.uint32(0))
        # even mantissa LSB kept → no round-up; odd → round-up
        self.assertEqual(e, np.uint32(0x3F800000))
        self.assertEqual(o, np.uint32(0x3F820000))

    def test_int8_symmetric_clip(self):
        x = np.array([1.0, -1.0, 0.5, 2.0, -2.0], dtype=np.float32)
        q = store(x, "int8")
        # clip to ±127/127
        self.assertTrue(np.allclose(q[0], 1.0))
        self.assertTrue(np.allclose(q[1], -1.0))
        self.assertTrue(np.allclose(q[3], 1.0))
        self.assertTrue(np.allclose(q[4], -1.0))


@unittest.skipUnless(HAVE_NUMPY, "numpy not installed")
class TestLayouts(unittest.TestCase):
    def test_layout_pair_budgets(self):
        self.assertEqual(LAYOUTS["residue_7_11_13_17"].n_pairs, 4)
        self.assertEqual(LAYOUTS["digit_ones_replica"].n_pairs, 4)
        self.assertEqual(LAYOUTS["digit_order_hint"].n_pairs, 4)
        self.assertEqual(LAYOUTS["residue_7_11_13"].n_pairs, 3)
        self.assertEqual(LAYOUTS["digit_base10"].n_pairs, 3)

    def test_encode_decode_identity_fp32(self):
        values = np.arange(RANGE_N, dtype=np.int64)
        for name, layout in LAYOUTS.items():
            pairs = layout.encode(values)
            pairs = store(pairs, "fp32")
            decoded = layout.decode(pairs, overflow_policy="trap")
            for v in values:
                d = decoded[int(v)]
                self.assertFalse(d.overflow, msg=f"{name} v={v}")
                if d.fallback:
                    continue
                self.assertEqual(d.value, int(v), msg=f"{name} v={v}")

    def test_plus_one_carries(self):
        for name, layout in LAYOUTS.items():
            for start in (9, 99):
                ok, detail = run_carry_case(layout, "fp32", start, cleanup_every_step=True)
                self.assertTrue(ok, msg=f"{name} {start}: {detail}")


@unittest.skipUnless(HAVE_NUMPY, "numpy not installed")
class TestOverflowAndOrder(unittest.TestCase):
    def test_trap_never_aliases_zero(self):
        for name, layout in LAYOUTS.items():
            d = decide_overflow_step(layout, 999, "fp32", "trap", store)
            self.assertTrue(d.overflow, msg=name)
            self.assertNotEqual(d.value, 0, msg=name)

    def test_wrap_modulus_range(self):
        for name, layout in LAYOUTS.items():
            d = decide_overflow_step(layout, 999, "fp32", "wrap", store)
            self.assertFalse(d.overflow, msg=name)
            self.assertEqual(d.value, 0, msg=f"{name}: {d}")

    def test_int8_order_decisions(self):
        cases = run_decision_cases(precisions=("int8",))
        order = [c for c in cases if c.case.startswith("order_")]
        self.assertGreaterEqual(len(order), 3 * len(LAYOUTS))
        failures = [c for c in order if not c.ok]
        self.assertEqual(
            failures,
            [],
            msg="order failures: "
            + ", ".join(f"{f.layout}/{f.case}: {f.detail}" for f in failures),
        )


@unittest.skipUnless(HAVE_NUMPY, "numpy not installed")
class TestBenchmarkSmoke(unittest.TestCase):
    def test_seed_constant(self):
        self.assertEqual(SEED, 20261206)

    def test_short_sweep_fp32_k1_cleanup(self):
        layout = LAYOUTS["residue_7_11_13_17"]
        metrics = run_sweep(layout, "fp32", k=1, cleanup_every_step=True)
        self.assertEqual(metrics.wrong_decodes, 0)
        self.assertEqual(metrics.wrong_decisions, 0)

    def test_measure_L_fp32_k1_at_least_base10(self):
        # Sanity: with cleanup, fp32 should sustain at least 10 levels at k=1.
        L = measure_L("fp32", k=1, max_L=64)
        self.assertGreaterEqual(L, 10)

    def test_full_benchmark_keys_and_counts(self):
        # Full first-slice run (sweeps × layouts × precisions × k × cleanup + L).
        results = run_benchmark()
        self.assertEqual(results["seed"], SEED)
        n_layouts = len(LAYOUTS)
        n_prec = len(PRECISIONS)
        n_k = 4
        n_cleanup = 2
        self.assertEqual(len(results["sweeps"]), n_layouts * n_prec * n_k * n_cleanup)
        self.assertEqual(len(results["L"]), n_prec * 2)  # k=64 and k=512
        self.assertTrue(results["decisions"])


if __name__ == "__main__":
    unittest.main()
