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
        COMPILER_LEVELS,
        SEED,
        format_ranges,
        measure_passing_sizes,
        run_benchmark,
        run_carry_case,
        run_decision_cases,
        run_sweep,
        sizes_to_ranges,
        trial_one_pair,
        validate_compiler_levels,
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
            self.assertTrue(np.all(stored <= 1.0 + 1e-5))
            self.assertTrue(np.all(stored >= -1.0 - 1e-5))

    def test_bf16_ties_to_even(self):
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
        self.assertEqual(e, np.uint32(0x3F800000))
        self.assertEqual(o, np.uint32(0x3F820000))

    def test_int8_symmetric_clip(self):
        x = np.array([1.0, -1.0, 0.5, 2.0, -2.0], dtype=np.float32)
        q = store(x, "int8")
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
            self.assertIn(d.trap_source, ("phase", "host"), msg=name)

    def test_trap_source_labels(self):
        # Residue+check can surface 1000 as CRT out-of-range (phase).
        res = decide_overflow_step(
            LAYOUTS["residue_7_11_13_17"], 999, "fp32", "trap", store
        )
        self.assertEqual(res.trap_source, "phase")
        # Pure digits alias 1000→0; host range check traps.
        dig = decide_overflow_step(LAYOUTS["digit_base10"], 999, "fp32", "trap", store)
        self.assertEqual(dig.trap_source, "host")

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
class TestSizeSweep(unittest.TestCase):
    def test_sizes_to_ranges(self):
        self.assertEqual(sizes_to_ranges([1, 2, 3, 5, 7, 8]), [(1, 3), (5, 5), (7, 8)])
        self.assertEqual(format_ranges([(1, 3), (5, 5)]), "1–3, 5")

    def test_int8_nonmonotonic_and_largest_432(self):
        # Reviewer: 380 fails, 381 passes, largest passing is 432 (both k).
        self.assertFalse(trial_one_pair("int8", 64, 380))
        self.assertTrue(trial_one_pair("int8", 64, 381))
        self.assertTrue(trial_one_pair("int8", 64, 432))
        self.assertFalse(trial_one_pair("int8", 64, 433))
        for k in (64, 512):
            result = measure_passing_sizes("int8", k, max_L=512)
            self.assertEqual(result.largest_passing, 432)
            self.assertNotIn(380, result.passing_sizes)
            self.assertIn(381, result.passing_sizes)
            self.assertIn(432, result.passing_sizes)
            self.assertFalse(result.all_pass_to_cap)
            self.assertIn("not a guarantee", result.note)

    def test_compiler_levels_validated(self):
        rows = validate_compiler_levels(precisions=("fp32", "int8"), ks=(64,))
        levels = {r.level for r in rows}
        self.assertEqual(levels, set(COMPILER_LEVELS))
        # fp32 must pass every compiler alphabet at k=64.
        for r in rows:
            if r.precision == "fp32":
                self.assertTrue(r.passed, msg=r)


@unittest.skipUnless(HAVE_NUMPY, "numpy not installed")
class TestFallbackSplit(unittest.TestCase):
    def test_residue_check_fallbacks_are_bound_crossing(self):
        layout = LAYOUTS["residue_7_11_13_17"]
        m = run_sweep(layout, "int8", k=512, cleanup_every_step=True)
        self.assertEqual(m.exact_fallbacks, 511)
        self.assertEqual(m.exact_fallbacks_in_range, 0)
        self.assertEqual(m.exact_fallbacks_bound_crossing, 511)
        # expected=1000 (start=488) is CRT out-of-range → phase trap.
        self.assertEqual(m.traps_phase, 1)
        self.assertEqual(m.traps_host, 0)

    def test_digit_alias_counts_host_trap(self):
        layout = LAYOUTS["digit_base10"]
        m = run_sweep(layout, "fp32", k=1, cleanup_every_step=True)
        # Only start=999 crosses; phases alias to 0 → host trap label + host-bound alias.
        self.assertEqual(m.traps_host, 1)
        self.assertEqual(m.traps_phase, 0)
        self.assertEqual(m.host_bound_aliases, 1)
        self.assertEqual(m.false_overflows, 0)
        self.assertEqual(m.wrong_decisions, 1)


@unittest.skipUnless(HAVE_NUMPY, "numpy not installed")
class TestBenchmarkSmoke(unittest.TestCase):
    def test_seed_constant(self):
        self.assertEqual(SEED, 20261206)

    def test_short_sweep_fp32_k1_cleanup(self):
        layout = LAYOUTS["residue_7_11_13_17"]
        metrics = run_sweep(layout, "fp32", k=1, cleanup_every_step=True)
        self.assertEqual(metrics.wrong_decodes, 0)
        self.assertEqual(metrics.wrong_decisions, 0)

    def test_full_benchmark_keys_and_counts(self):
        results = run_benchmark()
        self.assertEqual(results["seed"], SEED)
        n_layouts = len(LAYOUTS)
        n_prec = len(PRECISIONS)
        n_k = 4
        n_cleanup = 2
        self.assertEqual(len(results["sweeps"]), n_layouts * n_prec * n_k * n_cleanup)
        self.assertEqual(len(results["L"]), n_prec * 2)
        self.assertEqual(len(results["compiler_levels"]), n_prec * 2 * len(COMPILER_LEVELS))
        self.assertTrue(results["decisions"])
        # Sweep rows expose the split fallback / trap / decision fields.
        sample = results["sweeps"][0]
        for key in (
            "exact_fallbacks_in_range",
            "exact_fallbacks_bound_crossing",
            "traps_phase",
            "traps_host",
            "false_overflows",
            "host_bound_aliases",
        ):
            self.assertIn(key, sample)
        self.assertEqual(
            sample["wrong_decisions"],
            sample["false_overflows"] + sample["host_bound_aliases"],
        )


if __name__ == "__main__":
    unittest.main()
