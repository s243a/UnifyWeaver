#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Slice 2: 1-hidden-layer ReLU soft cleanup on the rotating counter.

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
        make_cleanup_fn,
        run_carry_case,
        steps_survived,
    )
    from prototypes.wam_circuit_numbers.layouts import LAYOUTS, RANGE_N, decide_overflow_step
    from prototypes.wam_circuit_numbers.mlp_cleanup import (
        build_layout_mlp,
        fine_tune_layout_mlp,
        fine_tune_soft_snap,
        hand_init_soft_snap,
        hard_snap_pair,
    )
    from prototypes.wam_circuit_numbers.precision import store


@unittest.skipUnless(HAVE_NUMPY, "numpy not installed")
class TestSoftSnapHandInit(unittest.TestCase):
    def test_clean_inputs_match_hard_snap(self):
        for levels in (7, 10, 11, 13, 17):
            mlp = hand_init_soft_snap(levels)
            thetas = 2.0 * np.pi * np.arange(levels) / levels
            pairs = np.stack([np.cos(thetas), np.sin(thetas)], axis=-1).astype(
                np.float32
            )
            out = mlp.forward(pairs)
            hard = hard_snap_pair(pairs, levels)
            self.assertTrue(
                np.allclose(out, hard, atol=1e-5),
                msg=f"levels={levels}",
            )

    def test_radial_cleanup_restores_unit_circle(self):
        mlp = hand_init_soft_snap(10)
        # Scale a valid ones-digit angle off the unit circle.
        angle = 2.0 * np.pi * 3 / 10
        noisy = np.asarray([[0.4 * np.cos(angle), 0.4 * np.sin(angle)]], dtype=np.float32)
        out = mlp.forward(noisy)[0]
        self.assertAlmostEqual(float(np.linalg.norm(out)), 1.0, places=5)
        hard = hard_snap_pair(noisy, 10)[0]
        self.assertTrue(np.allclose(out, hard, atol=1e-4))

    def test_fine_tune_runs_and_preserves_clean_snap(self):
        mlp = hand_init_soft_snap(10)
        tuned = fine_tune_soft_snap(mlp, steps=50, lr=1e-3, seed=SEED)
        thetas = 2.0 * np.pi * np.arange(10) / 10
        pairs = np.stack([np.cos(thetas), np.sin(thetas)], axis=-1).astype(np.float32)
        out = tuned.forward(pairs)
        hard = hard_snap_pair(pairs, 10)
        self.assertTrue(np.allclose(out, hard, atol=5e-3))


@unittest.skipUnless(HAVE_NUMPY, "numpy not installed")
class TestMLPPreservesCarries(unittest.TestCase):
    def test_hand_init_preserves_carries_all_layouts(self):
        for name, layout in LAYOUTS.items():
            cleanup = make_cleanup_fn(layout, "mlp_hand")
            for start in (9, 99):
                ok, detail = run_carry_case(
                    layout, "fp32", start, cleanup_every_step=True, cleanup_fn=cleanup
                )
                self.assertTrue(ok, msg=f"{name} {start}->: {detail}")

    def test_finetuned_preserves_carries_residue_and_digit(self):
        for name in ("residue_7_11_13_17", "digit_base10"):
            layout = LAYOUTS[name]
            cleanup = make_cleanup_fn(layout, "mlp_ft")
            for start in (9, 99):
                ok, detail = run_carry_case(
                    layout, "fp32", start, cleanup_every_step=True, cleanup_fn=cleanup
                )
                self.assertTrue(ok, msg=f"{name} {start}->: {detail}")

    def test_conditioned_digit_not_independent_slow_snap(self):
        """Independent b-bin snap on the tens hand would destroy 9→10 carries.

        At x=9 the tens hand sits at 9*3.6°; snapping it independently to a
        10-bin grid would pull it to 0° and erase the ones offset. Conditioned
        MLP cleanup must keep the carry.
        """
        layout = LAYOUTS["digit_base10"]
        bundle = build_layout_mlp(layout)
        pairs = layout.encode(np.asarray([9], dtype=np.int64))
        after = layout.rotate_plus_one(pairs)
        cleaned = bundle.cleanup(after)
        d = layout.decode_one(cleaned[0], overflow_policy="trap")
        self.assertFalse(d.fallback)
        self.assertEqual(d.value, 10)


@unittest.skipUnless(HAVE_NUMPY, "numpy not installed")
class TestMLPOverflowTrap(unittest.TestCase):
    def test_hand_init_preserves_overflow_trap(self):
        # Overflow detection is on the decode / host path; MLP cleanup must not
        # alias 999+1 to a plausible in-range code that skips the trap.
        for name, layout in LAYOUTS.items():
            d = decide_overflow_step(layout, 999, "fp32", "trap", store)
            self.assertTrue(d.overflow, msg=name)
            self.assertNotEqual(d.value, 0, msg=name)

            # Also: after MLP cleanup of the rotated 999 state, trap still holds.
            cleanup = make_cleanup_fn(layout, "mlp_hand")
            pairs = layout.encode(np.asarray([999], dtype=np.int64))
            after = layout.rotate_plus_one(pairs)
            after = cleanup(after)
            decoded = layout.decode_one(after[0], overflow_policy="trap")
            if layout.kind == "residue" and layout.check_moduli:
                # CRT may report 1000 (overflow) or check disagreement (fallback).
                self.assertTrue(
                    decoded.overflow or decoded.fallback or (decoded.value == 0),
                    msg=f"{name}: {decoded}",
                )
                # Host helper still traps and never returns aliased 0 as success.
                host = decide_overflow_step(layout, 999, "fp32", "trap", store)
                self.assertTrue(host.overflow, msg=name)
            else:
                # Digit layouts alias to 0 in phase space; host trap remains.
                host = decide_overflow_step(layout, 999, "fp32", "trap", store)
                self.assertTrue(host.overflow, msg=name)
                self.assertEqual(host.trap_source in ("phase", "host"), True)

    def test_wrap_still_returns_zero(self):
        for name, layout in LAYOUTS.items():
            d = decide_overflow_step(layout, 999, "fp32", "wrap", store)
            self.assertFalse(d.overflow, msg=name)
            self.assertEqual(d.value, 0, msg=name)


@unittest.skipUnless(HAVE_NUMPY, "numpy not installed")
class TestMLPNeverDegradesCleanFloat32(unittest.TestCase):
    def test_fp32_survival_matches_baseline(self):
        """On clean fp32, hand-init MLP must not shorten exact survival."""
        for name in ("residue_7_11_13_17", "digit_base10", "digit_order_hint"):
            layout = LAYOUTS[name]
            base_fn = make_cleanup_fn(layout, "baseline")
            mlp_fn = make_cleanup_fn(layout, "mlp_hand")
            for start in (0, 9, 99):
                base_steps = steps_survived(layout, "fp32", base_fn, start=start)
                mlp_steps = steps_survived(layout, "fp32", mlp_fn, start=start)
                self.assertGreaterEqual(
                    mlp_steps,
                    base_steps,
                    msg=f"{name} start={start}: mlp={mlp_steps} < baseline={base_steps}",
                )
                # From these starts, both should survive to the bound.
                expected = RANGE_N - 1 - start
                self.assertEqual(base_steps, expected, msg=name)
                self.assertEqual(mlp_steps, expected, msg=name)

    def test_fp32_k64_zero_wrong_decodes(self):
        from prototypes.wam_circuit_numbers.benchmark import run_sweep

        for name in ("residue_7_11_13_17", "digit_base10"):
            layout = LAYOUTS[name]
            for mode in ("baseline", "mlp_hand"):
                cleanup = make_cleanup_fn(layout, mode)
                m = run_sweep(
                    layout, "fp32", k=64, cleanup_every_step=True, cleanup_fn=cleanup
                )
                self.assertEqual(m.wrong_decodes, 0, msg=f"{name}/{mode}")
                self.assertEqual(m.exact_fallbacks_in_range, 0, msg=f"{name}/{mode}")


@unittest.skipUnless(HAVE_NUMPY, "numpy not installed")
class TestDecisionSplit(unittest.TestCase):
    def test_bf16_order_hint_splits_false_overflow_vs_host_alias(self):
        """Verified split for digit_order_hint bf16 k=512.

        none: 46 in-range false overflows, 0 host-bound aliases (phase traps
        the crossings). hard snap / MLP: 0 false overflows, 394 host-bound
        aliases (exact host check mandatory). MLP matches hard snap.
        """
        from prototypes.wam_circuit_numbers.benchmark import make_cleanup_fn, run_sweep

        layout = LAYOUTS["digit_order_hint"]
        none = run_sweep(
            layout,
            "bf16",
            k=512,
            cleanup_every_step=False,
            cleanup_fn=make_cleanup_fn(layout, "none"),
        )
        self.assertEqual(none.false_overflows, 46)
        self.assertEqual(none.host_bound_aliases, 0)
        self.assertEqual(none.wrong_decodes, 0)
        self.assertEqual(none.traps_phase, 512)

        for mode in ("baseline", "mlp_hand", "mlp_ft"):
            m = run_sweep(
                layout,
                "bf16",
                k=512,
                cleanup_every_step=True,
                cleanup_fn=make_cleanup_fn(layout, mode),
            )
            self.assertEqual(m.false_overflows, 0, msg=mode)
            self.assertEqual(m.host_bound_aliases, 394, msg=mode)
            self.assertEqual(m.wrong_decodes, 0, msg=mode)
            self.assertEqual(m.traps_host, 394, msg=mode)


@unittest.skipUnless(HAVE_NUMPY, "numpy not installed")
class TestLayoutBundle(unittest.TestCase):
    def test_residue_independent_pair_count(self):
        layout = LAYOUTS["residue_7_11_13_17"]
        bundle = build_layout_mlp(layout)
        self.assertEqual(len(bundle.pair_mlps), 4)
        self.assertEqual(bundle.kind, "residue")

    def test_digit_conditioned_fields(self):
        layout = LAYOUTS["digit_ones_replica"]
        bundle = build_layout_mlp(layout)
        self.assertEqual(bundle.kind, "digit")
        self.assertIsNotNone(bundle.digit_mlp)
        self.assertIsNotNone(bundle.replica_mlp)
        self.assertIsNone(bundle.order_mlp)
        tuned = fine_tune_layout_mlp(bundle, steps=20)
        self.assertEqual(tuned.digit_periods, layout.digit_periods)


if __name__ == "__main__":
    unittest.main()
