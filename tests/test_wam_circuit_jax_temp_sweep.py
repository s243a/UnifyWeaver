#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Dot's first Circuit IR temperature sweep (A3/A11).

Sweeps σ over one smoothed comparison gate and one short get_constant-like
chunk, scoring soft accuracy and gradient signal against the unmodified
hard-WAM noise baseline. Skips cleanly when jax is missing.
"""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
TARGETS = REPO_ROOT / "src" / "unifyweaver" / "targets"
sys.path.insert(0, str(TARGETS))

try:
    import jax
    import jax.numpy as jnp

    HAVE_JAX = True
except ImportError:
    HAVE_JAX = False

if HAVE_JAX:
    from wam_circuit_py.smoothed import (
        CHUNK_PROBE_ADDR_COUNT,
        DEFAULT_SIGMAS,
        address_bin_probs,
        chunk_all_zero_baseline,
        chunk_hard,
        chunk_soft,
        chunk_soft_paired,
        chunk_soft_separate_mix,
        compare_shared_address_at_bin_edge,
        format_sweep_table,
        gate_noise_baseline,
        gate_soft_accuracy,
        hard_gt,
        hard_index_read_centered,
        run_temperature_sweep,
        soft_index_read,
        soft_index_read_zero_noise_limit,
        smooth_eq,
        smooth_gt,
        _chunk_probe_addrs,
        _chunk_tables,
        _gate_probe_points,
    )


@unittest.skipUnless(
    HAVE_JAX, "jax not installed; skipping Circuit IR JAX temperature sweep"
)
class TestWamCircuitJaxTempSweep(unittest.TestCase):
    """Smoothed-mode primitives + first temperature-sweep experiment."""

    sweep_rows = None

    def test_smooth_gt_matches_hard_at_tiny_sigma(self):
        xs = jnp.asarray([-2.0, -0.5, 0.0, 0.5, 2.0], dtype=jnp.float32)
        soft = smooth_gt(xs, jnp.float32(0.0), jnp.float32(1e-4))
        hard = hard_gt(xs, jnp.float32(0.0))
        # Away from the boundary, soft ≈ hard; at 0, Φ(0)=0.5.
        self.assertAlmostEqual(float(soft[0]), 0.0, places=3)
        self.assertAlmostEqual(float(soft[-1]), 1.0, places=3)
        self.assertAlmostEqual(float(soft[2]), 0.5, places=3)
        self.assertEqual(float(hard[0]), 0.0)
        self.assertEqual(float(hard[-1]), 1.0)

    def test_smooth_eq_peaks_on_match(self):
        peak = float(smooth_eq(jnp.float32(7.0), jnp.float32(7.0), jnp.float32(0.1)))
        miss = float(smooth_eq(jnp.float32(7.0), jnp.float32(9.0), jnp.float32(0.1)))
        self.assertGreater(peak, 0.9)
        self.assertLess(miss, 0.1)

    def test_soft_index_read_centered_zero_noise_limit(self):
        # Length 5 so A3's example 3.7 → floor(3.7+0.5)=4 stays in-range.
        table = [10.0, 20.0, 30.0, 40.0, 50.0]
        # Exact integers and Handwired-style floor(i+0.5) bins.
        self.assertAlmostEqual(
            soft_index_read_zero_noise_limit(table, 2.0), 30.0, places=2
        )
        self.assertAlmostEqual(
            soft_index_read_zero_noise_limit(table, 3.7), 50.0, places=2
        )
        hard_v, hard_ok = hard_index_read_centered(
            jnp.asarray(table, dtype=jnp.float32), jnp.float32(3.7)
        )
        self.assertEqual(float(hard_v), 50.0)
        self.assertEqual(float(hard_ok), 1.0)

    def test_soft_index_read_is_jit_vmap_compatible(self):
        table = jnp.asarray([1.0, 2.0, 3.0, 4.0], dtype=jnp.float32)
        idxs = jnp.asarray([0.0, 1.2, 2.8], dtype=jnp.float32)
        sigmas = jnp.asarray([0.05, 0.5], dtype=jnp.float32)

        @jax.jit
        def sweep(sigs):
            def one_sigma(s):
                vals, masses = jax.vmap(
                    lambda i: soft_index_read(table, i, s)
                )(idxs)
                return jnp.stack([vals, masses], axis=1)

            return jax.vmap(one_sigma)(sigs)

        out = sweep(sigmas)
        self.assertEqual(tuple(out.shape), (2, 3, 2))

    def test_chunk_soft_agrees_with_hard_at_low_temperature(self):
        heap_tag = jnp.asarray([1.0, 0.0, 0.0, 0.0], dtype=jnp.float32)
        heap_val = jnp.asarray([7.0, 0.0, 0.0, 0.0], dtype=jnp.float32)
        soft = float(
            chunk_soft(
                jnp.float32(0.0),
                jnp.float32(7.0),
                heap_tag,
                heap_val,
                jnp.float32(0.01),
            )
        )
        hard = float(
            chunk_hard(
                jnp.float32(0.0), jnp.float32(7.0), heap_tag, heap_val
            )
        )
        self.assertEqual(hard, 1.0)
        self.assertGreater(soft, 0.9)

    def test_gate_baseline_is_analytic_soft_accuracy(self):
        xs = _gate_probe_points()
        for sigma in (0.05, 0.5, 2.0):
            soft = float(gate_soft_accuracy(jnp.float32(sigma), xs))
            base = float(gate_noise_baseline(jnp.float32(sigma), xs))
            self.assertAlmostEqual(soft, base, places=6, msg=f"sigma={sigma}")

    def test_chunk_probe_grid_is_dense_boundary_map(self):
        addrs = _chunk_probe_addrs()
        self.assertEqual(int(addrs.shape[0]), CHUNK_PROBE_ADDR_COUNT)
        self.assertGreaterEqual(CHUNK_PROBE_ADDR_COUNT, 21)
        # Covers OOR negative through past the matching cell.
        self.assertLess(float(addrs[0]), 0.0)
        self.assertGreater(float(addrs[-1]), 1.0)

    def test_shared_address_pairing_preserves_match_at_bin_edge(self):
        """Separate tag/val mix can erase a match; paired Σ p_k match_k keeps it."""
        cmp = compare_shared_address_at_bin_edge(addr=0.5, sigma=0.25)
        print(
            "\nSHARED_ADDRESS_COMPARISON "
            f"addr={cmp.addr} sigma={cmp.sigma} "
            f"separate_mix={cmp.separate_mix:.6f} "
            f"paired_match={cmp.paired_match:.6f} "
            f"slot0={cmp.hard_match_slot0} slot1={cmp.hard_match_slot1}"
        )
        self.assertEqual(cmp.hard_match_slot0, 1.0)
        self.assertEqual(cmp.hard_match_slot1, 0.0)
        # Verified figure: paired ≈ 0.499968 at (0.5, σ=0.25); separate → 0.
        self.assertAlmostEqual(cmp.paired_match, 0.499968, places=5)
        self.assertAlmostEqual(cmp.separate_mix, 0.0, places=5)
        self.assertLess(cmp.separate_mix, cmp.paired_match)

        # At σ=1 a centered address keeps only ~38.3% mass on the match bin.
        p0 = float(address_bin_probs(jnp.float32(0.0), 4, jnp.float32(1.0))[0])
        self.assertAlmostEqual(p0, 0.3829, places=3)
        heap_tag, heap_val = _chunk_tables()
        paired_center = float(
            chunk_soft_paired(
                jnp.float32(0.0), jnp.float32(7.0), heap_tag, heap_val, jnp.float32(1.0)
            )
        )
        self.assertAlmostEqual(paired_center, p0, places=5)
        self.assertLess(paired_center, 0.5)

    def test_temperature_sweep_runs_and_is_monotonic_enough(self):
        rows = run_temperature_sweep(DEFAULT_SIGMAS, seed=20260307)
        type(self).sweep_rows = rows
        self.assertEqual(len(rows), len(DEFAULT_SIGMAS))
        table = format_sweep_table(rows)
        print("\nTEMPERATURE_SWEEP_TABLE\n" + table)

        # Tiny σ: soft gate tracks hard closely; gradient finite & large.
        low = rows[0]
        self.assertLess(low.sigma, 0.05)
        self.assertGreater(low.gate_soft_accuracy, 0.85)
        self.assertGreater(low.gate_grad_signal, 1.0)
        # Analytic gate baseline == soft accuracy at every σ.
        all_zero = float(chunk_all_zero_baseline())
        self.assertAlmostEqual(all_zero, 31.0 / 41.0, places=5)
        for r in rows:
            self.assertAlmostEqual(
                r.gate_soft_accuracy, r.gate_noise_baseline, places=6
            )
            self.assertAlmostEqual(r.chunk_all_zero_baseline, all_zero, places=5)
            # Back-compat aliases track the renamed columns.
            self.assertAlmostEqual(r.chunk_soft_accuracy, r.chunk_separate_acc, places=6)
            self.assertAlmostEqual(
                r.chunk_noise_baseline, r.chunk_noisy_hard_agreement, places=6
            )
        # At σ=1 thresholded paired collapses to all-zero (mass < 0.5).
        row_s1 = next(r for r in rows if abs(r.sigma - 1.0) < 1e-6)
        self.assertAlmostEqual(
            row_s1.chunk_paired_acc, row_s1.chunk_all_zero_baseline, places=4
        )
        # Large σ: describing-function slope shrinks (~1/(σ√(2π))).
        high = rows[-1]
        self.assertGreater(high.sigma, 1.0)
        self.assertLess(high.gate_grad_signal, low.gate_grad_signal)
        expected_high_grad = 1.0 / (high.sigma * math.sqrt(2.0 * math.pi))
        self.assertAlmostEqual(
            high.gate_grad_signal, expected_high_grad, places=3
        )
        for r in rows:
            self.assertGreaterEqual(r.chunk_noisy_hard_agreement, 0.0)
            self.assertLessEqual(r.chunk_noisy_hard_agreement, 1.0)
            self.assertGreaterEqual(r.chunk_separate_acc, 0.0)
            self.assertLessEqual(r.chunk_separate_acc, 1.0)
            self.assertGreaterEqual(r.chunk_paired_acc, 0.0)
            self.assertLessEqual(r.chunk_paired_acc, 1.0)

        # At the smallest σ both soft chunk predictors still track hard.
        self.assertGreaterEqual(low.chunk_separate_acc, 0.6)
        self.assertGreaterEqual(low.chunk_paired_acc, 0.6)


if __name__ == "__main__":
    if not HAVE_JAX:
        print("SKIP: jax not installed", file=sys.stderr)
        sys.exit(0)
    unittest.main(verbosity=2)
