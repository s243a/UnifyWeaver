#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Fixed-trace independent-noise multi-step calibration sweep (extends A3/A11).

Compares separate tag/val soft reads vs paired ``Σ p_k match_k`` on short
fixed ``get_constant`` + ``proceed``-style chains with fresh address noise
per step — a calibration benchmark, not stateful-WAM robustness. Skips
cleanly when jax is missing.
"""

from __future__ import annotations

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
    from wam_circuit_py.smoothed_multistep import (
        MULTISTEP_SIGMAS,
        analytic_noisy_hard_success_prob,
        color_red_trace,
        compare_bin_edge_multistep,
        format_combined_tables,
        format_multistep_table,
        pair_ab_trace,
        rollout_hard,
        rollout_soft_paired,
        rollout_soft_separate,
        run_multistep_sweep,
        _heap_arrays,
    )


@unittest.skipUnless(
    HAVE_JAX,
    "jax not installed; skipping Circuit IR JAX multi-step temperature sweep",
)
class TestWamCircuitJaxMultistepSweep(unittest.TestCase):
    """Exact-limit parity, pairing calibration, and multi-step σ sweep."""

    pair_rows = None
    color_rows = None

    def test_exact_limit_parity_as_sigma_goes_to_zero(self):
        """As σ→0, soft multi-step rollouts match exact WAM hard outcomes."""
        for trace in (pair_ab_trace(), color_red_trace()):
            heap_tag, heap_val = _heap_arrays(trace)
            # Centered on the matching structure cell and a clear miss.
            for base in (0.0, 1.0, -1.0, 3.0):
                hard = float(
                    rollout_hard(
                        jnp.float32(base), trace, heap_tag, heap_val
                    )
                )
                sep = float(
                    rollout_soft_separate(
                        jnp.float32(base),
                        trace,
                        heap_tag,
                        heap_val,
                        jnp.float32(1e-4),
                    )
                )
                paired = float(
                    rollout_soft_paired(
                        jnp.float32(base),
                        trace,
                        heap_tag,
                        heap_val,
                        jnp.float32(1e-4),
                    )
                )
                self.assertAlmostEqual(
                    sep, hard, places=2, msg=f"{trace.name} sep base={base}"
                )
                self.assertAlmostEqual(
                    paired,
                    hard,
                    places=2,
                    msg=f"{trace.name} paired base={base}",
                )

    def test_paired_probability_vs_separate_mix_collapse_at_bin_edge(self):
        """Independent-noise edge ≈1/8; separate collapses; shared-base ≈1/2 later."""
        cmp = compare_bin_edge_multistep(
            pair_ab_trace(), base=0.5, sigma=0.25
        )
        print(
            "\nMULTISTEP_BIN_EDGE "
            f"base={cmp['base']} sigma={cmp['sigma']} "
            f"separate={cmp['separate']:.6f} paired={cmp['paired']:.6f} "
            f"hard={cmp['hard']} n_steps={cmp['n_steps']}"
        )
        # Three independent bin-edge reads ⇒ paired ≈ (1/2)^3 = 1/8.
        # Separate soft reads recombine across slots → product ≈ 0.
        self.assertEqual(cmp["hard"], 0.0)
        self.assertLess(cmp["separate"], 1e-3)
        self.assertAlmostEqual(cmp["paired"], 0.125, places=2)
        self.assertGreater(cmp["paired"], cmp["separate"])

        # Centered match: paired ≡ analytic noisy-hard success probability.
        heap_tag, heap_val = _heap_arrays(pair_ab_trace())
        base = jnp.float32(0.0)
        sigma = jnp.float32(0.25)
        paired = float(
            rollout_soft_paired(
                base, pair_ab_trace(), heap_tag, heap_val, sigma
            )
        )
        analytic = float(
            analytic_noisy_hard_success_prob(
                base, pair_ab_trace(), heap_tag, heap_val, sigma
            )
        )
        self.assertAlmostEqual(paired, analytic, places=5)
        self.assertGreater(paired, 0.5)

    def test_intermediate_sigma_gradients_finite_nonzero(self):
        """Bin-edge and grid-mean |grad| are finite; paired carries signal."""
        rows = run_multistep_sweep(
            pair_ab_trace(),
            sigmas=(0.1, 0.25, 0.5),
            seed=20261208,
            n_samples=32,
        )
        for r in rows:
            self.assertTrue(
                abs(r.separate_grad) < 1e6, msg=f"sep edge grad {r.sigma}"
            )
            self.assertTrue(
                abs(r.paired_grad) < 1e6, msg=f"paired edge grad {r.sigma}"
            )
            self.assertTrue(
                abs(r.separate_grad_mean) < 1e6,
                msg=f"sep mean grad {r.sigma}",
            )
            self.assertTrue(
                abs(r.paired_grad_mean) < 1e6,
                msg=f"paired mean grad {r.sigma}",
            )
            # Paired edge + mean carry usable mid-band signal.
            self.assertGreater(r.paired_grad, 0.0)
            self.assertGreater(r.paired_grad_mean, 0.0)
            # Separate soft path has no stop_gradient/argmax/int cast; when
            # the multi-step product collapses to ~0 the grads vanish too.
            self.assertGreaterEqual(r.separate_grad_mean, 0.0)

    def test_multistep_sweep_runs_and_prints_markdown_table(self):
        pair_rows = run_multistep_sweep(
            pair_ab_trace(),
            MULTISTEP_SIGMAS,
            seed=20261208,
            n_samples=64,
        )
        color_rows = run_multistep_sweep(
            color_red_trace(),
            MULTISTEP_SIGMAS,
            seed=20261208,
            n_samples=64,
        )
        type(self).pair_rows = pair_rows
        type(self).color_rows = color_rows

        self.assertEqual(len(pair_rows), len(MULTISTEP_SIGMAS))
        self.assertEqual(len(color_rows), len(MULTISTEP_SIGMAS))
        self.assertEqual(pair_rows[0].n_steps, 4)
        self.assertEqual(color_rows[0].n_steps, 3)

        table = format_combined_tables(pair_rows, color_rows)
        print("\nMULTISTEP_TEMPERATURE_SWEEP_TABLE\n" + table)

        low = pair_rows[0]
        self.assertAlmostEqual(low.sigma, 0.01, places=5)
        # Tiny σ: both soft predictors track hard; paired well-calibrated.
        self.assertGreater(low.separate_acc, 0.85)
        self.assertGreater(low.paired_acc, 0.85)
        self.assertLess(low.paired_brier, 0.05)
        self.assertLess(low.paired_l1, 0.15)

        # Mid σ: paired calibration stays ahead of separate (bin-edge collapse).
        mid = next(r for r in pair_rows if abs(r.sigma - 0.25) < 1e-6)
        self.assertLessEqual(mid.paired_brier, mid.separate_brier + 1e-6)
        self.assertLessEqual(mid.paired_l1, mid.separate_l1 + 1e-6)
        # Grid-mean separate is tiny (score collapse), not a cut gradient path.
        self.assertLess(mid.separate_grad_mean, 1e-3)
        self.assertGreater(mid.paired_grad_mean, mid.separate_grad_mean)

        # High σ: thresholded paired may collapse toward all-zero — report
        # honestly; calibration (Brier) is where pairing still helps.
        high = next(r for r in pair_rows if abs(r.sigma - 1.0) < 1e-6)
        self.assertLess(high.paired_brier, high.all_zero_brier + 0.05)
        for r in pair_rows:
            self.assertGreaterEqual(r.noisy_hard_agreement, 0.0)
            self.assertLessEqual(r.noisy_hard_agreement, 1.0)
            self.assertGreaterEqual(r.separate_grad, 0.0)
            self.assertGreaterEqual(r.paired_grad, 0.0)
            self.assertGreaterEqual(r.separate_grad_mean, 0.0)
            self.assertGreaterEqual(r.paired_grad_mean, 0.0)

        # Also emit the pair-only table (handy for PR snippets).
        print("\nPAIR_AB_TABLE\n" + format_multistep_table(pair_rows))


if __name__ == "__main__":
    if not HAVE_JAX:
        print("SKIP: jax not installed", file=sys.stderr)
        sys.exit(0)
    unittest.main(verbosity=2)
