# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Standalone NumPy rotating-counter benchmark for phase number layouts.

First slice + MLP soft-cleanup slice of docs/proposals/WAM_CIRCUIT_NUMBERS_PROPOSAL.md.
No Circuit IR dependency: encode/rotate/store/cleanup/decode live entirely here.
"""

from .benchmark import (
    COMPILER_LEVELS,
    MLP_CLEANUP_MODES,
    SEED,
    format_ranges,
    measure_L,
    measure_passing_sizes,
    mlp_comparison_as_table,
    results_as_tables,
    run_benchmark,
    run_decision_cases,
    run_l_measurement,
    run_mlp_comparison,
    sizes_to_ranges,
    validate_compiler_levels,
)
from .layouts import LAYOUTS, RANGE_N
from .mlp_cleanup import (
    LayoutMLPCleanup,
    SoftSnapMLP,
    build_layout_mlp,
    fine_tune_layout_mlp,
    hand_init_soft_snap,
)
from .precision import PRECISIONS, store

__all__ = [
    "COMPILER_LEVELS",
    "LAYOUTS",
    "MLP_CLEANUP_MODES",
    "PRECISIONS",
    "RANGE_N",
    "SEED",
    "LayoutMLPCleanup",
    "SoftSnapMLP",
    "build_layout_mlp",
    "fine_tune_layout_mlp",
    "format_ranges",
    "hand_init_soft_snap",
    "measure_L",
    "measure_passing_sizes",
    "mlp_comparison_as_table",
    "results_as_tables",
    "run_benchmark",
    "run_decision_cases",
    "run_l_measurement",
    "run_mlp_comparison",
    "sizes_to_ranges",
    "store",
    "validate_compiler_levels",
]
