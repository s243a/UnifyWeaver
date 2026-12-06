# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Standalone NumPy rotating-counter benchmark for phase number layouts.

First slice of docs/proposals/WAM_CIRCUIT_NUMBERS_PROPOSAL.md. No Circuit IR
dependency: encode/rotate/store/cleanup/decode live entirely in this package.
"""

from .benchmark import (
    COMPILER_LEVELS,
    SEED,
    format_ranges,
    measure_L,
    measure_passing_sizes,
    results_as_tables,
    run_benchmark,
    run_decision_cases,
    run_l_measurement,
    sizes_to_ranges,
    validate_compiler_levels,
)
from .layouts import LAYOUTS, RANGE_N
from .precision import PRECISIONS, store

__all__ = [
    "COMPILER_LEVELS",
    "LAYOUTS",
    "PRECISIONS",
    "RANGE_N",
    "SEED",
    "format_ranges",
    "measure_L",
    "measure_passing_sizes",
    "results_as_tables",
    "run_benchmark",
    "run_decision_cases",
    "run_l_measurement",
    "sizes_to_ranges",
    "store",
    "validate_compiler_levels",
]
