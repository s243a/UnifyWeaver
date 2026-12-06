# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Standalone NumPy rotating-counter benchmark for phase number layouts.

First slice of docs/proposals/WAM_CIRCUIT_NUMBERS_PROPOSAL.md. No Circuit IR
dependency: encode/rotate/store/cleanup/decode live entirely in this package.
"""

from .benchmark import (
    SEED,
    run_benchmark,
    run_decision_cases,
    run_l_measurement,
    results_as_tables,
)
from .layouts import LAYOUTS, RANGE_N
from .precision import PRECISIONS, store

__all__ = [
    "LAYOUTS",
    "PRECISIONS",
    "RANGE_N",
    "SEED",
    "results_as_tables",
    "run_benchmark",
    "run_decision_cases",
    "run_l_measurement",
    "store",
]
