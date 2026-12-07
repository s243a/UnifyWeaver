# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""NumPy/JAX backends for the WAM Circuit IR.

Evaluates fully expanded + materialized Circuit IR ops exported as JSON
from Prolog (`wam_circuit_json.pl`). Semantics match the Prolog reference
evaluator in `wam_circuit_ir.pl` under the A4/A13 exact-mode ±2^24
integer contract (A3 floor(i+0.5) is smoothed-mode only; see
``smoothed.py`` for the JAX temperature sweep).
"""

from .backend import FP32_EXACT_INT_MAX, check_exact_int
from .evaluator import (
    CircuitState,
    evaluate_circuit,
    evaluate_ops,
    evaluate_steps,
    load_circuit_state,
    states_equal,
    step_halted,
)
from .numpy_backend import NumpyBackend

try:
    from .jax_backend import HAVE_JAX, JaxBackend
except ImportError:  # pragma: no cover
    HAVE_JAX = False
    JaxBackend = None  # type: ignore

__all__ = [
    "CircuitState",
    "FP32_EXACT_INT_MAX",
    "HAVE_JAX",
    "JaxBackend",
    "NumpyBackend",
    "check_exact_int",
    "evaluate_circuit",
    "evaluate_ops",
    "evaluate_steps",
    "load_circuit_state",
    "states_equal",
    "step_halted",
]
