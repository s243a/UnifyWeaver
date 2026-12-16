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

try:
    from .jax_circuit_jit import (
        WholeCircuitJit,
        compile_whole_circuit,
        evaluate_circuit_whole_jit,
        parity_whole_circuit,
    )
except ImportError:  # pragma: no cover
    WholeCircuitJit = None  # type: ignore
    compile_whole_circuit = None  # type: ignore
    evaluate_circuit_whole_jit = None  # type: ignore
    parity_whole_circuit = None  # type: ignore

try:
    # Opt-in PTX backend; code generation and the CPU simulator need no GPU.
    from .ptx_backend import PtxCircuit, evaluate_circuit_ptx, evaluate_steps_ptx
except ImportError:  # pragma: no cover
    PtxCircuit = None  # type: ignore
    evaluate_circuit_ptx = None  # type: ignore
    evaluate_steps_ptx = None  # type: ignore

__all__ = [
    "CircuitState",
    "FP32_EXACT_INT_MAX",
    "HAVE_JAX",
    "JaxBackend",
    "NumpyBackend",
    "PtxCircuit",
    "WholeCircuitJit",
    "check_exact_int",
    "compile_whole_circuit",
    "evaluate_circuit",
    "evaluate_circuit_ptx",
    "evaluate_circuit_whole_jit",
    "evaluate_ops",
    "evaluate_steps",
    "evaluate_steps_ptx",
    "load_circuit_state",
    "parity_whole_circuit",
    "states_equal",
    "step_halted",
]
