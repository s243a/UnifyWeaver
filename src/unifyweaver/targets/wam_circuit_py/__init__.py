# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""NumPy (exact) backend for the WAM Circuit IR.

Evaluates fully expanded + materialized Circuit IR ops exported as JSON
from Prolog (`wam_circuit_json.pl`). Semantics match the Prolog reference
evaluator in `wam_circuit_ir.pl` (A3 centered-bin reads, A4 status).
"""

from .evaluator import CircuitState, evaluate_circuit
from .numpy_backend import NumpyBackend

__all__ = ["CircuitState", "NumpyBackend", "evaluate_circuit"]
