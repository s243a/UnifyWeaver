# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Shared backend interface for Circuit IR numeric evaluators (A13).

Backends expose explicit table-update and bounds-check operations instead
of scattering raw array library calls through the evaluator. A future JAX
backend can implement the same surface with functional updates.
"""

from __future__ import annotations

from typing import Any, MutableMapping, Protocol, Sequence, Tuple


# Exact integer grid for IEEE float32 (±2^24). Exact mode requires every
# wire value, index, term product, ReGLU product, and affine partial sum
# to be an integer in [-FP32_EXACT_INT_MAX, FP32_EXACT_INT_MAX] (A4/A13).
FP32_EXACT_INT_MAX = 1 << 24


def check_exact_int(value: Any, context: str) -> int:
    """Raise ValueError unless value is an integer in ±2^24.

    Returns the value as a Python ``int``. Checks are done in exact
    integer arithmetic (not float32) so intermediates such as
    ``2^24 + 1`` are rejected before FP32 would round them away.
    """
    if isinstance(value, bool):
        raise ValueError(
            f"fp32_exact_int({context}) violated by {value!r} "
            f"(exact mode requires integer in "
            f"[-{FP32_EXACT_INT_MAX}, {FP32_EXACT_INT_MAX}])"
        )
    if isinstance(value, int):
        iv = value
    else:
        v = float(value)
        if v != int(v):
            raise ValueError(
                f"fp32_exact_int({context}) violated by {v} "
                f"(exact mode requires integer in "
                f"[-{FP32_EXACT_INT_MAX}, {FP32_EXACT_INT_MAX}])"
            )
        iv = int(v)
    if abs(iv) > FP32_EXACT_INT_MAX:
        raise ValueError(
            f"fp32_exact_int({context}) violated by {iv} "
            f"(exact mode requires integer in "
            f"[-{FP32_EXACT_INT_MAX}, {FP32_EXACT_INT_MAX}])"
        )
    return iv


class CircuitBackend(Protocol):
    """Minimal array ops used by the Circuit IR evaluator."""

    dtype: Any

    def scalar(self, value: float) -> Any:
        """Cast a Python number to the backend scalar dtype (float32)."""

    def zeros(self, n: int) -> Any:
        """Length-n zero vector."""

    def copy_vector(self, values: Sequence[float]) -> Any:
        """Copy a sequence into a length-n float32 vector."""

    def as_python_float(self, value: Any) -> float:
        """Convert a backend scalar to a Python float."""

    def as_python_list(self, vector: Any) -> list:
        """Convert a backend vector to a Python list of floats."""

    def add(self, a: Any, b: Any) -> Any:
        ...

    def mul(self, a: Any, b: Any) -> Any:
        ...

    def greater(self, a: Any, b: Any) -> Any:
        """Elementwise / scalar a > b as float 1.0 / 0.0."""

    def floor_add_half(self, index: Any) -> int:
        """A3 centered-bin index: floor(i + 0.5) as a Python int.

        Exact mode rejects non-integer indices before calling this.
        """

    def index_read(
        self, table: Any, idx: int
    ) -> Tuple[Any, bool]:
        """Read table[idx]. Returns (value, in_bounds).

        Out-of-range does not clamp: in_bounds is False and value is 0.
        """

    def check_grid(self, value: Any, lo: float, hi: float, name: str) -> None:
        """Raise if value is outside the declared integer grid [lo, hi].

        Also enforces the exact-mode FP32 integer contract.
        """

    def slot_assign(self, table: Any, idx: int, value: Any) -> Any:
        """Return a table with slot idx replaced by value (bounds already checked)."""


class Env(dict):
    """SSA environment: name -> backend scalar."""


class Tables(dict):
    """Table name -> backend vector."""


class Wires(dict):
    """Declared wire name -> backend scalar."""


class Grids(MutableMapping):
    """name -> (lo, hi) for tables and wires."""

    def __init__(self, mapping=None):
        self._data = dict(mapping or {})

    def __getitem__(self, key):
        return self._data[key]

    def __setitem__(self, key, value):
        self._data[key] = value

    def __delitem__(self, key):
        del self._data[key]

    def __iter__(self):
        return iter(self._data)

    def __len__(self):
        return len(self._data)
