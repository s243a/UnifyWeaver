# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""NumPy float32 backend for exact Circuit IR parity."""

from __future__ import annotations

from typing import Any, Sequence, Tuple

import numpy as np

from .backend import FP32_EXACT_INT_MAX


class NumpyBackend:
    """In-place-friendly NumPy implementation of CircuitBackend."""

    dtype = np.float32

    def scalar(self, value: float) -> np.float32:
        return np.float32(value)

    def zeros(self, n: int) -> np.ndarray:
        return np.zeros(n, dtype=self.dtype)

    def copy_vector(self, values: Sequence[float]) -> np.ndarray:
        return np.asarray(list(values), dtype=self.dtype).copy()

    def as_python_float(self, value: Any) -> float:
        return float(np.asarray(value, dtype=self.dtype).item())

    def as_python_list(self, vector: Any) -> list:
        arr = np.asarray(vector, dtype=self.dtype)
        return [float(x) for x in arr.tolist()]

    def add(self, a: Any, b: Any) -> np.float32:
        return np.float32(np.float32(a) + np.float32(b))

    def mul(self, a: Any, b: Any) -> np.float32:
        return np.float32(np.float32(a) * np.float32(b))

    def greater(self, a: Any, b: Any) -> np.float32:
        return np.float32(1.0 if np.float32(a) > np.float32(b) else 0.0)

    def floor_add_half(self, index: Any) -> int:
        # Match Prolog: Idx is floor(I + 0.5), with float32 arithmetic.
        i = np.float32(index)
        return int(np.floor(i + np.float32(0.5)))

    def index_read(self, table: Any, idx: int) -> Tuple[np.float32, bool]:
        arr = np.asarray(table, dtype=self.dtype)
        n = int(arr.shape[0])
        if 0 <= idx < n:
            return np.float32(arr[idx]), True
        return np.float32(0.0), False

    def check_grid(self, value: Any, lo: float, hi: float, name: str) -> None:
        v = self.as_python_float(value)
        if not (lo <= v <= hi):
            raise ValueError(
                f"grid({name}, {lo}, {hi}) violated by {v} "
                f"(FP32 exact-int max ±{FP32_EXACT_INT_MAX})"
            )

    def slot_assign(self, table: Any, idx: int, value: Any) -> np.ndarray:
        arr = np.asarray(table, dtype=self.dtype).copy()
        arr[idx] = np.float32(value)
        return arr
