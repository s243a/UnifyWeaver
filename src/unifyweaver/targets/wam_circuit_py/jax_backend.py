# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""JAX float32 backend for Circuit IR exact mode (A13).

Implements ``CircuitBackend`` with ``jax.numpy`` and functional table
updates (``.at[].set``). Array-level helpers are ``jax.jit`` /
``jax.vmap`` traceable: no Python ``if`` on traced array values; index
reads use clipped gather plus an in-range flag.

Exact-mode pre-cast integer validation remains in the shared evaluator
(``check_exact_int``) so Case A/B / ``eq_round`` / ``param`` regressions
match ``numpy_backend.py``. Fractional ``floor(i+0.5)`` belongs to
smoothed mode (see ``smoothed.py``).
"""

from __future__ import annotations

from typing import Any, Optional, Sequence, Tuple

from .backend import FP32_EXACT_INT_MAX, check_exact_int

try:
    import jax
    import jax.numpy as jnp

    HAVE_JAX = True
except ImportError:  # pragma: no cover - exercised by skip paths in tests
    HAVE_JAX = False
    jax = None  # type: ignore
    jnp = None  # type: ignore


def _require_jax() -> None:
    if not HAVE_JAX:
        raise ImportError(
            "jax is required for JaxBackend; install with "
            "`pip install 'jax[cpu]'`"
        )


def index_read_traceable(table: Any, idx: Any) -> Tuple[Any, Any]:
    """Clipped gather + in-range flag (jit/vmap safe).

    Out-of-range does not clamp the *value*: returns ``(0, False)``.
    The gather index is clipped only to keep the gather defined under XLA.
    Empty tables (``n == 0``) are handled explicitly: always
    ``(0.0, False)``, matching NumPy (no gather on a length-0 array).
    """
    _require_jax()
    arr = jnp.asarray(table, dtype=jnp.float32)
    n = int(arr.shape[0])  # static under jit; safe for the empty check
    idx_i = jnp.asarray(idx, dtype=jnp.int32)
    if n == 0:
        # Match NumpyBackend.index_read on zeros(0): value 0, in_bounds False.
        # Do not gather — XLA/JAX raise on indexing a length-0 axis.
        return jnp.float32(0.0), jnp.bool_(False)
    in_bounds = (idx_i >= jnp.int32(0)) & (idx_i < jnp.int32(n))
    last = jnp.int32(n) - jnp.int32(1)
    safe_idx = jnp.clip(idx_i, jnp.int32(0), last)
    gathered = arr[safe_idx]
    zero = jnp.float32(0.0)
    value = jnp.where(in_bounds, gathered, zero)
    return value, in_bounds


def slot_assign_traceable(table: Any, idx: Any, value: Any) -> Any:
    """Functional table update: ``table.at[idx].set(value)``."""
    _require_jax()
    arr = jnp.asarray(table, dtype=jnp.float32)
    idx_i = jnp.asarray(idx, dtype=jnp.int32)
    val = jnp.asarray(value, dtype=jnp.float32)
    return arr.at[idx_i].set(val)


def add_traceable(a: Any, b: Any) -> Any:
    _require_jax()
    return jnp.asarray(a, dtype=jnp.float32) + jnp.asarray(b, dtype=jnp.float32)


def mul_traceable(a: Any, b: Any) -> Any:
    _require_jax()
    return jnp.asarray(a, dtype=jnp.float32) * jnp.asarray(b, dtype=jnp.float32)


def greater_traceable(a: Any, b: Any) -> Any:
    """``a > b`` as float32 1/0 (no Python branch on traced values)."""
    _require_jax()
    aa = jnp.asarray(a, dtype=jnp.float32)
    bb = jnp.asarray(b, dtype=jnp.float32)
    return jnp.where(aa > bb, jnp.float32(1.0), jnp.float32(0.0))


def floor_add_half_traceable(index: Any) -> Any:
    """A3 centered-bin helper in float32: ``floor(i + 0.5)`` as int32."""
    _require_jax()
    i = jnp.asarray(index, dtype=jnp.float32)
    return jnp.floor(i + jnp.float32(0.5)).astype(jnp.int32)


class JaxBackend:
    """Exact-mode CircuitBackend on JAX float32 arrays.

    Parameters
    ----------
    jit_primitives:
        When True, wrap array helpers with ``jax.jit`` so fixture parity
        exercises the compiled kernels (eager host loop still dispatches
        ops in Python; each primitive call is jitted).
    """

    dtype = None  # set in __init__ once jax is available

    def __init__(self, *, jit_primitives: bool = False) -> None:
        _require_jax()
        self.dtype = jnp.float32
        self.jit_primitives = bool(jit_primitives)
        if self.jit_primitives:
            # static_argnums for Python int indices keeps Protocol shape.
            self._add = jax.jit(add_traceable)
            self._mul = jax.jit(mul_traceable)
            self._greater = jax.jit(greater_traceable)
            self._floor_add_half = jax.jit(floor_add_half_traceable)
            self._index_read = jax.jit(index_read_traceable)
            self._slot_assign = jax.jit(slot_assign_traceable)
        else:
            self._add = add_traceable
            self._mul = mul_traceable
            self._greater = greater_traceable
            self._floor_add_half = floor_add_half_traceable
            self._index_read = index_read_traceable
            self._slot_assign = slot_assign_traceable

    def scalar(self, value: float) -> Any:
        return jnp.float32(value)

    def zeros(self, n: int) -> Any:
        return jnp.zeros(int(n), dtype=jnp.float32)

    def copy_vector(self, values: Sequence[float]) -> Any:
        return jnp.asarray(list(values), dtype=jnp.float32)

    def as_python_float(self, value: Any) -> float:
        return float(jnp.asarray(value, dtype=jnp.float32).item())

    def as_python_list(self, vector: Any) -> list:
        arr = jnp.asarray(vector, dtype=jnp.float32)
        return [float(x) for x in arr.tolist()]

    def add(self, a: Any, b: Any) -> Any:
        return self._add(a, b)

    def mul(self, a: Any, b: Any) -> Any:
        return self._mul(a, b)

    def greater(self, a: Any, b: Any) -> Any:
        return self._greater(a, b)

    def floor_add_half(self, index: Any) -> int:
        # A3 smoothed-mode helper (exact mode rejects non-integers first).
        # Match numpy_backend: float32 arithmetic, return Python int.
        return int(self._floor_add_half(index).item())

    def index_read(self, table: Any, idx: int) -> Tuple[Any, bool]:
        val, in_bounds = self._index_read(table, jnp.int32(int(idx)))
        # Protocol returns a Python bool for the evaluator's exact path.
        return val, bool(jnp.asarray(in_bounds).item())

    def check_grid(self, value: Any, lo: float, hi: float, name: str) -> None:
        v = self.as_python_float(value)
        check_exact_int(v, f"grid({name})")
        if not (lo <= v <= hi):
            raise ValueError(
                f"grid({name}, {lo}, {hi}) violated by {v} "
                f"(FP32 exact-int max ±{FP32_EXACT_INT_MAX})"
            )

    def slot_assign(self, table: Any, idx: int, value: Any) -> Any:
        return self._slot_assign(table, jnp.int32(int(idx)), value)


def make_jax_backend(*, jit_primitives: bool = False) -> Optional["JaxBackend"]:
    """Return a JaxBackend, or None when jax is not installed."""
    if not HAVE_JAX:
        return None
    return JaxBackend(jit_primitives=jit_primitives)
