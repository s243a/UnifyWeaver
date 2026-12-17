# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""PyTorch float32 backend for Circuit IR exact mode (A13).

Implements ``CircuitBackend`` with ``torch`` tensors, so the shared
evaluator (``evaluator.py``) runs unchanged on CPU or CUDA. Values are
0-d float32 tensors; tables are 1-d float32 tensors on ``device``.

Exact-mode integer validation (``check_exact_int``) stays in the shared
evaluator, exactly as for ``numpy_backend.py`` and ``jax_backend.py``.
The evaluator reads every intermediate back to Python to check it, so on
CUDA this backend synchronises once per op: it is the parity reference
for the device, not the fast path. ``torch_circuit.py`` keeps a whole
evaluation on the device and synchronises once at the end.

``device`` defaults to ``"cpu"``; pass ``"cuda"`` (or ``"cuda:N"``) to run
on a GPU. Nothing here depends on CUDA being present.
"""

from __future__ import annotations

from typing import Any, Optional, Sequence, Tuple

from .backend import FP32_EXACT_INT_MAX, check_exact_int

try:
    import torch

    HAVE_TORCH = True
except ImportError:  # pragma: no cover - exercised by skip paths in tests
    HAVE_TORCH = False
    torch = None  # type: ignore


def _require_torch() -> None:
    if not HAVE_TORCH:
        raise ImportError(
            "torch is required for TorchBackend; install a CPU build with "
            "`pip install torch --index-url https://download.pytorch.org/whl/cpu`"
        )


def resolve_device(device: Any = None) -> Any:
    """Return a ``torch.device``; ``None`` means CPU.

    Asking for CUDA on a machine without it raises here, rather than at
    the first tensor allocation deep inside an evaluation.
    """
    _require_torch()
    dev = torch.device("cpu" if device is None else device)
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            f"device {str(dev)!r} requested but torch.cuda.is_available() is False"
        )
    return dev


def index_read_tensor(table: Any, idx: Any) -> Tuple[Any, Any]:
    """Clamped gather plus an in-range flag, with no host synchronisation.

    Out of range does not clamp the *value*: it returns ``(0, False)``. The
    gather index is clamped only so the gather itself stays defined. An
    empty table always gives ``(0, False)``, matching NumPy.
    """
    _require_torch()
    n = int(table.shape[0])
    idx_t = torch.as_tensor(idx, device=table.device).to(torch.int64)
    if n == 0:
        zero = torch.zeros((), dtype=torch.float32, device=table.device)
        return zero, torch.zeros((), dtype=torch.bool, device=table.device)
    in_bounds = (idx_t >= 0) & (idx_t < n)
    safe = idx_t.clamp(0, n - 1)
    gathered = table[safe]
    value = torch.where(in_bounds, gathered, torch.zeros_like(gathered))
    return value, in_bounds


class TorchBackend:
    """Exact-mode CircuitBackend on PyTorch float32 tensors.

    Parameters
    ----------
    device:
        ``"cpu"`` (default), ``"cuda"``, ``"cuda:N"`` or a ``torch.device``.
    """

    dtype = None  # set in __init__ once torch is available

    def __init__(self, *, device: Any = None) -> None:
        _require_torch()
        self.dtype = torch.float32
        self.device = resolve_device(device)

    def _t(self, value: Any) -> Any:
        if torch.is_tensor(value):
            return value.to(device=self.device, dtype=torch.float32)
        return torch.tensor(float(value), dtype=torch.float32, device=self.device)

    def scalar(self, value: float) -> Any:
        return self._t(value)

    def zeros(self, n: int) -> Any:
        return torch.zeros(int(n), dtype=torch.float32, device=self.device)

    def copy_vector(self, values: Sequence[float]) -> Any:
        vals = [float(v) for v in values]
        return torch.tensor(vals, dtype=torch.float32, device=self.device)

    def as_python_float(self, value: Any) -> float:
        if torch.is_tensor(value):
            return float(value.detach().to(torch.float32).cpu().item())
        return float(value)

    def as_python_list(self, vector: Any) -> list:
        if torch.is_tensor(vector):
            return [float(x) for x in vector.detach().to(torch.float32).cpu().tolist()]
        return [float(x) for x in vector]

    def add(self, a: Any, b: Any) -> Any:
        return self._t(a) + self._t(b)

    def mul(self, a: Any, b: Any) -> Any:
        return self._t(a) * self._t(b)

    def greater(self, a: Any, b: Any) -> Any:
        aa = self._t(a)
        bb = self._t(b)
        return torch.where(aa > bb, torch.ones_like(aa), torch.zeros_like(aa))

    def floor_add_half(self, index: Any) -> int:
        # A3 smoothed-mode helper (exact mode rejects non-integers first).
        # float32 arithmetic, like numpy_backend and jax_backend.
        i = self._t(index)
        return int(torch.floor(i + torch.tensor(0.5, dtype=torch.float32,
                                                device=self.device)).item())

    def index_read(self, table: Any, idx: int) -> Tuple[Any, bool]:
        val, in_bounds = index_read_tensor(table, int(idx))
        # Protocol returns a Python bool for the evaluator's exact path.
        return val, bool(in_bounds.item())

    def check_grid(self, value: Any, lo: float, hi: float, name: str) -> None:
        v = self.as_python_float(value)
        check_exact_int(v, f"grid({name})")
        if not (lo <= v <= hi):
            raise ValueError(
                f"grid({name}, {lo}, {hi}) violated by {v} "
                f"(FP32 exact-int max ±{FP32_EXACT_INT_MAX})"
            )

    def slot_assign(self, table: Any, idx: int, value: Any) -> Any:
        out = table.clone()
        out[int(idx)] = self._t(value)
        return out


def make_torch_backend(*, device: Any = None) -> Optional["TorchBackend"]:
    """Return a TorchBackend, or None when torch is not installed."""
    if not HAVE_TORCH:
        return None
    return TorchBackend(device=device)
