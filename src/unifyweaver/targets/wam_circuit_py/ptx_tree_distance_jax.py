# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""``tree_distance(A, B, D)``'s PTX row kernel as a JAX op (XLA FFI).

The same kernel as the PyTorch op (``ptx_tree_distance.TreeDistanceOp``),
from the same ``build_kernel_source``, launched by an XLA FFI custom call
(``ptx_ffi/ptx_row_kernel_ffi.cc``) on the stream XLA gives it. It runs
inside ``jax.jit`` with no host round trip: the IDs, the tables and the
outputs stay on the GPU.

    op = TreeDistanceJax(parents, max_depth=64)            # or lowering="ancestry"
    dist, bad, status = op(ids)                             # ids: [batch, 2] integer
    f = jax.jit(op.apply)                                   # tables as an argument
    dist, bad, status = f(op.tables, op.put_ids(ids))       # IDs checked on the host

``op(ids)`` closes over the tables; inside a larger ``jax.jit`` prefer
``op.apply(tables, ids)``, so the table is an argument and not a constant
embedded in the compiled program.

Host IDs (lists, NumPy arrays) are checked before JAX sees them: they must
be integers that fit int32 and, if the caller declared an ``id_range``, lie
inside it. One that isn't raises; nothing is narrowed or wrapped, whether or
not ``jax_enable_x64`` is on. An accepted ID that names no node is a ``bad``
row, and the other rows of the batch keep their distances. The loaded tree's
``1..n`` is not a declared range, so it is never enforced as one.

``op(ids)`` and ``op.apply`` run these checks themselves, but a function
under ``jax.jit`` is handed arrays JAX has already converted (int64 wraps to
int32 with x64 off), so pass host IDs to a jitted function through
``op.put_ids``. Callers passing arrays already in JAX are past this
boundary: neither int32 fit nor ``id_range`` is checked there, and an ID
that wrapped during an earlier conversion can't be detected.

The table's shape is checked against the lowering's declared layout before
each launch (at trace time under ``jax.jit``).

Outputs match the PyTorch op: int32 ``dist`` and ``bad`` (0 ok, 1 or 2 for
an unknown ``a`` or ``b``) and int32 ``status`` per row. ``gradient(stop)``:
the IDs pass through ``lax.stop_gradient`` and the custom call has no
derivative rule, so nothing flows back through it.

CUDA only. With CPU-only JAX the op raises ``RuntimeError`` when called
(the CPU path for this kernel is the PyTorch op's PTX simulator).

Building: the handler is compiled with the host C++ compiler on first use
against ``jax.ffi.include_dir()`` and ``cuda.h`` (``CUDA_HOME``, else
``/usr/local/cuda``), linking ``libcuda``. The library is cached under
``~/.cache/unifyweaver/ptx_ffi`` (``UW_PTX_FFI_CACHE``), keyed by the
source and the JAX version.
"""

from __future__ import annotations

import ctypes
import hashlib
import itertools
import os
import shutil
import subprocess
import threading
from pathlib import Path
from typing import Optional, Sequence, Tuple

import numpy as np

from .backend import FP32_EXACT_INT_MAX
from .ptx_codegen import DEFAULT_PTX_VERSION, DEFAULT_TARGET
from .ptx_tree_distance import KERNEL_NAME, build_kernel_source

import jax
import jax.numpy as jnp

FFI_TARGET = "uw_ptx_row_kernel"
SOURCE = Path(__file__).resolve().parent / "ptx_ffi" / "ptx_row_kernel_ffi.cc"
BLOCK = 128
INT32 = np.iinfo(np.int32)

_lock = threading.Lock()
_lib: Optional[ctypes.CDLL] = None


def _cuda_include() -> Path:
    for root in (os.environ.get("CUDA_HOME"), os.environ.get("CUDA_PATH"), "/usr/local/cuda"):
        if root and (Path(root) / "include" / "cuda.h").exists():
            return Path(root)
    raise RuntimeError("ptx_tree_distance_jax: cuda.h not found; set CUDA_HOME to a CUDA "
                       "toolkit (only the driver API header and libcuda are needed)")


def build_library(cache_dir: Optional[Path] = None) -> Path:
    """Compile the FFI handler (once per source + JAX version) and return its path."""
    cxx = shutil.which(os.environ.get("CXX", "g++")) or shutil.which("c++")
    if cxx is None:
        raise RuntimeError("ptx_tree_distance_jax: no C++ compiler found (set CXX)")
    cuda = _cuda_include()
    include = jax.ffi.include_dir()
    key = hashlib.sha256(SOURCE.read_bytes() + jax.__version__.encode() + str(cuda).encode()).hexdigest()[:16]
    cache = Path(cache_dir or os.environ.get("UW_PTX_FFI_CACHE")
                 or Path.home() / ".cache" / "unifyweaver" / "ptx_ffi")
    cache.mkdir(parents=True, exist_ok=True)
    lib = cache / f"ptx_row_kernel_ffi_{key}.so"
    if lib.exists():
        return lib
    tmp = lib.with_suffix(f".{os.getpid()}.tmp")
    libdirs = [cuda / "lib64" / "stubs", cuda / "lib64", cuda / "lib" / "stubs"]
    cmd = [cxx, "-O2", "-std=c++17", "-shared", "-fPIC", "-w",
           "-isystem", include, "-isystem", str(cuda / "include"), str(SOURCE),
           *[f"-L{d}" for d in libdirs if d.exists()], "-lcuda", "-o", str(tmp)]
    done = subprocess.run(cmd, capture_output=True, text=True)
    if done.returncode != 0:
        raise RuntimeError("ptx_tree_distance_jax: building the FFI handler failed:\n"
                           + done.stderr[-4000:])
    os.replace(tmp, lib)
    return lib


def _library() -> ctypes.CDLL:
    """Load the handler and register the FFI target, once per process."""
    global _lib
    with _lock:
        if _lib is None:
            lib = ctypes.CDLL(str(build_library()))
            lib.ptx_ffi_register.argtypes = (ctypes.c_char_p, ctypes.c_char_p)
            lib.ptx_ffi_register.restype = ctypes.c_int64
            jax.ffi.register_ffi_target(FFI_TARGET, jax.ffi.pycapsule(lib.PtxRowKernel),
                                        platform="CUDA")
            _lib = lib
        return _lib


def _require_gpu() -> None:
    if jax.default_backend() != "gpu":
        raise RuntimeError(
            "TreeDistanceJax runs the PTX kernel and needs JAX with a CUDA GPU; the "
            f"default backend is {jax.default_backend()!r}. On a CPU use the PyTorch "
            "op (ptx_tree_distance.TreeDistanceOp), whose CPU path is the PTX simulator.")


def check_id_range(id_range: Sequence[int]) -> Tuple[int, int]:
    """A declared inclusive ``(low, high)`` ID range, which must fit int32."""
    low, high = id_range
    if type(low) is not int or type(high) is not int:
        raise TypeError("id_range must be two ints")
    if not INT32.min <= low <= high <= INT32.max:
        raise ValueError(f"id_range ({low}, {high}) must be ordered and fit int32")
    return low, high


def host_ids(ids, id_range: Optional[Sequence[int]] = None) -> np.ndarray:
    """Host ``[batch, 2]`` node IDs -> int32, checked with NumPy only.

    Raises ``TypeError`` for anything but integers (bool and float
    included), and ``ValueError`` for a wrong shape, an ID that does not fit
    int32 or an ID outside ``id_range``, when one is declared. Whether an ID
    names a node is the kernel's question (a ``bad`` row), not this one's.
    JAX is not involved, so an ID is never narrowed before it is checked.
    """
    if id_range is not None:
        low, high = check_id_range(id_range)
    if isinstance(ids, np.ndarray):
        if ids.dtype.kind not in "iu":
            raise TypeError(f"integer node IDs required, not {ids.dtype}")
        arr = ids
    else:
        # Check the Python types first: np.array would turn True into 1.
        ids = [tuple(row) for row in ids]
        for value in itertools.chain.from_iterable(ids):
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
                raise TypeError(f"integer node IDs required, not {type(value).__name__}")
        if any(len(row) != 2 for row in ids):
            raise ValueError("expected [batch, 2] node ID pairs")
        # object: exact Python ints of any size (int64 would overflow first)
        arr = np.array([[int(a), int(b)] for a, b in ids], dtype=object).reshape(-1, 2)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError("expected [batch, 2] node ID pairs")
    if arr.size:
        extremes = int(arr.min()), int(arr.max())
        for value in extremes:
            if not INT32.min <= value <= INT32.max:
                raise ValueError(f"node ID {value} does not fit int32")
        for value in extremes if id_range is not None else ():
            if not low <= value <= high:
                raise ValueError(f"node ID {value} is outside the declared range [{low}, {high}]")
    return arr.astype(np.int32)


def check_tables(tables, layout: Sequence[Tuple[str, int]], lowering: str) -> None:
    """Raise ``ValueError`` unless ``tables`` has the shape ``layout`` declares.

    The kernel reads the table at offsets fixed when it was compiled, with
    no bound of its own, so a short table would be read past its end.
    """
    want = (table_size(layout),)
    if np.shape(tables) != want:
        parts = " + ".join(f"{name}[{size}]" for name, size in layout)
        raise ValueError(f"table of shape {np.shape(tables)} does not match the {lowering!r} "
                         f"lowering, which reads {want}: {parts}")


def table_size(layout: Sequence[Tuple[str, int]]) -> int:
    return max(1, sum(size for _name, size in layout))  # no tables: one unused entry


def sanitize_ids(ids):
    """JAX ``[batch, 2]`` node IDs -> exact float32, as the PyTorch op's sanitize_ids.

    For arrays already in JAX, past the host checks; host IDs go through
    ``host_ids`` first.
    Integer IDs outside ±2^24, and floats that are not finite exact integers
    within ±2^24, become the invalid sentinel 0 (reported as an unknown node).
    """
    ids = jnp.asarray(ids)
    if ids.ndim != 2 or ids.shape[1] != 2:
        raise ValueError("expected [batch, 2] node ID pairs")
    if ids.dtype == jnp.bool_ or jnp.issubdtype(ids.dtype, jnp.complexfloating):
        raise TypeError("integer node IDs required")
    ids = jax.lax.stop_gradient(ids)
    if jnp.issubdtype(ids.dtype, jnp.floating):
        ok = jnp.isfinite(ids) & (ids == jnp.round(ids))
        ok &= (ids >= -FP32_EXACT_INT_MAX) & (ids <= FP32_EXACT_INT_MAX)
        return jnp.where(ok, ids, 0).astype(jnp.float32)
    inside = (ids >= -FP32_EXACT_INT_MAX) & (ids <= FP32_EXACT_INT_MAX)
    return jnp.where(inside, ids, 0).astype(jnp.float32)


class TreeDistanceJax:
    """``tree_distance(A, B, D)`` as a frozen, gradient-stopped JAX op (CUDA)."""

    def __init__(self, parents: Sequence[int], *, max_depth: int,
                 target: str = DEFAULT_TARGET, ptx_version: str = DEFAULT_PTX_VERSION,
                 lowering: str = "builder", id_range: Optional[Sequence[int]] = None) -> None:
        src = build_kernel_source(parents, max_depth=max_depth, target=target,
                                  ptx_version=ptx_version, lowering=lowering)
        self.tree, self.lowering, self.ptx = src["tree"], lowering, src["ptx"]
        # None: the caller declared no range, so any int32 ID is accepted.
        self.id_range = None if id_range is None else check_id_range(id_range)
        self.table_layout = src["table_layout"]
        self._host_tables = np.asarray(src["host_tables"] or [0.0], dtype=np.float32)
        check_tables(self._host_tables, self.table_layout, lowering)
        self.handle = int(_library().ptx_ffi_register(self.ptx.encode("utf-8"),
                                                       KERNEL_NAME.encode("utf-8")))
        self._tables = None

    @property
    def tables(self):
        """The kernel's table, on the default device (uploaded on first use)."""
        if self._tables is None:
            _require_gpu()
            self._tables = jax.device_put(self._host_tables)
        return self._tables

    def put_ids(self, ids):
        """Host IDs, checked (``host_ids``), as an int32 JAX array."""
        return jax.device_put(host_ids(ids, self.id_range))

    def forward_rows(self, tables, x):
        """Raw launch on float32 ``[batch, 2]``: (out f32 [batch, 2], status,
        viol, bad as int32 [batch, 2] holding the kernel's float64 bits).
        ``tables`` must have the shape the lowering declares."""
        check_tables(tables, self.table_layout, self.lowering)
        _require_gpu()
        batch = x.shape[0]
        shapes = (jax.ShapeDtypeStruct((batch, 2), jnp.float32),
                  jax.ShapeDtypeStruct((batch,), jnp.int32),
                  jax.ShapeDtypeStruct((batch,), jnp.int32),
                  jax.ShapeDtypeStruct((batch, 2), jnp.int32))
        call = jax.ffi.ffi_call(FFI_TARGET, shapes, has_side_effect=False)
        return call(x.astype(jnp.float32), tables.astype(jnp.float32),
                    handle=np.int64(self.handle), block=np.int64(BLOCK))

    def apply(self, tables, ids):
        """(dist, bad, status) for ``ids``; ``tables`` is ``self.tables``.

        Host IDs are checked here too, but under ``jax.jit`` the arguments
        are already JAX arrays: use ``put_ids`` for those.
        """
        if not isinstance(ids, jax.Array):  # tracers are jax.Array
            ids = host_ids(ids, self.id_range)
        x = sanitize_ids(ids)
        out, status, _viol, _bad = self.forward_rows(tables, x)
        return out[:, 0].astype(jnp.int32), out[:, 1].astype(jnp.int32), status

    def __call__(self, ids):
        if not isinstance(ids, jax.Array):
            ids = host_ids(ids, self.id_range)  # before the tables are uploaded
        return self.apply(self.tables, ids)
