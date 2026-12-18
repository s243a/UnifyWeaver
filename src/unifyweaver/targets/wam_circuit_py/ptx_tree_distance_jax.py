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
    dist, bad, status = f(op.tables, ids)

``op(ids)`` closes over the tables; inside a larger ``jax.jit`` prefer
``op.apply(tables, ids)``, so the table is an argument and not a constant
embedded in the compiled program.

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
import os
import shutil
import subprocess
import threading
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

import numpy as np

from .backend import FP32_EXACT_INT_MAX
from .ptx_codegen import DEFAULT_PTX_VERSION, DEFAULT_TARGET
from .ptx_tree_distance import KERNEL_NAME, build_kernel_source

import jax
import jax.numpy as jnp

FFI_TARGET = "uw_ptx_row_kernel"
SOURCE = Path(__file__).resolve().parent / "ptx_ffi" / "ptx_row_kernel_ffi.cc"
BLOCK = 128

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


def sanitize_ids(ids):
    """``[batch, 2]`` node IDs -> exact float32, as the PyTorch op's sanitize_ids.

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
                 lowering: str = "builder") -> None:
        src = build_kernel_source(parents, max_depth=max_depth, target=target,
                                  ptx_version=ptx_version, lowering=lowering)
        self.tree, self.lowering, self.ptx = src["tree"], lowering, src["ptx"]
        self._host_tables = np.asarray(src["host_tables"] or [0.0], dtype=np.float32)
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

    def forward_rows(self, tables, x):
        """Raw launch on float32 ``[batch, 2]``: (out f32 [batch, 2], status,
        viol, bad as int32 [batch, 2] holding the kernel's float64 bits)."""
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
        """(dist, bad, status) for ``ids``; ``tables`` is ``self.tables``."""
        x = sanitize_ids(ids)
        out, status, _viol, _bad = self.forward_rows(tables, x)
        return out[:, 0].astype(jnp.int32), out[:, 1].astype(jnp.int32), status

    def __call__(self, ids):
        return self.apply(self.tables, ids)
