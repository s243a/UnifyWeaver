# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Tree distance from dot products of ancestor rows (plain PyTorch).

A second version of ``tree_distance/3`` to compare with the PTX row kernel
in ``ptx_tree_distance.py``. Each node's ancestor row marks every ancestor,
the node included. For two nodes the dot product of their rows counts their
common ancestors, which is ``depth(LCA) + 1``, so

    dist(a, b) = depth(a) + depth(b) - 2 * (row(a) . row(b) - 1).

There are two forms of the same idea:

* ``AncestorDotDistance`` (dense): ``M`` is the ``N x N`` ancestor matrix.
  For a batch of pairs it gathers the two rows and takes their dot product.
  For all pairs of a node set it is one matrix product, ``M[S] @ M[S].T``.
  Memory is ``N^2`` entries, and a pair costs ``O(N)`` work even though a
  row has at most ``max_depth + 1`` ones, so gathers run in chunks.
* ``AncestorListDistance`` (sparse, padded): each row is the node's
  root-first ancestor list, padded with zeros to ``max_depth + 1``. Every
  ancestor sits at the column equal to its depth, so the dot product of the
  two indicator rows is the number of columns where the lists agree on a
  non-zero ID. Memory is ``N * (max_depth + 1)``, a pair costs
  ``O(max_depth)``. This is the same arithmetic as the PTX kernel, written
  as tensor ops.

Both use the host preparation of ``ptx_tree_distance.prepare_tree`` (same
depth bound, per node), check IDs **before** any table read (an unknown ID
is replaced by node 1 for every read and reported as ``bad = 1`` or ``2``,
``dist = 0``), and return the PTX op's interface: int32 ``(dist, bad,
status)`` on the input's device, ``status`` all ``ROW_OK``. They are frozen
and gradient-stopped: inputs are detached and the work runs under
``torch.no_grad()``.

This is a PTX/PyTorch comparison; neither version is compiled from the WAM.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Sequence, Tuple

from .ptx_codegen import ROW_OK
from .ptx_tree_distance import prepare_tree, sanitize_ids

try:
    import torch

    HAVE_TORCH = True
except ImportError:  # pragma: no cover
    torch = None  # type: ignore
    HAVE_TORCH = False


def _require_torch() -> None:
    if not HAVE_TORCH:
        raise ImportError("torch is required for the dot-product tree distance")


class _Base:
    """Shared preparation, ID checks and output packing."""

    def __init__(self, parents: Sequence[int], *, max_depth: int) -> None:
        _require_torch()
        self.tree = prepare_tree(parents, max_depth)
        self.n = int(self.tree["n"])
        self.width = int(self.tree["width"])
        self._per_device: Dict[str, Dict[str, Any]] = {}

    def _tables(self, device) -> Dict[str, Any]:
        key = str(device)
        if key not in self._per_device:
            self._per_device[key] = self._build(device)
        return self._per_device[key]

    def _build(self, device) -> Dict[str, Any]:  # pragma: no cover - abstract
        raise NotImplementedError

    def _checked_ids(self, ids):
        """Valid flags and safe 0-based rows, computed before any read."""
        x = sanitize_ids(ids).to(torch.int64)  # detached; bad IDs already 0
        a, b = x[:, 0], x[:, 1]
        va = (a >= 1) & (a <= self.n)
        vb = (b >= 1) & (b <= self.n)
        one = torch.ones_like(a)
        ra = torch.where(va, a, one) - 1
        rb = torch.where(vb, b, one) - 1
        bad = torch.where(~va, one, torch.where(~vb, 2 * one, torch.zeros_like(a)))
        return ra, rb, va & vb, bad

    def _finish(self, dist, both, bad):
        dist = torch.where(both, dist, torch.zeros_like(dist)).to(torch.int32)
        status = torch.full_like(dist, ROW_OK)
        return dist, bad.to(torch.int32), status

    def __call__(self, ids):
        with torch.no_grad():
            return self._forward(ids)

    def _forward(self, ids):  # pragma: no cover - abstract
        raise NotImplementedError


class AncestorListDistance(_Base):
    """Sparse form: padded root-first ancestor lists, ``O(max_depth)`` a pair."""

    def _build(self, device) -> Dict[str, Any]:
        paths = torch.tensor(self.tree["paths"], dtype=torch.int32, device=device)
        depth = torch.tensor(self.tree["depth"], dtype=torch.int32, device=device)
        return {"paths": paths.view(self.n, self.width), "depth": depth}

    def _forward(self, ids):
        t = self._tables(ids.device)
        ra, rb, both, bad = self._checked_ids(ids)
        pa, pb = t["paths"][ra], t["paths"][rb]
        common = ((pa == pb) & (pa != 0)).sum(dim=1, dtype=torch.int32)
        dist = t["depth"][ra] + t["depth"][rb] - 2 * (common - 1)
        return self._finish(dist, both, bad)


class AncestorDotDistance(_Base):
    """Dense form: the ``N x N`` ancestor matrix ``M``.

    ``dtype`` is the storage and matmul type of ``M``. ``float32`` is exact
    here: counts are at most ``max_depth + 1``. ``max_chunk_elems`` bounds
    the temporary ``chunk x N`` gathers in the per-pair path (default
    32M entries, 128 MB in float32).
    """

    def __init__(
        self,
        parents: Sequence[int],
        *,
        max_depth: int,
        dtype: Optional["torch.dtype"] = None,
        max_chunk_elems: int = 1 << 25,
    ) -> None:
        super().__init__(parents, max_depth=max_depth)
        self.dtype = dtype if dtype is not None else torch.float32
        self.max_chunk_elems = int(max_chunk_elems)

    def _build(self, device) -> Dict[str, Any]:
        n, w = self.n, self.width
        paths = torch.tensor(self.tree["paths"], dtype=torch.int64, device=device).view(n, w)
        m = torch.zeros((n, n + 1), dtype=self.dtype, device=device)
        rows = torch.arange(n, device=device).unsqueeze(1).expand(n, w)
        m[rows, paths] = 1  # column 0 collects the padding; dropped below
        m = m[:, 1:].contiguous()
        depth = torch.tensor(self.tree["depth"], dtype=torch.int32, device=device)
        return {"m": m, "depth": depth}

    def matrix_bytes(self) -> int:
        return self.n * self.n * torch.tensor([], dtype=self.dtype).element_size()

    def _forward(self, ids):
        t = self._tables(ids.device)
        ra, rb, both, bad = self._checked_ids(ids)
        batch = int(ra.shape[0])
        chunk = max(1, self.max_chunk_elems // max(self.n, 1))
        parts = []
        for start in range(0, batch, chunk):
            sa = ra[start:start + chunk]
            sb = rb[start:start + chunk]
            parts.append((t["m"][sa] * t["m"][sb]).sum(dim=1))
        dots = torch.cat(parts) if parts else torch.zeros(0, dtype=self.dtype, device=ids.device)
        common = dots.round().to(torch.int32)
        dist = t["depth"][ra] + t["depth"][rb] - 2 * (common - 1)
        return self._finish(dist, both, bad)

    def all_pairs(self, nodes):
        """Distances for every pair of ``nodes`` (valid 1-based IDs): ``M[S] M[S]^T``."""
        with torch.no_grad():
            t = self._tables(nodes.device)
            idx = nodes.to(torch.int64)
            if bool(((idx < 1) | (idx > self.n)).any()):
                raise ValueError("all_pairs takes known node IDs only")
            rows = t["m"][idx - 1]
            common = (rows @ rows.T).round().to(torch.int32)
            d = t["depth"][idx - 1]
            return d.unsqueeze(1) + d.unsqueeze(0) - 2 * (common - 1)
