# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""First PTX predicate: exact tree distance as a PyTorch op (gradient stop).

This is the first slice of ``docs/proposals/PTX_PREDICATES_PROPOSAL.md``.
``tree_distance(A, B, D)`` is declared in Prolog with ``ptx_predicate/2``
(``ptx_predicate.pl``); this module builds its circuit, emits a **row
kernel** (``ptx_codegen.emit_row_ptx``: one thread per ``(A, B)`` row,
shared read-only tables, per-row status written on the device) and wraps it
as a PyTorch op that launches on PyTorch's own memory and current stream.

The circuit is built by a dedicated builder for this one predicate shape;
compiling arbitrary predicate bodies to Circuit IR is later work. It uses
only existing Circuit IR primitives, so the lowering, the exact-mode checks
and the CPU simulator from #4493 apply unchanged:

1. **IDs are checked first.** ``valid_a = 1 <= a <= n`` (and for ``b``) is
   computed before anything is read. An invalid ID is replaced by node 1
   for every table read, so no read ever uses it; the row reports
   ``bad = 1`` (``a`` unknown) or ``bad = 2`` (``b`` unknown), like the
   integer arm of #4469, and ``dist = 0``.
2. **LCA depth by path agreement.** Each node has a root-first path row of
   ``max_depth + 1`` IDs, zero-padded (as in #4469). Two paths agree on a
   prefix and then differ, so the LCA depth is the number of columns where
   both rows hold the same non-zero ID, minus one.
3. ``dist = depth[a] + depth[b] - 2 * lca_depth``, exact integers.

``max_depth`` bounds each node's depth, not the sum of the two walks: a
distance can reach ``2 * max_depth`` (two depth-``max_depth`` leaves that
meet only at the root).

Gradient: the op is ``params(frozen)``, ``gradient(stop)``. The wrapper
detaches its input and runs the launch inside an ``autograd.Function`` that
marks every output non-differentiable, so nothing flows back through it.

Two lowerings make the same row circuit contract (inputs ``a``, ``b``;
outputs ``dist``, ``bad``), selected by ``TreeDistanceOp(lowering=...)``:

- ``"builder"`` (the default): ``build_case`` below, over root-first path
  rows.
- ``"ancestry"``: ``wam_circuit_ancestry.pl``'s ``tree_dist(table)``
  lowering (count-to-dot over the nearest-first chain table and
  ``anc_count``), on the row interface by ``anc_lower_rows/4``, which adds
  the same ID checks (an unknown ID reads as NONE, an absorbing row).
  ``ancestry_case`` exports it through ``swipl``
  (``scripts/anc_tree_dist_row_case.pl``). It is here to check parity
  with the builder before the builder is dropped.

Device: on a CUDA tensor the row kernel runs on the GPU (``cuda-python``,
PyTorch's primary context and current stream, no copies, no host sync). On
a CPU tensor the same instruction list runs on the PTX-semantics simulator,
row by row (slow; for tests and for machines without a GPU).
"""

from __future__ import annotations

import ctypes
import json
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .backend import FP32_EXACT_INT_MAX
from .ptx_codegen import (
    DEFAULT_PTX_VERSION,
    DEFAULT_TARGET,
    NO_VIOLATION,
    ROW_CHECK_FAILED,
    ROW_FAIL,
    ROW_INCOMPLETE,
    ROW_OK,
    emit_row_ptx,
    lower_circuit,
    simulate_row,
)

try:
    import torch

    HAVE_TORCH = True
except ImportError:  # pragma: no cover
    torch = None  # type: ignore
    HAVE_TORCH = False

KERNEL_NAME = "tree_distance_rows"
REPO_ROOT = Path(__file__).resolve().parents[4]
ANCESTRY_CASE_SCRIPT = REPO_ROOT / "scripts" / "anc_tree_dist_row_case.pl"
LOWERINGS = ("builder", "ancestry", "bsearch")
INPUTS = ("a", "b")
OUTPUTS = ("dist", "bad")


# --------------------------------------------------------------------------
# Host preparation
# --------------------------------------------------------------------------
def prepare_tree(parents: Sequence[int], max_depth: int, *,
                 deep: bool = False) -> Dict[str, Any]:
    """Root-first path rows and depths for one rooted, numbered tree.

    ``parents[i]`` is the parent of node ``i + 1``; node 1 is the root
    (parent 0) and every other parent is an earlier node, as in #4469.
    Raises ``ValueError`` for a forest, a cycle, or a node deeper than
    ``max_depth`` (the declared bound applies to each node's depth).

    With ``deep=True`` a node deeper than ``max_depth`` is kept instead
    (the method policy, PTX_PREDICATE_BODIES.md §4): its path row and its
    ``depth`` entry are zeros, ``deep`` marks it 1, and a row that reads it
    is ``incomplete`` (``build_case(..., deep=True)``), so a later method
    answers it. ``tree_depth`` is the deepest node's depth either way.
    """
    if type(max_depth) is not int or max_depth < 0:
        raise ValueError(f"max_depth must be a non-negative int, not {max_depth!r}")
    if not parents or parents[0] != 0:
        raise ValueError("expected one rooted tree: node 1 must be the root")
    n = len(parents)
    if n > FP32_EXACT_INT_MAX:
        raise ValueError("too many nodes for exact float32 IDs")
    width = max_depth + 1
    paths: List[Optional[List[int]]] = []
    depth: List[int] = []
    true_depth: List[int] = []
    for node, parent in enumerate(parents, 1):
        if type(parent) is not int:
            raise TypeError("integer parent IDs required")
        if node > 1 and not 1 <= parent < node:
            raise ValueError("expected one topologically numbered tree")
        d = true_depth[parent - 1] + 1 if parent else 0
        true_depth.append(d)
        if d > max_depth:
            if not deep:
                raise ValueError(f"node {node} has depth {d} > max_depth {max_depth}")
            paths.append(None)
            depth.append(0)
            continue
        path = paths[parent - 1] + [node] if parent else [node]
        paths.append(path)
        depth.append(d)
    flat: List[int] = []
    for path in paths:
        flat.extend((path or []) + [0] * (width - len(path or [])))
    out = {"n": n, "max_depth": max_depth, "width": width, "paths": flat, "depth": depth,
           "tree_depth": max(true_depth)}
    if deep:
        out["deep"] = [1 if p is None else 0 for p in paths]
    return out


def tree_depth(parents: Sequence[int]) -> int:
    """The deepest node's depth, checking the tree as ``prepare_tree`` does
    (one root at node 1, every other parent an earlier node), without
    building path rows."""
    if not parents or parents[0] != 0:
        raise ValueError("expected one rooted tree: node 1 must be the root")
    depth: List[int] = []
    for node, parent in enumerate(parents, 1):
        if type(parent) is not int:
            raise TypeError("integer parent IDs required")
        if node > 1 and not 1 <= parent < node:
            raise ValueError("expected one topologically numbered tree")
        depth.append(depth[parent - 1] + 1 if parent else 0)
    return max(depth)


# --------------------------------------------------------------------------
# Circuit
# --------------------------------------------------------------------------
def max_nodes(max_depth: int) -> int:
    """The largest tree the PTX op accepts at this depth bound.

    IDs are checked separately (they must be exact too, so ``n <= 2^24``).
    The tightest value is the row offset: the ``paths`` table is read at
    ``(id - 1) * (max_depth + 1) + k`` and the circuit forms
    ``id * (max_depth + 1)`` on the way, so ``n * (max_depth + 1)`` must stay
    within 2^24 for the float32 integer path to be exact. At ``max_depth`` 64
    that is 258,111 nodes. Checking it here refuses an oversized tree when
    the op is built, before anything is launched.
    """
    return FP32_EXACT_INT_MAX // (max_depth + 1)


def build_case(n: int, max_depth: int, *, deep: bool = False) -> Dict[str, Any]:
    """The tree-distance circuit for ``n`` nodes and the given bound.

    The tables in ``state0`` are placeholders of the right size; the real
    tables are uploaded separately and shared by every row.

    ``deep=True`` adds a ``deep`` table (1 for a node deeper than the bound,
    ``prepare_tree(..., deep=True)``): a row with two known IDs, either of
    them deep, is ``incomplete`` with ``dist`` 0. An unknown ID still
    decides the row first (``bad``), as in the parent walk.
    """
    width = max_depth + 1
    m = FP32_EXACT_INT_MAX
    if n > max_nodes(max_depth):
        raise ValueError(
            f"tree too large for the PTX op: {n} nodes at max_depth {max_depth}. "
            f"Row offsets reach n * (max_depth + 1) = {n * width}, past the exact "
            f"float32 integer limit 2^24 = {m}; at this bound the op takes at most "
            f"{max_nodes(max_depth)} nodes. Use a smaller max_depth, or the PyTorch "
            f"versions in tree_distance_dot.py, which index in int64.")
    ops: List[Dict[str, Any]] = []

    def in_range(x):
        return {"op": "and", "args": [{"op": "ge", "args": [x, 1]},
                                       {"op": "le", "args": [x, n]}]}

    # 1. ID checks, before any table read.
    ops.append({"op": "boolean", "out": "va", "expr": in_range("a")})
    ops.append({"op": "boolean", "out": "vb", "expr": in_range("b")})
    ops.append({"op": "boolean", "out": "both", "expr": {"op": "and", "args": [in_range("a"), in_range("b")]}})
    ops.append({"op": "boolean", "out": "bad_a", "expr": {"op": "not", "args": [in_range("a")]}})
    ops.append({"op": "boolean", "out": "bad_b_only", "expr": {"op": "and", "args": [
        in_range("a"), {"op": "not", "args": [in_range("b")]}]}})
    ops.append({"op": "affine", "out": "bad", "bias": 0,
                "terms": [{"w": 1, "x": "bad_a"}, {"w": 2, "x": "bad_b_only"}]})
    # Safe IDs: the real ID when valid, otherwise node 1.  sa = 1 + va*a - va.
    for x, v, s in (("a", "va", "sa"), ("b", "vb", "sb")):
        ops.append({"op": "reglu", "out": f"{s}_g", "gate": v, "val": x})
        ops.append({"op": "affine", "out": s, "bias": 1,
                    "terms": [{"w": 1, "x": f"{s}_g"}, {"w": -1, "x": v}]})
        ops.append({"op": "affine", "out": f"{s}_row", "bias": -width,
                    "terms": [{"w": width, "x": s}]})
    # 2. LCA depth + 1 = number of columns where both paths hold the same node.
    for k in range(width):
        for s in ("sa", "sb"):
            ops.append({"op": "affine", "out": f"{s}_i{k}", "bias": k,
                        "terms": [{"w": 1, "x": f"{s}_row"}]})
            ops.append({"op": "index_read", "out": f"{s}_p{k}", "table": "paths",
                        "index": f"{s}_i{k}"})
        ops.append({"op": "boolean", "out": f"eq{k}", "expr": {"op": "and", "args": [
            {"op": "eq", "args": [f"sa_p{k}", f"sb_p{k}"]},
            {"op": "neq", "args": [f"sa_p{k}", 0]}]}})
    ops.append({"op": "affine", "out": "common", "bias": 0,
                "terms": [{"w": 1, "x": f"eq{k}"} for k in range(width)]})
    # 3. dist = depth[a] + depth[b] - 2 * (common - 1), and 0 for a bad row.
    for s in ("sa", "sb"):
        ops.append({"op": "affine", "out": f"{s}_d", "bias": -1, "terms": [{"w": 1, "x": s}]})
        ops.append({"op": "index_read", "out": f"{s}_depth", "table": "depth", "index": f"{s}_d"})
        if deep:
            ops.append({"op": "index_read", "out": f"{s}_deep", "table": "deep",
                        "index": f"{s}_d"})
    ops.append({"op": "affine", "out": "raw", "bias": 2,
                "terms": [{"w": 1, "x": "sa_depth"}, {"w": 1, "x": "sb_depth"},
                          {"w": -2, "x": "common"}]})
    gate = "both"
    if deep:
        # 4. A known node past the bound: the row is incomplete, dist 0.
        any_deep = {"op": "or", "args": [{"op": "eq", "args": ["sa_deep", 1]},
                                         {"op": "eq", "args": ["sb_deep", 1]}]}
        # (boolean "and" takes two arguments; "both" is the ID check above)
        ops.append({"op": "boolean", "out": "incomplete",
                    "expr": {"op": "and", "args": ["both", any_deep]}})
        ops.append({"op": "boolean", "out": "answered",
                    "expr": {"op": "and", "args": ["both", {"op": "not", "args": [any_deep]}]}})
        gate = "answered"
    ops.append({"op": "reglu", "out": "dist", "gate": gate, "val": "raw"})

    tables = [
        {"name": "paths", "size": n * width, "grid": [0, n]},
        {"name": "depth", "size": n, "grid": [0, max_depth]},
    ]
    state_tables = {"paths": [0] * (n * width), "depth": [0] * n}
    if deep:
        tables.append({"name": "deep", "size": n, "grid": [0, 1]})
        state_tables["deep"] = [0] * n
    return {
        "name": f"tree_distance_n{n}_d{max_depth}" + ("_deep" if deep else ""),
        "decls": {
            "tables": tables,
            "wires": [
                {"name": "fail", "grid": [0, 1]},
                {"name": "incomplete", "grid": [0, 1]},
                {"name": "a", "grid": [-m, m]},
                {"name": "b", "grid": [-m, m]},
                {"name": "dist", "grid": [0, 2 * max_depth]},
                {"name": "bad", "grid": [0, 2]},
            ],
        },
        "state0": {
            "tables": state_tables,
            "wires": {"fail": 0, "incomplete": 0, "a": 0, "b": 0, "dist": 0, "bad": 0},
            "status": "ok",
        },
        "ops": ops,
    }


# --------------------------------------------------------------------------
# The op
# --------------------------------------------------------------------------
def ancestry_case(parents: Sequence[int], count: str = "table") -> Dict[str, Any]:
    """The ``tree_dist(count)`` row case from ``wam_circuit_ancestry.pl``.

    Runs ``scripts/anc_tree_dist_row_case.pl`` under ``swipl``; the case's
    ``state0`` carries the filled ``chain`` and ``anc_count`` tables. The
    chain width is the tree's actual depth + 1 (the module's forest
    encoding), not the declared bound.
    """
    if count not in ("table", "rowsum"):
        raise ValueError(f"count must be 'table' or 'rowsum', not {count!r}")
    swipl = shutil.which("swipl")
    if swipl is None:
        raise RuntimeError("the ancestry lowering needs swipl on PATH")
    done = subprocess.run(
        [swipl, str(ANCESTRY_CASE_SCRIPT)],
        input=json.dumps({"parents": [int(p) for p in parents], "count": count}),
        capture_output=True, text=True,
    )
    if done.returncode != 0:
        raise RuntimeError(f"ancestry lowering failed: {done.stderr.strip()[-2000:]}")
    return json.loads(done.stdout)


def sanitize_ids(ids: "torch.Tensor") -> "torch.Tensor":
    """``[batch, 2]`` node IDs -> exact float32 on the same device, detached.

    Integer tensors are the normal input. Float tensors are accepted too
    (a gradient-stopped op may sit after a float layer); a float that is
    not an integer is not a node ID. Any ID that is not an exact integer
    within ±2^24 becomes the invalid sentinel 0 (reported as an unknown
    node), never a nearby valid ID. Done with tensor ops, so it adds no
    host synchronisation. ``detach()`` is the gradient stop at the wrapper
    boundary.
    """
    if ids.dim() != 2 or ids.shape[1] != 2:
        raise ValueError("expected [batch, 2] node ID pairs")
    if ids.dtype == torch.bool or ids.is_complex():
        raise TypeError("integer node IDs required")
    ids = ids.detach()
    if ids.dtype.is_floating_point:
        x = ids.to(torch.float64)
        ok = torch.isfinite(x) & (x == torch.round(x))
        ok &= (x >= -FP32_EXACT_INT_MAX) & (x <= FP32_EXACT_INT_MAX)
        return torch.where(ok, x, torch.zeros_like(x)).to(torch.float32).contiguous()
    ids = ids.to(torch.int64)
    inside = (ids >= -FP32_EXACT_INT_MAX) & (ids <= FP32_EXACT_INT_MAX)
    return torch.where(inside, ids, torch.zeros_like(ids)).to(torch.float32).contiguous()


def build_kernel_source(
    parents: Sequence[int],
    *,
    max_depth: int,
    target: str = DEFAULT_TARGET,
    ptx_version: str = DEFAULT_PTX_VERSION,
    lowering: str = "builder",
    deep: bool = False,
) -> Dict[str, Any]:
    """The row kernel for a tree, without any GPU framework.

    ``deep=True`` keeps nodes deeper than ``max_depth`` (``prepare_tree``):
    the builder's rows that read one are ``incomplete``; the ancestry
    lowering's chain is as wide as the tree's depth, so it answers them; the
    bsearch lowering refuses such a tree. With no deep node, every lowering
    builds the kernel it builds without ``deep``.

    Returns ``tree`` (``prepare_tree``), ``case`` and ``prog`` (the circuit
    and its lowering), ``init`` (initial wires), ``ptx`` (the PTX text,
    kernel ``KERNEL_NAME``), ``host_tables`` (the flat float table list
    the kernel reads, in ``prog.table_names`` order) and ``table_layout``
    (``(name, size)`` per table, in that order: what this lowering's kernel
    was compiled to read, which a caller can check a table against before a
    launch). Shared by the PyTorch op and the JAX FFI op.
    """
    if lowering not in LOWERINGS:
        raise ValueError(f"lowering must be one of {LOWERINGS}, not {lowering!r}")
    # Validates the tree (one root, topological, depth bound) either way.
    if lowering == "ancestry" and deep:
        # Validate the declared bound first, as prepare_tree would, so a
        # float such as 1e9 is refused rather than turned into a depth.
        if type(max_depth) is not int or max_depth < 0:
            raise ValueError(f"max_depth must be a non-negative int, not {max_depth!r}")
        # The ancestry chain is as wide as the tree, not the bound: prepare
        # (and allocate) path rows no wider than the tree's depth, however
        # large max_depth is ([dot] on #4566).
        max_depth = min(max_depth, tree_depth(parents))
    tree = prepare_tree(parents, max_depth, deep=deep)
    has_deep = any(tree.get("deep", ()))
    if lowering == "bsearch" and has_deep:
        raise ValueError(f"the bsearch lowering has no rows past max_depth {max_depth}: "
                         f"the tree is {tree['tree_depth']} deep")
    if lowering == "bsearch":
        # Written directly as PTX, not through the Circuit IR: no circuit,
        # so no CPU simulator (see ptx_tree_distance_bsearch).
        from .ptx_tree_distance_bsearch import bsearch_tables, emit_bsearch_ptx

        t = bsearch_tables(tree)
        ptx = emit_bsearch_ptx(t["n"], t["width"], target=target,
                               ptx_version=ptx_version, kernel_name=KERNEL_NAME)
        return {"tree": tree, "case": None, "prog": None, "init": None, "ptx": ptx,
                "host_tables": t["host"], "table_layout": t["layout"]}
    if lowering == "builder":
        case = build_case(tree["n"], max_depth, deep=has_deep)
        tables = tree
    else:
        case = ancestry_case(parents)
        tables = case["state0"]["tables"]
    # Grids hold for any prepared tree, so the grid-assuming lowering is
    # safe: every table value lies in its declared grid (builder: path
    # IDs in [0, n], depths in [0, max_depth]; ancestry: chain IDs in
    # [0, n], counts in [0, depth + 1]).
    prog = lower_circuit(case, assume_grids=True)
    init = dict(case["state0"]["wires"])
    ptx = emit_row_ptx(prog, inputs=INPUTS, outputs=OUTPUTS, init=init, target=target,
                       ptx_version=ptx_version, kernel_name=KERNEL_NAME)
    host = []
    for name in prog.table_names:
        host.extend(tables[name])
    sizes = {t["name"]: int(t["size"]) for t in case["decls"]["tables"]}
    layout = tuple((name, sizes[name]) for name in prog.table_names)
    return {"tree": tree, "case": case, "prog": prog, "init": init, "ptx": ptx,
            "host_tables": host, "table_layout": layout}


def on_current_stream(t: "torch.Tensor") -> "torch.Tensor":
    """``t``, a tensor kept from call to call, for use on the current stream.

    Its upload is done by now on every stream: a copy from pageable host
    memory with ``non_blocking=False`` returns after the transfer. But a
    launch through the driver is unknown to PyTorch's allocator, which would
    reuse the memory of a freed ``t`` as soon as the stream it was made on
    allows. After ``record_stream`` it also waits for the work that this
    stream holds when ``t`` is freed. It is not a sync."""
    if t.device.type == "cuda":
        t.record_stream(torch.cuda.current_stream(t.device))
    return t


class _CudaRowKernel:
    """The row kernel loaded in PyTorch's primary context on one device."""

    def __init__(self, ptx: str, device: "torch.device", kernel_name: str = KERNEL_NAME,
                 jit_opt_level: Optional[int] = None) -> None:
        """``jit_opt_level`` (0-4) sets the driver JIT's optimization level;
        None keeps the driver's default (4). Large straight-line kernels,
        such as unrolled recursions, take minutes to JIT at the default."""
        from cuda.bindings import driver as cu

        self.cu = cu
        torch.cuda.init()
        with torch.cuda.device(device):
            torch.cuda.current_stream(device)  # make sure PyTorch's context exists
            self._check(cu.cuInit(0))
            dev = self._check(cu.cuDeviceGet(device.index if device.index is not None else torch.cuda.current_device()))
            self.ctx = self._check(cu.cuDevicePrimaryCtxRetain(dev))
            self._check(cu.cuCtxSetCurrent(self.ctx))
            image = ptx.encode("utf-8") + b"\0"
            if jit_opt_level is None:
                self.module = self._check(cu.cuModuleLoadData(image))
            else:
                opts = [cu.CUjit_option.CU_JIT_OPTIMIZATION_LEVEL]
                self.module = self._check(cu.cuModuleLoadDataEx(image, len(opts), opts,
                                                                [int(jit_opt_level)]))
            self.fn = self._check(cu.cuModuleGetFunction(self.module, kernel_name.encode()))

    def _check(self, result):
        err = result[0]
        if err != self.cu.CUresult.CUDA_SUCCESS:
            _e, msg = self.cu.cuGetErrorString(err)
            raise RuntimeError(f"CUDA driver error {err}: {msg}")
        return result[1] if len(result) == 2 else None

    def launch(self, x, out, status, viol, bad, tables, batch, stream_handle, block=128):
        cu = self.cu
        self._check(cu.cuCtxSetCurrent(self.ctx))
        grid = max(1, (batch + block - 1) // block)
        args = (
            (x.data_ptr(), out.data_ptr(), status.data_ptr(), viol.data_ptr(),
             bad.data_ptr(), tables.data_ptr(), batch),
            (ctypes.c_uint64,) * 6 + (ctypes.c_uint32,),
        )
        self._check(cu.cuLaunchKernel(self.fn, grid, 1, 1, block, 1, 1, 0,
                                      cu.CUstream(stream_handle), args, 0))


class TreeDistanceOp:
    """``tree_distance(A, B, D)`` as a frozen, gradient-stopped PyTorch op.

    ``op(ids)`` takes an integer ``[batch, 2]`` tensor and returns
    ``(dist, bad, status)``: ``dist`` and ``bad`` as int32, and ``status``
    (int32 per row: ``ROW_OK``, ``ROW_FAIL``, ``ROW_INCOMPLETE``,
    ``ROW_CHECK_FAILED``), all on the input's device. Nothing is read back
    to the host; ``checked`` is the debug wrapper that is.
    """

    def __init__(
        self,
        parents: Sequence[int],
        *,
        max_depth: int,
        target: str = DEFAULT_TARGET,
        ptx_version: str = DEFAULT_PTX_VERSION,
        lowering: str = "builder",
        deep: bool = False,
    ) -> None:
        """``deep``: keep nodes deeper than ``max_depth``; rows that need
        one are ``incomplete`` (``build_kernel_source``)."""
        if not HAVE_TORCH:
            raise ImportError("torch is required for TreeDistanceOp")
        src = build_kernel_source(parents, max_depth=max_depth, target=target,
                                  ptx_version=ptx_version, lowering=lowering, deep=deep)
        self.tree, self.lowering, self.case = src["tree"], lowering, src["case"]
        self.prog, self.init, self.ptx = src["prog"], src["init"], src["ptx"]
        self._host_tables = src["host_tables"]
        self._tables: Dict[str, "torch.Tensor"] = {}
        self._kernels: Dict[str, _CudaRowKernel] = {}

    @classmethod
    def from_export(cls, spec: Dict[str, Any]) -> "TreeDistanceOp":
        """Build the op from ``ptx_predicate_export/2`` JSON (a dict).

        Only the first slice's settings are accepted: ``tree_distance/3``,
        ``params(frozen)``, ``gradient(stop)``.
        """
        if (spec.get("name"), spec.get("arity")) != ("tree_distance", 3):
            raise ValueError(f"not a tree_distance/3 declaration: {spec.get('name')}")
        if spec.get("params") != "frozen" or spec.get("gradient") != "stop":
            raise ValueError("first slice: params(frozen) and gradient(stop) only")
        return cls(spec["parents"], max_depth=int(spec["max_depth"]),
                   target=str(spec.get("target", DEFAULT_TARGET)))

    # -- device resources ---------------------------------------------------
    def tables_on(self, device: "torch.device") -> "torch.Tensor":
        key = str(device)
        if key not in self._tables:
            self._tables[key] = torch.tensor(self._host_tables or [0.0],
                                             dtype=torch.float32, device=device)
        return on_current_stream(self._tables[key])

    def _kernel(self, device: "torch.device") -> _CudaRowKernel:
        key = str(device)
        if key not in self._kernels:
            self._kernels[key] = _CudaRowKernel(self.ptx, device)
        return self._kernels[key]

    # -- forward (no autograd) ---------------------------------------------
    def forward_rows(self, x: "torch.Tensor"):
        """Raw launch on float32 ``[batch, 2]``: (out f32, status u32-as-int32, viol, bad)."""
        batch = int(x.shape[0])
        dev = x.device
        out = torch.empty((batch, len(OUTPUTS)), dtype=torch.float32, device=dev)
        status = torch.empty((batch,), dtype=torch.int32, device=dev)
        viol = torch.empty((batch,), dtype=torch.int32, device=dev)
        bad = torch.empty((batch,), dtype=torch.float64, device=dev)
        if batch == 0:
            return out, status, viol, bad
        tables = self.tables_on(dev)
        if dev.type == "cuda":
            stream = torch.cuda.current_stream(dev)
            self._kernel(dev).launch(x, out, status, viol, bad, tables, batch,
                                     stream.cuda_stream)
            return out, status, viol, bad
        # CPU: the PTX-semantics simulator, one row at a time.
        if self.prog is None:
            raise NotImplementedError(
                f"the {self.lowering!r} lowering is written directly as PTX and has no "
                "CPU simulator; run it on a CUDA device")
        host_tables = self._host_tables
        for i, (a, b) in enumerate(x.tolist()):
            vals, st, vi, bd = simulate_row(
                self.prog, inputs={"a": a, "b": b}, outputs=OUTPUTS,
                init=self.init, tables=host_tables)
            out[i, 0], out[i, 1] = vals[0], vals[1]
            status[i] = st
            viol[i] = vi if vi != NO_VIOLATION else -1
            bad[i] = bd
        return out, status, viol, bad

    def __call__(self, ids: "torch.Tensor"):
        return _TreeDistanceStop.apply(self, ids)

    # -- debug wrapper (synchronises) ----------------------------------------
    def checked(self, ids: "torch.Tensor"):
        """Like ``op(ids)`` but reads the status back and raises on a bad row.

        This synchronises with the device by design; it is a debugging aid,
        not part of the no-sync path.
        """
        dist, bad, status = self(ids)
        st = status.cpu()
        if bool((st != ROW_OK).any()):
            row = int(torch.nonzero(st != ROW_OK)[0].item())
            code = int(st[row].item())
            name = {ROW_FAIL: "fail", ROW_INCOMPLETE: "incomplete",
                    ROW_CHECK_FAILED: "exact-mode check failed"}.get(code, str(code))
            raise ValueError(f"tree_distance row {row}: {name}")
        return dist, bad, status


if HAVE_TORCH:

    class _TreeDistanceStop(torch.autograd.Function):
        """gradient(stop): inputs detached, every output non-differentiable."""

        @staticmethod
        def forward(ctx, op: TreeDistanceOp, ids: "torch.Tensor"):
            x = sanitize_ids(ids)  # detaches
            out, status, _viol, _bad = op.forward_rows(x)
            dist = out[:, 0].to(torch.int32)
            bad = out[:, 1].to(torch.int32)
            ctx.mark_non_differentiable(dist, bad, status)
            return dist, bad, status

        @staticmethod
        def backward(ctx, *grads):  # pragma: no cover - outputs are non-differentiable
            return None, None
