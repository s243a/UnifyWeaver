# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Row ops compiled from predicate clauses (slices 2 and 3 of PTX_PREDICATE_BODIES.md).

``ptx_row_lower.pl`` classifies a predicate, runs the load checks the
classifier listed on the loaded facts, and compiles the clauses to a
Circuit IR row circuit. This module turns that export into a row op:

* the predicate's own **row kernel** (``ptx_codegen.emit_row_ptx``), with
  the same instruction list run on the CPU by ``simulate_row``;
* its **prior launches**: calls to predicates with a named method (only
  ``tree_distance/3`` today, through ``ptx_tree_distance``), which run
  first, as their own kernels, on the same rows and stream.

How a row's result is composed, on the device, with no host sync once the
op is warm (the first call per device loads kernels and uploads tables):

1. Each prior launch gives ``(outputs, bad, status)``. A prior row that is
   not ``ROW_OK`` with ``bad == 0`` decides the row: its status (and its
   ``bad`` code, mapped to the caller's head position) is the row's, and
   the row's outputs are 0. The first such prior, in call order, wins.
   The own kernel gets ``prior_ok`` (1 when every prior row is fine) and
   computes on zeros otherwise, so it can't raise a check.
2. Otherwise the own kernel's ``(outputs, bad, status)`` is the row's.
3. Inputs are checked before anything runs, on the integers as given
   (no narrowing first). A declared ID input (``:- ptx_id_inputs(PI,
   Ps)``) that is not an integer in ``1..N`` makes the row bad, with the
   first such head position as the code. Any other input that is not an
   integer within ±2^24 makes the row ``ROW_CHECK_FAILED``. These win over
   everything above ([dot] on #4528; also the SWI oracle's rule).

A bad row is ``ROW_OK`` with ``bad > 0`` (the head position of the unknown
ID) and outputs 0, as in #4498's ``tree_distance`` op. Outputs of a row
that is not ``ROW_OK`` are 0. A recursion unrolled to its declared bound
(slice 3) makes a row ``ROW_INCOMPLETE`` when it would go past the bound.

Unrolling makes long straight-line kernels, which the driver's JIT takes
minutes to compile at its default optimization level. ``RowPredicateOp``
loads a kernel of more than ``LARGE_KERNEL_OPS`` ops at JIT level 1
(``jit_opt_level``), which compiles the depth-64 parent walk in seconds.

``lower`` and ``oracle`` call ``scripts/ptx_rows.pl`` under ``swipl``.
``RowPredicate.run_cpu`` needs no GPU framework; ``RowPredicateOp`` is
the PyTorch op (CUDA kernels on CUDA tensors, the simulator on CPU ones).
"""

from __future__ import annotations

import ctypes
import json
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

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

REPO_ROOT = Path(__file__).resolve().parents[4]
ROWS_SCRIPT = REPO_ROOT / "scripts" / "ptx_rows.pl"
KERNEL_NAME = "ptx_predicate_rows"
LARGE_KERNEL_OPS = 2000           # above this, JIT at level 1 (see the docstring)
STATUS_NAMES = {ROW_OK: "ok", ROW_FAIL: "fail", ROW_INCOMPLETE: "incomplete",
                ROW_CHECK_FAILED: "check_failed"}
STATUS_CODES = {v: k for k, v in STATUS_NAMES.items()}


class Refused(ValueError):
    """The classifier, a load check or the lowering refused the predicate."""


# --------------------------------------------------------------------------
# Prolog side
# --------------------------------------------------------------------------
def _swipl(command: str, request: Mapping[str, Any]) -> Dict[str, Any]:
    swipl = shutil.which("swipl")
    if swipl is None:
        raise RuntimeError("the row lowering needs swipl on PATH")
    done = subprocess.run(
        [swipl, str(ROWS_SCRIPT), command],
        input=json.dumps(request), capture_output=True, text=True, cwd=str(REPO_ROOT),
    )
    if done.returncode != 0:
        raise RuntimeError(f"ptx_rows.pl {command} failed: {done.stderr.strip()[-2000:]}")
    return json.loads(done.stdout)


def _request(program: Sequence[str], predicate: str, facts: str,
             program_text: str = "", options: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    return {"program": [str(p) for p in program], "program_text": program_text,
            "facts": facts, "predicate": predicate, "options": dict(options or {})}


def lower(program: Sequence[str], predicate: str, facts: str, *,
          program_text: str = "", options: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """The export of ``ptx_row_lower/5``; raises ``Refused`` with the reason."""
    out = _swipl("lower", _request(program, predicate, facts, program_text, options))
    if "refused" in out:
        raise Refused(out["refused"])
    return out


def oracle(program: Sequence[str], predicate: str, facts: str, rows: Sequence[Sequence[int]], *,
           program_text: str = "", options: Optional[Mapping[str, Any]] = None
           ) -> List[Dict[str, Any]]:
    """SWI's answer per row (``ptx_row_oracle.pl``), as dicts like ``run_cpu``'s."""
    req = _request(program, predicate, facts, program_text, options)
    req["rows"] = [list(r) for r in rows]   # as given: SWI sees a 2.5 as 2.5
    return _swipl("oracle", req)["results"]


# --------------------------------------------------------------------------
# Kernels
# --------------------------------------------------------------------------
def exact_input(x: Any) -> bool:
    return (type(x) is int and -FP32_EXACT_INT_MAX <= x <= FP32_EXACT_INT_MAX)


class _Prior:
    """One prior launch: a named op on some of the row's inputs."""

    def __init__(self, spec: Mapping[str, Any], *, target: str, ptx_version: str) -> None:
        if spec["predicate"] != "tree_distance/3":
            raise ValueError(f"no named op for {spec['predicate']}")
        from .ptx_tree_distance import build_kernel_source

        self.spec = spec
        self.in_positions = [int(p) for p in spec["in_positions"]]
        self.out_wires = list(spec["out_wires"])
        self.bad_map = {int(j): int(p) for j, p in spec["bad_map"]}
        data = spec["data"]
        self.parents = [int(p) for p in data["parents"]]
        self.max_depth = int(data["max_depth"])
        self.src = build_kernel_source(self.parents, max_depth=self.max_depth,
                                       target=target, ptx_version=ptx_version)
        self._torch_op = None

    def run_cpu(self, row: Sequence[int], head_inputs: Sequence[int]) -> Tuple[List[float], int, int]:
        """(outputs, bad, status) for one row, on the simulator."""
        by_pos = dict(zip(head_inputs, row))
        a, b = (float(by_pos[p]) for p in self.in_positions)
        vals, st, _vi, _bd = simulate_row(self.src["prog"], inputs={"a": a, "b": b},
                                          outputs=("dist", "bad"), init=self.src["init"],
                                          tables=self.src["host_tables"])
        return [vals[0]], int(vals[1]), st

    def torch_op(self):
        if self._torch_op is None:
            from .ptx_tree_distance import TreeDistanceOp

            self._torch_op = TreeDistanceOp(self.parents, max_depth=self.max_depth)
        return self._torch_op


class RowPredicate:
    """A predicate's row kernel and its prior launches, from an export."""

    def __init__(self, export: Mapping[str, Any], *, target: str = DEFAULT_TARGET,
                 ptx_version: str = DEFAULT_PTX_VERSION) -> None:
        self.export = export
        self.case = export["case"]
        self.inputs = list(export["inputs"])
        self.outputs = list(export["outputs"])          # head outputs, then "bad"
        self.head_inputs = [int(p) for p in export["head_inputs"]]
        self.head_outputs = [int(p) for p in export["head_outputs"]]
        self.ids = export.get("ids")                    # N, or None
        self.id_inputs = [int(p) for p in export.get("id_inputs", [])]
        self.priors = [_Prior(p, target=target, ptx_version=ptx_version) for p in export["priors"]]
        # Table values lie in their declared grids by construction.
        self.prog = lower_circuit(self.case, assume_grids=True)
        self.init = dict(self.case["state0"]["wires"])
        self.ptx = emit_row_ptx(self.prog, inputs=self.inputs, outputs=self.outputs,
                                init=self.init, target=target, ptx_version=ptx_version,
                                kernel_name=KERNEL_NAME)
        tables = self.case["state0"]["tables"]
        self.host_tables: List[float] = []
        for name in self.prog.table_names:
            self.host_tables.extend(float(v) for v in tables[name])

    @property
    def n_out(self) -> int:
        return len(self.head_outputs)

    def input_bad(self, row: Sequence[Any]) -> int:
        """The first declared ID input that is not an integer in 1..N, or 0."""
        by_pos = dict(zip(self.head_inputs, row))
        for p in self.id_inputs:
            v = by_pos[p]
            if not (type(v) is int and self.ids is not None and 1 <= v <= self.ids):
                return p
        return 0

    def run_cpu(self, rows: Sequence[Sequence[int]]) -> List[Dict[str, Any]]:
        """Every row on the PTX-semantics simulator, composed as described above."""
        return [self._row_cpu(list(r)) for r in rows]

    def _row_cpu(self, row: List[int]) -> Dict[str, Any]:
        zero = {"status": "ok", "outputs": [0] * self.n_out, "bad": 0}
        if len(row) != len(self.head_inputs):
            raise ValueError(f"expected {len(self.head_inputs)} inputs, got {row}")
        bad_in = self.input_bad(row)
        if bad_in:
            return dict(zero, bad=bad_in)
        if not all(exact_input(x) for x in row):
            return dict(zero, status="check_failed")
        inputs = {f"in_{p}": float(x) for p, x in zip(self.head_inputs, row)}
        decided: Optional[Dict[str, Any]] = None
        prior_ok = 1.0
        for pr in self.priors:
            outs, bad, st = pr.run_cpu(row, self.head_inputs)
            for w, v in zip(pr.out_wires, outs):
                inputs[w] = v
            if st != ROW_OK or bad != 0:
                prior_ok = 0.0
                if decided is None:
                    if st != ROW_OK:
                        decided = dict(zero, status=STATUS_NAMES[st])
                    else:
                        decided = dict(zero, bad=pr.bad_map[bad])
        if self.priors:
            inputs["prior_ok"] = prior_ok
        vals, st, _vi, _bd = simulate_row(self.prog, inputs=inputs, outputs=self.outputs,
                                          init=self.init, tables=self.host_tables)
        if decided is not None:
            return decided
        bad = int(vals[-1])
        if st != ROW_OK:
            return dict(zero, status=STATUS_NAMES[st])
        if bad:
            return dict(zero, bad=bad)
        return {"status": "ok", "outputs": [int(v) for v in vals[:-1]], "bad": 0}


def same_result(got: Mapping[str, Any], want: Mapping[str, Any]) -> bool:
    """Compare a row result with the oracle's (outputs only on a good row)."""
    if got["status"] != want["status"] or int(got["bad"]) != int(want["bad"]):
        return False
    if got["status"] == "ok" and int(got["bad"]) == 0:
        return [int(v) for v in got["outputs"]] == [int(v) for v in want["outputs"]]
    return True


# --------------------------------------------------------------------------
# PyTorch op
# --------------------------------------------------------------------------
try:
    import torch

    HAVE_TORCH = True
except ImportError:  # pragma: no cover
    torch = None  # type: ignore
    HAVE_TORCH = False


class RowPredicateOp:
    """The row op on PyTorch tensors: ``op(x) -> (outputs, bad, status)``.

    ``x`` is an integer ``[batch, n_inputs]`` tensor (the head inputs, in
    head order). Returns ``outputs`` int32 ``[batch, n_outputs]``, ``bad``
    int32 and ``status`` int32, on ``x``'s device. On CUDA every step
    (prior launches, own launch, composition) is queued on PyTorch's
    current stream; nothing is read back to the host. The first call on a
    device loads the kernels and uploads the tables, which may sync; later
    calls do not (examples/ptx_rows/gpu_check.py checks a warmed call).
    """

    def __init__(self, export: Mapping[str, Any], *, jit_opt_level: Any = "auto",
                 **kw: Any) -> None:
        """``jit_opt_level``: the CUDA JIT optimization level (0-4) for the
        own kernel; "auto" uses 1 for kernels of more than
        ``LARGE_KERNEL_OPS`` ops and the driver's default otherwise; None
        always uses the driver's default."""
        if not HAVE_TORCH:
            raise ImportError("torch is required for RowPredicateOp")
        self.rp = RowPredicate(export, **kw)
        if jit_opt_level == "auto":
            jit_opt_level = 1 if len(self.rp.case["ops"]) > LARGE_KERNEL_OPS else None
        self.jit_opt_level = jit_opt_level
        self._tables: Dict[str, Any] = {}
        self._kernels: Dict[str, Any] = {}
        self._maps: Dict[str, Any] = {}

    def _kernel(self, device):
        from .ptx_tree_distance import _CudaRowKernel

        key = str(device)
        if key not in self._kernels:
            self._kernels[key] = _CudaRowKernel(self.rp.ptx, device, kernel_name=KERNEL_NAME,
                                                jit_opt_level=self.jit_opt_level)
        return self._kernels[key]

    def _tables_on(self, device):
        key = str(device)
        if key not in self._tables:
            self._tables[key] = torch.tensor(self.rp.host_tables or [0.0],
                                             dtype=torch.float32, device=device)
        return self._tables[key]

    def _bad_map(self, k: int, pr: _Prior, device):
        key = f"{k}:{device}"
        if key not in self._maps:
            size = max([0] + list(pr.bad_map)) + 1
            m = [0] * size
            for j, p in pr.bad_map.items():
                m[j] = p
            self._maps[key] = torch.tensor(m, dtype=torch.int32, device=device)
        return self._maps[key]

    def __call__(self, x: "torch.Tensor"):
        rp = self.rp
        if x.dim() != 2 or x.shape[1] != len(rp.head_inputs):
            raise ValueError(f"expected [batch, {len(rp.head_inputs)}] inputs")
        # Signed integers (and uint8) widen to int64 exactly; wider unsigned
        # types could wrap, so they are refused rather than narrowed.
        if x.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8):
            raise TypeError(f"signed integer inputs required, not {x.dtype}")
        dev = x.device
        x = x.detach().to(torch.int64)
        batch = int(x.shape[0])
        in_range = (x >= -FP32_EXACT_INT_MAX) & (x <= FP32_EXACT_INT_MAX)
        # Declared ID inputs: the first outside 1..N decides the row (bad).
        id_bad = torch.zeros((batch,), dtype=torch.int32, device=dev)
        for p in reversed(rp.id_inputs):
            col = x[:, rp.head_inputs.index(p)]
            n = rp.ids if rp.ids is not None else 0
            ok_id = (col >= 1) & (col <= n)
            id_bad = torch.where(ok_id, id_bad, torch.full_like(id_bad, p))
            in_range[:, rp.head_inputs.index(p)] = ok_id
        exact = in_range.all(dim=1)
        xf = torch.where(in_range, x, torch.zeros_like(x)).to(torch.float32)
        cols = [xf]
        prior_res = []
        prior_ok = torch.ones((batch,), dtype=torch.bool, device=dev)
        for pr in rp.priors:
            # Column by column with Python ints: indexing with a list would
            # copy an index tensor from the host (a sync, seen on the GPU).
            ids = torch.stack([xf[:, rp.head_inputs.index(p)] for p in pr.in_positions],
                              dim=1).contiguous()
            out, status, _viol, _bad = pr.torch_op().forward_rows(ids)
            dist = out[:, :1]
            pbad = out[:, 1].to(torch.int32)
            ok_k = (status == ROW_OK) & (pbad == 0)
            prior_res.append((ok_k, status, pbad, pr))
            prior_ok = prior_ok & ok_k
            cols.append(dist)
        if rp.priors:
            cols.append(prior_ok.to(torch.float32).unsqueeze(1))
        kin = torch.cat(cols, dim=1).contiguous()
        out = torch.empty((batch, len(rp.outputs)), dtype=torch.float32, device=dev)
        status = torch.empty((batch,), dtype=torch.int32, device=dev)
        viol = torch.empty((batch,), dtype=torch.int32, device=dev)
        badv = torch.empty((batch,), dtype=torch.float64, device=dev)
        if batch:
            if dev.type == "cuda":
                stream = torch.cuda.current_stream(dev)
                self._kernel(dev).launch(kin, out, status, viol, badv, self._tables_on(dev),
                                         batch, stream.cuda_stream)
            else:
                names = rp.inputs
                for i, row in enumerate(kin.tolist()):
                    vals, st, _vi, _bd = simulate_row(rp.prog, inputs=dict(zip(names, row)),
                                                      outputs=rp.outputs, init=rp.init,
                                                      tables=rp.host_tables)
                    out[i] = torch.tensor(vals, dtype=torch.float32)
                    status[i] = st
        outs = out[:, :-1].to(torch.int32)
        bad = out[:, -1].to(torch.int32)
        # Own kernel: a row that is not ROW_OK, or is bad, has outputs 0.
        good = (status == ROW_OK) & (bad == 0)
        bad = torch.where(status == ROW_OK, bad, torch.zeros_like(bad))
        # Priors, last first, so the first undecided prior wins.
        for ok_k, st_k, bad_k, pr in reversed(prior_res):
            k = rp.priors.index(pr)
            mapped = self._bad_map(k, pr, dev)[bad_k.clamp(min=0).to(torch.int64)]
            status = torch.where(ok_k, status, st_k)
            bad = torch.where(ok_k, bad, torch.where(st_k == ROW_OK, mapped, torch.zeros_like(bad)))
            good = good & ok_k
        status = torch.where(exact, status, torch.full_like(status, ROW_CHECK_FAILED))
        bad = torch.where(exact, bad, torch.zeros_like(bad))
        good = good & exact
        has_id_bad = id_bad != 0
        status = torch.where(has_id_bad, torch.full_like(status, ROW_OK), status)
        bad = torch.where(has_id_bad, id_bad, bad)
        good = good & ~has_id_bad
        outs = torch.where(good.unsqueeze(1), outs, torch.zeros_like(outs))
        return outs, bad, status
