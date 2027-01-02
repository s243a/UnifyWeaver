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

Looped passes (note §8): an export lowered with ``passes: P`` is a pass
kernel that reads and writes a per-row state (``state_inputs``,
``state_outputs``) and a ``resumable`` output. The op runs ``P`` passes on
the stream with no read-back, and a row keeps the result of the first pass
that decides it; ``RowPredicateOp.checked`` then reruns only the rows
still resumable, up to ``max_passes`` (it reads ``resumable`` back). A row
whose ``index_read`` latched is never resumable ([dot], note §11.2).

In-kernel loop (note §11): an export lowered with ``in_kernel`` runs the
same pass kernel in a loop inside one row-kernel launch, with the state in
registers (``ptx_codegen.loop_program``). The kernel takes one more input,
``go`` (the row may go round: inputs exact, no unknown ID, priors fine),
and returns complete answers with no read-back; ``trips`` (on request) is
the trips each row ran. Its trips are compiled in (``max_trips``), so a
runtime pass count or cap (``run_cpu(passes=)``, ``checked(max_passes=)``)
is refused on such an export rather than ignored ([dot], note §11.10):
under ``max_ops`` the in-kernel loop is the default, and a caller that
wants a short cap lowers with ``in_kernel: false`` (host passes).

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
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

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
    latch_resumable,
    loop_program,
    lower_circuit,
    simulate_row,
)
from .ptx_widths import check_stepped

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
        self.target, self.ptx_version = target, ptx_version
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

            self._torch_op = TreeDistanceOp(self.parents, max_depth=self.max_depth,
                                            target=self.target, ptx_version=self.ptx_version)
        return self._torch_op


class RowPredicate:
    """A predicate's row kernel and its prior launches, from an export."""

    def __init__(self, export: Mapping[str, Any], *, target: str = DEFAULT_TARGET,
                 ptx_version: str = DEFAULT_PTX_VERSION, paranoid: bool = False) -> None:
        """``paranoid``: keep every check (``lower_circuit``), and with the
        in-kernel loop, check every carried value on the back edge."""
        self.export = export
        check_stepped(export)
        self.case = export["case"]
        self.inputs = list(export["inputs"])
        self.outputs = list(export["outputs"])          # head outputs, then "bad"
        self.head_inputs = [int(p) for p in export["head_inputs"]]
        self.head_outputs = [int(p) for p in export["head_outputs"]]
        # List outputs (findall/3, note §10.4): head position -> max length.
        # Such a position is 1 + M kernel output columns: the length, then
        # the elements padded with 0.
        self.lists = {int(l["position"]): int(l["max_length"]) for l in export.get("lists", [])}
        # Elements that are flat terms, such as Y-D (note §10.9): head
        # position -> their functor and arity. The position is then
        # 1 + M * arity columns, a block of M for each field in turn.
        self.list_terms = {int(l["position"]): (l["functor"], int(l["fields"]))
                           for l in export.get("lists", []) if "fields" in l}
        self.ids = export.get("ids")                    # N, or None
        self.id_inputs = [int(p) for p in export.get("id_inputs", [])]
        self.priors = [_Prior(p, target=target, ptx_version=ptx_version) for p in export["priors"]]
        # Looped passes (note §8): state wires read and written by each pass.
        self.loop = export.get("loop")
        # A kernel size limit (note §9): how the passes were chosen.
        self.budget = export.get("budget")
        self.state_in = list(export.get("state_inputs", []))
        self.state_out = list(export.get("state_outputs", []))
        # The in-kernel loop (note §11): {max_trips, trips} or None.
        self.in_kernel = (self.loop or {}).get("in_kernel")
        self.trips = bool(self.in_kernel and self.in_kernel.get("trips"))
        if self.in_kernel:
            self.kernel_inputs = self.inputs + ["go"]
            # No resumable output: the loop returns no state and has no
            # resume call, so even a row capped at max_trips is terminal
            # ([dot], note §11.2).
            self.kernel_outputs = self.outputs + (["trips"] if self.trips else [])
        else:
            self.kernel_inputs = self.inputs + self.state_in
            self.kernel_outputs = (self.outputs + self.state_out
                                   + (["resumable"] if self.loop else []))
        # Table values lie in their declared grids by construction.
        self.prog = lower_circuit(self.case, assume_grids=True, paranoid=paranoid)
        if self.loop:
            self.prog = latch_resumable(self.prog)
        if self.in_kernel:
            self.prog = loop_program(self.prog, list(zip(self.state_in, self.state_out)),
                                     max_trips=self.in_kernel["max_trips"],
                                     trips="trips" if self.trips else None)
        self.init = dict(self.case["state0"]["wires"])
        self.ptx = emit_row_ptx(self.prog, inputs=self.kernel_inputs, outputs=self.kernel_outputs,
                                init=self.init, target=target, ptx_version=ptx_version,
                                kernel_name=KERNEL_NAME)
        tables = self.case["state0"]["tables"]
        self.host_tables: List[float] = []
        for name in self.prog.table_names:
            self.host_tables.extend(float(v) for v in tables[name])

    @property
    def n_out(self) -> int:
        """The number of kernel output columns before ``bad`` (one per head
        output; 1 + M for a list output of maximum length M, 1 + M * N
        when its elements are flat terms of N fields)."""
        return len(self.outputs) - 1

    def head_values(self, flat: Sequence[Any]) -> List[Any]:
        """Kernel output columns as head output values, in head order: an
        integer each, or for a list output its first ``length`` elements. An
        element that is a flat term is the list of its fields: ``7-2`` is
        ``[7, 2]``, its functor in ``list_terms``."""
        out: List[Any] = []
        i = 0
        for p in self.head_outputs:
            if p in self.lists:
                n, m = int(flat[i]), self.lists[p]
                _f, nf = self.list_terms.get(p, (None, 1))
                cols = [[int(v) for v in flat[i + 1 + k * m:i + 1 + k * m + n]]
                        for k in range(nf)]
                out.append([list(e) for e in zip(*cols)] if p in self.list_terms else cols[0])
                i += 1 + m * nf
            else:
                out.append(int(flat[i]))
                i += 1
        return out

    def flat_outputs(self, values: Sequence[Any]) -> List[int]:
        """Head output values as kernel output columns (``head_values``
        backwards): a list output is its length, its elements and zeros up
        to its maximum length. A list longer than that is refused."""
        flat: List[int] = []
        for p, v in zip(self.head_outputs, values):
            if p in self.lists:
                m = self.lists[p]
                if not isinstance(v, list) or len(v) > m:
                    raise ValueError(f"output {p}: {v!r} is not a list of at most {m}")
                if p in self.list_terms:
                    f, nf = self.list_terms[p]
                    if any(not isinstance(e, (list, tuple)) or len(e) != nf for e in v):
                        raise ValueError(f"output {p}: {v!r} is not a list of {f}/{nf} terms")
                    cols = [[e[k] for e in v] for k in range(nf)]
                else:
                    cols = [v]
                flat.append(len(v))
                for col in cols:
                    flat += [int(e) for e in col] + [0] * (m - len(v))
            else:
                flat.append(int(v))
        if len(flat) != self.n_out or len(values) != len(self.head_outputs):
            raise ValueError(f"expected {len(self.head_outputs)} head outputs, got {values!r}")
        return flat

    @property
    def passes(self) -> int:
        """The default number of passes (1 without looped passes, and with
        the in-kernel loop: one launch)."""
        if not self.loop or self.in_kernel:
            return 1
        return int(self.loop.get("passes") or 2)

    @property
    def default_max_passes(self) -> int:
        """The checked wrapper's default cap: 3, or for passes chosen by a
        kernel size limit (note §9.3), the export's conservative bound
        ``max_passes_needed``, and never below the fixed passes. 1 with the
        in-kernel loop: one launch, its trips compiled in (note §11.10)."""
        if self.in_kernel:
            return 1
        if self.loop and self.budget:
            return max(self.passes, int(self.budget["max_passes_needed"]))
        return 3

    def run_kernel_cpu(self, inputs: Dict[str, float], passes: int
                       ) -> Tuple[List[float], int, bool, int]:
        """The own kernel on the simulator, up to ``passes`` passes with the
        state carried (note §8). Returns (outputs + bad, status, resumable,
        passes run). A row is decided by the first pass whose status is not
        a resumable ``incomplete``; a row still resumable after ``passes``
        is ``ROW_INCOMPLETE`` with resumable True."""
        n_main = len(self.outputs)
        if self.in_kernel:
            go = 1.0 if inputs.get("prior_ok", 1.0) == 1.0 else 0.0
            vals, st, _vi, _bd = simulate_row(self.prog, inputs={**inputs, "go": go},
                                              outputs=self.kernel_outputs, init=self.init,
                                              tables=self.host_tables)
            used = int(vals[n_main]) if self.trips else None
            return vals[:n_main], st, False, used
        state = {w: 0.0 for w in self.state_in}
        for p in range(1, max(1, passes) + 1):
            vals, st, _vi, _bd = simulate_row(self.prog, inputs={**inputs, **state},
                                              outputs=self.kernel_outputs, init=self.init,
                                              tables=self.host_tables)
            if not self.loop:
                return vals, st, False, 1
            resumable = vals[-1] == 1.0
            if not (st == ROW_INCOMPLETE and resumable):
                return vals[:n_main], st, False, p
            state = dict(zip(self.state_in, vals[n_main:n_main + len(self.state_out)]))
        return vals[:n_main], ROW_INCOMPLETE, True, passes

    def input_bad(self, row: Sequence[Any]) -> int:
        """The first declared ID input that is not an integer in 1..N, or 0."""
        by_pos = dict(zip(self.head_inputs, row))
        for p in self.id_inputs:
            v = by_pos[p]
            if not (type(v) is int and self.ids is not None and 1 <= v <= self.ids):
                return p
        return 0

    def run_cpu(self, rows: Sequence[Sequence[int]], *, passes: Optional[int] = None,
                prior: Optional[Callable[..., Tuple[List[float], int, int]]] = None
                ) -> List[Dict[str, Any]]:
        """Every row on the PTX-semantics simulator, composed as described above.

        With looped passes, ``passes`` (default: the export's) is the most
        passes a row gets; each result then also has ``resumable`` and
        ``passes`` (the passes it took). With the in-kernel loop the trips
        are compiled in, so ``passes`` is refused (note §11.10).

        ``prior(i, k, run)`` gives row ``i``'s result of prior launch ``k``
        in place of ``run()`` (a group's shared launch, note §12)."""
        if self.in_kernel and passes is not None:
            raise ValueError("the in-kernel loop's trips are compiled in (max_trips "
                             f"{self.in_kernel['max_trips']}); passes={passes} is not "
                             "a trip cap: lower with in_kernel false for host passes")
        n = self.passes if passes is None else passes
        if prior is None:
            return [self._row_cpu(list(r), n) for r in rows]
        return [self._row_cpu(list(r), n, lambda k, run, i=i: prior(i, k, run))
                for i, r in enumerate(rows)]

    def _row_cpu(self, row: List[int], passes: int = 1,
                 prior: Optional[Callable[..., Tuple[List[float], int, int]]] = None
                 ) -> Dict[str, Any]:
        zero = {"status": "ok", "outputs": [0] * self.n_out, "bad": 0}
        if self.loop:
            zero["resumable"] = False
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
        for k, pr in enumerate(self.priors):
            def run(pr=pr):
                return pr.run_cpu(row, self.head_inputs)

            outs, bad, st = run() if prior is None else prior(k, run)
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
        vals, st, resumable, used = self.run_kernel_cpu(inputs, passes)
        if decided is not None:
            return decided
        if self.loop:
            zero = dict(zero, passes=used)
        bad = int(vals[-1])
        if st != ROW_OK:
            return dict(zero, status=STATUS_NAMES[st], resumable=resumable) if self.loop \
                else dict(zero, status=STATUS_NAMES[st])
        if bad:
            return dict(zero, bad=bad)
        return dict(zero, outputs=self.head_values(vals[:-1]))


def _ints(vs: Sequence[Any]) -> List[Any]:
    return [_ints(v) if isinstance(v, list) else int(v) for v in vs]


def same_result(got: Mapping[str, Any], want: Mapping[str, Any]) -> bool:
    """Compare a row result with the oracle's (outputs only on a good row)."""
    if got["status"] != want["status"] or int(got["bad"]) != int(want["bad"]):
        return False
    if got["status"] == "ok" and int(got["bad"]) == 0:
        return _ints(got["outputs"]) == _ints(want["outputs"])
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

INPUT_DTYPES = ((torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8)
                if HAVE_TORCH else ())


class RowPredicateOp:
    """The row op on PyTorch tensors: ``op(x) -> (outputs, bad, status)``.

    ``x`` is an integer ``[batch, n_inputs]`` tensor (the head inputs, in
    head order). Returns ``outputs`` int32 ``[batch, n_outputs]`` (a list
    output is its length, then its padded elements: ``RowPredicate.head_values``
    reads one row back as head values), ``bad``
    int32 and ``status`` int32, on ``x``'s device. On CUDA every step
    (prior launches, own launch, composition) is queued on PyTorch's
    current stream; nothing is read back to the host. The first call on a
    device loads the kernels and uploads the tables, which may sync; later
    calls do not (examples/ptx_rows/gpu_check.py checks a warmed call).
    """

    def __init__(self, export: Mapping[str, Any], *, jit_opt_level: Any = "auto",
                 rows_per_launch: Optional[int] = None, **kw: Any) -> None:
        """``jit_opt_level``: the CUDA JIT optimization level (0-4) for the
        own kernel; "auto" uses 1 for kernels of more than
        ``LARGE_KERNEL_OPS`` ops and the driver's default otherwise; None
        always uses the driver's default.

        ``rows_per_launch``: the own kernel runs a larger batch in launches
        of at most this many rows, one after another on the same stream,
        with the same results. None, the default, is one launch for the
        batch. Try 16,384 for large batches over a wide table (note §10.8).
        Prior launches are not split."""
        if not HAVE_TORCH:
            raise ImportError("torch is required for RowPredicateOp")
        self.rows_per_launch = rows_per_launch
        self.rp = RowPredicate(export, **kw)
        if jit_opt_level == "auto":
            jit_opt_level = 1 if len(self.rp.case["ops"]) > LARGE_KERNEL_OPS else None
        self.jit_opt_level = jit_opt_level
        self._tables: Dict[str, Any] = {}
        self._kernels: Dict[str, Any] = {}
        self._maps: Dict[str, Any] = {}

    @property
    def rows_per_launch(self) -> Optional[int]:
        return self._rows_per_launch

    @rows_per_launch.setter
    def rows_per_launch(self, n: Optional[int]) -> None:
        if n is not None and (type(n) is not int or n < 1):
            raise ValueError(f"rows_per_launch is a positive int or None, not {n!r}")
        self._rows_per_launch = n

    def _kernel(self, device):
        from .ptx_tree_distance import _CudaRowKernel

        key = str(device)
        if key not in self._kernels:
            self._kernels[key] = _CudaRowKernel(self.rp.ptx, device, kernel_name=KERNEL_NAME,
                                                jit_opt_level=self.jit_opt_level)
        return self._kernels[key]

    def _tables_on(self, device):
        from .ptx_tree_distance import on_current_stream

        key = str(device)
        if key not in self._tables:
            self._tables[key] = torch.tensor(self.rp.host_tables or [0.0],
                                             dtype=torch.float32, device=device)
        return on_current_stream(self._tables[key])

    def _bad_map(self, k: int, pr: _Prior, device):
        from .ptx_tree_distance import on_current_stream

        key = f"{k}:{device}"
        if key not in self._maps:
            size = max([0] + list(pr.bad_map)) + 1
            m = [0] * size
            for j, p in pr.bad_map.items():
                m[j] = p
            self._maps[key] = torch.tensor(m, dtype=torch.int32, device=device)
        return on_current_stream(self._maps[key])

    @property
    def passes(self) -> int:
        return self.rp.passes

    def _launch(self, kin: "torch.Tensor"):
        """The own kernel on every row of ``kin``, in launches of at most
        ``rows_per_launch`` rows: (outputs [batch, n_kernel_outputs]
        float32, status int32)."""
        dev = kin.device
        batch = int(kin.shape[0])
        out = torch.empty((batch, len(self.rp.kernel_outputs)), dtype=torch.float32, device=dev)
        status = torch.empty((batch,), dtype=torch.int32, device=dev)
        size = min(batch, self.rows_per_launch or batch)
        # What a check saw is not read here, so the launches share the buffers.
        viol = torch.empty((size,), dtype=torch.int32, device=dev)
        badv = torch.empty((size,), dtype=torch.float64, device=dev)
        kin = kin.contiguous()
        for i in range(0, batch, size or 1):
            self._launch_rows(kin[i:i + size], out[i:i + size], status[i:i + size], viol, badv)
        return out, status

    def _launch_rows(self, kin: "torch.Tensor", out: "torch.Tensor", status: "torch.Tensor",
                     viol: "torch.Tensor", badv: "torch.Tensor") -> None:
        """One launch, on every row of ``kin``, into ``out`` and ``status``."""
        rp, dev = self.rp, kin.device
        if dev.type == "cuda":
            self._kernel(dev).launch(kin, out, status, viol, badv, self._tables_on(dev),
                                     int(kin.shape[0]), torch.cuda.current_stream(dev).cuda_stream)
            return
        names = rp.kernel_inputs
        for i, row in enumerate(kin.tolist()):
            vals, st, _vi, _bd = simulate_row(rp.prog, inputs=dict(zip(names, row)),
                                              outputs=rp.kernel_outputs, init=rp.init,
                                              tables=rp.host_tables)
            out[i] = torch.tensor(vals, dtype=torch.float32)
            status[i] = st

    def _passes(self, kin_base: "torch.Tensor", passes: int, max_passes: int,
                eligible: "torch.Tensor"):
        """The own kernel's result per row: (outputs incl. bad, status,
        resumable, state). Without looped passes, one launch. With them
        (note §8), ``passes`` launches on every row, then, up to
        ``max_passes`` in all, one more launch at a time on the rows still
        resumable only (that part reads ``resumable`` back: a sync). A row
        keeps the result of the first pass that decides it. Only
        ``eligible`` rows (inputs exact, no unknown ID, every prior launch
        fine) can be resumable and rerun ([dot] on c530cb9); the others are
        decided by the host composition."""
        rp = self.rp
        n_main = len(rp.outputs)
        if not rp.loop:
            out, status = self._launch(kin_base)
            no = torch.zeros_like(status, dtype=torch.bool)
            return out[:, :n_main], status, no, None
        if rp.in_kernel:
            # Note §11: one launch, the loop inside it; no read-back.
            go = eligible.to(torch.float32).unsqueeze(1)
            out, status = self._launch(torch.cat([kin_base, go], dim=1))
            self.last_trips = out[:, n_main].to(torch.int32) if rp.trips else None
            no = torch.zeros_like(status, dtype=torch.bool)
            return out[:, :n_main], status, no, None
        ns = len(rp.state_out)
        dev = kin_base.device
        batch = int(kin_base.shape[0])
        state = torch.zeros((batch, ns), dtype=torch.float32, device=dev)
        final = torch.zeros((batch, n_main), dtype=torch.float32, device=dev)
        fstatus = torch.full((batch,), ROW_INCOMPLETE, dtype=torch.int32, device=dev)
        pending = eligible.clone()
        self.last_retried: List[int] = []

        def step(rows, kin, st, pend):
            out, status = self._launch(torch.cat([kin, st], dim=1))
            resum = out[:, -1] == 1.0
            still = (status == ROW_INCOMPLETE) & resum
            new = pend & ~still
            return out, status, new, pend & still, out[:, n_main:n_main + ns]

        for _ in range(max(1, passes)):
            out, status, new, pending, state = step(None, kin_base, state, pending)
            final = torch.where(new.unsqueeze(1), out[:, :n_main], final)
            fstatus = torch.where(new, status, fstatus)
        for _ in range(max(0, max_passes - passes)):
            idx = torch.nonzero(pending).flatten()            # sync: the checked wrapper only
            if idx.numel() == 0:
                break
            self.last_retried.append(int(idx.numel()))
            out, status, new, still, st = step(idx, kin_base[idx], state[idx],
                                               torch.ones_like(idx, dtype=torch.bool))
            final[idx] = torch.where(new.unsqueeze(1), out[:, :n_main], final[idx])
            fstatus[idx] = torch.where(new, status, fstatus[idx])
            pending[idx] = still
            state[idx] = st
        return final, fstatus, pending, state

    def __call__(self, x: "torch.Tensor"):
        """``(outputs, bad, status)``; with looped passes, the export's
        number of passes, with no read-back."""
        r = self.run(x)
        return r["outputs"], r["bad"], r["status"]

    def checked(self, x: "torch.Tensor", *, max_passes: Optional[int] = None,
                passes: Optional[int] = None,
                prior: Optional[Callable[..., Any]] = None):
        """The checked wrapper (note §4, §8.5): the fixed passes, then more
        passes on the resumable rows only, up to ``max_passes`` in all
        (default ``RowPredicate.default_max_passes``: 3, or the bound of a
        kernel size limit, note §9.3). Synchronizes. Rows still resumable
        stay ``incomplete``. With the in-kernel loop it is the op itself,
        and a pass count or cap is refused (note §11.10)."""
        if self.rp.in_kernel:
            return self.run(x, passes=passes, max_passes=max_passes, prior=prior)
        if max_passes is None:
            max_passes = self.rp.default_max_passes
        return self.run(x, passes=passes, max_passes=max_passes, prior=prior)

    def run(self, x: "torch.Tensor", *, passes: Optional[int] = None,
            max_passes: Optional[int] = None,
            prior: Optional[Callable[..., Any]] = None) -> Dict[str, Any]:
        """``{"outputs", "bad", "status", "resumable", "state"}`` per row.

        ``prior(k, launch)`` gives prior launch ``k``'s raw ``(out,
        status)`` in place of ``launch()`` (a group's shared launch, note
        §12); this op reads them and never writes to them."""
        rp = self.rp
        if rp.in_kernel and (passes is not None or max_passes is not None):
            raise ValueError("the in-kernel loop's trips are compiled in (max_trips "
                             f"{rp.in_kernel['max_trips']}); passes and max_passes are "
                             "not trip caps: lower with in_kernel false for host passes")
        n_passes = self.passes if passes is None else passes
        if max_passes is not None and max_passes < n_passes:
            raise ValueError(f"max_passes {max_passes} is below passes {n_passes}")
        mx_passes = n_passes if max_passes is None else max_passes
        if x.dim() != 2 or x.shape[1] != len(rp.head_inputs):
            raise ValueError(f"expected [batch, {len(rp.head_inputs)}] inputs")
        # Signed integers (and uint8) widen to int64 exactly; wider unsigned
        # types could wrap, so they are refused rather than narrowed.
        if x.dtype not in INPUT_DTYPES:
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
        for k, pr in enumerate(rp.priors):
            def launch(pr=pr):
                # Column by column with Python ints: indexing with a list
                # would copy an index tensor from the host (a sync, seen on
                # the GPU).
                ids = torch.stack([xf[:, rp.head_inputs.index(p)] for p in pr.in_positions],
                                  dim=1).contiguous()
                return pr.torch_op().forward_rows(ids)[:2]

            out, status = launch() if prior is None else prior(k, launch)
            dist = out[:, :1]
            pbad = out[:, 1].to(torch.int32)
            ok_k = (status == ROW_OK) & (pbad == 0)
            prior_res.append((ok_k, status, pbad, pr))
            prior_ok = prior_ok & ok_k
            cols.append(dist)
        if rp.priors:
            cols.append(prior_ok.to(torch.float32).unsqueeze(1))
        kin = torch.cat(cols, dim=1).contiguous()
        eligible = exact & (id_bad == 0) & prior_ok
        out, status, resumable, state = self._passes(kin, n_passes, mx_passes, eligible)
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
        resumable = resumable & (status == ROW_INCOMPLETE) & exact & ~has_id_bad
        for ok_k, _st_k, _bad_k, _pr in prior_res:
            resumable = resumable & ok_k
        return {"outputs": outs, "bad": bad, "status": status, "resumable": resumable,
                "state": state}
