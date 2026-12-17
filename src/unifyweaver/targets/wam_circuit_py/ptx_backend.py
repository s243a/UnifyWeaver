# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Opt-in PTX backend for exact-mode Circuit IR (JAX stays the default).

``PtxCircuit`` lowers a case once (``ptx_codegen.lower_circuit``) and then
runs circuit steps either

* on a CUDA GPU, by loading the generated PTX through the CUDA driver API
  (``cuda-python``: ``pip install cuda-python``) and launching one thread
  per state, or
* on the CPU, by interpreting the very same instruction list with PTX
  semantics (``engine="sim"``). This is how the lowering is checked against
  NumPy and the Prolog oracle on machines without a GPU.

Both engines share the host logic: ``state0`` is validated on the host
(``check_exact_int``) exactly like ``evaluator.load_circuit_state``; after
each step the first failing check is turned into the reference evaluator's
``ValueError`` message; status and the step loop follow
``evaluator._finalize_status`` and ``evaluator.evaluate_steps``.

The GPU path is written against ``cuda.bindings.driver`` but has not been
run here (no GPU in the cloud session); see ``docs/WAM_CIRCUIT_STATUS.md``
for the commands that check it on a CUDA machine.
"""

from __future__ import annotations

import ctypes
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from .backend import check_exact_int
from .ptx_codegen import (
    DEFAULT_PTX_VERSION,
    DEFAULT_TARGET,
    KERNEL_NAME,
    NO_VIOLATION,
    CircuitProgram,
    emit_ptx,
    lower_circuit,
    simulate,
    state_within_grids,
)

try:  # NumPy is only needed for the GPU buffers.
    import numpy as np

    HAVE_NUMPY = True
except ImportError:  # pragma: no cover
    np = None  # type: ignore
    HAVE_NUMPY = False

try:
    from cuda.bindings import driver as cu

    HAVE_CUDA_PYTHON = True
except ImportError:  # pragma: no cover - depends on the machine
    cu = None  # type: ignore
    HAVE_CUDA_PYTHON = False


def _finalize_status(status0: str, fail: float, inc: float) -> str:
    """Same decision table as ``evaluator._finalize_status``."""
    if status0 == "fail" and fail == 1.0:
        return "fail"
    if status0 == "incomplete" and inc == 1.0:
        return "incomplete"
    if fail == 1.0:
        return "fail"
    if inc == 1.0:
        return "incomplete"
    if status0 in ("fail", "incomplete"):
        return status0
    return "ok"


# --------------------------------------------------------------------------
# ptxas
# --------------------------------------------------------------------------
def find_ptxas() -> Optional[str]:
    """``ptxas`` on PATH, or the one shipped in the nvidia-cuda-nvcc wheel."""
    p = shutil.which("ptxas")
    if p:
        return p
    try:
        import nvidia.cuda_nvcc as nv  # type: ignore

        for base in getattr(nv, "__path__", []):
            cand = Path(base) / "bin" / "ptxas"
            if cand.exists():
                return str(cand)
    except ImportError:
        pass
    return None


def assemble_ptx(ptx: str, *, target: str = DEFAULT_TARGET, ptxas: Optional[str] = None) -> Tuple[bool, str]:
    """Run ``ptxas`` on ``ptx``. Returns ``(ok, stderr)``; no GPU needed."""
    exe = ptxas or find_ptxas()
    if exe is None:
        raise FileNotFoundError("ptxas not found (pip install nvidia-cuda-nvcc-cu12)")
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "circuit.ptx"
        src.write_text(ptx, encoding="utf-8")
        out = Path(td) / "circuit.cubin"
        proc = subprocess.run(
            [exe, f"--gpu-name={target}", "-o", str(out), str(src)],
            capture_output=True,
            text=True,
            check=False,
        )
        return proc.returncode == 0 and out.exists(), proc.stderr


# --------------------------------------------------------------------------
# CUDA driver runner
# --------------------------------------------------------------------------
def _cu_check(result: Any) -> Any:
    """Unwrap a ``cuda.bindings.driver`` result tuple, raising on error."""
    err = result[0]
    if err != cu.CUresult.CUDA_SUCCESS:
        _e, msg = cu.cuGetErrorString(err)
        text = msg.decode() if isinstance(msg, bytes) else str(msg)
        raise RuntimeError(f"CUDA driver error {err}: {text}")
    if len(result) == 1:
        return None
    if len(result) == 2:
        return result[1]
    return result[1:]


class CudaKernel:
    """One loaded ``circuit_step`` kernel plus device buffers for a batch."""

    def __init__(self, ptx: str, *, device: int = 0, kernel_name: str = KERNEL_NAME) -> None:
        if not HAVE_CUDA_PYTHON:
            raise ImportError("cuda-python is required for the GPU engine (pip install cuda-python)")
        if not HAVE_NUMPY:
            raise ImportError("numpy is required for the GPU engine")
        _cu_check(cu.cuInit(0))
        self.dev = _cu_check(cu.cuDeviceGet(device))
        self.ctx = _cu_check(cu.cuDevicePrimaryCtxRetain(self.dev))
        _cu_check(cu.cuCtxSetCurrent(self.ctx))
        self.module = _cu_check(cu.cuModuleLoadData(ptx.encode("utf-8") + b"\0"))
        self.fn = _cu_check(cu.cuModuleGetFunction(self.module, kernel_name.encode("utf-8")))
        self.stream = _cu_check(cu.cuStreamCreate(0))
        self._bufs: Dict[str, Tuple[Any, int]] = {}

    def _buffer(self, name: str, nbytes: int) -> Any:
        nbytes = max(int(nbytes), 8)
        cur = self._bufs.get(name)
        if cur is not None and cur[1] >= nbytes:
            return cur[0]
        if cur is not None:
            _cu_check(cu.cuMemFree(cur[0]))
        ptr = _cu_check(cu.cuMemAlloc(nbytes))
        self._bufs[name] = (ptr, nbytes)
        return ptr

    def upload(self, name: str, host: "np.ndarray") -> Any:
        ptr = self._buffer(name, host.nbytes)
        _cu_check(cu.cuMemcpyHtoD(ptr, host.ctypes.data, host.nbytes))
        return ptr

    def download(self, name: str, host: "np.ndarray") -> "np.ndarray":
        ptr = self._bufs[name][0]
        _cu_check(cu.cuMemcpyDtoH(host.ctypes.data, ptr, host.nbytes))
        return host

    def launch(self, batch: int, *, block: int = 128) -> None:
        grid = (batch + block - 1) // block
        args = (
            (
                self._bufs["slots"][0],
                self._bufs["tables"][0],
                self._bufs["viol"][0],
                self._bufs["bad"][0],
                self._bufs["latch"][0],
                batch,
            ),
            (None, None, None, None, None, ctypes.c_uint32),
        )
        _cu_check(cu.cuLaunchKernel(self.fn, grid, 1, 1, block, 1, 1, 0, self.stream, args, 0))

    def synchronize(self) -> None:
        _cu_check(cu.cuStreamSynchronize(self.stream))

    def time_launch_ms(self, batch: int, *, iters: int = 20) -> float:
        """Mean device time of one step launch (CUDA events), in ms."""
        start = _cu_check(cu.cuEventCreate(0))
        end = _cu_check(cu.cuEventCreate(0))
        self.launch(batch)  # warm
        self.synchronize()
        _cu_check(cu.cuEventRecord(start, self.stream))
        for _ in range(iters):
            self.launch(batch)
        _cu_check(cu.cuEventRecord(end, self.stream))
        _cu_check(cu.cuEventSynchronize(end))
        ms = _cu_check(cu.cuEventElapsedTime(start, end))
        _cu_check(cu.cuEventDestroy(start))
        _cu_check(cu.cuEventDestroy(end))
        return float(ms) / iters

    def close(self) -> None:
        for ptr, _n in self._bufs.values():
            cu.cuMemFree(ptr)
        self._bufs.clear()
        cu.cuModuleUnload(self.module)
        cu.cuStreamDestroy(self.stream)
        cu.cuDevicePrimaryCtxRelease(self.dev)


def cuda_available() -> bool:
    """True when cuda-python can see at least one CUDA device."""
    if not HAVE_CUDA_PYTHON:
        return False
    try:
        if cu.cuInit(0)[0] != cu.CUresult.CUDA_SUCCESS:
            return False
        err, count = cu.cuDeviceGetCount()
        return err == cu.CUresult.CUDA_SUCCESS and count > 0
    except Exception:  # noqa: BLE001 - missing driver library, etc.
        return False


# --------------------------------------------------------------------------
# Circuit
# --------------------------------------------------------------------------
class PtxCircuit:
    """A lowered circuit, run on ``engine="cuda"`` or ``engine="sim"``.

    ``target`` (default ``sm_75``) and ``ptx_version`` only affect the PTX
    text; the simulator runs the same instruction list. ``paranoid=True``
    keeps the read-side exactness re-checks (see ``ptx_codegen``).
    """

    def __init__(
        self,
        case: Mapping[str, Any],
        *,
        engine: str = "sim",
        target: str = DEFAULT_TARGET,
        ptx_version: str = DEFAULT_PTX_VERSION,
        device: int = 0,
        paranoid: bool = False,
        assume_grids: Optional[bool] = None,
    ) -> None:
        if engine not in ("sim", "cuda"):
            raise ValueError(f"engine must be 'sim' or 'cuda', not {engine!r}")
        self.case = case
        self.engine = engine
        self.target = target
        self.ptx_version = ptx_version
        t0 = time.perf_counter()
        # Range analysis may assume declared grids only when state0 keeps to
        # them (the reference does not require it); later states do, since
        # every write is grid-checked.
        # ``assume_grids=False`` forces the general kernel (tests use it).
        auto = state_within_grids(case)
        if assume_grids is True and not auto:
            raise ValueError("assume_grids=True but state0 is outside its declared grids")
        self.assume_grids = (not paranoid) and (auto if assume_grids is None else assume_grids)
        self.prog: CircuitProgram = lower_circuit(
            case, paranoid=paranoid, assume_grids=self.assume_grids
        )
        self.ptx = emit_ptx(self.prog, target=target, ptx_version=ptx_version)
        self.codegen_ms = (time.perf_counter() - t0) * 1000.0
        self._kernel: Optional[CudaKernel] = None
        if engine == "cuda":
            self._kernel = CudaKernel(self.ptx, device=device)

    # -- state ------------------------------------------------------------
    def initial_state(self) -> Tuple[List[float], List[float], str]:
        """Host-validated ``state0`` as (wire values, concatenated tables, status)."""
        state0 = self.case["state0"]
        p = self.prog
        slots = [
            float(check_exact_int(state0["wires"][n], f"state0_wire({n})"))
            for n in p.wire_names
        ]
        tables: List[float] = []
        for n in p.table_names:
            tables.extend(
                float(check_exact_int(v, f"state0_table({n})")) for v in state0["tables"][n]
            )
        return slots, tables, str(state0["status"])

    def snapshot(self, slots: Sequence[float], tables: Sequence[float], status: str) -> dict:
        p = self.prog
        return {
            "tables": {
                n: [float(x) for x in tables[p.table_offset[n]: p.table_offset[n] + p.table_len[n]]]
                for n in p.table_names
            },
            "wires": {n: float(slots[i]) for i, n in enumerate(p.wire_names)},
            "status": status,
        }

    # -- one step ---------------------------------------------------------
    def _raw_step(
        self, slots: List[float], tables: List[float]
    ) -> Tuple[List[float], List[float], int, float, bool]:
        if self.engine == "sim":
            return simulate(self.prog, slots, tables)
        k = self._kernel
        assert k is not None
        h_slots = np.asarray(slots, dtype=np.float32)
        h_tables = np.asarray(tables if tables else [0.0], dtype=np.float32)
        k.upload("slots", h_slots)
        k.upload("tables", h_tables)
        k.upload("viol", np.zeros(1, dtype=np.uint32))
        k.upload("bad", np.zeros(1, dtype=np.float64))
        k.upload("latch", np.zeros(1, dtype=np.uint32))
        k.launch(1)
        k.synchronize()
        k.download("slots", h_slots)
        k.download("tables", h_tables)
        viol = int(k.download("viol", np.zeros(1, dtype=np.uint32))[0])
        bad = float(k.download("bad", np.zeros(1, dtype=np.float64))[0])
        latch = bool(k.download("latch", np.zeros(1, dtype=np.uint32))[0])
        new_tables = [float(x) for x in h_tables.tolist()][: len(tables)]
        return [float(x) for x in h_slots.tolist()], new_tables, viol, bad, latch

    def step(
        self, slots: List[float], tables: List[float], status0: str
    ) -> Tuple[List[float], List[float], str]:
        """One pass over the ops; raises the reference's first error."""
        slots, tables, viol, bad, latch = self._raw_step(slots, tables)
        if viol != NO_VIOLATION:
            raise self.prog.checks[viol].error(bad)
        p = self.prog
        status = "incomplete" if latch else status0
        status = _finalize_status(status, slots[p.fail_index], slots[p.incomplete_index])
        return slots, tables, status

    def run(self) -> dict:
        """Evaluate the ops once from ``state0`` (``evaluate_circuit``)."""
        slots, tables, status = self.initial_state()
        slots, tables, status = self.step(slots, tables, status)
        return self.snapshot(slots, tables, status)

    def run_steps(self) -> Tuple[List[dict], dict]:
        """Step loop with the same halting rules as ``evaluate_steps``."""
        slots, tables, status = self.initial_state()
        p = self.prog
        max_steps = int(self.case.get("max_steps", 1))
        trace: List[dict] = []
        left = max_steps
        while True:
            fail = slots[p.fail_index]
            inc = slots[p.incomplete_index]
            done = slots[p.done_index] if p.done_index is not None else 0.0
            if fail == 1.0 or inc == 1.0 or done == 1.0:
                status = "fail" if fail == 1.0 else ("incomplete" if inc == 1.0 else "ok")
                break
            if left <= 0:
                slots = list(slots)
                slots[p.incomplete_index] = 1.0
                status = "incomplete"
                break
            slots, tables, status = self.step(slots, tables, status)
            trace.append(self.snapshot(slots, tables, status))
            left -= 1
        return trace, self.snapshot(slots, tables, status)

    def step_batch(
        self, states: Sequence[Tuple[Sequence[float], Sequence[float]]]
    ) -> List[Tuple[List[float], List[float], int, float, bool]]:
        """One raw step for each ``(slots, tables)`` state, one thread each.

        Returns per state ``(slots, tables, viol, bad, latch)`` without
        raising, so callers can compare engines thread by thread. On the
        simulator this is a loop over ``simulate``.
        """
        if self.engine == "sim":
            return [simulate(self.prog, list(sl), list(tb)) for sl, tb in states]
        k = self._kernel
        assert k is not None
        n = len(states)
        nw = self.prog.n_wires
        nt = max(self.prog.table_total, 1)
        h_slots = np.zeros(n * max(nw, 1), dtype=np.float32)
        h_tables = np.zeros(n * nt, dtype=np.float32)
        for i, (sl, tb) in enumerate(states):
            h_slots[i * nw: i * nw + nw] = np.asarray(sl, dtype=np.float32)
            if tb:
                h_tables[i * nt: i * nt + len(tb)] = np.asarray(tb, dtype=np.float32)
        k.upload("slots", h_slots)
        k.upload("tables", h_tables)
        k.upload("viol", np.zeros(n, dtype=np.uint32))
        k.upload("bad", np.zeros(n, dtype=np.float64))
        k.upload("latch", np.zeros(n, dtype=np.uint32))
        k.launch(n)
        k.synchronize()
        k.download("slots", h_slots)
        k.download("tables", h_tables)
        viol = k.download("viol", np.zeros(n, dtype=np.uint32))
        bad = k.download("bad", np.zeros(n, dtype=np.float64))
        latch = k.download("latch", np.zeros(n, dtype=np.uint32))
        out = []
        for i, (_sl, tb) in enumerate(states):
            out.append((
                [float(x) for x in h_slots[i * nw: i * nw + nw].tolist()],
                [float(x) for x in h_tables[i * nt: i * nt + len(tb)].tolist()],
                int(viol[i]),
                float(bad[i]),
                bool(latch[i]),
            ))
        return out

    # -- timing (GPU) -----------------------------------------------------
    def time_step_ms(self, *, batch: int = 1, iters: int = 20) -> float:
        """Mean device time for one step over ``batch`` copies of ``state0``."""
        if self.engine != "cuda":
            raise RuntimeError("time_step_ms needs engine='cuda'")
        k = self._kernel
        assert k is not None
        slots, tables, _status = self.initial_state()
        k.upload("slots", np.tile(np.asarray(slots, dtype=np.float32), batch))
        k.upload("tables", np.tile(np.asarray(tables or [0.0], dtype=np.float32), batch))
        k.upload("viol", np.zeros(batch, dtype=np.uint32))
        k.upload("bad", np.zeros(batch, dtype=np.float64))
        k.upload("latch", np.zeros(batch, dtype=np.uint32))
        return k.time_launch_ms(batch, iters=iters)

    def close(self) -> None:
        if self._kernel is not None:
            self._kernel.close()
            self._kernel = None


def evaluate_circuit_ptx(case: Mapping[str, Any], *, engine: str = "sim", **kw: Any) -> dict:
    """Lower and run once; returns a snapshot like ``CircuitState.snapshot``."""
    c = PtxCircuit(case, engine=engine, **kw)
    try:
        return c.run()
    finally:
        c.close()


def evaluate_steps_ptx(
    case: Mapping[str, Any], *, engine: str = "sim", **kw: Any
) -> Tuple[List[dict], dict]:
    """Lower once and run the step loop; returns ``(trace, final)`` snapshots."""
    c = PtxCircuit(case, engine=engine, **kw)
    try:
        return c.run_steps()
    finally:
        c.close()
