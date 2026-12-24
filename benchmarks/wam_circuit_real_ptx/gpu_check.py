#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Measure the PTX lowering of real circuits (exp, log and friends) on a GPU.

    python3 benchmarks/wam_circuit_real_ptx/gpu_check.py --json real_ptx.json

Parts, in order (``--only`` picks some):

  probe      single instructions at the points the lowering relies on: which
             side of the rounding ``.ftz`` flushes on, and what ``ex2.approx``,
             ``lg2.approx`` and ``rcp.approx`` do at their edges
  functions  every ``--stride``-th operand of each function's domain. Full
             accuracy: the GPU's bits against the same instructions on the
             CPU. Fast: the largest error, against the limit of real_fast/2
  cost       time and machine instructions of one function, full and fast
             (the instructions need ptxas and cuobjdump)
  circuits   the relaxed gate, context mix and a counting formula, full and
             fast, values only
  jax        the same circuits on JAX's default device (``real_circuit.py`` and
             the hand-written ``relaxed_logic.py``). It needs no cuda-python,
             so it can run alone in another Python environment

The parity of whole circuits is a test, not a part of this:

    WAM_CIRCUIT_PTX_ENGINE=cuda python3 -m unittest tests.test_wam_circuit_real_ptx -v

Needs numpy, cuda-python and gcc, and SWI-Prolog (or its cached dumps) for the
last two parts.
``--dry-run-sim`` runs what it can on the CPU simulator, to test this script;
its fast errors and probe say nothing about a GPU. Exits 1 if a check fails.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src" / "unifyweaver" / "targets"), str(ROOT / "tests"),
                str(Path(__file__).resolve().parent)]  # fmt: skip

import exhaustive as X  # noqa: E402
from wam_circuit_py import ptx_real as P  # noqa: E402

TINY = 2.0**-126
# real_fast/2: ulps, ulps for each unit of |x|, absolute on [1/2, 2] (0: none).
# tests/test_wam_circuit_real_ptx.py compares them with the Prolog file.
FAST = {"exp": (4, 1.2, 0), "exp2": (4, 0, 0), "log": (4, 0, 2.0**-21), "log2": (4, 0, 2.0**-21),
        "sigmoid": (12, 2.4, 0), "softplus": (16, 2.4, 0)}  # fmt: skip


def one_op(fn: str, fast: bool = False) -> dict:
    op = {"op": "real", "out": "y", "fn": fn, "args": ["a"], "active": 1}
    if fast:
        op["accuracy"] = "fast"
    return {
        "mode": "real", "arithmetic": "float32_ftz",
        "inputs": [{"name": "a", "kind": "real", "size": None}],
        "ops": [op], "outputs": [{"name": "y", "abs": 0, "rel": 0}],
    }  # fmt: skip


def sass_count(ptx: str, target: str):
    """Instructions in the machine code, or None without the CUDA toolkit."""
    if not (shutil.which("ptxas") and shutil.which("cuobjdump")):
        return None
    with tempfile.TemporaryDirectory() as folder:
        src, cubin = Path(folder) / "k.ptx", Path(folder) / "k.cubin"
        src.write_text(ptx)
        subprocess.run(["ptxas", f"-arch={target}", str(src), "-o", str(cubin)], check=True)
        text = subprocess.run(["cuobjdump", "-sass", str(cubin)], check=True,
                              capture_output=True, text=True).stdout  # fmt: skip
    ops = re.findall(r"^\s*/\*[0-9a-f]+\*/\s+(?:@!?U?P\w+\s+)?([A-Z][A-Z0-9_]*)", text, re.M)
    return sum(op != "NOP" for op in ops)


class Check:
    def __init__(self, engine: str, target: str) -> None:
        self.engine, self.target = engine, target
        self.report: dict = {"engine": engine, "target": target, "failures": []}

    def kernel(self, case: dict, **kw) -> P.RealPtx:
        return P.RealPtx(case, engine=self.engine, target=self.target, **kw)

    def must(self, good: bool, what: str) -> str:
        if not good:
            self.report["failures"].append(what)
        return "ok" if good else "FAIL"

    # -- single instructions ----------------------------------------------
    def probe(self) -> None:
        inf, sub = float("inf"), 2.0**-127
        below_one = 1 - 2.0**-24
        # (name, instruction, operands, the result the lowering needs or None)
        rows = [
            ("add.ftz of a subnormal and 0", "add_z", [sub, 0.0], 0.0),
            ("add.ftz with a subnormal sum", "add_z", [1.5 * TINY, -TINY], 0.0),
            ("mul.rn, 2^-126 * (1 - 2^-24)", "mul", [TINY, below_one], TINY),
            ("mul.rn.ftz, the same", "mul_z", [TINY, below_one], None),
            ("div.rn, 2^-126 / (1 + 2^-23)", "div", [TINY, 1 + 2.0**-23], None),
            ("ex2 of 0", "ex2", [0.0], None), ("ex2 of a subnormal", "ex2", [sub], None),
            ("ex2 of 1", "ex2", [1.0], None), ("ex2 of -126", "ex2", [-126.0], None),
            ("ex2 of -126.5 (subnormal)", "ex2", [-126.5], 0.0), ("ex2 of -inf", "ex2", [-inf], 0.0),
            ("ex2 of 128", "ex2", [128.0], inf), ("lg2 of 1", "lg2", [1.0], None),
            ("lg2 of 2^-126", "lg2", [TINY], None), ("lg2 of 2", "lg2", [2.0], None),
            ("rcp of 1", "rcp", [1.0], None), ("rcp of 2", "rcp", [2.0], None),
        ]  # fmt: skip
        print("\n## Single instructions\n\n| case | result | needed |\n|---|---|---|")
        self.report["probe"] = []
        for name, op, args, need in rows:
            # A kernel with this one instruction between a load and a store.
            k = P.RealPtx(one_op("neg"))
            names = ["a", "b"][: len(args)]
            k.prog.inputs[:] = [(n, "real", None) for n in names]
            k.prog.body[:] = [("ld_f", f"f{i + 1}", n) for i, n in enumerate(names)] + [
                (op, "f9", *[f"f{i + 1}" for i in range(len(args))]),
                ("st_f", "y", "f9", True), ("st_p", "y/valid", True)]  # fmt: skip
            k.prog.registers = 9
            k.ptx = P.emit_ptx(k.prog, target=self.target)
            if self.engine == "cuda":
                from wam_circuit_py.ptx_backend import CudaKernel

                k.engine, k._kernel = "cuda", CudaKernel(k.ptx, kernel_name=P.KERNEL_NAME)
            got = float(k.run_batch({n: np.array([v]) for n, v in zip(names, args)}).outputs["y"][0][0])
            k.close()
            state = "" if need is None else f"{need!r}: {self.must(got == need, f'probe: {name}')}"
            print(f"| {name} | {got!r} = {np.float32(got).view(np.uint32):#010x} | {state} |")
            self.report["probe"].append({"case": name, "result": got, "needed": need})

    # -- functions --------------------------------------------------------
    def functions(self, stride: int, jobs: int) -> None:
        print(f"\n## Functions, every {stride:,}th operand\n\n"
              "| function | accuracy | operands | largest error (ulp) | at | share of the limit | "
              "bits differ from the CPU | |\n|---|---|---:|---:|---:|---:|---:|---|")  # fmt: skip
        self.report["functions"] = []
        for fn, (limit, _) in X.FUNCTIONS.items():
            with tempfile.TemporaryDirectory() as folder:
                c = X.compile_c(X.c_source(fn), Path(folder))
                for fast in [False] + [True] * (fn in FAST):
                    k = self.kernel(one_op(fn, fast))
                    lim = FAST[fn] if fast else (limit, 0, 0)
                    r = self.one_function(k, c, X.domain(fn), stride, lim, jobs, fast)
                    k.close()
                    good = r["share"] <= 1 and not r["subnormal"] and not r["differ"] and not r["failed"]
                    r.update(fn=fn, accuracy="fast" if fast else "full")
                    self.report["functions"].append(r)
                    print(f"| `{fn}` | {r['accuracy']} | {r['n']:,} | {r['ulp']:.0f} | {r['at']:.9g} | "
                          f"{100 * r['share']:.0f}% | {'' if fast else r['differ']} | "
                          f"{self.must(good, 'function: ' + fn + ' ' + r['accuracy'])} |", flush=True)

    @staticmethod
    def one_function(k, c, spans, stride, limit, jobs, fast) -> dict:
        size = 1 << 23
        parts = [(lo + i * stride, min(lo + (i + size) * stride, hi)) for lo, hi in spans
                 for i in range(0, (hi - lo + stride - 1) // stride, size)]  # fmt: skip
        r = {"n": 0, "ulp": 0.0, "at": 0.0, "share": 0.0, "share_at": 0.0,
             "subnormal": 0, "differ": 0, "failed": 0}  # fmt: skip

        def look(x, y):  # on the CPU, while the GPU has the next part
            out = np.zeros(5)
            c.compare(x.ctypes.data, y.ctypes.data, len(x), *limit, out.ctypes.data)
            differ = 0
            if not fast:
                want = np.zeros_like(x)
                c.many(x.ctypes.data, want.ctypes.data, len(x))
                # As stored: a zero is +0.
                differ = int(np.sum((want + np.float32(0)).view(np.uint32) != y.view(np.uint32)))
            return out, differ

        with ThreadPoolExecutor(jobs) as pool:
            waiting = []
            for lo, hi in parts:
                x = np.arange(lo, hi, stride, dtype=np.uint64).astype(np.uint32).view(np.float32)
                got = k.run_batch({"a": x})
                r["n"] += len(x)
                r["failed"] += int(np.sum(got.op >= 0))
                waiting.append(pool.submit(look, x, got.outputs["y"][0]))
                while len(waiting) > jobs or (hi == parts[-1][1] and lo == parts[-1][0] and waiting):
                    out, differ = waiting.pop(0).result()
                    r["differ"] += differ
                    r["subnormal"] += int(out[4])
                    if out[0] > r["ulp"]:
                        r["ulp"], r["at"] = float(out[0]), float(out[1])
                    if out[2] > r["share"]:
                        r["share"], r["share_at"] = float(out[2]), float(out[3])
        return r

    # -- time per function ------------------------------------------------
    def cost(self) -> None:
        if self.engine != "cuda":
            return
        terms, lanes = 16, 1 << 22
        x = np.random.default_rng(1).uniform(0.05, 0.95, (1, lanes)).astype(np.float32)

        def case(fn, fast):
            # The sum of f(x * c) over 16 constants c, so that the function and
            # not the memory is what takes the time.
            ops, total = [], 0.0
            for j in range(terms):
                c = float(np.float32(0.5 + j / 32))
                ops.append({"op": "real", "out": f"x{j}", "fn": "mul", "args": ["a", c], "active": 1})
                arg = f"x{j}"
                if fn:
                    op = {"op": "real", "out": f"y{j}", "fn": fn, "args": [arg], "active": 1}
                    ops.append({**op, "accuracy": "fast"} if fast else op)
                    arg = f"y{j}"
                ops.append({"op": "real", "out": f"s{j}", "fn": "add", "args": [arg, total], "active": 1})
                total = f"s{j}"
            return {"mode": "real", "arithmetic": "float32_ftz",
                    "inputs": [{"name": "a", "kind": "real", "size": "n"}],
                    "ops": ops, "outputs": [{"name": total, "abs": 0, "rel": 0}]}  # fmt: skip

        def ns(fn, fast=False):
            k = self.kernel(case(fn, fast))
            ms = k.time_ms({"a": x})
            k.close()
            return ms * 1e6 / lanes / terms

        def size(fn, fast=False):
            """Machine instructions of the kernel with this one function."""
            return sass_count(P.RealPtx(one_op(fn, fast), target=self.target).ptx, self.target)

        base, around = ns(None), size("neg")
        print(f"\n## Time per call\n\nDevice time for each function call, less the {base * 1e3:.2f} ps "
              f"of the multiply, add and checks around it ({lanes:,} lanes, {terms} calls each).\n\n"
              "| function | full (ps) | fast (ps) | full / fast | machine instructions, full | fast |\n"
              "|---|---:|---:|---:|---:|---:|")  # fmt: skip
        self.report["cost_ps"] = {"around": base * 1e3}
        for fn in X.FUNCTIONS:
            full = (ns(fn) - base) * 1e3
            fast = (ns(fn, True) - base) * 1e3 if fn in FAST else None
            count = [None if around is None or (f and fast is None) else size(fn, f) - around
                     for f in (False, True)]  # fmt: skip
            self.report["cost_ps"][fn] = {"full": full, "fast": fast, "instructions": count}
            tail = f"{fast:.1f} | {full / fast:.1f}" if fast else " | "
            count_cells = " | ".join("" if n is None else str(n) for n in count)
            print(f"| `{fn}` | {full:.1f} | {tail} | {count_cells} |", flush=True)

    # -- circuits ---------------------------------------------------------
    @staticmethod
    def jobs() -> list:
        """(label, circuit, inputs, the function of relaxed_logic)."""
        from wam_circuit_fixture_cache import load_fixtures

        rng = np.random.default_rng(2)
        rules = json.loads(
            (ROOT / "src/unifyweaver/targets/wam_circuit_py/relaxed_rules.json").read_text())
        quants = {(d["encoding"], d["quant"], d["body"]): d["circuit"]
                  for d in load_fixtures("relaxed", label="relaxed rules") if d["kind"] == "quant"}
        many = 100_000

        def u(*shape):
            return rng.random(shape).astype(np.float32)

        def full(n, v):
            return np.full(n, v, np.float32)

        def count(batch, n):
            # About six members of each set are not plainly false, so that the
            # answer is open. They are multiples of 1/64: the sums are then exact
            # in any order, and the limit declared for small sets holds here too.
            x = rng.integers(1, 41, (batch, n)) / 64 * (rng.random((batch, n)) < 6 / n)
            return (f"k3 exactly(2) p, {batch:,} x {n:,}", quants["k3", "exactly(2)", "p"],
                    {"x_p": x.astype(np.float32), "m": rng.random((batch, n)) < 0.9, "tau": full(batch, 0.1),
                     "tau_c": full(batch, 1.0)}, "exactly")  # fmt: skip

        return [
            (f"gate, {many:,} candidates", rules["gate"],
             {**{n: u(many) for n in ("hf", "ha", "sf", "sa", "wf", "wa", "v")},
              "p": rng.random(many) < 0.3, "tau": full(many, 0.1)}, "gate"),
            ("context mix, 10,000 x 32", rules["context_mix"],
             {"logits": 8 * u(10_000, 32) - 4, "for_c": u(10_000, 32), "against_c": u(10_000, 32),
              "tau": full(10_000, 1.0)}, "context_mix"),
            count(200, 500), count(20_000, 500),
            # One batch element, so one thread adds all the lanes in order.
            count(1, many),
        ]  # fmt: skip

    SAMPLE = 64  # batch elements of each circuit that NumPy evaluates too

    def against_numpy(self, c: dict, inputs: dict, got) -> tuple:
        """Compare up to SAMPLE batch elements, evenly spaced, with the NumPy
        evaluator: status, validity, and every value. Each side may be off by an
        output's declared limit, so two of them may differ by twice that.
        Returns (all good, largest share of that)."""
        from wam_circuit_py import real_circuit as rc

        batch = len(got.op)
        good, share = True, 0.0
        for b in np.unique(np.linspace(0, batch - 1, min(batch, self.SAMPLE)).astype(int)):
            with np.errstate(all="ignore"):
                outs, op, cause = rc.trace(c, {k: v[b] for k, v in inputs.items()}, np)
            good &= (int(op), int(cause)) == (int(got.op[b]), int(got.cause[b]))
            for o in c["outputs"]:
                want, valid = (np.asarray(v) for v in outs[o["name"]])
                y, ok = (v[b] for v in got.outputs[o["name"]])
                good &= bool(np.array_equal(ok, valid))
                if "band" in o:  # a decision
                    good &= bool(np.array_equal(y, want))
                    continue
                limit = 2 * (o["abs"] + o["rel"] * np.abs(want.astype(np.float64)))
                error = np.abs(y.astype(np.float64) - want)
                good &= bool(np.all(error <= limit))
                share = max(share, float(np.max(error / np.maximum(limit, TINY), initial=0)))
        return good, share

    def circuits(self) -> None:
        print("\n## Circuits on PTX, one evaluation (ms of device time, by CUDA events)\n\n"
              f"Up to {self.SAMPLE} batch elements of each are checked against the NumPy evaluator: "
              "status, validity, and values within twice the declared limit (once for each side). "
              "The shares are the largest differences as a part of that.\n\n"
              "| circuit | layout | full | fast | share, full | share, fast | |\n"
              "|---|---|---:|---:|---:|---:|---|")  # fmt: skip
        self.report["circuits"] = []
        for label, c, inputs, _ in self.jobs():
            v = inputs[next(iter(inputs))]
            if self.engine == "sim" and (v.size > 100_000 or v.shape[-1] == v.size and v.ndim == 2):
                continue  # too slow there
            row, good = {"circuit": label, "layout": P.default_layout(c)}, True
            for name, case in (("full", c), ("fast", P.with_fast(c))):
                k = self.kernel(case)
                got = k.run_batch(inputs)
                fine, share = self.against_numpy(c, inputs, got)
                good &= fine and bool(np.all(got.op == -1))
                row[name + "_share"] = share
                row[name] = k.time_ms(inputs) if self.engine == "cuda" else None
                k.close()
            self.report["circuits"].append(row)
            cells = [f"{row[n]:.3f}" if row[n] is not None else "" for n in ("full", "fast")]
            cells += [f"{100 * row[n + '_share']:.1f}%" for n in ("full", "fast")]
            print(f"| {label} | {row['layout']} | {' | '.join(cells)} | "
                  f"{self.must(good, 'circuit: ' + label)} |", flush=True)

    def jax(self) -> None:
        try:
            import jax
            import jax.numpy as jnp
        except ImportError:
            print("\nNo JAX in this Python environment, so no JAX times.")
            self.report["jax"] = None
            return
        from wam_circuit_py import real_circuit as rc
        from wam_circuit_py import relaxed_logic as rl

        hand = {
            "gate": lambda i: rl.soft_gate(i["hf"], i["ha"], i["sf"], i["sa"], i["tau"], i["wf"],
                                           i["wa"], i["v"], presence=i["p"]),
            "context_mix": lambda i: rl.context_mix(i["logits"], i["for_c"], i["against_c"],
                                                    i["tau"][:, None]),
            "exactly": lambda i: rl.k3_quant(("exactly", 2), "p", {"p": i["x_p"]}, i["tau"],
                                             i["tau_c"], i["m"]),
        }  # fmt: skip
        device = str(jax.devices()[0])
        self.report["jax"] = {"device": device, "version": jax.__version__, "circuits": []}
        print(f"\n## The same on JAX {jax.__version__}, {device}\n\nValues only, compiled, inputs on "
              "the device: the median time in ms from the call to `block_until_ready`, which "
              "includes JAX's dispatch.\n\n| circuit | `real_circuit.py` | `relaxed_logic.py` |\n"
              "|---|---:|---:|")  # fmt: skip
        for label, c, inputs, oracle in self.jobs():
            arrays = {k: jnp.asarray(v) for k, v in inputs.items()}

            def circuit(i, c=c):
                return jax.vmap(lambda one: {n: v for n, (v, _) in rc.trace(c, one, jnp)[0].items()})(i)

            ms = []
            for fn in (jax.jit(circuit), jax.jit(hand[oracle])):
                jax.block_until_ready(fn(arrays))
                times = []
                for _ in range(30):
                    t = time.perf_counter()
                    jax.block_until_ready(fn(arrays))
                    times.append(time.perf_counter() - t)
                ms.append(1e3 * float(np.median(times)))
            self.report["jax"]["circuits"].append({"circuit": label, "circuit_ms": ms[0], "hand_ms": ms[1]})
            print(f"| {label} | {ms[0]:.3f} | {ms[1]:.3f} |", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parts = ("probe", "functions", "cost", "circuits", "jax")
    ap.add_argument("--only", nargs="*", choices=parts, default=list(parts))
    ap.add_argument("--stride", type=int, default=17, help="operands to skip; 1 takes them all")
    ap.add_argument("--jobs", type=int, default=4, help="CPU threads that check the results")
    ap.add_argument("--target", default=P.DEFAULT_TARGET)
    ap.add_argument("--json", type=Path)
    ap.add_argument("--dry-run-sim", action="store_true")
    args = ap.parse_args()
    engine = "sim" if args.dry_run_sim else "jax only" if args.only == ["jax"] else "cuda"
    check = Check(engine, args.target)
    if engine == "cuda":
        from wam_circuit_py.ptx_backend import _cu_check, cu, cuda_available

        if not cuda_available():
            print("no CUDA device is visible to cuda-python", file=sys.stderr)
            return 2
        dev = _cu_check(cu.cuDeviceGet(0))
        name = _cu_check(cu.cuDeviceGetName(128, dev))
        check.report["device"] = (
            name.decode() if isinstance(name, bytes) else str(name)).split("\0")[0].strip()
        check.report["driver"] = _cu_check(cu.cuDriverGetVersion())
        print(f"Device: {check.report['device']}, driver API {check.report['driver']}, {args.target}")
    for part in args.only:
        if part == "functions":
            check.functions(args.stride, args.jobs)
        else:
            getattr(check, part)()
    if args.json:
        args.json.write_text(json.dumps(check.report, indent=1), encoding="utf-8")
    failures = check.report["failures"]
    print(f"\nREAL_PTX_GPU_CHECK engine={engine} {'PASS' if not failures else 'FAIL ' + '; '.join(failures)}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
