#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Why a wide-table row kernel slows down in one large batch.

On ``powerlaw:6000`` (175 slots) the count takes about 12.9 ms for 262,144
rows in one launch and about 0.23 ms for 16,384, so sixteen small launches
should take about 3.7 ms. The ``last`` reader does not show this, which is
why it looked faster than the count (PTX_PREDICATE_BODIES.md section 10.8).

The hypothesis: in a launch with more rows than the GPU holds at once, rows
at different points of the kernel want different table columns, and all the
columns together (4.2 MB) don't fit in the 1.5 MB L2 cache. Three changes
that leave the kernel alone test it:

    one:R      one launch of R rows, R from 8,192 to 262,144
    split:C    all 262,144 rows in launches of C rows, one after another
    keys:L     262,144 rows in one launch, keys folded into the first L
               ids, so the kernel reads the same number of cells from L
               rows of each column (1,500 ids: about 1 MB in 175 columns)

If the hypothesis holds, ``split:16384`` and ``keys:1500`` bring the count
near the sum of the small launches. If neither does, it is wrong.

    python3 benchmarks/ptx_findall_trace/batch_split.py run --out split.jsonl
    python3 benchmarks/ptx_findall_trace/batch_split.py report split.jsonl
    # hardware counters (Nsight Compute), a second and separate run:
    python3 benchmarks/ptx_findall_trace/batch_split.py counters --out-dir DIR

Every kernel runs in fresh processes of its own (``--repeats`` of them), and
every row of the full batch is compared with the Python reference in every
condition. Public synthetic data only.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import findall_trace as F  # noqa: E402
import workloads as W  # noqa: E402

R = F.R
KERNELS = ("count", "count@1", "last", "findall", "select")
SWEEP = [8192, 16384, 24576, 32768, 49152, 65536, 131072, 262144]
METRICS = ("gpu__time_duration.sum", "lts__t_sectors_op_read.sum",
           "lts__t_sectors_op_read_lookup_hit.sum", "lts__t_sectors_op_read_lookup_miss.sum",
           "lts__t_sectors_op_write.sum", "dram__bytes_read.sum", "dram__bytes_write.sum")


def conditions(args) -> List[str]:
    return ([f"one:{r}" for r in args.sweep if r <= args.rows]
            + [f"split:{c}" for c in args.split if c < args.rows]
            + [f"keys:{n}" for n in args.keys])


def batch_of(cond: str, rows: Sequence[int]) -> Tuple[List[int], int]:
    """(row keys, rows per launch) of a condition."""
    kind, n = cond.split(":")
    if kind == "one":
        return list(rows[:int(n)]), int(n)
    if kind == "split":
        return list(rows), int(n)
    if kind == "keys":
        return [1 + (x - 1) % int(n) for x in rows], len(rows)
    raise ValueError(cond)


def build_job(args) -> Dict[str, Any]:
    ns = argparse.Namespace(synthetic=[args.workload], histogram=args.histogram, private_edges=None,
                            trim=None, hub=None, preds="kids", K=None, M=str(args.M))
    (w,) = F.build_workloads(ns)
    (c,) = F.configs(ns, w)
    ref = F.Reference(w, "kids", c["M"], 0)
    pair = F.lower_pair(w, c, compare=True, consumers=True)
    job: Dict[str, Any] = {"config": c, "rows": W.sample_rows(w, args.rows, args.seed),
                           "conditions": conditions(args), "warmups": args.warmups,
                           "trials": args.trials, "kernels": {}, "exports": {}, "want": {}}
    for name in args.kernels.split(","):
        role, _, level = name.partition("@")
        ops = pair[role]["ir_ops"]
        job["kernels"][name] = {"export": role, "ir_ops": ops,
                                "level": int(level) if level else
                                (1 if ops > R.LARGE_KERNEL_OPS else None)}
        if role not in job["exports"]:
            job["exports"][role] = pair[role]["export"]
            job["want"][role] = [ref.want(role, x) for x in range(1, w.n + 1)]
    return job


# --------------------------------------------------------------------------
# child: one kernel in one process
# --------------------------------------------------------------------------
def gpu_state() -> Dict[str, str]:
    q = "clocks.sm,clocks.mem,temperature.gpu,utilization.gpu,pstate"
    try:
        out = subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=20).stdout
        return dict(zip(q.split(","), [v.strip() for v in out.splitlines()[0].split(",")]))
    except (OSError, IndexError, subprocess.SubprocessError):
        return {}


def setup(job: Dict[str, Any], name: str):
    import torch

    cuda = torch.cuda.is_available()
    dev = torch.device("cuda", torch.cuda.current_device()) if cuda else torch.device("cpu")
    k = job["kernels"][name]
    op = R.RowPredicateOp(job["exports"][k["export"]], jit_opt_level=k["level"])
    op._tables_on(dev)
    compiled = {}
    if cuda:
        kernel = op._kernel(dev)
        attr = kernel.cu.CUfunction_attribute
        # What the driver's JIT made: registers a thread, and spill space.
        compiled = {n: kernel._check(kernel.cu.cuFuncGetAttribute(getattr(attr, a), kernel.fn))
                    for n, a in (("registers", "CU_FUNC_ATTRIBUTE_NUM_REGS"),
                                 ("local_bytes", "CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES"))}
    batches = {}
    for cond in job["conditions"]:
        keys, chunk = batch_of(cond, job["rows"])
        kin = torch.tensor([[v] for v in keys], dtype=torch.float32, device=dev)
        batches[cond] = (keys, [kin[i:i + chunk] for i in range(0, len(keys), chunk)])
    return torch, cuda, op, compiled, batches


def check(job, op, export, keys, parts) -> int:
    """Rows of the whole batch that differ from the reference."""
    wrong, i, want = 0, 0, job["want"][export]
    for part in parts:
        out, status = op._launch(part)
        for o, s in zip(out.cpu().tolist(), status.cpu().tolist()):
            w = want[keys[i] - 1]
            i += 1
            ok = R.STATUS_NAMES[int(s)] == w["status"]
            if ok and w["status"] == "ok":
                # The kernel's own columns: the outputs, then ``bad``.
                ok = R._ints(op.rp.head_values(o[:-1])) == R._ints(w["outputs"]) and not o[-1]
            wrong += not ok
    return wrong + (i != len(keys))


def child(job_path: str, name: str) -> None:
    job = json.loads(Path(job_path).read_text())
    torch, cuda, op, compiled, batches = setup(job, name)
    conds = job["conditions"]
    res = {"kind": "split", "kernel": name, "workload": job["config"]["workload"],
           "S": job["config"]["S_declared"], "M": job["config"]["M"],
           "ir_ops": job["kernels"][name]["ir_ops"], "conditions": conds,
           "jit_opt_level": op.jit_opt_level,
           "gpu": torch.cuda.get_device_name() if cuda else "none (dry run)", **compiled,
           "before": gpu_state(),
           "wrong": {c: check(job, op, job["kernels"][name]["export"], *batches[c]) for c in conds}}

    def go(cond):
        for part in batches[cond][1]:
            op._launch(part)

    if not any(res["wrong"].values()):
        for c in conds:
            for _ in range(job["warmups"]):
                go(c)
        ms: Dict[str, List[float]] = {c: [] for c in conds}
        for t in range(job["trials"]):
            k = (t // 2) % len(conds)                  # rotated, each order also reversed
            order = conds[k:] + conds[:k]
            for c in (order if t % 2 == 0 else order[::-1]):
                if cuda:
                    torch.cuda.synchronize()
                ms[c].append(round(F.timed(lambda: go(c), cuda), 4))
        res["ms"] = ms
    res["after"] = gpu_state()
    print("RESULT " + json.dumps(res), flush=True)


def child_counters(job_path: str, name: str) -> None:
    """The conditions once each after one warm call, for ``ncu``. Launch
    order: the first condition twice (the first is the warm call), then
    the others."""
    job = json.loads(Path(job_path).read_text())
    torch, cuda, op, _compiled, batches = setup(job, name)
    for cond in [job["conditions"][0]] + job["conditions"]:
        for part in batches[cond][1]:
            op._launch(part)
        if cuda:
            torch.cuda.synchronize()


# --------------------------------------------------------------------------
def write_job(args) -> str:
    scratch = Path(os.path.expanduser(args.scratch))
    scratch.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", suffix=".json", dir=scratch, delete=False) as fh:
        json.dump(build_job(args), fh)
    return fh.name


def run(args) -> int:
    job = write_job(args)
    names = args.kernels.split(",")
    bad = 0
    try:
        with open(args.out, "a") as sink:
            for rep in range(args.repeats):
                k = rep % len(names)
                for name in names[k:] + names[:k]:
                    p = subprocess.run([sys.executable, str(Path(__file__).resolve()), "child", job, name],
                                       capture_output=True, text=True, timeout=args.wall_cap_s,
                                       env=dict(os.environ, CUDA_CACHE_DISABLE="1"))
                    got = [ln[7:] for ln in p.stdout.splitlines() if ln.startswith("RESULT ")]
                    rec = json.loads(got[-1]) if got else {"kind": "split", "kernel": name,
                                                          "error": p.stderr[-1500:]}
                    rec["repeat"] = rep
                    failed = "ms" not in rec
                    bad += failed
                    sink.write(json.dumps(rec, sort_keys=True) + "\n")
                    sink.flush()
                    print(f"repeat {rep} {name}: {'FAILED' if failed else 'ok'}", flush=True)
    finally:
        os.unlink(job)
    return 1 if bad else 0


def counters(args) -> int:
    out = Path(os.path.expanduser(args.out_dir))
    out.mkdir(parents=True, exist_ok=True)
    args.sweep, args.split = [16384, args.rows], []
    job = write_job(args)
    print("launches in order:", [conditions(args)[0]] + conditions(args))
    bad = 0
    try:
        for name in args.kernels.split(","):
            dest = out / f"counters_{name.replace('@', '_level')}.csv"
            p = subprocess.run(["ncu", "--csv", "--print-units", "base", "--kernel-name", R.KERNEL_NAME,
                                "--metrics", ",".join(METRICS), sys.executable,
                                str(Path(__file__).resolve()), "child-counters", job, name],
                               capture_output=True, text=True, timeout=args.wall_cap_s)
            dest.write_text(p.stdout)
            print(f"{name}: exit {p.returncode}, {dest}", flush=True)
            if p.returncode:
                bad += 1
                print(p.stderr[-1500:], file=sys.stderr)
    finally:
        os.unlink(job)
    return 1 if bad else 0


def report(paths: Sequence[str]) -> None:
    """Median kernel ms per condition: the median over the processes'
    medians, with their range."""
    recs = [json.loads(ln) for p in paths for ln in Path(p).read_text().splitlines() if ln.strip()]
    recs = [r for r in recs if r.get("kind") == "split" and "ms" in r]
    names = list(dict.fromkeys(r["kernel"] for r in recs))
    conds = list(dict.fromkeys(c for r in recs for c in r["conditions"]))
    print("| condition | " + " | ".join(names) + " |\n|---|" + "---:|" * len(names))
    for c in conds:
        cells = []
        for n in names:
            m = [statistics.median(r["ms"][c]) for r in recs if r["kernel"] == n and c in r["ms"]]
            cells.append(f"{statistics.median(m):.3f} ({min(m):.3f} to {max(m):.3f})" if m else "")
        print(f"| {c} | " + " | ".join(cells) + " |")
    print("\n| kernel | JIT level | registers | spill bytes | processes | wrong rows |\n|---|---|---:|---:|---:|---:|")
    for n in names:
        rs = [r for r in recs if r["kernel"] == n]
        print(f"| {n} | {rs[0]['jit_opt_level'] or 'default'} | {rs[0].get('registers', '')} | "
              f"{rs[0].get('local_bytes', '')} | {len(rs)} | {sum(sum(r['wrong'].values()) for r in rs)} |")


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["child"]:
        child(*argv[1:])
        return 0
    if argv[:1] == ["child-counters"]:
        child_counters(*argv[1:])
        return 0
    if argv[:1] == ["report"]:
        report(argv[1:])
        return 0
    ints = lambda s: [int(x) for x in s.split(",") if x]  # noqa: E731
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["run", "counters"])
    ap.add_argument("--workload", default="powerlaw:6000")
    ap.add_argument("--histogram")
    ap.add_argument("--M", type=int, default=4)
    ap.add_argument("--kernels", default=",".join(KERNELS))
    ap.add_argument("--rows", type=int, default=262144)
    ap.add_argument("--sweep", type=ints, default=SWEEP)
    ap.add_argument("--split", type=ints, default=[8192, 16384, 32768, 65536])
    ap.add_argument("--keys", type=ints, default=[1500, 3000])
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--warmups", type=int, default=3)
    ap.add_argument("--trials", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--wall-cap-s", type=float, default=600)
    ap.add_argument("--out", default="split.jsonl")
    ap.add_argument("--out-dir", default="~/.cache/ptx_findall_trace/counters")
    ap.add_argument("--scratch", default="~/.cache/ptx_findall_trace")
    args = ap.parse_args(argv)
    return run(args) if args.stage == "run" else counters(args)


if __name__ == "__main__":
    sys.exit(main())
