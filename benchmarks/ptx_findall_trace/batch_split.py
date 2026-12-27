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
columns together (4.2 MB) don't fit in the 1.5 MB L2 cache. Changes that
leave the machine code alone test it ([dot] on the controls):

    one:R       one launch of R rows
    split:C     all rows in launches of C rows, one after another
    sorted      one launch of the same keys, grouped by key: the same
                answers with neighbours reading the same cells
    compact:L   one launch over L representative keys, picked across the
                fan-outs, in a table that numbers them 1..L
    spread:L    the same representatives, answers (up to the renumbering) and row
                order in a table that numbers them evenly over the whole id range

``compact`` and ``spread`` differ only in where the same cells lie, so that
pair isolates the footprint of the table reads. It does not tell the L2
cache from address translation; the counters stage helps there.

    python3 benchmarks/ptx_findall_trace/batch_split.py run --out split.jsonl
    python3 benchmarks/ptx_findall_trace/batch_split.py report split.jsonl
    # hardware counters (Nsight Compute), a second and separate run:
    python3 benchmarks/ptx_findall_trace/batch_split.py counters --out-dir DIR

Each kernel runs in fresh processes of its own (``--repeats`` of them).
Every row of every condition is compared with the Python reference first
(status, raw columns from NaN buffers, no failed check). ``kernel`` times
are launches into buffers made beforehand; ``op`` times go through
``RowPredicateOp._launch``, which makes its own buffers and splits the batch
itself (``rows_per_launch``). Both span the
whole sequence of launches, gaps between submissions included, so for
``split`` they are not a sum of isolated kernel times. ``report``
fails on a missing or failed process. Public synthetic data only.
"""

from __future__ import annotations

import argparse
import array
import csv
import hashlib
import json
import os
import random
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import findall_trace as F  # noqa: E402
import workloads as W  # noqa: E402

R = F.R
KERNELS = ("count", "count@1", "last", "findall", "select")
SWEEP = [8192, 16384, 24576, 32768, 49152, 65536, 131072, 262144]
SECTIONS = ("LaunchStats", "Occupancy", "WarpStateStats", "SchedulerStats", "MemoryWorkloadAnalysis",
            "SourceCounters")
SCALARS = ("count", "length", *F.FOLDS[:2], *F.ITEMS[:2])    # answers that hold no node ID
STALL = "smsp__average_warps_issue_stalled_"
METRICS = ("gpu__time_duration.sum", "lts__t_sectors_op_read.sum",
           "lts__t_sectors_op_read_lookup_hit.sum", "lts__t_sectors_op_read_lookup_miss.sum",
           "lts__t_sectors_op_write.sum", "dram__bytes_read.sum", "dram__bytes_write.sum")
NO_VIOLATION = -1                                      # 4294967295 as int32


# --------------------------------------------------------------------------
# parent: the job
# --------------------------------------------------------------------------
def conditions(args) -> List[str]:
    return ([f"one:{r}" for r in args.sweep if r <= args.rows]
            + [f"split:{c}" for c in args.split if c < args.rows] + ["sorted"]
            + [f"{kind}:{n}" for n in args.keys for kind in ("compact", "spread")])


def representatives(w: W.Workload, n: int, seed: int) -> Tuple[List[int], Dict[int, int]]:
    """``n`` keys picked across the fan-outs, in a shuffled order, and the
    representative of every key: the keys sorted by fan-out are cut into
    ``n`` groups, and one key of each stands for its group."""
    if w.n % n:
        raise ValueError(f"{n} keys don't divide {w.n}")
    rng, kids, g = random.Random(seed), w.children(), w.n // n
    order = list(range(1, w.n + 1))
    rng.shuffle(order)
    order.sort(key=lambda x: len(kids.get(x, [])))
    groups = [order[i:i + g] for i in range(0, w.n, g)]
    rng.shuffle(groups)
    reps, rep_of = [], {}
    for grp in groups:
        reps.append(rng.choice(grp))
        rep_of.update({x: reps[-1] for x in grp})
    return reps, rep_of


def relabel(w: W.Workload, reps: Sequence[int], stride: int) -> Tuple[W.Workload, Dict[int, int]]:
    """The same graph with ``reps[j]`` numbered ``1 + j * stride`` and the
    other nodes in the ids left over; facts keep their order, and ``names``
    the first ids, which the made-up distances go by."""
    new = {x: 1 + j * stride for j, x in enumerate(reps)}
    used = set(new.values())
    free = iter([i for i in range(1, w.n + 1) if i not in used])
    for x in range(1, w.n + 1):
        if x not in new:
            new[x] = next(free)
    return W.Workload(name=w.name, n=w.n, child=[(new[p], new[c]) for p, c in w.child],
                      rows=list(w.rows), names={i: x for x, i in new.items()}), new


def build_job(args, d: Path) -> Dict[str, Any]:
    """Writes the tables and expected raw rows to ``d``; returns the job."""
    ns = argparse.Namespace(synthetic=[args.workload], histogram=args.histogram, private_edges=None,
                            trim=None, hub=None, preds="kids", K=None, M=str(args.M))
    (w,) = F.build_workloads(ns)
    (c,) = F.configs(ns, w)
    rows = W.sample_rows(w, args.rows, args.seed)
    layouts: Dict[str, W.Workload] = {"base": w}
    conds: Dict[str, Dict[str, Any]] = {}
    for cond in conditions(args):
        kind, _, n = cond.partition(":")
        keys, chunk, layout = rows, len(rows), "base"
        if kind == "one":
            keys, chunk = rows[:int(n)], int(n)
        elif kind == "split":
            chunk = int(n)
        elif kind == "sorted":
            keys = sorted(rows)
        else:
            reps, rep_of = representatives(w, int(n), args.seed)
            layouts[cond], new = relabel(w, reps, 1 if kind == "compact" else w.n // int(n))
            keys, layout = [new[rep_of[x]] for x in rows], cond
        kids = layouts[layout].children()
        live = [len(kids.get(x, [])) for x in keys]
        conds[cond] = {"keys": keys, "chunk": chunk, "layout": layout,
                       "live": {**W.live_stats(live),
                                "share_over_M": round(sum(v > c["M"] for v in live) / len(live), 5),
                                "distinct_keys": len(set(keys))}}
    names = args.kernels.split(",")
    roles = list(dict.fromkeys(n.partition("@")[0] for n in names))
    job: Dict[str, Any] = {"config": c, "conditions": conds, "warmups": args.warmups, "trials": args.trials,
                           "seed": args.seed, "kernels": {}, "roles": {r: {"tables": {}, "want": {}} for r in roles}}
    for layout, lw in layouts.items():
        pair = F.lower_pair(lw, c, compare=True, consumers=True, fold=any(r in F.FOLDS for r in roles),
                            item=any(r in F.ITEMS for r in roles), only=roles)
        ref = F.Reference(lw, "kids", c["M"], 0)
        for role in roles:
            rp, jr = pair[role]["rp"], job["roles"][role]
            if layout == "base":
                jr.update(export=pair[role]["export"], ir_ops=pair[role]["ir_ops"],
                          ptx_sha256=hashlib.sha256(rp.ptx.encode()).hexdigest())
            elif hashlib.sha256(rp.ptx.encode()).hexdigest() != jr["ptx_sha256"]:
                raise SystemExit(f"{role}: the {layout} table changed the kernel, not only its data")
            jr["tables"][layout] = save(d, array.array("f", rp.host_tables))
            jr["want"][layout] = save(d, expected(rp, [ref.want(role, x) for x in range(1, lw.n + 1)]))
            jr["columns"] = len(rp.kernel_outputs)
    job["paired"] = paired(job, d, roles, args.keys)
    for name in names:
        role, _, level = name.partition("@")
        ops = job["roles"][role]["ir_ops"]
        job["kernels"][name] = {"role": role, "level": int(level) if level else
                                (1 if ops > R.LARGE_KERNEL_OPS else None)}
    return job


def paired(job: Dict[str, Any], d: Path, roles: Sequence[str], sizes: Sequence[int]) -> Dict[str, Any]:
    """For the answers without node IDs: the expected rows of ``compact:N``,
    row by row those of ``spread:N`` ([dot]), as one hash per kernel. The
    base table has other keys, so its answers may differ."""
    out: Dict[str, Any] = {}
    for role in [r for r in roles if r in SCALARS]:
        r, n = job["roles"][role], 1 + job["roles"][role]["columns"]
        for size in sizes:
            seen = []
            for cond in (f"compact:{size}", f"spread:{size}"):
                raw, w = (d / r["want"][cond]).read_bytes(), 4 * n
                seen.append(hashlib.sha256(b"".join(raw[w * (k - 1):w * k] for k in
                                                    job["conditions"][cond]["keys"])).hexdigest())
            if seen[0] != seen[1]:
                raise SystemExit(f"{role}: compact:{size} and spread:{size} expect different rows")
            out.setdefault(role, {})[str(size)] = seen[0]
    return out


def save(d: Path, a: "array.array") -> str:
    name = hashlib.sha256(a.tobytes()).hexdigest()[:16] + ".f32"
    (d / name).write_bytes(a.tobytes())
    return name


def expected(rp, want: Sequence[Dict[str, Any]]) -> "array.array":
    """Per key: the status code, then the kernel's raw columns (outputs,
    then ``bad`` = 0); the columns only count where the status is ok."""
    n, flat = len(rp.kernel_outputs), array.array("f")
    for w in want:
        cols = list(rp.flat_outputs(w["outputs"])) + [0] if w["status"] == "ok" else [0] * n
        if len(cols) != n:
            raise ValueError(f"{len(cols)} expected columns for {rp.kernel_outputs}")
        flat.extend([R.STATUS_CODES[w["status"]]] + cols)
    return flat


# --------------------------------------------------------------------------
# child: one kernel in one process
# --------------------------------------------------------------------------
def gpu_state() -> Dict[str, str]:
    q = "clocks.sm,clocks.mem,temperature.gpu,utilization.gpu,pstate,driver_version"
    try:
        out = subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=20).stdout
        return dict(zip(q.split(","), [v.strip() for v in out.splitlines()[0].split(",")]))
    except (OSError, IndexError, subprocess.SubprocessError):
        return {}


class Bench:
    """One loaded kernel, its tables by layout, and buffers per condition."""

    def __init__(self, job: Dict[str, Any], d: Path, name: str, dry: bool) -> None:
        import torch

        self.torch, self.job = torch, job
        self.cuda = torch.cuda.is_available()
        if not self.cuda and not dry:
            raise SystemExit("no CUDA device: pass --dry-run to run the simulator on the CPU instead")
        if self.cuda and dry:
            raise SystemExit("--dry-run is for a machine without CUDA")
        self.dev = torch.device("cuda", torch.cuda.current_device()) if self.cuda else torch.device("cpu")
        k = job["kernels"][name]
        role = self.role = job["roles"][k["role"]]
        self.op = R.RowPredicateOp(role["export"], jit_opt_level=k["level"])
        if hashlib.sha256(self.op.rp.ptx.encode()).hexdigest() != role["ptx_sha256"]:
            raise SystemExit("the child built another kernel than the parent")

        def load(name):
            return torch.frombuffer(bytearray((d / name).read_bytes()), dtype=torch.float32).to(self.dev)

        self.tables = {ly: load(f) for ly, f in role["tables"].items()}
        self.want = {ly: load(f).view(-1, 1 + role["columns"]) for ly, f in role["want"].items()}
        self.launches, self.op_launches, self.compiled = 0, {}, {}
        if self.cuda:
            self.kernel = self.op._kernel(self.dev)
            attr = self.kernel.cu.CUfunction_attribute
            # What the driver's JIT made. local_bytes is stack a thread is
            # given, not traffic.
            self.compiled = {n: self.kernel._check(self.kernel.cu.cuFuncGetAttribute(
                getattr(attr, a), self.kernel.fn)) for n, a in (
                    ("registers", "CU_FUNC_ATTRIBUTE_NUM_REGS"),
                    ("local_bytes", "CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES"))}
        self.parts, self.keys, self.kin = {}, {}, {}
        for cond, c in job["conditions"].items():
            self.keys[cond] = torch.tensor(c["keys"], dtype=torch.int64, device=self.dev)
            kin = self.kin[cond] = self.keys[cond].to(torch.float32).unsqueeze(1)
            self.parts[cond] = [self.buffers(kin[i:i + c["chunk"]]) for i in range(0, len(kin), c["chunk"])]

    def buffers(self, kin):
        t, n = self.torch, len(kin)
        return (kin, t.full((n, self.role["columns"]), float("nan"), device=self.dev),
                t.full((n,), -9, dtype=t.int32, device=self.dev),
                t.zeros((n,), dtype=t.int32, device=self.dev),
                t.full((n,), float("nan"), dtype=t.float64, device=self.dev))

    def go(self, cond: str) -> None:
        """Every launch of a condition, into its own buffers."""
        table = self.tables[self.job["conditions"][cond]["layout"]]
        if self.cuda:
            stream = self.torch.cuda.current_stream(self.dev).cuda_stream
            for kin, out, status, viol, bad in self.parts[cond]:
                self.kernel.launch(kin, out, status, viol, bad, table, len(kin), stream)
                self.launches += 1
            return
        self.op.rp.host_tables = table.tolist()
        for kin, out, status, viol, bad in self.parts[cond]:
            o, s = self.op._launch(kin)
            out.copy_(o), status.copy_(s), viol.fill_(NO_VIOLATION), bad.zero_()
            self.launches += 1

    def go_op(self, cond: str) -> List[Tuple[Any, Any]]:
        """The same through the op, which makes its own buffers and splits
        the batch itself (``rows_per_launch``)."""
        self.op._tables[str(self.dev)] = self.tables[self.job["conditions"][cond]["layout"]]
        if not self.cuda:
            self.op.rp.host_tables = self.tables[self.job["conditions"][cond]["layout"]].tolist()
        self.op.rows_per_launch = self.job["conditions"][cond]["chunk"]
        return [self.op._launch(self.kin[cond])]

    def wrong(self, cond: str) -> int:
        """Rows whose raw results differ from the reference, after a launch
        into buffers filled with NaN and impossible codes."""
        t = self.torch
        for _k, out, status, viol, bad in self.parts[cond]:
            out.fill_(float("nan")), status.fill_(-9), viol.fill_(0), bad.fill_(float("nan"))
        self.go(cond)
        out, status, viol, bad = (t.cat([p[i] for p in self.parts[cond]]) for i in range(1, 5))
        return int((~(self.agrees(cond, out, status) & (viol == NO_VIOLATION) & (bad == 0))).sum())

    def op_wrong(self, cond: str) -> int:
        """The same check on the op's path, so that its timing can't have
        read another layout's table. Keeps the rows of each of the op's
        launches too."""
        one, n = self.op._launch_rows, []
        self.op._launch_rows = lambda *a: (n.append(len(a[0])), one(*a))[1]
        try:
            got = self.go_op(cond)
        finally:
            del self.op._launch_rows
        self.op_launches[cond] = n
        out, status = (self.torch.cat([g[i] for g in got]) for i in range(2))
        return int((~self.agrees(cond, out, status)).sum())

    def agrees(self, cond: str, out, status):
        """Per row: the reference's status and, where that is ok, its raw
        columns. The columns of any other row are unspecified."""
        want = self.want[self.job["conditions"][cond]["layout"]][self.keys[cond] - 1]
        ok = want[:, 0] == R.STATUS_CODES["ok"]
        return (status == want[:, 0]) & (~ok | (out == want[:, 1:]).all(dim=1))


def child(job_path: str, name: str, dry: str) -> None:
    job = json.loads(Path(job_path).read_text())
    b = Bench(job, Path(job_path).parent, name, dry == "dry")
    conds = list(job["conditions"])
    res: Dict[str, Any] = {
        "kernel": name, "ir_ops": b.role["ir_ops"], "ptx_sha256": b.role["ptx_sha256"],
        "jit_opt_level": b.op.jit_opt_level, "torch": b.torch.__version__,
        "gpu": b.torch.cuda.get_device_name() if b.cuda else "none (dry run)", **b.compiled,
        "before": gpu_state(), "wrong": {}, "op_wrong": {}, "launches": {}, "op_launches": {}}
    for c in conds:
        n = b.launches
        res["wrong"][c] = b.wrong(c)
        res["launches"][c] = b.launches - n
        res["op_wrong"][c] = b.op_wrong(c)
        res["op_launches"][c] = len(b.op_launches[c])
    if any(res["wrong"].values()) or any(res["op_wrong"].values()):
        print("RESULT " + json.dumps(res), flush=True)
        raise SystemExit(f"wrong rows: {res['wrong']}, through the op: {res['op_wrong']}")
    for c, v in job["conditions"].items():
        n, size = len(v["keys"]), v["chunk"]
        if b.op_launches[c] != [min(size, n - i) for i in range(0, n, size)]:
            raise SystemExit(f"{c}: the op launched {b.op_launches[c]} rows")
    sync = b.torch.cuda.synchronize if b.cuda else (lambda: None)
    for c in conds:
        for _ in range(job["warmups"]):
            b.go(c), b.go_op(c)
    ms: Dict[str, Dict[str, List[float]]] = {k: {c: [] for c in conds} for k in ("kernel", "op", "wall")}
    for t in range(job["trials"]):
        k = (t // 2) % len(conds)                      # rotated, each order also reversed
        order = conds[k:] + conds[:k]
        for c in (order if t % 2 == 0 else order[::-1]):
            sync()
            ms["kernel"][c].append(round(F.timed(lambda: b.go(c), b.cuda), 4))
            sync()
            t0 = time.perf_counter()
            b.go(c)
            sync()
            ms["wall"][c].append(round((time.perf_counter() - t0) * 1e3, 4))
            ms["op"][c].append(round(F.timed(lambda: b.go_op(c), b.cuda), 4))
    res["ms"], res["after"] = ms, gpu_state()
    print("RESULT " + json.dumps(res), flush=True)


def counter_order(job: Dict[str, Any]) -> List[str]:
    """Single launches only: a small warm one, then each condition once."""
    one = [c for c in job["conditions"] if job["conditions"][c]["chunk"] == len(job["conditions"][c]["keys"])]
    return [one[0]] + one


def child_counters(job_path: str, name: str, dry: str) -> None:
    job = json.loads(Path(job_path).read_text())
    b = Bench(job, Path(job_path).parent, name, dry == "dry")
    for cond in counter_order(job):
        b.go(cond)
        if b.cuda:
            b.torch.cuda.synchronize()


# --------------------------------------------------------------------------
# parent: running and reporting
# --------------------------------------------------------------------------
def git_head() -> str:
    done = subprocess.run(["git", "describe", "--always", "--dirty", "--abbrev=40"], capture_output=True,
                          text=True, cwd=str(HERE))
    return done.stdout.strip()


def header(job: Dict[str, Any], args) -> Dict[str, Any]:
    c = job["config"]
    # Schema 2: records have ``op_launches`` ([dot] on #4661).
    return {"kind": "split_header", "schema": 2, "commit": git_head(), "workload": c["workload"], "S": c["S_declared"],
            "M": c["M"], "rows": args.rows, "seed": args.seed, "repeats": args.repeats,
            "trials": args.trials, "warmups": args.warmups, "kernels": args.kernels.split(","),
            "paired_rows_sha256": job["paired"],
            "conditions": {k: {"launches": -(-len(v["keys"]) // v["chunk"]), "rows": len(v["keys"]),
                               "layout": v["layout"], "live": v["live"],
                               "keys_sha256": hashlib.sha256(json.dumps(v["keys"]).encode()).hexdigest()}
                           for k, v in job["conditions"].items()}}


def job_dir(args) -> Path:
    scratch = Path(os.path.expanduser(args.scratch))
    scratch.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix="batch_split_", dir=scratch))


def run(args) -> int:
    if Path(args.out).exists():
        raise SystemExit(f"{args.out} exists: each run writes a fresh receipt")
    d, names, bad = job_dir(args), args.kernels.split(","), 0
    try:
        job = build_job(args, d)
        (d / "job.json").write_text(json.dumps(job))
        with open(args.out, "x") as sink:
            sink.write(json.dumps(header(job, args)) + "\n")
            for rep in range(args.repeats):
                k = rep % len(names)
                for name in names[k:] + names[:k]:
                    rec: Dict[str, Any] = {"kind": "split", "kernel": name, "repeat": rep}
                    try:
                        p = subprocess.run([sys.executable, str(Path(__file__).resolve()), "child",
                                            str(d / "job.json"), name, "dry" if args.dry_run else "gpu"],
                                           capture_output=True, text=True, timeout=args.wall_cap_s,
                                           env=dict(os.environ, CUDA_CACHE_DISABLE="1"))
                        got = [ln[7:] for ln in p.stdout.splitlines() if ln.startswith("RESULT ")]
                        rec["exit"] = p.returncode if got or p.returncode else "no result"
                        rec.update(json.loads(got[-1]) if got else {})
                        if p.returncode or not got:
                            rec["stderr_tail"] = p.stderr[-1500:]
                    except subprocess.TimeoutExpired:
                        rec["exit"] = "timeout"
                    bad += rec["exit"] != 0
                    sink.write(json.dumps(rec) + "\n")
                    sink.flush()
                    print(f"repeat {rep} {name}: {'ok' if rec['exit'] == 0 else 'FAILED'}", flush=True)
    finally:
        shutil.rmtree(d)
    return 1 if bad else 0


def problems(head: Dict[str, Any], recs: Sequence[Dict[str, Any]]) -> List[str]:
    """Everything that makes a receipt incomplete."""
    out, conds = [], head["conditions"]
    if head.get("schema", 2) != 2:
        return [f"schema {head['schema']!r}: this report reads schema 2, or a header without one (from before the op could split)"]
    for n in head["kernels"]:
        for rep in range(head["repeats"]):
            got = [r for r in recs if r["kernel"] == n and r["repeat"] == rep]
            who = f"{n}, process {rep}"
            if len(got) != 1:
                out.append(f"{who}: {len(got)} records")
                continue
            r = got[0]
            if r.get("exit") != 0 or "ms" not in r:
                out.append(f"{who}: exit {r.get('exit')}")
                continue
            for c, want in conds.items():
                for k in ("wrong", "op_wrong"):
                    if r[k].get(c) != 0:
                        out.append(f"{who}, {c}: {k} {r[k].get(c)}")
                for k in ("launches", "op_launches") if "schema" in head else ("launches",):
                    if r.get(k, {}).get(c) != want["launches"]:
                        out.append(f"{who}, {c}: {r.get(k, {}).get(c)} {k}, not {want['launches']}")
                for k in ("kernel", "op", "wall"):
                    if len(r["ms"][k].get(c, [])) != head["trials"]:
                        out.append(f"{who}, {c}: {len(r['ms'][k].get(c, []))} {k} trials")
    for key in ("ptx_sha256", "registers", "local_bytes", "torch", "gpu"):
        for n in head["kernels"]:
            if len({str(r.get(key)) for r in recs if r["kernel"] == n and r.get("exit") == 0}) > 1:
                out.append(f"{n}: {key} differs between processes")
    return out


def report(path: str) -> int:
    """Per condition the median over the processes' medians, and their range."""
    lines = [json.loads(ln) for ln in Path(path).read_text().splitlines() if ln.strip()]
    (head,), recs = [r for r in lines if r["kind"] == "split_header"], [r for r in lines if r["kind"] == "split"]
    faults = problems(head, recs)
    if faults:
        print("INCOMPLETE:\n" + "\n".join(f"- {f}" for f in faults))
        return 1
    names, conds = head["kernels"], head["conditions"]
    print(f"{head['workload']}, S = {head['S']}, M = {head['M']}, seed {head['seed']}, {head['commit']}; "
          f"{head['repeats']} processes a kernel, {head['trials']} trials each; {recs[0]['gpu']}, "
          f"torch {recs[0]['torch']}, driver {recs[0]['before'].get('driver_version', '?')}. "
          "Each time is the median over the processes' medians (lowest to highest of those medians, not of the trials).\n")
    for kind, title in (("kernel", "Device ms of the launch sequence, buffers made beforehand"), ("op", "Device ms of the launch sequence through the op"),
                        ("wall", "Host wall ms, submit to finish")):
        print(f"**{title}**\n\n| condition | " + " | ".join(names) + " |\n|---|" + "---:|" * len(names))
        for c in conds:
            cells = []
            for n in names:
                m = [statistics.median(r["ms"][kind][c]) for r in recs if r["kernel"] == n]
                cells.append(f"{statistics.median(m):.3f} ({min(m):.3f} to {max(m):.3f})")
            print(f"| {c} | " + " | ".join(cells) + " |")
        print()
    pairs = [n for n in names if f"{n}@1" in names]
    if pairs:
        print("**Device ms, the kernel at its own JIT level over the same PTX at level 1**\n\n| condition | "
              + " | ".join(pairs) + " |\n|---|" + "---:|" * len(pairs))
        for c in conds:
            mid = {n: statistics.median(statistics.median(r["ms"]["kernel"][c]) for r in recs if r["kernel"] == n)
                   for n in names}
            print(f"| {c} | " + " | ".join(f"{mid[n] / mid[n + '@1']:.2f}" for n in pairs) + " |")
        both = [m for n in pairs for m in (n, n + "@1")]
        print("\n**Share of all timed sequences on the device, prepared kernel and op pooled, that took more than "
              "twice the fastest one of either level** (a split sequence is all its launches)\n\n| condition | " + " | ".join(both) + " |\n|---|" + "---:|" * len(both))
        for c in conds:
            ms = {n: [x for r in recs if r["kernel"] == n for k in ("kernel", "op") for x in r["ms"][k][c]] for n in both}
            print(f"| {c} | " + " | ".join(
                f"{sum(x > 2 * min(ms[n.partition('@')[0]] + ms[n.partition('@')[0] + '@1']) for x in ms[n]) / len(ms[n]):.0%}"
                for n in both) + " |")
        print()
    print("| condition | rows | launches | distinct keys | live answers mean / p99 / max | share empty | "
          "share over M |\n|---|---:|---:|---:|---|---:|---:|")
    for c, v in conds.items():
        lv = v["live"]
        print(f"| {c} | {v['rows']:,} | {v['launches']} | {lv['distinct_keys']:,} | {lv['mean']} / {lv['p99']} / "
              f"{lv['max']} | {lv['share_empty']} | {lv['share_over_M']} |")
    print("\n| kernel | IR ops | JIT level | registers | local bytes |\n|---|---:|---|---:|---:|")
    for n in names:
        r = next(r for r in recs if r["kernel"] == n)
        print(f"| {n} | {r['ir_ops']} | {r['jit_opt_level'] or 'default'} | {r.get('registers', '')} | "
              f"{r.get('local_bytes', '')} |")
    return 0


def counters(args) -> int:
    out = Path(os.path.expanduser(args.out_dir))
    out.mkdir(parents=True, exist_ok=True)
    if list(out.glob("counters_*")):
        raise SystemExit(f"{out} already holds counters: use a fresh directory")
    args.sweep, args.split = [r for r in (16384, args.rows) if r <= args.rows], []
    d, bad = job_dir(args), 0
    try:
        job = build_job(args, d)
        (d / "job.json").write_text(json.dumps(job))
        order = counter_order(job)
        (out / "counters_order.json").write_text(json.dumps(
            {**header(job, args), "order": order, "replay_mode": "kernel", "cache_control": "all",
             "clock_control": "base"}, indent=1))
        for name in args.kernels.split(","):
            dest = out / f"counters_{name.replace('@', '_level')}.csv"
            # Replays start from flushed caches at base clocks, so these are
            # counts, not the warm timing of the run stage. The exported
            # report also holds the driver's own machine code and samples of
            # where it stalls; it names the machine, so it stays there.
            cmd = ["ncu", "--csv", "--page", "raw", "--print-units", "base", "--log-file", str(dest),
                   "--export", str(dest.with_suffix("")), "--replay-mode", "kernel", "--cache-control", "all", "--clock-control", "base",
                   "--kernel-name", R.KERNEL_NAME, "--metrics", ",".join(METRICS)]
            for s in SECTIONS:
                cmd += ["--section", s]
            p = subprocess.run(cmd + [sys.executable, str(Path(__file__).resolve()), "child-counters",
                                      str(d / "job.json"), name, "gpu"],
                               capture_output=True, text=True, timeout=args.wall_cap_s)
            if dest.exists():                          # the log names the report's folder
                dest.write_text("".join(ln for ln in dest.read_text().splitlines(True)
                                        if not ln.startswith("==PROF== Report:")))
            got = read_counters(dest) if dest.exists() else []
            ok = p.returncode == 0 and len(got) == len(order) and not missing(got)
            bad += not ok
            print(f"{name}: {'ok' if ok else 'FAILED'}, {dest}", flush=True)
            if not ok:
                print(p.stderr[-1500:], file=sys.stderr)
    finally:
        shutil.rmtree(d)
    return 1 if bad else 0


def read_counters(path: Path) -> List[Dict[str, str]]:
    """The launches of an ``ncu --csv --page raw`` log, in launch order."""
    lines = path.read_text().splitlines()
    start = next((i for i, ln in enumerate(lines) if ln.startswith('"ID"')), len(lines))
    rows = [r for r in csv.DictReader(ln for ln in lines[start:] if ln.startswith('"')) if r["ID"].strip()]
    return sorted(rows, key=lambda r: int(r["ID"]))


def missing(rows: Sequence[Dict[str, str]]) -> List[str]:
    """The primary metrics some launch has no number for."""
    def number(v):
        try:
            return float((v or "").replace(",", "")) >= 0        # nan is not
        except ValueError:
            return False
    return [m for m in METRICS if not all(number(r.get(m)) for r in rows)]


def report_counters(d: str) -> int:
    """Absolute counts per row, not hit rates alone ([dot])."""
    meta = json.loads((Path(d) / "counters_order.json").read_text())

    def num(r, k):
        return float(r[k].replace(",", ""))

    shown = ("registers", "warps_active")
    data = {n: read_counters(Path(d) / f"counters_{n.replace('@', '_level')}.csv") for n in meta["kernels"]}
    for name, got in data.items():
        if len(got) != len(meta["order"]) or missing(got):
            print(f"INCOMPLETE: {name} has {len(got)} of {len(meta['order'])} launches; "
                  f"unsupported or missing: {', '.join(missing(got)) or 'none'}. Draw nothing from these counters.")
            return 1
    print("| kernel | condition | ms | L2 read sectors a row | L2 read misses a row | L2 write sectors a row | "
          "DRAM read bytes a row | DRAM write bytes a row |\n|---|---|" + "---:|" * 6)
    rest, stalls = [], []
    for name, got in data.items():
        for cond, r in list(zip(meta["order"], got))[1:]:
            n = meta["conditions"][cond]["rows"]
            print(f"| {name} | {cond} | {num(r, METRICS[0]) / 1e6:.3f} | " + " | ".join(
                f"{num(r, k) / n:.1f}" for k in (METRICS[1], METRICS[3], METRICS[4], METRICS[5], METRICS[6])) + " |")
            why = sorted(((num(r, k), k[len(STALL):].partition("_per_")[0]) for k, v in r.items()
                          if k.startswith(STALL) and v and "_not_issued" not in k), reverse=True)
            stalls.append(f"| {name} | {cond} | " + ", ".join(f"{k} {v:.1f}" for v, k in why[:3]) + " |")
            rest += [f"| {name} | {cond} | {k} | {v} |" for k, v in r.items()
                     if v and any(s in k.lower() for s in shown)]
    print(f"\nThe three largest of `{STALL}<reason>_per_issue_active.ratio`: stalled warps over the cycles with an "
          "issue, not how many warps wait at once.\n\n| kernel | condition | reason and ratio |\n|---|---|---|\n"
          + "\n".join(stalls))
    print("\n| kernel | condition | counter | value |\n|---|---|---|---:|\n" + "\n".join(rest))
    return 0


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    stages = {"child": child, "child-counters": child_counters}
    if argv[:1] and argv[0] in stages:
        stages[argv[0]](*argv[1:])
        return 0
    if argv[:1] == ["report"]:
        return report(argv[1])
    if argv[:1] == ["report-counters"]:
        return report_counters(argv[1])

    def ints(s):
        return [int(x) for x in s.split(",") if x]

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["run", "counters"])
    ap.add_argument("--workload", default="powerlaw:6000")
    ap.add_argument("--histogram")
    ap.add_argument("--M", type=int, default=4)
    ap.add_argument("--kernels", default=",".join(KERNELS))
    ap.add_argument("--rows", type=int, default=262144)
    ap.add_argument("--sweep", type=ints, default=SWEEP)
    ap.add_argument("--split", type=ints, default=[8192, 16384, 32768, 65536])
    ap.add_argument("--keys", type=ints, default=[1500, 3000], help="representative keys (divisors of the ids)")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--warmups", type=int, default=3)
    ap.add_argument("--trials", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--wall-cap-s", type=float, default=900)
    ap.add_argument("--dry-run", action="store_true", help="the simulator on the CPU; no timing claim")
    ap.add_argument("--out", default="split.jsonl")
    ap.add_argument("--out-dir", default="~/.cache/ptx_findall_trace/counters")
    ap.add_argument("--scratch", default="~/.cache/ptx_findall_trace")
    args = ap.parse_args(argv)
    return run(args) if args.stage == "run" else counters(args)


if __name__ == "__main__":
    sys.exit(main())
