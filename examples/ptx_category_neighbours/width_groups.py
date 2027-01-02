#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""neighbours.pl with the categories grouped by how many parents they have: a
padding of the tables, and a kernel, for each group (WIDTH_GROUPS.md). The groups
are in groups_<data>.pl. From the repo root:

    W=examples/ptx_category_neighbours/width_groups.py
    python3 $W sizes --out sizes.jsonl     # CPU: cells, ops, code, compile times
    python3 $W check --out check.jsonl     # CPU: every category, simulator and SWI
    python3 $W gpu --commit SHA --out gpu.jsonl    # CUDA: every row checked, then timings
    python3 $W report sizes.jsonl check.jsonl gpu.jsonl

Four builds answer the same rows: ``one`` is a kernel for all, as run.py has it;
``padding`` has the padded tables only; ``widths`` the kernels only; ``groups`` both.
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import json
import math
import os
import re
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import run as N                                             # sets sys.path up
from run import C, R, T

from unifyweaver.targets.wam_circuit_py import ptx_methods as M  # noqa: E402
from unifyweaver.targets.wam_circuit_py.ptx_backend import find_ptxas  # noqa: E402
from unifyweaver.targets.wam_circuit_py.ptx_batch_sim import simulate_rows  # noqa: E402

PREDS = ("closest/3", "closest_agg/3", "related/3", "near/4", "near3/8")
BUILDS = ("one", "padding", "widths", "groups")
CAP = 32
# What the compiler may refuse: the two builds of near3/8 that have every slot
# on Simple English. Any other refusal, or one of these missing, stops a GPU run.
REFUSED = {("wide_simplewiki", "near3/8", b): "list_items_past_limit(71049,max_items(8192))" for b in ("one", "padding")}
# Said before any run: worth keeping if `groups` is this much faster than `one` on
# Simple English, end to end at the largest batch, for either predicate.
KEEP, KEEP_AT, KEEP_PREDS = 1.3, 262144, ("related/3", "closest_agg/3")
# The run that decides, which is what `gpu` does by default.
DATA = ("wide_simplewiki", "wide_enwiki")
DECIDES = {"roster": [[d, p] for d in DATA for p in PREDS], "builds": list(BUILDS), "R": [16384, 262144],
           "warmups": 3, "trials": 15, "dry_run": False}


def groups_text(data: str, build: str) -> Optional[str]:
    """groups_<data>.pl, with only the part that ``build`` uses."""
    if build == "one":
        return None
    text = (N.HERE / f"groups_{data}.pl").read_text(encoding="utf-8")
    if build == "padding":
        text = re.sub(r"(?ms)^:- ptx_predicate\(.*?\)\]\)\.\n", "", text)
    if build == "widths":
        text = re.sub(r", padding\(\[.*?\]\)", "", text)
    return text


class Build:
    """One predicate in one build: its method chain, with what making it took."""

    def __init__(self, g: C.Graph, build: str, pred: str) -> None:
        self.pred, self.facts = pred, g.facts(CAP)
        self.text = g.program(CAP, groups_text(g.name, build))
        t = time.perf_counter()
        self.plan = M.plan([], pred, self.facts, program_text=self.text)
        self.lower_s = time.perf_counter() - t
        t = time.perf_counter()
        self.chain = chain(self.plan, self.facts, self.text)
        self.emit_s = time.perf_counter() - t


def chain(plan: Dict[str, Any], facts: str, text: str) -> M.MethodChain:
    return M.MethodChain(plan, program=[], facts=facts, program_text=text)


def make(g: C.Graph, build: str, pred: str):
    """A ``Build``, or the reason it was refused."""
    try:
        return Build(g, build, pred)
    except R.Refused as exc:
        return str(exc)


def short(method: str) -> str:
    """``lowered(rows,[widths([broader/4-3])])`` as ``3``; the full width as ``all``."""
    found = re.search(r"/\d+-(\d+)", method)
    return found[1] if found else "host" if method.startswith("host") else "all"


# --------------------------------------------------------------------------
# sizes (CPU)
# --------------------------------------------------------------------------
def assembled(ptx: str, level: Optional[int]) -> Dict[str, Any]:
    """ptxas on a kernel, at the level that the op asks the driver for."""
    exe = find_ptxas()
    if exe is None:
        return {}
    with tempfile.TemporaryDirectory() as d:
        src, out = Path(d) / "k.ptx", Path(d) / "k.cubin"
        src.write_text(ptx)
        t = time.perf_counter()
        done = subprocess.run([exe, "-v", "-arch=sm_75", f"-O{3 if level is None else level}", str(src), "-o", str(out)],
                              capture_output=True, text=True, check=True)
        took = time.perf_counter() - t
        regs = re.search(r"Used (\d+) registers", done.stdout + done.stderr)
        return {"ptxas_s": round(took, 2), "cubin_bytes": out.stat().st_size, "registers": int(regs[1]) if regs else None}


def sizes(data: str, pred: str, build: str) -> Dict[str, Any]:
    rec = {"kind": "size", "data": data, "pred": pred, "build": build}
    b = make(C.load(data), build, pred)
    if isinstance(b, str):
        return {**rec, "refused": b}
    kernels = []
    for name, rp in b.chain.row_predicates.items():
        ops = len(rp.case["ops"])
        own = next(m["export"] for m in b.chain.available if m["method"] == name)
        kernels.append({"width": short(name), "ir_ops": ops, "ptx_instr": T.ptx_instructions(rp.ptx),
                        "own_cells": sum(map(len, own["case"]["state0"]["tables"].values())),
                        **assembled(rp.ptx, 1 if ops > R.LARGE_KERNEL_OPS else None)})
    return {**rec, "kernels": kernels, "cells": len(rp.host_tables), "lower_s": round(b.lower_s, 2),
            "emit_s": round(b.emit_s, 2), "host": b.chain.host is not None,
            "skipped": [m["reason"] for m in b.chain.methods if m["status"] == "skipped"]}


def sizes_stage(args) -> bool:
    jobs = [(d, p, b) for d in args.data for p in args.preds for b in args.builds]
    with concurrent.futures.ThreadPoolExecutor(args.jobs) as pool:
        for rec in pool.map(lambda j: sizes(*j), jobs):
            N.emit(rec, args.out)
    return True


# --------------------------------------------------------------------------
# check (CPU)
# --------------------------------------------------------------------------
def on_arrays(op: R.RowPredicateOp) -> R.RowPredicateOp:
    """``op`` with its CPU launches on the batch simulator: the same instructions
    as the kernel's, a batch at a time."""
    def launch(kin, out, status, _viol, _badv):
        rp = op.rp
        got, st, _ = simulate_rows(rp.prog, inputs=rp.kernel_inputs, rows=kin.numpy(), outputs=rp.kernel_outputs,
                                   init=rp.init, tables=rp.host_tables)
        out.copy_(R.torch.from_numpy(got.copy()))
        status.copy_(R.torch.from_numpy(st.astype("int32")))
    op._launch_rows = launch
    op.rows_per_launch = max(256, 30_000_000 // len(op.rp.prog.ir))    # memory
    return op


def too_wide(g: C.Graph, ref: C.Reference, pred: str, row: Sequence[int], w: int) -> bool:
    """Whether a category that the row looks up has over ``w`` parents."""
    wide = lambda x: len(g.up.get(x, ())) > w                               # noqa: E731
    if any(map(wide, row)):
        return True
    near = ref.closest(row[0], 2) if pred == "near3/8" else None
    return bool(near and near[1] <= CAP and any(wide(y) for y in g.down[near[0]] if y != row[0]))


def compare(got: Dict[str, Any], want: Sequence[List[Any]]) -> int:
    """Rows that are not what the op should return."""
    rows = zip(got["outputs"].tolist(), got["bad"].tolist(), got["status"].tolist(), strict=True)
    return sum(list(r) != w for r, w in zip(rows, want, strict=True))


def check(data: str, pred: str, build: str) -> Dict[str, Any]:
    """Every category, or a pair for each, and the rows picked for their edges:
    the chain's answers, then each kernel's alone, against the reference."""
    g = C.load(data)
    ref, b = g.reference(CAP), make(g, build, pred)
    rec = {"kind": "check", "data": data, "pred": pred, "build": build}
    if isinstance(b, str):
        return {**rec, "refused": b}
    every = N.rows_for(g, pred, None)
    rows = [r for r in N.picked_rows(g, ref, pred) if all(isinstance(v, int) for v in r)] + every
    n_out = int(pred.split("/")[1]) - len(rows[0])
    want = [N.as_returned(N.expect(g, ref, pred, r), n_out) for r in rows]
    x = R.torch.tensor(rows, dtype=R.torch.int64)
    op = M.MethodChainOp(b.chain)
    for one in op.ops:
        on_arrays(one)
    t = time.perf_counter()
    got = op.checked(x)
    rec.update(rows=len(rows), wrong=compare(got, want), seconds=round(time.perf_counter() - t, 1))
    names = [short(m) for m in op.method_names]
    if len(op.ops) > 1:
        rec["start"], rec["moved_on"] = dict(zip(names, op.last_rows["start"])), dict(zip(names, op.last_rows["moved_on"]))
        rec["answered"] = {names[k]: n for k, n in sorted(collections.Counter(got["method"].tolist()).items())}
        # Each kernel alone, on every row: right, or incomplete just where a category is too wide.
        rec["alone_wrong"] = {}
        for one, name in zip(op.ops, names):
            w = 10 ** 9 if name == "all" else int(name)
            late = [[0] * n_out, 0, R.ROW_INCOMPLETE]
            expected = [late if not e[1] and too_wide(g, ref, pred, r, w) else e for r, e in zip(rows, want)]
            out, bad, st = one(x)
            rec["alone_wrong"][name] = compare({"outputs": out, "bad": bad, "status": st}, expected)
        rec["batch"] = traffic(g, op, pred, rows, got["method"].tolist(), names)
    swi = N.swi_all(g, CAP, pred, every)
    rec["swi_wrong"] = sum(a != ref.want(pred, r) for a, r in zip(swi["answers"], every))
    rec["swi_s"] = round(swi["seconds"], 3)
    return rec


def traffic(g: C.Graph, op: M.MethodChainOp, pred: str, rows, method: List[int], names: List[str]) -> Dict[str, Any]:
    """Where the 262,144 rows of run.py's largest batch start and end, and the ops
    of an average row, each launch it is in counted."""
    timed = N.rows_for(g, pred, 262144)
    start = op.starts(R.torch.tensor(timed, dtype=R.torch.int64)).tolist()
    # A question about one category ends where it did above. A pair meets no other key.
    end = start
    if len(timed[0]) == 1:
        at = {r[0]: m for r, m in zip(rows, method)}
        end = [at[r[0]] for r in timed]
    ops = [len(rp.case["ops"]) for rp in op.chain.row_predicates.values()]
    total = sum(sum(ops[a:b + 1]) for a, b in zip(start, end))
    count = lambda ks: {names[k]: n for k, n in sorted(collections.Counter(ks).items())}   # noqa: E731
    return {"rows": len(timed), "start": count(start), "end": count(end), "ops_per_row": round(total / len(timed), 1)}


def check_stage(args) -> bool:
    fine = True
    for job in [(d, p, b) for d in args.data for p in args.preds for b in args.builds]:
        rec = check(*job)
        fine &= not (rec.get("wrong") or rec.get("swi_wrong") or any(rec.get("alone_wrong", {}).values()))
        N.emit(rec, args.out)
    return fine


# --------------------------------------------------------------------------
# gpu: a fresh process for each graph and predicate
# --------------------------------------------------------------------------
class Stop(Exception):
    """A GPU run must not go on, or its receipt must not be read."""


def gpu_job(data: str, pred: str, builds: Sequence[str], sizes_: Sequence[int], warmups: int, trials: int):
    """The child's work. ``want`` is what the op returns for each row of the
    largest batch, and ``edges`` the picked rows with theirs."""
    g = C.load(data)
    ref = g.reference(CAP)
    made = {b: make(g, b, pred) for b in builds}
    refused = {b: m for b, m in made.items() if isinstance(m, str)}
    for b in builds:
        why = REFUSED.get((data, pred, b))
        if (why is None) != (b not in refused) or why and why not in refused[b]:
            raise Stop(f"{data} {pred} {b}: {refused.get(b, 'compiled, and a refusal was expected')}")
    made = {b: m for b, m in made.items() if b not in refused}
    rows = N.rows_for(g, pred, max(sizes_))
    edges = [r for r in N.picked_rows(g, ref, pred) if all(isinstance(v, int) for v in r)]
    n_out, seen = int(pred.split("/")[1]) - len(rows[0]), {}
    for r in map(tuple, rows + edges):
        if r not in seen:
            seen[r] = N.as_returned(N.expect(g, ref, pred, r), n_out)
    job = {"pred": pred, "facts": g.facts(CAP), "R": list(sizes_), "warmups": warmups, "trials": trials,
           "builds": {b: {"plan": m.plan, "text": m.text} for b, m in made.items()},
           "rows": rows, "want": [seen[tuple(r)] for r in rows],
           "edges": edges, "edges_want": [seen[tuple(r)] for r in edges]}
    return job, refused, {b: round(m.lower_s, 2) for b, m in made.items()}


def at_commit(wanted: Optional[str]) -> str:
    """HEAD, which has to be ``wanted`` with no tracked file changed."""
    at = N.commit()
    if not wanted or len(wanted) != 40 or at != wanted:
        raise Stop(f"HEAD is {at} (+: changed files), and --commit says {wanted}")
    return at


def expected(data: str, pred: str, job: Dict[str, Any], refused: Dict[str, str]) -> Dict[str, Any]:
    """What the job's receipt has to say, written down before anything is timed."""
    return {"data": data, "pred": pred, "refused": refused, "rows": len(job["rows"]) + len(job["edges"]),
            "kernels": {b: sum(m["status"] == "available" and m["kind"] == M.LOWERED for m in spec["plan"]["methods"])
                        for b, spec in job["builds"].items()},
            "sha256": {k: N.digest(job[k]) for k in ("facts", "rows", "want", "edges", "edges_want", "builds")},
            "rows_sha256": {str(n): N.digest(job["rows"][:n]) for n in job["R"]},
            "answers_sha256": {str(n): N.digest(job["want"][:n]) for n in job["R"]}}


def problems(want: Dict[str, Any], trials: int, dry_run: bool, res: Dict[str, Any]) -> List[str]:
    """What a child's receipt lacks or has wrong, by ``expected``. Empty: every build
    that was asked for checked every row, and has every trial of every batch."""
    bad: List[str] = []
    fine = lambda v: type(v) in (int, float) and math.isfinite(v) and v >= 0          # noqa: E731
    if not res.get("device") or (res["device"] == "cpu (simulator)") != dry_run:
        bad.append(f"device {res.get('device')}")
    if set(res.get("builds", {})) != set(want["kernels"]):
        bad.append(f"builds {sorted(res.get('builds', {}))}, not {sorted(want['kernels'])}")
    if res.get("rows_sha256") != want["rows_sha256"]:
        bad.append("the batches are not the job's")
    for b, one in res.get("builds", {}).items():
        kernels = want["kernels"].get(b, 0)
        if (one.get("wrong"), one.get("checked")) != (0, want["rows"]):
            bad.append(f"{b}: {one.get('wrong')} of {one.get('checked')} rows wrong, and {want['rows']} to check")
        if len(one.get("jit_s", [])) != kernels or not all(map(fine, [one.get("chain_s"), one.get("tables_s"), *one.get("jit_s", [])])):
            bad.append(f"{b}: loading {one.get('chain_s')}, {one.get('tables_s')}, {one.get('jit_s')}")
        if set(one.get("ms", {})) != set(want["rows_sha256"]):
            bad.append(f"{b}: batches {sorted(one.get('ms', {}))}")
        for n, ms in one.get("ms", {}).items():
            for k in ("resident", "end_to_end"):
                v = ms.get(k, [])
                if len(v) != trials or not all(fine(t) and t > 0 for t in v):
                    bad.append(f"{b}: {k} trials at {n}: {v}")
        if one.get("answers_sha256") != want["answers_sha256"]:
            bad.append(f"{b}: other answers after the trials")
        if kernels > 1:
            for n in want["rows_sha256"]:
                got, steps = one.get("rows", {}).get(n, {}), one.get("steps_ms", {}).get(n, {})
                if sum(got.get("start", [])) != int(n) or len(got.get("moved_on", [])) != kernels:
                    bad.append(f"{b}: rows by method at {n}: {got}")
                if not {"sort", "gather", "scatter"} <= set(steps) or not all(map(fine, steps.values())):
                    bad.append(f"{b}: steps at {n}: {steps}")
    return bad


def run_child(job: Dict[str, Any], want: Dict[str, Any], dry_run: bool, wall_cap_s: float) -> Dict[str, Any]:
    """The child's receipt, or ``Stop``."""
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as fh:
        json.dump(job, fh)
    try:
        done = subprocess.run([sys.executable, str(Path(__file__).resolve()), "child", fh.name] + ["--dry-run"] * dry_run,
                              capture_output=True, text=True, cwd=str(N.REPO), timeout=wall_cap_s,
                              env=dict(os.environ, CUDA_CACHE_DISABLE="1"))
    except subprocess.TimeoutExpired as exc:
        raise Stop(f"over {wall_cap_s} s") from exc
    finally:
        os.unlink(fh.name)
    found = [json.loads(l[7:]) for l in done.stdout.splitlines() if l.startswith("RESULT ")]
    bad = problems(want, job["trials"], dry_run, found[0]) if len(found) == 1 else [f"{len(found)} receipts"]
    if done.returncode or bad:
        raise Stop(f"exit {done.returncode}: {'; '.join(bad)[:1500]} {done.stderr[-1500:]}")
    return found[0]


def gpu_stage(args) -> bool:
    """Everything is made and checked before the first timing. One run: the first
    thing wrong ends it, and the last line says that it got to the end."""
    if not args.dry_run and not (R.HAVE_TORCH and R.torch.cuda.is_available()):
        print("no CUDA device: --dry-run runs the simulator instead (slow)", file=sys.stderr)
        return False
    if args.out:
        try:
            open(args.out, "x").close()
        except FileExistsError:
            print(f"{args.out} exists: gpu needs a new file", file=sys.stderr)
            return False
    roster = [[d, p] for d in args.data for p in args.preds]
    done = 0
    try:
        commit = N.commit() if args.dry_run else at_commit(args.commit)
        if not args.dry_run and not args.out:
            raise Stop("--out is needed")
        made = [gpu_job(d, p, args.builds, args.R, args.warmups, args.trials) for d, p in roster]
        wants = [expected(d, p, job, refused) for (d, p), (job, refused, _) in zip(roster, made)]
        N.emit({"kind": "gpu_start", "commit": commit, "roster": roster, "builds": args.builds, "R": args.R,
                "warmups": args.warmups, "trials": args.trials, "dry_run": args.dry_run, "expected": wants}, args.out)
        for (data, pred), (job, _, lower_s), want in zip(roster, made, wants):
            res = run_child(job, want, args.dry_run, args.wall_cap_s)
            N.emit({"kind": "gpu", "data": data, "pred": pred, "commit": commit, "lower_s": lower_s, **res}, args.out)
            done += 1
        if not args.dry_run:
            at_commit(args.commit)
    except Stop as exc:
        N.emit({"kind": "gpu_stopped", "done": done, "of": len(roster), "why": str(exc)}, args.out)
        print(f"stopped: {exc}", file=sys.stderr)
        return False
    N.emit({"kind": "gpu_end", "done": done, "of": len(roster)}, args.out)
    return True


class Build1:
    """A build in the child: how to run it, and what loading it took."""

    def __init__(self, spec: Dict[str, Any], facts: str, dev, sync) -> None:
        t = time.perf_counter()
        self.op = op = M.MethodChainOp(chain(spec["plan"], facts, spec["text"]))
        chain_s = time.perf_counter() - t                  # writing the PTX, on the CPU
        t = time.perf_counter()
        op.op._tables_on(dev)
        op.starts(R.torch.zeros((1, len(op.op.rp.head_inputs)), dtype=R.torch.int64, device=dev))
        sync()
        self.load = {"chain_s": round(chain_s, 4), "tables_s": round(time.perf_counter() - t, 4), "jit_s": []}
        for one in op.ops:
            t = time.perf_counter()
            if dev.type == "cuda":
                one._kernel(dev)
            else:
                on_arrays(one)
            self.load["jit_s"].append(round(time.perf_counter() - t, 3))

    def __call__(self, x):
        """The checked wrapper for every build, so all do the same work: every
        row answered, also by the host, and the same read-backs around it."""
        r = self.op.checked(x)
        return r["outputs"], r["bad"], r["status"]

    def steps(self, x, sync) -> Dict[str, float]:
        """Milliseconds by step, each one waited for. To see where time goes: with the
        waits they are not parts that add up to the call's."""
        ms: Dict[str, float] = collections.defaultdict(float)
        sync()
        last = [time.perf_counter()]

        def mark(name: str, k: int) -> None:
            sync()
            now = time.perf_counter()
            ms[f"{name} {short(self.op.method_names[k])}" if name == "kernel" else name] += (now - last[0]) * 1e3
            last[0] = now
        self.op.on_step = mark
        try:
            self.op.checked(x)
        finally:
            self.op.on_step = None
        return dict(ms)


def answers(got) -> List[List[Any]]:
    """An op's three tensors as the rows of ``want``."""
    return [list(r) for r in zip(*(v.cpu().tolist() for v in got), strict=True)]


def child(path: str, dry_run: bool) -> int:
    """Check every row in every build, then time; nothing is timed after a wrong row.
    ``resident`` is the wall time of the checked call on inputs that are on the card,
    waited for, with its read-backs and the host's rows: not the kernels' alone.
    ``end_to_end`` is from inputs to answers in the host's memory."""
    torch = R.torch
    job = json.loads(Path(path).read_text())
    if not dry_run and not torch.cuda.is_available():
        print("no CUDA device", file=sys.stderr)
        return 2
    dev = torch.device("cpu") if dry_run else torch.device("cuda", torch.cuda.current_device())
    sync = (lambda: None) if dry_run else torch.cuda.synchronize
    res: Dict[str, Any] = {"device": "cpu (simulator)" if dry_run else torch.cuda.get_device_name(dev),
                           "torch": torch.__version__, "rows_sha256": {}, "builds": {}}
    builds = {}
    for b, spec in job["builds"].items():
        builds[b] = Build1(spec, job["facts"], dev, sync)
        res["builds"][b] = {**builds[b].load, "checked": 0, "wrong": 0, "ms": {}, "answers_sha256": {}, "steps_ms": {}, "rows": {}}
    for rows, want in ((job["edges"], job["edges_want"]), (job["rows"], job["want"])):
        x = torch.tensor(rows, dtype=torch.int64, device=dev)
        for b, run in builds.items():
            o, bad, st = run(x)
            res["builds"][b]["checked"] += len(rows)
            res["builds"][b]["wrong"] += compare({"outputs": o.cpu(), "bad": bad.cpu(), "status": st.cpu()}, want)
    if any(one["wrong"] for one in res["builds"].values()):
        print("RESULT " + json.dumps(res), flush=True)
        return 3
    for size in job["R"]:
        host = torch.tensor(job["rows"][:size], dtype=torch.int64)
        res["rows_sha256"][str(size)] = N.digest(host.tolist())
        x = host.to(dev)
        got = {b: {"resident": [], "end_to_end": []} for b in builds}
        for run in builds.values():
            for _ in range(job["warmups"]):
                run(x)
        order, last = list(builds), {}
        for trial in range(job["trials"]):
            for b in order[trial % len(order):] + order[:trial % len(order)]:
                sync()
                t = time.perf_counter()
                builds[b](x)
                sync()
                got[b]["resident"].append(round((time.perf_counter() - t) * 1e3, 5))
                t = time.perf_counter()
                last[b] = [v.cpu() for v in builds[b](host.to(dev))]
                got[b]["end_to_end"].append(round((time.perf_counter() - t) * 1e3, 5))
        for b, run in builds.items():
            one = res["builds"][b]
            one["ms"][str(size)] = got[b]
            one["answers_sha256"][str(size)] = N.digest(answers(last[b]))
            if len(run.op.ops) > 1:
                run(x)
                one["rows"][str(size)] = dict(run.op.last_rows, methods=[short(m) for m in run.op.method_names])
                parts = [run.steps(x, sync) for _ in range(max(3, job["trials"] // 2))]
                one["steps_ms"][str(size)] = {k: round(statistics.median(p.get(k, 0.0) for p in parts), 4) for k in parts[0]}
    print("RESULT " + json.dumps(res), flush=True)
    return 0


# --------------------------------------------------------------------------
# report
# --------------------------------------------------------------------------
def report(paths: Sequence[str]) -> bool:
    recs = [json.loads(l) for p in paths for l in Path(p).read_text().splitlines()]
    sized = [r for r in recs if r["kind"] == "size"]
    if sized:
        print("| data | predicate | build | table cells | IR ops by kernel | PTX instructions, all kernels | lowering s | "
              "ptxas s, all kernels | registers by kernel |\n|---|---|---|---:|---|---:|---:|---:|---|")
    for r in sized:
        head = f"| {r['data']} | `{r['pred']}` | {r['build']} | "
        if "refused" in r:
            print(head + f"{r['refused']} | | | | | |")
            continue
        ks = r["kernels"]
        print(head + f"{r['cells']:,} | " + ", ".join(f"{k['width']}: {k['ir_ops']:,}" for k in ks)
              + f" | {sum(k['ptx_instr'] for k in ks):,} | {r['lower_s']} | {sum(k.get('ptxas_s', 0) for k in ks):.2f} | "
              + ", ".join(str(k.get("registers")) for k in ks) + " |")
    checks = [r for r in recs if r["kind"] == "check"]
    say = lambda d: ", ".join(f"{k}: {n:,}" for k, n in d.items())                     # noqa: E731
    if checks:
        print("\n| data | predicate | build | wrong: chain / kernels alone / SWI | rows by the method that answered | "
              "262,144 rows, start | 262,144 rows, end | ops per row |\n|---|---|---|---|---|---|---|---:|")
    for r in checks:
        head = f"| {r['data']} | `{r['pred']}` | {r['build']} | "
        if "refused" in r:
            print(head + "refused | | | | |")
            continue
        b = r.get("batch")
        alone = sum(r["alone_wrong"].values()) if b else "-"
        print(head + f"{r['wrong']} of {r['rows']:,} / {alone} / {r['swi_wrong']} | "
              + (f"{say(r['answered'])} | {say(b['start'])} | {say(b['end'])} | {b['ops_per_row']} |" if b else "| | | |"))
    return report_gpu(recs) if any(r["kind"].startswith("gpu") for r in recs) else True


def receipt_problems(recs: Sequence[Dict[str, Any]]) -> List[str]:
    """Why these lines are not one whole run that did what its first line says."""
    start, jobs, end = recs[0], recs[1:-1], recs[-1]
    if start["kind"] != "gpu_start" or end["kind"] != "gpu_end":
        return [f"it did not get to its end: {end.get('why', 'parts are missing')}"]
    try:
        bad = []
        asked = [[w["data"], w["pred"]] for w in start["expected"]]
        if not asked == start["roster"] == [[r["data"], r["pred"]] for r in jobs]:
            bad.append("its jobs are not those of its roster")
        if (end["done"], end["of"]) != (len(asked), len(asked)):
            bad.append(f"it ended with {end['done']} of {end['of']} jobs")
        if len({r["device"] for r in jobs}) != 1:
            bad.append("its jobs are not from one device")
        for w, r in zip(start["expected"], jobs):
            at = f"{r['data']} {r['pred']}: "
            if r["commit"] != start["commit"]:
                bad.append(at + f"commit {r['commit']}")
            if set(w["kernels"]) | set(w["refused"]) != set(start["builds"]) or set(w["kernels"]) & set(w["refused"]):
                bad.append(at + "its builds are not those asked for")
            if set(w["rows_sha256"]) != set(map(str, start["R"])):
                bad.append(at + "its batches are not those asked for")
            known = {b: why for (d, p, b), why in REFUSED.items() if [d, p] == [w["data"], w["pred"]] and b in start["builds"]}
            if set(w["refused"]) != set(known) or any(why not in w["refused"][b] for b, why in known.items()):
                bad.append(at + f"refused {w['refused']}")
            if set(r["lower_s"]) != set(w["kernels"]):
                bad.append(at + f"lowering times {r['lower_s']}")
            bad += [at + p for p in problems(w, start["trials"], start["dry_run"], r)]
        return bad
    except (KeyError, TypeError, AttributeError, ValueError) as exc:
        return [f"a part is missing or malformed: {exc!r}"]


def report_gpu(recs: Sequence[Dict[str, Any]]) -> bool:
    """The times of one whole run, each part checked again. Whether it is worth
    keeping is said for the default run on a card only."""
    recs = [r for r in recs if r["kind"].startswith("gpu")]
    bad = receipt_problems(recs)
    if bad:
        print("\nNo times from this GPU run:\n" + "\n".join("- " + p[:300] for p in bad))
        return False
    start, jobs = recs[0], recs[1:-1]
    med = lambda one, n, k: statistics.median(one["ms"][n][k])                          # noqa: E731
    print(f"\n{jobs[0]['device']}, commit {start['commit']}, {start['trials']} trials. Median wall ms of the checked call, with its inputs "
          "on the card / from host to host, and how many times faster than `one` from host to host. The steps are waited for one by "
          "one, to see where time goes; they don't add up to the call's time.\n\n"
          "| data | predicate | build | wrong | lowering, PTX, tables, JIT s | batch | on the card / host to host | faster | steps |\n"
          "|---|---|---|---|---|---:|---|---:|---|")
    faster = {}
    for r in jobs:
        for n in map(str, start["R"]):
            for b, one in r["builds"].items():
                if "one" in r["builds"]:
                    faster[r["data"], r["pred"], b, n] = med(r["builds"]["one"], n, "end_to_end") / med(one, n, "end_to_end")
                gain = faster.get((r["data"], r["pred"], b, n))
                steps = ", ".join(f"{k} {v:.2f}" for k, v in one["steps_ms"].get(n, {}).items())
                print(f"| {r['data']} | `{r['pred']}` | {b} | {one['wrong']} of {one['checked']:,} | {r['lower_s'][b]}, {one['chain_s']}, "
                      f"{one['tables_s']}, {' + '.join(map(str, one['jit_s']))} | {int(n):,} | {med(one, n, 'resident'):.2f} / "
                      f"{med(one, n, 'end_to_end'):.2f} | {f'{gain:.2f}' if gain else '-'} | {steps} |")
    other = [k for k, v in DECIDES.items() if start[k] != v]
    if other or not re.fullmatch("[0-9a-f]{40}", start["commit"]):
        print(f"\nNot the run that decides ({', '.join(other) or 'commit'}).")
    else:
        asked = [faster["wide_simplewiki", p, "groups", str(KEEP_AT)] for p in KEEP_PREDS]
        print(f"\nWorth keeping ({KEEP} times faster for either): " + ", ".join(f"`{p}` {v:.2f}" for p, v in zip(KEEP_PREDS, asked))
              + f": {'yes' if max(asked) >= KEEP else 'no'}.")
    return True


def main() -> int:
    if sys.argv[1:2] == ["child"]:
        return child(sys.argv[2], "--dry-run" in sys.argv[3:])
    if sys.argv[1:2] == ["report"]:
        return 0 if report(sys.argv[2:]) else 1
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=("sizes", "check", "gpu"))
    names = lambda s: s.split(",")                                                        # noqa: E731
    ap.add_argument("--data", type=names, default=list(DATA))
    ap.add_argument("--preds", type=names, default=list(PREDS))
    ap.add_argument("--builds", type=names, default=list(BUILDS))
    ap.add_argument("--out")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--R", type=lambda s: [int(v) for v in s.split(",")], default=DECIDES["R"])
    ap.add_argument("--warmups", type=int, default=DECIDES["warmups"])
    ap.add_argument("--trials", type=int, default=DECIDES["trials"])
    ap.add_argument("--wall-cap-s", type=int, default=900)
    ap.add_argument("--commit", help="gpu: the full hash that HEAD must be")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    return 0 if {"sizes": sizes_stage, "check": check_stage, "gpu": gpu_stage}[args.stage](args) else 1


if __name__ == "__main__":
    sys.exit(main())
