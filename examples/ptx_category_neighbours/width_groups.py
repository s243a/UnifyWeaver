#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""neighbours.pl with the categories grouped by how many parents they have: a
padding of the tables, and a kernel, for each group (WIDTH_GROUPS.md). The groups
are in groups_<data>.pl. From the repo root:

    W=examples/ptx_category_neighbours/width_groups.py
    python3 $W sizes --out sizes.jsonl     # CPU: cells, ops, code, compile times
    python3 $W check --out check.jsonl     # CPU: every category, simulator and SWI
    python3 $W gpu --out gpu.jsonl         # CUDA: every row checked, then timings
    python3 $W report sizes.jsonl check.jsonl gpu.jsonl

Four builds answer the same rows: ``one`` is a kernel for all, as run.py has it;
``padding`` has the padded tables only; ``widths`` the kernels only; ``groups`` both.
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import json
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
def gpu_job(data: str, pred: str, builds: Sequence[str], sizes_: Sequence[int], warmups: int, trials: int):
    """The child's work. ``want`` is what the op returns for each row of the
    largest batch, and ``edges`` the picked rows with theirs."""
    g = C.load(data)
    ref = g.reference(CAP)
    made = {b: make(g, b, pred) for b in builds}
    refused = {b: m for b, m in made.items() if isinstance(m, str)}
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
    return job, refused, {b: round(m.lower_s + m.emit_s, 2) for b, m in made.items()}


def gpu_stage(args) -> bool:
    if not args.dry_run and not (R.HAVE_TORCH and R.torch.cuda.is_available()):
        print("no CUDA device: --dry-run runs the simulator instead (slow)", file=sys.stderr)
        return False
    if args.out and Path(args.out).exists():
        print(f"{args.out} exists: gpu needs a new file", file=sys.stderr)
        return False
    at = N.commit()
    for data in args.data:
        for pred in args.preds:
            job, refused, prepared = gpu_job(data, pred, args.builds, args.R, args.warmups, args.trials)
            head = {"kind": "gpu", "data": data, "pred": pred, "commit": at, "refused": refused, "lower_emit_s": prepared,
                    "sha256": {k: N.digest(job[k]) for k in ("facts", "rows", "want", "builds")}}
            with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as fh:
                json.dump(job, fh)
            try:
                done = subprocess.run([sys.executable, str(Path(__file__).resolve()), "child", fh.name]
                                      + ["--dry-run"] * args.dry_run, capture_output=True, text=True, cwd=str(N.REPO),
                                      timeout=args.wall_cap_s, env=dict(os.environ, CUDA_CACHE_DISABLE="1"))
                found = [json.loads(l[7:]) for l in done.stdout.splitlines() if l.startswith("RESULT ")]
                res = found[0] if len(found) == 1 else {}
                error = None if done.returncode == 0 and res else f"exit {done.returncode}: {done.stderr[-1500:]}"
            except subprocess.TimeoutExpired:
                res, error = {}, f"over {args.wall_cap_s} s"
            finally:
                os.unlink(fh.name)
            N.emit({**head, "error": error, **res}, args.out)
            if error:
                print("stopped: the last process failed", file=sys.stderr)
                return False
    return True


class Build1:
    """A build in the child: how to run it, and what loading it took."""

    def __init__(self, spec: Dict[str, Any], facts: str, dev, sync) -> None:
        self.op = op = M.MethodChainOp(chain(spec["plan"], facts, spec["text"]))
        t = time.perf_counter()
        op.op._tables_on(dev)
        op.starts(R.torch.zeros((1, len(op.op.rp.head_inputs)), dtype=R.torch.int64, device=dev))
        sync()
        self.load = {"tables_s": round(time.perf_counter() - t, 4), "jit_s": []}
        for one in op.ops:
            t = time.perf_counter()
            if dev.type == "cuda":
                one._kernel(dev)
            else:
                on_arrays(one)
            self.load["jit_s"].append(round(time.perf_counter() - t, 3))
        # With one kernel, the op that never waits; with several, the sorted one.
        self.by_width = len(op.ops) > 1

    def __call__(self, x):
        if self.by_width:
            r = self.op.checked(x)
            return r["outputs"], r["bad"], r["status"]
        return self.op(x)

    def steps(self, x, sync) -> Dict[str, float]:
        """Milliseconds by step, each one waited for, so their sum is over the op's time."""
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


def child(path: str, dry_run: bool) -> int:
    """Check every row in every build, then time; nothing is timed after a wrong row."""
    torch = R.torch
    job = json.loads(Path(path).read_text())
    if not dry_run and not torch.cuda.is_available():
        print("no CUDA device", file=sys.stderr)
        return 2
    dev = torch.device("cpu") if dry_run else torch.device("cuda", torch.cuda.current_device())
    sync = (lambda: None) if dry_run else torch.cuda.synchronize
    res: Dict[str, Any] = {"device": "cpu (simulator)" if dry_run else torch.cuda.get_device_name(dev),
                           "torch": torch.__version__, "builds": {}}
    builds = {}
    for b, spec in job["builds"].items():
        builds[b] = Build1(spec, job["facts"], dev, sync)
        res["builds"][b] = {**builds[b].load, "ms": {}, "steps_ms": {}, "rows": {}}
    wrong = 0
    for rows, want in ((job["edges"], job["edges_want"]), (job["rows"], job["want"])):
        x = torch.tensor(rows, dtype=torch.int64, device=dev)
        for b, run in builds.items():
            o, bad, st = run(x)
            n = compare({"outputs": o.cpu(), "bad": bad.cpu(), "status": st.cpu()}, want)
            res["builds"][b]["checked"] = res["builds"][b].get("checked", 0) + len(rows)
            res["builds"][b]["wrong"] = res["builds"][b].get("wrong", 0) + n
            wrong += n
    if wrong:
        print("RESULT " + json.dumps(res), flush=True)
        return 3
    for size in job["R"]:
        host = torch.tensor(job["rows"][:size], dtype=torch.int64)
        x = host.to(dev)
        got = {b: {"device": [], "end_to_end": []} for b in builds}
        for run in builds.values():
            for _ in range(job["warmups"]):
                run(x)
        order = list(builds)
        for trial in range(job["trials"]):
            for b in order[trial % len(order):] + order[:trial % len(order)]:
                sync()
                t = time.perf_counter()
                builds[b](x)
                sync()
                got[b]["device"].append((time.perf_counter() - t) * 1e3)
                t = time.perf_counter()
                [v.cpu() for v in builds[b](host.to(dev))]
                got[b]["end_to_end"].append((time.perf_counter() - t) * 1e3)
        for b, run in builds.items():
            one = res["builds"][b]
            one["ms"][str(size)] = {k: [round(q, 4) for q in statistics.quantiles(v, n=4)] for k, v in got[b].items()}
            if run.by_width:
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
    timed = [r for r in recs if r["kind"] == "gpu"]
    if timed:
        print("\nMedian ms, device / end to end:\n\n| data | predicate | build | wrong | JIT s | batch | device / end to end | steps |\n"
              "|---|---|---|---|---|---:|---|---|")
    for r in timed:
        for b, one in r.get("builds", {}).items():
            for size, ms in one["ms"].items():
                steps = ", ".join(f"{k} {v:.2f}" for k, v in one["steps_ms"].get(size, {}).items())
                print(f"| {r['data']} | `{r['pred']}` | {b} | {one['wrong']} of {one['checked']:,} | "
                      f"{', '.join(map(str, one['jit_s']))} | {int(size):,} | {ms['device'][1]:.2f} / {ms['end_to_end'][1]:.2f} | {steps} |")
        if r["error"]:
            print(f"| {r['data']} | `{r['pred']}` | {r['error'].splitlines()[0]} | | | | | |")
    return True


def main() -> int:
    if sys.argv[1:2] == ["child"]:
        return child(sys.argv[2], "--dry-run" in sys.argv[3:])
    if sys.argv[1:2] == ["report"]:
        return 0 if report(sys.argv[2:]) else 1
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=("sizes", "check", "gpu"))
    names = lambda s: s.split(",")                                                        # noqa: E731
    ap.add_argument("--data", type=names, default=["wide_simplewiki", "wide_enwiki"])
    ap.add_argument("--preds", type=names, default=list(PREDS))
    ap.add_argument("--builds", type=names, default=list(BUILDS))
    ap.add_argument("--out")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--R", type=lambda s: [int(v) for v in s.split(",")], default=[16384, 262144])
    ap.add_argument("--warmups", type=int, default=3)
    ap.add_argument("--trials", type=int, default=15)
    ap.add_argument("--wall-cap-s", type=int, default=900)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    return 0 if {"sizes": sizes_stage, "check": check_stage, "gpu": gpu_stage}[args.stage](args) else 1


if __name__ == "__main__":
    sys.exit(main())
