#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Nearest neighbours of Wikipedia categories (see README.md). From the repo root:

    R=examples/ptx_category_neighbours/run.py
    python3 $R show Machine_learning Temperature     # answers, by name (SWI)
    python3 $R check --out check.jsonl               # CPU: sizes, SWI and simulator parity
    python3 $R gpu --out gpu.jsonl                   # CUDA: every answer, then timings
    python3 $R report check.jsonl gpu.jsonl          # Markdown tables
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import random
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path[:0] = [str(HERE), str(REPO / "src"), str(REPO / "benchmarks" / "ptx_findall_trace")]

import categories as C  # noqa: E402
import descendants as D  # noqa: E402
import findall_trace as T  # noqa: E402
from unifyweaver.targets.wam_circuit_py import ptx_rows as R  # noqa: E402

# Each pair gives the same answers: with a list, and without or as one join.
PREDS = ("closest/3", "closest_agg/3", "related/3", "related_facts/3",
         "near/4", "near_join/4", "near3/8")
# Timed together. With --by descendants, each control beside descendants.pl's form.
GROUPS = {"children": (("closest/3", "closest_agg/3"), ("related/3", "related_facts/3"),
                       ("near/4", "near_join/4"), ("near3/8",)),
          "descendants": (("closest/3", "closest_span/3"), ("near/4", "near_span/4"),
                          ("near3/8", "near3_span/8"))}
VARIANTS = ("real", "shuffled", "even")


def variant(g: C.Graph, which: str, cap: int) -> C.Graph:
    return {"real": lambda: g, "shuffled": lambda: C.shuffled(g),
            "even": lambda: C.even(g, cap)}[which]()


def rows_for(g: C.Graph, pred: str, count: Optional[int], seed: int = 0) -> List[List[int]]:
    """``count`` rows: categories, shuffled and repeated as needed, or pairs, of
    which every second one is two children of one parent. ``None``: every
    category once, or a pair for each. A renumbered graph gets the rows of the
    graph it renumbers, under the new IDs."""
    if g.source is not None:
        return [[g.relabel[x] for x in r] for r in rows_for(g.source, pred, count, seed)]
    rng = random.Random(seed)
    count = count or g.n
    xs: List[int] = []
    while len(xs) < count:
        one = list(range(1, g.n + 1))
        rng.shuffle(one)
        xs += one
    xs = xs[:count]
    if not pred.startswith("related"):
        return [[x] for x in xs]
    return [[x, rng.choice(g.down[rng.choice(g.up[x])]) if i % 2 and g.up.get(x)
             else rng.randint(1, g.n)] for i, x in enumerate(xs)]


def picked_rows(g: C.Graph, ref: C.Reference, pred: str, extra: int = 24) -> List[List[Any]]:
    """Rows for the simulator and the oracle: the category with most parents, one
    with a single parent, one with none, one that is an only child, closest
    shared parents of 2, CAP - 1, CAP, CAP + 1 and the most children, a tie for
    the closest, unknown IDs, and random ones."""
    xs = range(1, g.n + 1)
    close = {x: ref.closest(x, 2) for x in xs}
    size = {x: e[1] for x, e in close.items() if e}
    tied = lambda x: x in size and [g.size[p] for p in g.up[x]].count(size[x]) > 1  # noqa: E731
    tests = [lambda x: len(g.up.get(x, ())) == g.max_parents, lambda x: len(g.up.get(x, ())) == 1,
             lambda x: x not in g.up, lambda x: x in g.up and x not in size, tied]
    tests += [lambda x, w=w: size.get(x) == w
              for w in (2, ref.cap - 1, ref.cap, ref.cap + 1, max(size.values(), default=0))]
    tests += ref.edges()
    picks = [next((x for x in xs if t(x)), None) for t in tests]
    picks = list(dict.fromkeys(x for x in picks if x)) + random.Random(1).sample(xs, min(extra, g.n))
    if not pred.startswith("related"):
        return [[x] for x in picks] + [[0], [g.n + 1], [-1], [1.5]]
    out = [[x, y] for x in picks for y in [x, *(g.down[g.up[x][0]][:2] if x in g.up else [])]]
    return out[:3 * extra] + [[picks[0], g.n + 1], [0, 1], [1, 2]]


def swi_all(g: C.Graph, cap: int, pred: str, rows: Sequence[Sequence[int]]) -> Dict[str, Any]:
    """The author's clauses in plain SWI, with no compiler code: every row's
    outputs (None where it fails), and the seconds the calls took."""
    name, arity = pred.split("/")
    k = len(rows[0])
    keep = "\n".join(l for l in g.program(cap).splitlines() if not l.startswith(":-") or l.startswith(":- dynamic"))
    outs = [f"O{i}" for i in range(int(arity) - k)]
    ins = [f"I{i}" for i in range(k)]
    goal = f"{name}({', '.join(ins + outs)})"
    with tempfile.TemporaryDirectory() as d:
        src = Path(d) / "p.pl"
        src.write_text(":- style_check(-discontiguous).\n" + keep + "\n"
                       + g.facts(cap).replace(". ", ".\n") + "\n"
                       + "\n".join(f"row({', '.join(map(str, r))})." for r in rows) + f"""
answers(As) :- findall(A, ( row({', '.join(ins)}), ( {goal} -> A = [{', '.join(outs)}] ; A = none ) ), As).
main :- answers(_), statistics(cputime, T0), answers(As), statistics(cputime, T1),
    T is T1 - T0, print(T), nl, forall(member(A, As), ( print(A), nl )).
""", encoding="utf-8")
        done = subprocess.run(["swipl", "-q", "-g", "main", "-t", "halt", str(src)],
                              capture_output=True, text=True, check=True)
    first, *lines = done.stdout.splitlines()
    return {"seconds": float(first),
            "answers": [None if a == "none" else json.loads(a) for a in lines]}


def bad_input(g: C.Graph, row: Sequence[Any]) -> int:
    """The first head position that is no category, or 0."""
    return next((i for i, v in enumerate(row, 1) if v != int(v) or not 1 <= v <= g.n), 0)


def expect(g: C.Graph, ref: C.Reference, pred: str, row: Sequence[Any]) -> Dict[str, Any]:
    """A row's result as ``RowPredicate.run_cpu`` gives it."""
    bad = bad_input(g, row)
    want = None if bad else ref.want(pred, row)
    return {"status": "fail" if want is None and not bad else "ok", "bad": bad, "outputs": want}


def lower(g: C.Graph, cap: int, preds: Sequence[str]) -> Dict[str, Any]:
    """Each predicate's export and sizes, or the reason it was refused."""
    t = time.perf_counter()
    facts, text = g.facts(cap), g.program(cap)
    out: Dict[str, Any] = {"facts": facts, "text": text, "facts_s": round(time.perf_counter() - t, 3)}
    for p in preds:
        t = time.perf_counter()
        try:
            e = R.lower([], p, facts, program_text=text)
        except R.Refused as exc:
            out[p] = {"refused": str(exc)}
            continue
        t1 = time.perf_counter()
        rp = R.RowPredicate(e)
        out[p] = {"export": e, "rp": rp, "ir_ops": len(e["case"]["ops"]),
                  "ptx_instr": T.ptx_instructions(rp.ptx), "table_cells": len(rp.host_tables),
                  "lower_s": round(t1 - t, 2), "emit_s": round(time.perf_counter() - t1, 2)}
    return out


def emit(rec: Dict[str, Any], path: Optional[str]) -> None:
    line = json.dumps(rec)
    print(line, flush=True)
    if path:
        with open(path, "a") as fh:
            fh.write(line + "\n")


def graphs(args):
    """(data, variant, graph) for each one asked for."""
    for data in args.data.split(","):
        g = C.load(data)
        for v in args.variants.split(","):
            h = variant(g, v, args.cap)
            yield data, v, D.with_spans(h) if args.by == "descendants" else h


# --------------------------------------------------------------------------
# check (CPU)
# --------------------------------------------------------------------------
def parity(g: C.Graph, cap: int, p: str, sim_budget: float) -> Dict[str, Any]:
    """Sizes of ``p``'s kernel, and its picked rows on the oracle and simulator."""
    ref, low = g.reference(cap), lower(g, cap, [p])
    rec = {k: x for k, x in low[p].items() if k not in ("export", "rp")}
    if "rp" in low[p]:
        rows = picked_rows(g, ref, p)
        want = [expect(g, ref, p, r) for r in rows]
        some = rows[:max(12, int(sim_budget / rec["ptx_instr"]))]
        for k, got in (("oracle", R.oracle([], p, low["facts"], rows, program_text=low["text"])),
                       ("sim", low[p]["rp"].run_cpu(some))):
            rec[f"{k}_rows"], rec[f"{k}_wrong"] = len(got), sum(not T.same(a, b) for a, b in zip(got, want))
    return rec


def check_stage(args) -> bool:
    fine, preds = True, args.preds.split(",")
    for data, v, g in graphs(args):
        head = {"data": data, "variant": v, "cap": args.cap}
        emit({"kind": "graph", **head, "categories": g.n,
              "links": len(g.links), "max_parents": g.max_parents, "max_children": g.max_children,
              "coverage": C.coverage(g, args.cap),
              **({"quality": C.quality(g, args.cap)} if args.by == "children" else {})}, args.out)
        ref = g.reference(args.cap)
        with concurrent.futures.ThreadPoolExecutor(args.jobs) as pool:
            recs = list(pool.map(lambda p: parity(g, args.cap, p, args.sim_budget), preds))
        for p, rec in zip(preds, recs):                # plain SWI is timed, so one at a time
            every = rows_for(g, p, None)
            swi = swi_all(g, args.cap, p, every)
            rec["swi_s"], rec["swi_rows"] = round(swi["seconds"], 3), len(every)
            rec["swi_wrong"] = sum(a != ref.want(p, r) for a, r in zip(swi["answers"], every))
            fine &= not any(rec.get(f"{k}_wrong") for k in ("swi", "oracle", "sim"))
            emit({"kind": "check", **head, "pred": p, **rec}, args.out)
    return fine


# --------------------------------------------------------------------------
# gpu: a fresh process for each graph and pair of predicates
# --------------------------------------------------------------------------
def kernel_inputs(g: C.Graph, rows: Sequence[Sequence[int]]) -> List[List[float]]:
    """The rows as the op hands them to its kernel: 0 in place of an unknown ID."""
    return [[float(x) if 1 <= x <= g.n else 0.0 for x in r] for r in rows]


def simulated(rp: R.RowPredicate, kin: Sequence[float]) -> List[Any]:
    """[output columns with `bad`, status, first violation, its value] of one row."""
    vals, *rest = R.simulate_row(rp.prog, inputs=dict(zip(rp.kernel_inputs, kin)),
                                 outputs=rp.kernel_outputs, init=rp.init, tables=rp.host_tables)
    return [vals, *rest]


def launched(op, kins: Sequence[Sequence[float]], dev) -> List[List[Any]]:
    """The same from the kernel itself, before the op casts or masks anything,
    in buffers that start as junk, so a column that nothing wrote shows."""
    torch = R.torch
    if dev.type != "cuda":
        return [simulated(op.rp, k) for k in kins]
    n = len(kins)
    out = torch.full((n, len(op.rp.kernel_outputs)), float("nan"), device=dev)
    status, viol = (torch.full((n,), -7, dtype=torch.int32, device=dev) for _ in range(2))
    value = torch.full((n,), float("nan"), dtype=torch.float64, device=dev)
    op._kernel(dev).launch(torch.tensor(kins, dtype=torch.float32, device=dev), out, status, viol, value,
                           op._tables_on(dev), n, torch.cuda.current_stream(dev).cuda_stream)
    torch.cuda.synchronize()
    return [list(e) for e in zip(out.cpu().tolist(), status.cpu().tolist(),
                                 [v & 0xFFFFFFFF for v in viol.cpu().tolist()], value.cpu().tolist())]


def wrong_raw(got: Sequence[Sequence[Any]], sim: Sequence[Sequence[Any]],
              want: Sequence[Dict[str, Any]]) -> int:
    """Rows whose raw buffers are wrong: the first ones against the simulator's,
    all four of them; then every known category's against its answer."""
    bad = {i for i, (a, b) in enumerate(zip(got, sim)) if a != b}
    for i, (g, w) in enumerate(zip(got, want, strict=True)):
        if not w["bad"] and (g[1] != R.STATUS_CODES[w["status"]]
                             or w["status"] == "ok" and g[0] != [*w["outputs"], 0]):
            bad.add(i)
    return len(bad)


def gpu_job(g: C.Graph, cap: int, exports: Dict[str, Any], sizes: Sequence[int],
            warmups: int, trials: int) -> Dict[str, Any]:
    """The child's work: predicates that take the same rows. ``every`` is the
    picked rows, unknown IDs included, and every category (or a pair for each);
    ``raw`` is the simulator's buffers for the picked ones."""
    ref, first = g.reference(cap), next(iter(exports))
    picked = [r for r in picked_rows(g, ref, first) if all(isinstance(x, int) for x in r)]
    every = picked + rows_for(g, first, None)
    return {"exports": exports, "every": every,
            "raw": {p: [simulated(R.RowPredicate(e), kin) for kin in kernel_inputs(g, picked)]
                    for p, e in exports.items()}, "n": g.n,
            "want": {p: [expect(g, ref, p, r) for r in every] for p in exports},
            "rows": rows_for(g, first, max(sizes)), "R": list(sizes),
            "warmups": warmups, "trials": trials}


def digest(value: Any) -> str:
    text = value if isinstance(value, str) else json.dumps(value, sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()


def commit() -> str:
    """HEAD, with ``+`` when a tracked file differs from it."""
    git = lambda *a: subprocess.run(["git", *a], capture_output=True, text=True,  # noqa: E731
                                    cwd=str(REPO)).stdout.strip()
    return git("rev-parse", "HEAD") + ("+" if git("status", "--porcelain", "-uno") else "")


def run_job(job: Dict[str, Any], wall_cap_s: float, dry_run: bool = False) -> Dict[str, Any]:
    """The child's results, or ``error``: a bad exit, a missing predicate or a
    short count is one, whatever else the child printed."""
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as fh:
        json.dump(job, fh)
    try:
        done = subprocess.run([sys.executable, str(Path(__file__).resolve()), "child", fh.name]
                              + (["--dry-run"] if dry_run else []),
                              capture_output=True, text=True, cwd=str(REPO), timeout=wall_cap_s,
                              env=dict(os.environ, CUDA_CACHE_DISABLE="1"))
    except subprocess.TimeoutExpired:
        return {"error": f"over {wall_cap_s} s"}
    finally:
        os.unlink(fh.name)
    found = [json.loads(l[7:]) for l in done.stdout.splitlines() if l.startswith("RESULT ")]
    res = found[0] if len(found) == 1 else {}
    if done.returncode or not res:
        res["error"] = f"exit {done.returncode}: {done.stderr[-1500:]}"
    elif set(res["preds"]) != set(job["exports"]):
        res["error"] = f"results for {sorted(res['preds'])} only"
    elif any(one["rows"] != len(job["every"]) or one["raw_rows"] != len(job["every"]) or set(one["ms"]) != set(map(str, job["R"]))
             for one in res["preds"].values()):
        res["error"] = "rows or batch sizes missing"
    return res


def gpu_stage(args) -> bool:
    if not args.dry_run and not (R.HAVE_TORCH and R.torch.cuda.is_available()):
        print("no CUDA device: --dry-run runs the simulator instead (slow)", file=sys.stderr)
        return False
    fine, at = True, commit()
    for data, v, g in graphs(args):
        low = lower(g, args.cap, args.preds.split(","))
        for group in GROUPS[args.by]:
            group = [p for p in group if p in args.preds.split(",")]
            for p in [p for p in group if "refused" in low[p]]:
                emit({"kind": "refused", "data": data, "variant": v, "pred": p, **low[p]}, args.out)
            group = [p for p in group if "rp" in low[p]]
            if not group:
                continue
            job = gpu_job(g, args.cap, {p: low[p]["export"] for p in group}, args.R,
                          args.warmups, args.trials)
            t = time.perf_counter()
            rec = run_job(job, args.wall_cap_s, args.dry_run)
            wall = round(time.perf_counter() - t, 1)
            for p in group:
                one = rec.get("preds", {}).get(p, {})
                fine &= not rec.get("error") and one["wrong"] == one["raw_wrong"] == 0
                emit({"kind": "gpu", "data": data, "variant": v, "cap": args.cap, "pred": p,
                      "commit": at, "device": rec.get("device"), "error": rec.get("error"),
                      "sha256": {"program": digest(low["text"]), "facts": digest(low["facts"]),
                                 "checked_rows": digest(job["every"]), "timed_rows": digest(job["rows"]),
                                 "export": digest(low[p]["export"])},
                      "ir_ops": low[p]["ir_ops"], "child_s": wall, **one}, args.out)
    return fine


def child(path: str, dry_run: bool = False) -> int:
    """Load, check every row, then time; nothing is timed after a wrong row."""
    import torch
    job = json.loads(Path(path).read_text())
    cuda = not dry_run
    if cuda and not torch.cuda.is_available():
        print("no CUDA device", file=sys.stderr)
        return 2
    dev = torch.device("cuda", torch.cuda.current_device()) if cuda else torch.device("cpu")
    sync = torch.cuda.synchronize if cuda else (lambda: None)
    res: Dict[str, Any] = {"device": torch.cuda.get_device_name(dev) if cuda else "cpu (simulator)",
                           "torch": torch.__version__, "preds": {}}
    ops = {}
    for p, export in job["exports"].items():
        op = ops[p] = R.RowPredicateOp(export)
        t = time.perf_counter()
        op._tables_on(dev)
        sync()
        tables_s = time.perf_counter() - t
        t = time.perf_counter()
        if cuda:
            op._kernel(dev)
        jit_s = time.perf_counter() - t
        res["preds"][p] = {"jit_level": op.jit_opt_level, "jit_s": round(jit_s, 3), "tables_s": round(tables_s, 4)}
    # Every category first (a pair for each), twice: the kernel's own buffers, then
    # what the op makes of them, with 0 in every column of a row with no answer.
    kins = [[float(v) if 1 <= v <= job["n"] else 0.0 for v in row] for row in job["every"]]
    x = torch.tensor(job["every"], dtype=torch.int64, device=dev)
    for p, op in ops.items():
        got = [[o, b, s] for o, b, s in zip(*(v.cpu().tolist() for v in op(x)), strict=True)]
        want = [[w["outputs"] or [0] * op.rp.n_out, w["bad"], R.STATUS_CODES[w["status"]]]
                for w in job["want"][p]]
        one = res["preds"][p]
        one["rows"] = len(got)
        one["wrong"] = sum(a != b for a, b in zip(got, want, strict=True))
        raw = launched(op, kins, dev)
        one["raw_rows"], one["sim_rows"] = len(raw), len(job["raw"][p])
        one["raw_wrong"] = wrong_raw(raw, job["raw"][p], job["want"][p])       # 1.5 != 1
        one["ms"] = {}
    if any(one["wrong"] or one["raw_wrong"] for one in res["preds"].values()):
        print("RESULT " + json.dumps(res), flush=True)
        return 3
    names = list(ops)
    for r in job["R"]:
        host = torch.tensor(job["rows"][:r], dtype=torch.int64)
        x = host.to(dev)
        kin = x.to(torch.float32).contiguous()
        for p in names:
            for _ in range(job["warmups"]):
                ops[p](x)
                ops[p]._launch(kin)
        got = {p: {"kernel": [], "op": [], "e2e": []} for p in names}
        for trial in range(job["trials"]):
            for p in names if trial % 2 == 0 else names[::-1]:
                op = ops[p]
                got[p]["op"].append(T.timed(lambda: op(x), cuda))
                got[p]["kernel"].append(T.timed(lambda: op._launch(kin), cuda))
                sync()
                t = time.perf_counter()
                [v.cpu() for v in op(host.to(dev))]
                got[p]["e2e"].append((time.perf_counter() - t) * 1e3)
        for p in names:
            res["preds"][p]["ms"][str(r)] = {k: [round(q, 4) for q in statistics.quantiles(v, n=4)]
                                             for k, v in got[p].items()}          # quartiles
    print("RESULT " + json.dumps(res), flush=True)
    return 0


# --------------------------------------------------------------------------
# show, report
# --------------------------------------------------------------------------
def show(args) -> bool:
    g = C.load(args.data.split(",")[0])
    g = D.with_spans(g) if args.by == "descendants" else g
    ids = {name: i for i, name in enumerate(g.names, 1)}
    known = [n for n in args.names if n in ids]
    for n in set(args.names) - set(known):
        print(f"{n}: not in {g.name}")
    if known:
        ref, pred = g.reference(args.cap), "near3/8"
        if args.by == "descendants":
            ref, pred = ref.by_span, "near3_span/8"
        near3 = swi_all(g, args.cap, pred, [[ids[n]] for n in known])["answers"]
        for n, (code, *flat) in zip(known, near3):
            if code == C.NONE:
                print(f"{n}: no parent with another child")
                continue
            p, w = ref.closest(ids[n], 2)
            print(f"{n}: closest shared parent {g.names[p - 1]} ({w} children"
                  + (f", {g.span[p]:,} descendants)" if args.by == "descendants" else ")")
                  + (", over the cap: not searched" if code == C.TOO_WIDE else ""))
            for y, s in zip(flat[::2], flat[1::2]):
                if y:
                    print(f"    {g.names[y - 1]}  ({s / C.UNIT:.3f})")
    return True


def report(paths: Sequence[str]) -> bool:
    recs = [json.loads(l) for p in paths for l in Path(p).read_text().splitlines()]
    checks = [r for r in recs if r["kind"] == "check"]
    if checks:
        print("| data | links | predicate | IR ops | PTX instructions | lower s | wrong: SWI / oracle / simulator | "
              "SWI ms per 1,000 rows |\n|---|---|---|---:|---:|---:|---|---:|")
        for r in checks:
            wrong = " / ".join(f"{r[k + '_wrong']} of {r[k + '_rows']:,}" if k + "_rows" in r else "-"
                               for k in ("swi", "oracle", "sim"))
            print(f"| {r['data']} | {r['variant']} | `{r['pred']}` | {r.get('ir_ops', r.get('refused', ''))} | "
                  f"{r.get('ptx_instr', '-')} | {r.get('lower_s', '-')} | {wrong} | "
                  f"{1e6 * r['swi_s'] / r['swi_rows']:.1f} |")
    gpus = [r for r in recs if r["kind"] == "gpu"]
    if gpus:
        sizes = sorted({int(k) for r in gpus for k in r.get("ms", {})})
        print("\nMedian kernel / end-to-end ms by batch size:\n\n| data | links | predicate | IR ops | JIT level | "
              "JIT s | wrong: op / raw | " + " | ".join(f"{s:,}" for s in sizes) + " |\n|---|---|---|---:|---|---:|---|"
              + "---|" * len(sizes))
        for r in gpus:
            if r["error"]:
                print(f"| {r['data']} | {r['variant']} | `{r['pred']}` | {r['ir_ops']} | "
                      f"{r['error'].splitlines()[0]} |")
                continue
            ms = " | ".join(f"{r['ms'][str(s)]['kernel'][1]:.3f} / {r['ms'][str(s)]['e2e'][1]:.3f}" for s in sizes)
            print(f"| {r['data']} | {r['variant']} | `{r['pred']}` | {r['ir_ops']} | {r['jit_level'] or 'default'} | "
                  f"{r['jit_s']} | {r['wrong']} / {r['raw_wrong']} of {r['rows']:,} | {ms} |")
    return True


def main(argv: Optional[Sequence[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["child"]:
        return child(argv[1], "--dry-run" in argv[2:])
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=("show", "check", "gpu", "report"))
    ap.add_argument("names", nargs="*", help="show: categories; report: JSON-lines files")
    ap.add_argument("--data", default="wide_enwiki", help="folders of data/benchmark, comma-separated")
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--by", choices=tuple(GROUPS), default="children",
                    help="what makes a parent close; descendants adds the predicates of descendants.pl")
    ap.add_argument("--preds", help="comma-separated; default: all")
    ap.add_argument("--cap", type=int, default=32, help="most children of a parent whose children are searched")
    ap.add_argument("--R", type=lambda s: [int(x) for x in s.split(",")], default=[1024, 16384, 262144])
    ap.add_argument("--warmups", type=int, default=5)
    ap.add_argument("--trials", type=int, default=20)
    ap.add_argument("--dry-run", action="store_true", help="gpu: the simulator on the CPU, not a GPU")
    ap.add_argument("--wall-cap-s", type=float, default=900)
    ap.add_argument("--sim-budget", type=float, default=2e6, help="simulator instructions times rows")
    ap.add_argument("--jobs", type=int, default=4, help="check: predicates at a time")
    ap.add_argument("--out", help="append JSON lines here")
    args = ap.parse_args(argv)
    args.preds = args.preds or ",".join(p for group in GROUPS[args.by] for p in group)
    if args.stage == "report":
        return 0 if report(args.names) else 1
    return 0 if {"show": show, "check": check_stage, "gpu": gpu_stage}[args.stage](args) else 1


if __name__ == "__main__":
    raise SystemExit(main())
