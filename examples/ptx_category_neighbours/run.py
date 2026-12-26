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
import findall_trace as T  # noqa: E402
from unifyweaver.targets.wam_circuit_py import ptx_rows as R  # noqa: E402

# Each pair gives the same answers: with a list, and without or as one join.
PREDS = ("closest/3", "closest_agg/3", "related/3", "related_facts/3",
         "near/4", "near_join/4", "near3/8")
VARIANTS = ("real", "shuffled", "even")


def variant(g: C.Graph, which: str, cap: int) -> C.Graph:
    return {"real": lambda: g, "shuffled": lambda: C.shuffled(g),
            "even": lambda: C.even(g, cap)}[which]()


def rows_for(g: C.Graph, pred: str, count: Optional[int], seed: int = 0) -> List[List[int]]:
    """``count`` rows: categories, shuffled and repeated as needed, or pairs, of
    which every second one is two children of one parent. ``None``: every
    category once, or a pair for each."""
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
              for w in (2, ref.cap - 1, ref.cap, ref.cap + 1, max(size.values()))]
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
    keep = "\n".join(l for l in g.program(cap).splitlines() if not l.startswith(":-"))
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
            yield data, v, variant(g, v, args.cap)


# --------------------------------------------------------------------------
# check (CPU)
# --------------------------------------------------------------------------
def parity(g: C.Graph, cap: int, p: str, sim_budget: float) -> Dict[str, Any]:
    """Sizes of ``p``'s kernel, and its picked rows on the oracle and simulator."""
    ref, low = C.Reference(g, cap), lower(g, cap, [p])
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
              "links": len(g.links), "max_parents": g.max_parents, "max_children": max(g.size.values()),
              "coverage": C.coverage(g, args.cap), "quality": C.quality(g, args.cap)}, args.out)
        ref = C.Reference(g, args.cap)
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
def gpu_job(g: C.Graph, cap: int, exports: Dict[str, Any], sizes: Sequence[int],
            warmups: int, trials: int) -> Dict[str, Any]:
    """The child's work: predicates that take the same rows. ``every`` is every
    category (or a pair for each) and the picked rows, unknown IDs included."""
    ref, first = C.Reference(g, cap), next(iter(exports))
    every = rows_for(g, first, None) + [r for r in picked_rows(g, ref, first)
                                        if all(isinstance(x, int) for x in r)]
    return {"exports": exports, "every": every,
            "want": {p: [expect(g, ref, p, r) for r in every] for p in exports},
            "rows": rows_for(g, first, max(sizes)), "R": list(sizes),
            "warmups": warmups, "trials": trials}


def gpu_stage(args) -> bool:
    fine = True
    for data, v, g in graphs(args):
        low = lower(g, args.cap, args.preds.split(","))
        for group in (("closest/3", "closest_agg/3"), ("related/3", "related_facts/3"),
                      ("near/4", "near_join/4"), ("near3/8",)):
            group = [p for p in group if p in args.preds.split(",")]
            for p in [p for p in group if "refused" in low[p]]:
                emit({"kind": "refused", "data": data, "variant": v, "pred": p, **low[p]}, args.out)
            group = [p for p in group if "rp" in low[p]]
            if not group:
                continue
            job = gpu_job(g, args.cap, {p: low[p]["export"] for p in group}, args.R,
                          args.warmups, args.trials)
            with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as fh:
                json.dump(job, fh)
            t = time.perf_counter()
            try:
                done = subprocess.run([sys.executable, str(Path(__file__).resolve()), "child", fh.name],
                                      capture_output=True, text=True, cwd=str(REPO), timeout=args.wall_cap_s,
                                      env=dict(os.environ, CUDA_CACHE_DISABLE="1"))
                res = [json.loads(l[7:]) for l in done.stdout.splitlines() if l.startswith("RESULT ")]
                rec = res[0] if res else {"error": done.stderr[-1500:]}
            except subprocess.TimeoutExpired:
                rec = {"error": f"over {args.wall_cap_s} s"}
            finally:
                os.unlink(fh.name)
            for p in group:
                one = rec.get(p, {})
                wrong = one.get("wrong")
                fine &= wrong == 0
                emit({"kind": "gpu", "data": data, "variant": v, "cap": args.cap, "pred": p,
                      "device": rec.get("device"), "error": rec.get("error"),
                      "ir_ops": low[p]["ir_ops"], "child_s": round(time.perf_counter() - t, 1), **one},
                     args.out)
    return fine


def child(path: str) -> None:
    import torch
    job = json.loads(Path(path).read_text())
    cuda = torch.cuda.is_available()
    dev = torch.device("cuda", torch.cuda.current_device()) if cuda else torch.device("cpu")
    sync = torch.cuda.synchronize if cuda else (lambda: None)
    res: Dict[str, Any] = {"device": torch.cuda.get_device_name(dev) if cuda else "cpu (simulator)"}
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
        res[p] = {"jit_level": op.jit_opt_level, "jit_s": round(jit_s, 3), "tables_s": round(tables_s, 4)}
    # Every category first (a pair for each): the raw columns, `bad` and status.
    x = torch.tensor(job["every"], dtype=torch.int64, device=dev)
    for p, op in ops.items():
        outs, bad, status = (v.cpu().tolist() for v in op(x))
        res[p]["rows"] = len(outs)
        res[p]["wrong"] = sum(
            [R.STATUS_NAMES[int(s)], int(b), [int(v) for v in o]]
            != [w["status"], w["bad"], w["outputs"] or [0] * len(o)]
            for o, b, s, w in zip(outs, bad, status, job["want"][p]))
        res[p]["ms"] = {}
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
            res[p]["ms"][r] = {k: [round(q, 4) for q in statistics.quantiles(v, n=4)]
                               for k, v in got[p].items()}          # quartiles
    print("RESULT " + json.dumps(res), flush=True)


# --------------------------------------------------------------------------
# show, report
# --------------------------------------------------------------------------
def show(args) -> bool:
    g = C.load(args.data.split(",")[0])
    ids = {name: i for i, name in enumerate(g.names, 1)}
    known = [n for n in args.names if n in ids]
    for n in set(args.names) - set(known):
        print(f"{n}: not in {g.name}")
    if known:
        ref = C.Reference(g, args.cap)
        near3 = swi_all(g, args.cap, "near3/8", [[ids[n]] for n in known])["answers"]
        for n, (code, *flat) in zip(known, near3):
            if code == C.NONE:
                print(f"{n}: no parent with another child")
                continue
            p, w = ref.closest(ids[n], 2)
            print(f"{n}: closest shared parent {g.names[p - 1]} ({w} children)"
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
              "JIT s | wrong | " + " | ".join(f"{s:,}" for s in sizes) + " |\n|---|---|---|---:|---|---:|---|"
              + "---|" * len(sizes))
        for r in gpus:
            if "ms" not in r:
                print(f"| {r['data']} | {r['variant']} | `{r['pred']}` | {r['ir_ops']} | {r['error']} |")
                continue
            ms = " | ".join(f"{r['ms'][str(s)]['kernel'][1]:.3f} / {r['ms'][str(s)]['e2e'][1]:.3f}" for s in sizes)
            print(f"| {r['data']} | {r['variant']} | `{r['pred']}` | {r['ir_ops']} | {r['jit_level'] or 'default'} | "
                  f"{r['jit_s']} | {r['wrong']} of {r['rows']:,} | {ms} |")
    return True


def main(argv: Optional[Sequence[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["child"]:
        child(argv[1])
        return 0
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=("show", "check", "gpu", "report"))
    ap.add_argument("names", nargs="*", help="show: categories; report: JSON-lines files")
    ap.add_argument("--data", default="wide_enwiki", help="folders of data/benchmark, comma-separated")
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--preds", default=",".join(PREDS))
    ap.add_argument("--cap", type=int, default=32, help="most children of a parent whose children are searched")
    ap.add_argument("--R", type=lambda s: [int(x) for x in s.split(",")], default=[1024, 16384, 262144])
    ap.add_argument("--warmups", type=int, default=5)
    ap.add_argument("--trials", type=int, default=20)
    ap.add_argument("--wall-cap-s", type=float, default=900)
    ap.add_argument("--sim-budget", type=float, default=2e6, help="simulator instructions times rows")
    ap.add_argument("--jobs", type=int, default=4, help="check: predicates at a time")
    ap.add_argument("--out", help="append JSON lines here")
    args = ap.parse_args(argv)
    if args.stage == "report":
        return 0 if report(args.names) else 1
    return 0 if {"show": show, "check": check_stage, "gpu": gpu_stage}[args.stage](args) else 1


if __name__ == "__main__":
    raise SystemExit(main())
