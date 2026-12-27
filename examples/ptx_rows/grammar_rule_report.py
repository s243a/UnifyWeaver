#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""What each rule of the bounded grammar costs, and what goes wrong without it.

    python3 examples/ptx_rows/grammar_rule_report.py           # size and answers
    python3 examples/ptx_rows/grammar_rule_report.py --gpu     # and times on the card

It compiles the grammar once for each sentence pattern and refused construction
left out (``without([Name])``), once without all refusals, and once without
those refusals that changed no answer by themselves. Then it holds each smaller
grammar's answers against the full one's. ``--also a,b`` adds a set of names. The sentences are the made-up
ones of ``tests/test_grammar_chart.py`` for the ordinary word table, so the
numbers say which *kinds* of sentence a rule matters for, not how often such
sentences turn up in real text.

For each sentence whose answer changes:

* **lost**: the full grammar answers it (``complete``, with a parse), the
  smaller one doesn't, and its status says so;
* **reading missing**: both answer, but the smaller one has fewer parses.
  Nothing in its answer says that one is gone;
* **wrongly answered**: the full grammar refuses it or knows that its list is
  cut, and the smaller one calls its parses complete. Nothing says so here
  either;
* **other reason**: neither answers, and the reason given changes.

The two silent kinds are the ones to look at before a rule is dropped.
``tests/test_grammar_chart.py`` holds the smaller kernels against SWI-Prolog
with the same rules left out; here only the kernels are compared.

``--gpu`` checks each kernel's answers on the card, then gives its load time,
registers, local memory per thread, and the median, least and most of 7 launches
of ``--batch`` sentences, kernels taking turns. It has not run on a card yet.
"""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_CACHE_DISABLE", "1")        # so that a load is a real one

import argparse  # noqa: E402
import concurrent.futures as cf  # noqa: E402
import json  # noqa: E402
import multiprocessing  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))

import gpu_check_grammar as C  # noqa: E402  (also sets the paths below)
from wam_circuit_py import grammar_chart as G  # noqa: E402

COMPLETE, TOO_MANY = "complete", "incomplete(cap(parses))"
KINDS = ("lost", "reading missing", "wrongly answered", "other reason")


def options_of(left_out, parse) -> str:
    return f"[without([{', '.join(left_out)}]), parse({str(parse).lower()})]"


def compiled(left_out):
    """Exports with and without parse K, and the refusals' names by clause."""
    return ([G.lower(options_of(left_out, parse)) for parse in (False, True)],
            G.rule_names(options_of(left_out, False))[1])


def answers_of(job):
    export, rows = job
    out, bad, status = G.GrammarChart(export).run_cpu(rows)
    C.need(not bad.any() and not status.any(), "a row is not ok")
    return out


def changes(code, names, full, some):
    """``{kind: which rows}`` for two grammars' answers. ``code`` gives the
    number of a status, and ``names`` each grammar's refusals by clause."""
    f, s = full.T, some.T
    trees, refused = 2, 4
    answered = [(a[0] == code[COMPLETE]) & (a[trees] > 0) for a in (f, s)]
    cut = f[0] == code[TOO_MANY]
    named = [np.array(["", *n])[a[refused]] for n, a in zip(names, (f, s))]
    fewer = s[trees] < f[trees]
    C.need((s[trees] <= f[trees]).all(), "a smaller grammar has a parse that the full one lacks")
    return {
        "lost": answered[0] & ~answered[1],
        "reading missing": answered[1] & fewer & (answered[0] | cut),
        "wrongly answered": answered[1] & ~answered[0] & ~(cut & fewer),
        "other reason": ~answered[0] & ~answered[1] & ((f[0] != s[0]) | (named[0] != named[1])),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", action="store_true")
    ap.add_argument("--cpu", action="store_true", help="--gpu's own steps on CPU tensors: two grammars, one launch")
    ap.add_argument("--batch", type=int, default=262144)
    ap.add_argument("--every", type=int, default=1, help="take every Nth sentence")
    ap.add_argument("--examples", type=int, default=3)
    ap.add_argument("--also", action="append", default=[], metavar="NAMES")
    ap.add_argument("--out")
    args = ap.parse_args()
    import test_grammar_chart as T

    sets = T.input_sets(T.load_cases())
    texts = sorted({t for name in ("brute force", "shapes and splices") for _, some in sets[name]
                    for t in some} | {G.quoted(s) for s in T.many_readings(20000)})[::args.every]
    patterns, refusals = G.rule_names()
    export = G.lower(options_of((), False))
    rows = G.GrammarChart(export).rows(G.encode(texts))[1]
    code = dict(export["statuses"])
    made, out, report = {}, {}, {"sentences": len(texts), "without": {}}
    processes = cf.ProcessPoolExecutor(min(4, os.cpu_count() or 1),
                                       mp_context=multiprocessing.get_context("spawn"))

    def add(choices):
        with cf.ThreadPoolExecutor(4) as pool:
            made.update(zip(choices, pool.map(compiled, choices)))
        out.update(zip(choices, processes.map(answers_of, [(made[c][0][0], rows) for c in choices])))
        for c in choices:
            cell = {"operations": dict(zip(("counts", "parse K"),
                                           [len(e["case"]["ops"]) for e in made[c][0]]))}
            if not c:
                full = out[c]
                report["full"] = dict(cell, answered=int(((full[:, 0] == code[COMPLETE])
                                                          & (full[:, 2] > 0)).sum()))
                continue
            found = changes(code, (made[()][1], made[c][1]), out[()], out[c])
            cell.update({k: int(m.sum()) for k, m in found.items()}, examples={})
            for k, m in found.items():
                at = np.flatnonzero(m)
                pick = at[np.linspace(0, len(at) - 1, min(args.examples, len(at))).astype(int)]
                cell["examples"][k] = [json.loads(texts[i]) for i in pick]
            report["without"][", ".join(c)] = cell

    single = [(n,) for n in dict.fromkeys(refusals)]
    add([(), *((n,) for n in patterns), *single, ("refusals",)])
    silent = ("lost", "reading missing", "wrongly answered")
    spare = tuple(c[0] for c in single if not any(report["without"][c[0]][k] for k in silent))
    more = [c for c in (spare, *(tuple(a.replace(" ", "").split(",")) for a in args.also))
            if c and c not in made]
    add(more)
    processes.shutdown()
    size = report["full"]["operations"]
    print(f"{len(texts)} made-up sentences, {report['full']['answered']} with a complete answer. Full "
          f"kernel: {size['counts']} operations for the counts, {size['parse K']} with parse K.\n")
    print("| Left out | Counts | With parse K | " + " | ".join(k.capitalize() for k in KINDS) + " |")
    print("|---|" + "---:|" * (2 + len(KINDS)))
    for name, cell in report["without"].items():
        less = [100 * (1 - cell["operations"][k] / size[k]) for k in size]
        print(f"| {name} | -{less[0]:.1f}% | -{less[1]:.1f}% | "
              + " | ".join(f"{cell[k]:,}" for k in KINDS) + " |")
    print()
    for name, cell in report["without"].items():
        for kind in ("reading missing", "wrongly answered"):
            for text in cell["examples"][kind]:
                print(f"without {name}, {kind}: {text}")
    if args.gpu or args.cpu:
        dev = C.torch.device("cuda:0" if args.gpu else "cpu")
        some = made if args.gpu else dict(list(made.items())[:2])
        report["times"] = timed(some, rows, args.batch, dev)
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=1) + "\n")
    print("GRAMMAR_RULE_REPORT done")
    return 0


def timed(made, rows, n, dev):
    """Load time, size on the card and launch time of every kernel, answers checked."""
    steps, cells = {}, {}
    x = C.torch.tensor(np.resize(rows, (n, rows.shape[1])), device=dev)
    checked = rows[::7]
    C.sync(dev)
    for c, (exports, _) in made.items():
        for which, export in zip(("counts", "parse K"), exports):
            chart = G.GrammarChart(export)
            name = f"{which} without {', '.join(c)}" if c else f"{which}, full"
            cell = cells[name] = {"jit_opt_level": chart.op.jit_opt_level}
            if dev.type == "cuda":
                began = time.perf_counter()
                kernel = chart.op._kernel(dev)
                cell["load_s"] = round(time.perf_counter() - began, 3)
                attr = kernel.cu.CUfunction_attribute
                for what, k in (("registers", attr.CU_FUNC_ATTRIBUTE_NUM_REGS),
                                ("local_bytes_per_thread", attr.CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES)):
                    cell[what] = int(kernel._check(kernel.cu.cuFuncGetAttribute(k, kernel.fn)))
                C.same(C.Raw(chart, dev, most=len(checked))(checked)[0],
                       chart.run_cpu(checked)[0], f"{name}: the answers on the card")
            steps[name] = (C.device_ms, lambda op=chart.op: op(x))
    rounds, warm = (7, 0.5) if dev.type == "cuda" else (1, 0)
    for name, took in C.median_of(steps, dev, rounds, warm).items():
        cells[name]["ms"] = took
        print(f"{name}: {n} sentences in {took[0]:.2f} ms, {cells[name]}")
    return {"device": C.torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu tensors",
            "batch": n, "kernels": cells}


if __name__ == "__main__":
    try:
        sys.exit(main())
    except C.Wrong as e:
        print(f"FAIL {e}")
        sys.exit(1)
