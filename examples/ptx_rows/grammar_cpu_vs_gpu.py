#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""The grammar kernel on a CPU and on a GPU, and the text step on both.

    python3 examples/ptx_rows/grammar_cpu_vs_gpu.py            # with a GPU
    python3 examples/ptx_rows/grammar_cpu_vs_gpu.py --cpu      # without one

It needs swipl, a C compiler (GCC or Clang), NumPy and PyTorch. Two questions:

* how much does the GPU add on the same computer? ``c_rows.py`` prints the
  same instruction list as C, several sentences at a time, for 1 thread and
  for ``--threads``;
* what does the text step cost when it is array steps too (``grammar_text.py``)
  and not Prolog?

Answers first, stopping at the first that is wrong. The sentences are those of
the ordinary word table, their further parses and the odd rows of
``gpu_check_grammar.py``:

1. the C kernels, on one thread and on all of them, give the simulator's
   raw outputs and status, and the function around them its answers;
2. the GPU kernels do too, into buffers full of junk, with every status, check
   and error value looked at (``Raw``), and so does the PyTorch op;
3. the text step gives ``grammar_chart_encode/3``'s rows on each device, and
   text to numeric answers gives the simulator's answers. A small mix of
   ASCII and other text is among it;
4. a number that is no word is reported by its position on both sides;
5. who did what, read from the numbers as columns (``grammar_facts.py``): every
   parse has G1's facts, and both devices give the same columns.

Then times, medians of 7 rounds with the steps taking turns:

* **kernel**: rows packed for the CPU, or already on the card. Nothing else;
* **rows to answers**: from a host array of rows to host arrays of outputs,
  word-number checks and statuses, so with packing and unpacking, or both
  transfers;
* **text to answers**: the same from a list of Python strings. It includes
  joining the texts and, on the GPU, the upload and the waits for the number
  of words;
* **text to facts**: from the strings to the columns of every parse in host
  memory, for the usual mix, where 1 sentence in 25 has a parse, and for a
  batch where all of them do. It includes the second launch for further
  parses and the copies, and leaves out setup and Prolog terms.
  **answers to facts** is the lookups alone, for one row per sentence (K = 0)
  that is already on the device: not every parse.

SWI's CPU time on this computer for the same texts is reported too: its own
parse, ``encode`` and ``decode``. No step here builds a Prolog tree except
that ``decode``.

``--out FILE`` keeps the numbers as JSON, with hashes of the inputs, exports,
PTX and C, the compiler, the threads that took part and the compile times.
``--every N`` takes every Nth sentence, for a quick run.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
from dataclasses import fields
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import gpu_check_grammar as C  # noqa: E402  (also sets the paths below)
from wam_circuit_py import grammar_chart as G  # noqa: E402
from wam_circuit_py.c_rows import CRows  # noqa: E402
from wam_circuit_py.grammar_facts import FactReader, Facts, facts_of  # noqa: E402
from wam_circuit_py.grammar_text import TextEncoder  # noqa: E402
from wam_circuit_py.ptx_batch_sim import simulate_rows  # noqa: E402
from wam_circuit_py.ptx_codegen import ROW_OK  # noqa: E402

MIXED = ["the cat ran", "the caf\u00e9 ran.", "cafe\u0301 cat", "the\u00a0cat\u2003chased the dog",
         "The CAT chased the dogs.", "\u0130 cat", "the dog\u2019s cat", "\u200dcat", "", "."]


def columns(facts) -> list:
    return [getattr(facts, c.name) for c in fields(facts)]


def text_of(*command) -> str:
    done = subprocess.run(command, capture_output=True, text=True, cwd=str(C.REPO_ROOT))
    return done.stdout.strip()


def cpu_name() -> str:
    try:
        return re.search(r"model name\s*:\s*(.+)", Path("/proc/cpuinfo").read_text())[1]
    except (OSError, TypeError):
        return platform.processor()


class OnCPU:
    """The C kernel, from rows to what the PyTorch op gives."""

    def __init__(self, chart, pool, threads):
        rp = chart.rp
        self.ids, self.pool, self.threads = rp.ids, pool, threads
        self.c = CRows(rp.prog, inputs=rp.kernel_inputs, outputs=rp.kernel_outputs, init=rp.init,
                       tables=rp.host_tables)

    def __call__(self, rows, threads=None):
        k = threads or self.threads
        words = rows[:, 2:]
        wrong = (words < 1) | (words > self.ids)
        bad = np.where(wrong.any(axis=1), wrong.argmax(axis=1) + 3, 0)
        out, status = self.c.run(rows, self.pool if k > 1 else None, k)
        out = G.whole_numbers(out[:, :-1])
        status = np.where(bad != 0, ROW_OK, status)
        out[(bad != 0) | (status != ROW_OK)] = 0
        return out, bad, status


def raw_same(chart, kernel, rows, pool, threads) -> None:
    """Every raw output, the last column too, and every status."""
    rp = chart.rp
    x = rows.astype(np.float32)
    out, status = kernel.run(x, pool if threads > 1 else None, threads)
    for at in range(0, len(x), 4096):
        want, want_status, _ = simulate_rows(
            rp.prog, inputs=rp.kernel_inputs, rows=x[at:at + 4096], outputs=rp.kernel_outputs,
            init=rp.init, tables=rp.host_tables)
        C.same(out[at:at + 4096], want, f"the C kernel's raw outputs, {threads} threads")
        C.same(status[at:at + 4096], want_status, f"the C kernel's status, {threads} threads")


def no_word(run, chart, rows, what) -> None:
    """Numbers that are no word: named by position, and no answer given."""
    wrong = rows[:4].copy()
    wrong[range(4), [2, 9, 17, 5]] = [0, 129, -7, 2 ** 40]
    mixed = np.concatenate([rows[:4], wrong])
    out, bad, status = (np.asarray(a) for a in run(mixed))
    C.same(bad, [0] * 4 + [3, 10, 18, 6], f"{what}: a number that is no word")
    C.need(not status.any() and not out[4:].any(), f"{what}: an answer for a number that is no word")
    C.same(out[:4], chart.run_cpu(rows[:4])[0], f"{what}: the rows beside them")


def clean(answer, want, what) -> None:
    out, bad, status = (np.asarray(a) for a in answer)
    C.need(not bad.any() and not status.any(), f"{what}: a row is not ok")
    C.same(out, want, what)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--threads", type=int, default=len(os.sched_getaffinity(0)))
    ap.add_argument("--batches", nargs="+", type=int, default=list(C.BATCHES))
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--out")
    args = ap.parse_args()
    if not args.cpu and not torch.cuda.is_available():
        print("no CUDA device")
        return 2
    import test_grammar_chart as T

    gpu, here = not args.cpu, torch.device("cpu")
    dev = torch.device("cuda:0") if gpu else here
    pool = cf.ThreadPoolExecutor(args.threads)
    sets = T.input_sets(T.load_cases())
    texts = [t for name in ("brute force", "shapes and splices") for _, some in sets[name]
             for t in some][::args.every]
    texts = [texts[i] for i in np.random.default_rng(7).permutation(len(texts))]
    said = [json.loads(t) for t in texts]
    swi = {"sentences": len(texts)}
    coded = G._swipl("encode", {"inputs": texts, "options": "[]"})
    swi["encode_s"] = coded["seconds"]
    mix = np.concatenate([np.zeros((len(texts), 1), np.int64), np.array(coded["rows"])], 1)

    # -- the answers -------------------------------------------------------
    charts = {name: G.GrammarChart(options=options) for name, options in C.KERNELS.items()}
    full = charts["counts and parse K"]
    trees = full.run_cpu(mix)[0][:, 2]
    asked = np.repeat(np.arange(len(mix)), np.maximum(trees - 1, 0))
    more = mix[asked].copy()
    more[:, 0] = [k for t in trees.tolist() for k in range(1, t)]
    checked = np.concatenate([mix, more, C.edge_rows(full, mix, 400)])
    on_cpu, kernels, wants = {}, {}, {}
    for name, chart in charts.items():
        want, bad, status = chart.run_cpu(checked)
        C.need(not bad.any() and not status.any(), "the simulator: a row is not ok")
        wants[name] = want
        on_cpu[name] = OnCPU(chart, pool, args.threads)
        for k in sorted({1, args.threads}):
            raw_same(chart, on_cpu[name].c, checked, pool, k)
            no_word(lambda rows: on_cpu[name](rows, k), chart, mix, f"{name}: the C kernel")
            clean(on_cpu[name](checked, k), want, f"{name}: the C kernel, {k} threads")
        rp, c = chart.rp, on_cpu[name].c
        kernels[name] = {"export_sha256": C.sha(json.dumps(chart.export, sort_keys=True)),
                         "ptx_sha256": C.sha(chart.ptx), "c_sha256": c.sha256, "lanes": c.lanes,
                         "compiler": c.compiler, "c_compile_s": round(c.compile_s, 3)}
        if gpu:
            began = time.perf_counter()
            chart.op._kernel(dev)
            kernels[name].update(gpu_load_s=round(time.perf_counter() - began, 3),
                                 jit_opt_level=chart.op.jit_opt_level)
            clean(C.Raw(chart, dev)(checked), want, f"{name}: the GPU kernel")
            clean(chart.run_torch(dev)(checked), want, f"{name}: the op on the GPU")
            no_word(chart.run_torch(dev), chart, mix, f"{name}: the op on the GPU")
    print(f"PASS 1{', 2' * gpu} and 4 the kernels give the simulator's answers on {len(checked)} rows",
          flush=True)
    encoders = {"CPU": TextEncoder(full.export, device=here)}
    if gpu:
        encoders["GPU"] = TextEncoder(full.export, device=dev)

    def answers_of(where, chart_name, sentences):
        rows = encoders[where](sentences)
        if where == "GPU":
            return tuple(t.cpu().numpy() for t in charts[chart_name].op(rows))
        return on_cpu[chart_name](rows.numpy())

    mixed = np.array(G.encode([G.quoted(t) for t in MIXED]))
    mixed = np.concatenate([np.zeros((len(mixed), 1), np.int64), mixed], 1)
    for where, encoder in encoders.items():
        C.same(encoder(said).cpu(), mix, f"the text step on the {where}")
        C.same(encoder(MIXED).cpu(), mixed, f"the text step on the {where}, mixed text")
        for name, chart in charts.items():
            clean(answers_of(where, name, MIXED), chart.run_cpu(mixed)[0],
                  f"{name}: mixed text to answers on the {where}")
        for name in charts:
            clean(answers_of(where, name, said), wants[name][:len(mix)],
                  f"{name}: text to answers on the {where}")
    print(f"PASS 3 text to rows and to answers for {len(texts)} sentences", flush=True)

    # Who did what. The second batch has a parse in every sentence.
    options = C.KERNELS["counts and parse K"]
    readings = T.many_readings(20000)[::args.every]
    codes = G.encode([G.quoted(t) for t in readings], options)
    found = full.parse_all(codes, on_cpu["counts and parse K"])
    mine = full.parse_all(coded["rows"], on_cpu["counts and parse K"])
    parsing = [(t, a) for t, a in [*zip(said, mine), *zip(readings, found)] if a[0][2]]
    parsing = [parsing[i] for i in np.random.default_rng(8).permutation(len(parsing))]
    parsing_texts = [t for t, _ in parsing]
    on_c = lambda x: tuple(torch.from_numpy(np.asarray(a, np.int64))  # noqa: E731
                           for a in on_cpu["counts and parse K"](x.numpy()))
    readers = {where: FactReader(full.export, options, device=e.device) for where, e in encoders.items()}

    def facts_in(where, sentences):
        rows = encoders[where](sentences)
        _, facts = readers[where].every_parse(full, rows, on_c if where == "CPU" else None)
        return [c.cpu() for c in columns(facts)]

    theirs = facts_of([G.quoted(t) for t in parsing_texts], [a for _, a in parsing], options)
    theirs = [facts for some in theirs for facts in some]
    for name, sentences in (("every sentence parses", parsing_texts), ("usual mix", said)):
        first = facts_in("CPU", sentences)
        if name == "every sentence parses":
            got = readers["CPU"].terms(Facts(*first))
            C.need(len(got) == len(theirs) and
                   all(sorted(a, key=repr) == sorted(b, key=repr) for a, b in zip(got, theirs)),
                   "a parse's facts differ from G1's")
        if gpu:
            for mine_, other in zip(first, facts_in("GPU", sentences)):
                C.same(other, mine_, f"{name}: the columns on the GPU")
    print(f"PASS 5 G1's facts for {len(theirs)} parses of {len(parsing)} sentences", flush=True)
    swi_parsing = G.compare([G.quoted(t) for t in parsing_texts], [a for _, a in parsing], options)
    C.need(not swi_parsing["wrong"], "whole results differ from SWI's")

    answers = mine
    done = G.compare(texts, answers)
    C.need(not done["wrong"], f"whole results differ from SWI's: {done['wrong'][:1]}")
    swi.update(parse_s=done["swi_seconds"], decode_s=done["decode_seconds"],
               sentences_that_parse=int((trees > 0).sum()),
               batch_that_parses={"sentences": len(parsing), "parses": len(theirs),
                                  "parse_s": swi_parsing["swi_seconds"],
                                  "decode_s": swi_parsing["decode_seconds"]})
    print("SWI on this computer, CPU seconds: " + ", ".join(f"{k} {v:.2f}" for k, v in swi.items()
                                                        if k.endswith("_s")))
    report = {"commit": text_of("git", "rev-parse", "HEAD"),
              "changed_files": text_of("git", "status", "--porcelain", "--untracked-files=no"),
              "inputs_sha256": hashlib.sha256("\n".join(texts).encode()).hexdigest(),
              "checked_rows_sha256": hashlib.sha256(checked.tobytes()).hexdigest(),
              "rows_checked": len(checked), "every": args.every,
              "cpu": cpu_name(), "threads_allowed": args.threads,
              "compiler_version": text_of(on_cpu["counts only"].c.compiler[0], "--version").split("\n")[0],
              "torch": torch.__version__, "torch_threads": torch.get_num_threads(),
              "swipl": text_of("swipl", "--version"), "gpu": None, "kernels": kernels,
              "swi": swi, "threads_used": {}, "ms": {}}
    if gpu:
        smi = shutil.which("nvidia-smi") or "/usr/lib/wsl/lib/nvidia-smi"
        report.update(gpu=torch.cuda.get_device_name(dev), cuda=torch.version.cuda,
                      driver=text_of(smi, "--query-gpu=driver_version", "--format=csv,noheader")
                      if Path(smi).exists() else "unknown")

    # -- the times ---------------------------------------------------------
    for n in args.batches:
        rows, some = np.resize(mix, (n, mix.shape[1])), (said * (n // len(said) + 1))[:n]
        host = torch.from_numpy(rows)
        cell = report["ms"][n] = {}
        for name, chart in charts.items():
            mine, op = on_cpu[name], chart.op if gpu else None
            x = mine.c.pack(rows)
            out, status = mine.c.buffers(len(x))
            steps = {}
            for k in sorted({1, args.threads}):
                who = f"CPU, {k} thread{'s' * (k > 1)}"
                turn = pool if k > 1 else None
                report["threads_used"][f"{n} sentences, {k} parts"] = mine.c.launch(x, out, status, turn, k)
                steps[f"kernel: {who}"] = (
                    C.host_ms, lambda k=k, turn=turn: mine.c.launch(x, out, status, turn, k))
                steps[f"rows to answers: {who}"] = (C.host_ms, lambda k=k: mine(rows, k))
            steps["text to answers: CPU"] = (C.host_ms, lambda: answers_of("CPU", name, some))
            if gpu:
                raw, on_card = C.Raw(chart, dev, most=n), host.to(dev).to(torch.float32)
                steps["kernel: GPU"] = (C.device_ms, lambda: raw.launch(on_card))
                steps["rows to answers: GPU"] = (
                    C.host_ms, lambda: [t.cpu() for t in op(host.to(dev))])
                steps["text to answers: GPU"] = (C.host_ms, lambda: answers_of("GPU", name, some))
            cell[name] = C.median_of(dict(sorted(steps.items())), dev, C.ROUNDS, 0.5)
        cell["text alone"] = C.median_of(
            {f"text to rows: {where}": (C.host_ms, lambda e=e: e(some)) for where, e in encoders.items()},
            dev, C.ROUNDS, 0.5)
        for name, sentences in (("usual mix", said), ("every sentence parses", parsing_texts)):
            batch = (sentences * (n // len(sentences) + 1))[:n]
            steps = {}
            for where, reader in readers.items():
                x = encoders[where](batch)
                numbers = (on_c if where == "CPU" else full.op)(x)[0]
                steps[f"text to facts: {where}"] = (C.host_ms, lambda w=where: facts_in(w, batch))
                steps[f"answers to facts: {where}"] = (
                    C.device_ms if where == "GPU" else C.host_ms,
                    lambda r=reader, x=x, a=numbers: r(x, a))
            cell[name] = C.median_of(steps, dev, C.ROUNDS, 0.5)
        print(f"{n} sentences (median ms)")
        for group, took in cell.items():
            for step, t in took.items():
                print(f"  {group:20s} {step:36s} {t[0]:10.3f}")
        sys.stdout.flush()
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=1) + "\n")
    print("GRAMMAR_CPU_VS_GPU answers PASS")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except C.Wrong as e:
        print(f"FAIL {e}")
        sys.exit(1)
