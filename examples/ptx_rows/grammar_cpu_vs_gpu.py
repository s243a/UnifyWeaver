#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""The grammar kernel on a CPU and on a GPU, and the text step on both.

    python3 examples/ptx_rows/grammar_cpu_vs_gpu.py            # with a GPU
    python3 examples/ptx_rows/grammar_cpu_vs_gpu.py --cpu      # without one

It needs swipl, a C compiler (GCC or Clang), NumPy and PyTorch. Two questions:

* how much of the kernel's speed is the GPU? ``c_rows.py`` prints the same
  instruction list as C, several sentences at a time, and it runs on 1 thread and
  up to ``--threads`` of them;
* what does the text step cost when it is array steps too (``grammar_text.py``)
  and not Prolog?

Answers first: the C kernels against the simulator, every output and status of
every sentence of the ordinary word table, its further parses and the odd rows
of the GPU check; and the text step's rows against ``grammar_chart_encode/3``.
Then times: medians of 7 rounds, the steps taking turns. ``--out FILE`` keeps
the numbers as JSON.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import gpu_check_grammar as C  # noqa: E402  (also sets the paths below)
from wam_circuit_py import grammar_chart as G  # noqa: E402
from wam_circuit_py.c_rows import CRows  # noqa: E402
from wam_circuit_py.grammar_text import TextEncoder  # noqa: E402
from wam_circuit_py.ptx_batch_sim import simulate_rows  # noqa: E402


def c_kernel(chart, **kw):
    rp = chart.rp
    return CRows(rp.prog, inputs=rp.kernel_inputs, outputs=rp.kernel_outputs, init=rp.init,
                 tables=rp.host_tables, **kw)


def check_c(chart, kernel, rows) -> None:
    rp = chart.rp
    for at in range(0, len(rows), 4096):
        part = rows[at:at + 4096].astype(np.float32)
        want, status, _ = simulate_rows(rp.prog, inputs=rp.kernel_inputs, rows=part,
                                        outputs=rp.kernel_outputs, init=rp.init,
                                        tables=rp.host_tables)
        got, got_status = kernel.run(part)
        C.same(got, want, "the C kernel's outputs")
        C.same(got_status, status, "the C kernel's status")


def cpu_name() -> str:
    try:
        return re.search(r"model name\s*:\s*(.+)", Path("/proc/cpuinfo").read_text())[1]
    except (OSError, TypeError):
        return platform.processor()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--threads", type=int, default=len(os.sched_getaffinity(0)))
    ap.add_argument("--batches", nargs="+", type=int, default=list(C.BATCHES))
    ap.add_argument("--out")
    args = ap.parse_args()
    if not args.cpu and not torch.cuda.is_available():
        print("no CUDA device")
        return 2
    import test_grammar_chart as T

    dev = torch.device("cpu" if args.cpu else "cuda:0")
    here = torch.device("cpu")
    sets = T.input_sets(T.load_cases())
    texts = [t for name in ("brute force", "shapes and splices") for _, some in sets[name]
             for t in some]
    sentences = [json.loads(t) for t in texts]
    codes = np.array(G.encode(texts))
    encoders = {}
    for name, d in {"CPU": here, "GPU": dev}.items():
        if name == "CPU" or dev.type == "cuda":
            encoders[name] = TextEncoder(G.lower(), device=d)
            C.same(encoders[name](sentences).cpu()[:, 1:], codes, f"the text step on the {name}")
    print(f"PASS the text step gives Prolog's rows for {len(texts)} sentences", flush=True)

    order = np.random.default_rng(7).permutation(len(texts))
    mix = np.concatenate([np.zeros((len(codes), 1), np.int64), codes], 1)[order]
    said = [sentences[i] for i in order]
    charts = {name: G.GrammarChart(options=options) for name, options in C.KERNELS.items()}
    full = charts["counts and parse K"]
    trees = full.run_cpu(mix)[0][:, 2]
    asked = np.repeat(np.arange(len(mix)), np.maximum(trees - 1, 0))
    more = mix[asked].copy()
    more[:, 0] = np.concatenate([np.arange(1, t) for t in trees if t > 1])
    checked = np.concatenate([mix, more, C.edge_rows(full, mix, 400)])
    kernels = {}
    for name, chart in charts.items():
        kernels[name] = c_kernel(chart)
        check_c(chart, kernels[name], checked)
    print(f"PASS the C kernels give the simulator's answers on {len(checked)} rows", flush=True)

    def git(*a):
        return subprocess.run(["git", *a], capture_output=True, text=True,
                              cwd=str(C.REPO_ROOT)).stdout.strip()

    report = {"commit": git("rev-parse", "HEAD"),
              "changed_files": git("status", "--porcelain", "--untracked-files=no"),
              "cpu": cpu_name(), "threads": args.threads, "torch": torch.__version__,
              "gpu": None if args.cpu else torch.cuda.get_device_name(dev),
              "sentences": len(texts), "rows_checked": len(checked), "ms": {}}
    counts = sorted({1, args.threads})
    pool = ThreadPoolExecutor(args.threads)
    for n in args.batches:
        rows, some = np.resize(mix, (n, mix.shape[1])), (said * (n // len(said) + 1))[:n]
        cell = report["ms"][n] = {}
        for name, chart in charts.items():
            kernel, steps = kernels[name], {}
            x = kernel.pack(rows)
            out, status = kernel.buffers(len(x))
            for k in counts:
                steps[f"C kernel, {k} thread{'s' * (k > 1)}"] = (
                    C.host_ms, lambda k=k: kernel.launch(x, out, status, pool if k > 1 else None, k))
            if dev.type == "cuda":
                raw, xg = C.Raw(chart, dev, most=n), torch.tensor(rows, device=dev).to(torch.float32)
                steps["GPU kernel"] = (C.device_ms, lambda: raw.launch(xg))
            cell[name] = C.median_of(steps, dev, C.ROUNDS, 0.5)
        steps = {}
        for name, encoder in encoders.items():
            steps[f"text to rows, {name}"] = (C.host_ms, lambda e=encoder: e(some))
        if dev.type == "cuda":
            steps["text to answers on the host, GPU"] = (
                C.host_ms, lambda: full.op(encoders["GPU"](some))[0].cpu())
        cell["text"] = C.median_of(steps, dev, C.ROUNDS, 0.5)
        print(f"{n} sentences (median ms)")
        for group, took in cell.items():
            for step, t in took.items():
                print(f"  {group:20s} {step:36s} {t[0]:10.3f}")
        sys.stdout.flush()
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except C.Wrong as e:
        print(f"FAIL {e}")
        sys.exit(1)
