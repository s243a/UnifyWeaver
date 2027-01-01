#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""GPU check for the grammar kernel (step G3, src/unifyweaver/grammar/README.md).

Run on a CUDA machine with swipl, from the repo root:

    pip install numpy torch cuda-python
    python3 examples/ptx_rows/gpu_check_grammar.py

The question: does one launch of the compiled grammar give SWI-Prolog's exact
answer for every sentence? Checks, stopping at the first that fails:

1. every answer: G1's 102 fixtures, its 42,214 brute-force sentences and about
   104,000 others, each parse of each ambiguous sentence included. The decoded
   results must equal ``parse_sentence/3``'s whole terms. These launches go
   straight to the kernel, into buffers filled with junk. Its status, its
   check result and its error value must be clean for every row, every output
   must be a whole number before it is cast, and nothing may be written past
   the last row;
2. the kernel that only counts gives the same status and counts;
3. rows at the edges (parse numbers past the last parse, negative and huge
   ones, lengths outside 0 to 16, junk words after the end), against the
   simulator bit for bit, twice into the same buffers; and the PyTorch op,
   which adds the check for word numbers that are no word;
4. every parse in two launches, with the parse numbers made on the card,
   against the simulator and against one launch per parse number; and an error
   in place of a list cut short;
5. a warmed call of the op runs with no host sync. (Asking for every parse
   does sync: the host has to know how many there are.)

Then the costs, for each kernel (counts only; counts and parse number K) at
the driver's default JIT level and at level 1, each in a process of its own
with ``CUDA_CACHE_DISABLE=1``. Each process first repeats check 3 and 4's
rows, so a kernel is timed only if it is right:

* the cold load (the driver's compile), the process's peak host memory, the
  kernel's registers and local memory per thread;
* at 1, 1,024, 16,384 and 262,144 sentences, medians of 7 rounds after 1 s of
  untimed work: the kernel into buffers it already has, and the whole op with
  its checks and buffers, by CUDA events; the upload, the download, and the
  warm call from host array to host array;
* the same for every parse of every sentence, on the usual mix and on
  ambiguous sentences only. This can be many more rows than sentences, so the
  number is printed;
* PyTorch's peak memory, and what the card reports in use (by anything).

A process that runs out of time or memory is reported as stopped, with no
time for it, and the costs as incomplete. That is kept apart from the verdict
on the answers, which is incomplete only if a process stopped before its own
checks were done. ``receipt.json`` has the hashes of the PTX and of the compiled
case, the JIT level, the driver, what the batches were made of and every
number.

SWI's time for the same sentences on one core is printed for scale. It isn't
a race: SWI also splits the text and builds the whole result, and the
sentences here are encoded beforehand (that time is printed too).

``--cpu`` runs the script's own steps on a few sentences with the simulator.
``--out DIR`` names a new folder for ``receipt.json``; without it one is made.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src" / "unifyweaver" / "targets"))
sys.path.insert(0, str(REPO_ROOT / "tests"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from wam_circuit_py import grammar_chart as G  # noqa: E402
from wam_circuit_py.ptx_codegen import NO_VIOLATION, ROW_OK  # noqa: E402
from wam_circuit_py.ptx_rows import RowPredicateOp  # noqa: E402

KERNELS = {"counts only": "[parse(false)]", "counts and parse K": "[]"}
BATCHES = (1, 1024, 16384, 262144)
ROUNDS = 7
LIMIT_S = 900                   # for one kernel at one JIT level
JUNK = 7e9
CHECKED = "every answer checked"
PAST = 64                       # rows kept after the last one, to see a stray write
MOST_PARSES = 2_000_000         # more further parses than this are not launched


class Wrong(Exception):
    """A check failed."""


def need(ok, what) -> None:
    if not ok:
        raise Wrong(what)


def same(got, want, what) -> None:
    got, want = np.asarray(got), np.asarray(want)
    need(got.shape == want.shape, f"{what}: shape {got.shape}, not {want.shape}")
    if not got.size:
        return
    rows = np.flatnonzero((got != want).reshape(len(got), -1).any(axis=1))
    need(len(rows) == 0, f"{what}: {len(rows)} rows differ, first {rows[:1].tolist()}: "
                         f"{got[rows[:1]].tolist()} != {want[rows[:1]].tolist()}")


class Raw:
    """The kernel straight into its own buffers, and everything it writes
    looked at. ``raw(rows)`` answers as ``GrammarChart.run_cpu`` does."""

    def __init__(self, chart, dev, kernel=None, most=65536):
        self.dev, self.most = dev, most
        self.rp = chart.rp
        self.kernel = kernel or chart.op._kernel(dev)
        self.tables = chart.op._tables_on(dev)
        n = most + PAST
        self.out = torch.empty((n, len(self.rp.kernel_outputs)), dtype=torch.float32, device=dev)
        self.status = torch.empty((n,), dtype=torch.int32, device=dev)
        self.viol = torch.empty((n,), dtype=torch.int32, device=dev)
        self.bad = torch.empty((n,), dtype=torch.float64, device=dev)

    def launch(self, x):
        """Queue one launch on the current stream."""
        stream = torch.cuda.current_stream(self.dev).cuda_stream if self.dev.type == "cuda" else 0
        self.kernel.launch(x, self.out, self.status, self.viol, self.bad, self.tables, len(x),
                           stream)

    def __call__(self, rows, junk=True):
        outs = []
        for at in range(0, len(rows), self.most):
            x = torch.tensor(np.asarray(rows[at:at + self.most]), device=self.dev).to(torch.float32)
            n = len(x)
            buffers = (self.out, self.status, self.viol, self.bad)
            if junk:
                for b in buffers:
                    b.fill_(-5 if b.dtype == torch.int32 else JUNK)
            tails = [b[n:n + PAST].clone() for b in buffers]
            self.launch(x)
            out, status, viol, bad = (b[:n].cpu().numpy() for b in buffers)
            need(all(torch.equal(b[n:n + PAST], t) for b, t in zip(buffers, tails)),
                 "written past the last row")
            need((status == ROW_OK).all(), "a row's status is not ok")
            need((viol.view(np.uint32) == NO_VIOLATION).all(), "a row failed one of its checks")
            need((bad == 0).all(), "a row's error value is not 0")
            out = G.whole_numbers(out)
            need((out[:, -1] == 0).all(), "a row is bad")
            outs.append(out[:, :-1])
        out = np.concatenate(outs) if outs else np.zeros((0, len(self.rp.kernel_outputs) - 1), np.int64)
        return out, np.zeros(len(out), np.int64), np.zeros(len(out), np.int64)


# -- the checks ------------------------------------------------------------
def every_answer(run_of, sets):
    """Check 1 and 2. Returns the report, and for the ordinary word table the
    encoded sentences, their texts and SWI's seconds."""
    report, plain, texts, swi = {}, [], [], 0.0
    for name, groups in sets.items():
        done = {"sentences": 0, "parses": 0, "swi_seconds": 0.0, "statuses": {}}
        for options, inputs in groups:
            codes = G.encode(inputs, options)
            chart = G.GrammarChart(options=options)
            answers = chart.parse_all(codes, run_of(chart))
            with cf.ThreadPoolExecutor(4) as pool:
                parts = list(pool.map(
                    lambda i: G.compare(inputs[i::4], answers[i::4], options), range(4)))
            wrong = [w for p in parts for w in p["wrong"]]
            need(not wrong, f"{name}: {len(wrong)} answers differ from SWI's, first {wrong[:1]}")
            need(sum(p["same"] for p in parts) == len(inputs), f"{name}: answers missing")
            kept, first = chart.rows(codes)
            small = G.GrammarChart(options=("[parse(false)]" if options == "[]" else
                                            "[parse(false), " + options[1:]))
            out, bad, status = run_of(small)(first)
            need(not np.any(bad) and not np.any(status), f"{name}: counts-only rows not ok")
            same(out, [answers[i][0][:5] for i in kept], f"{name}: counts only")
            done["sentences"] += len(inputs)
            done["parses"] += sum(min(a[0][2], chart.max_rank) for a in answers if a)
            for p in parts:
                done["swi_seconds"] += p["swi_seconds"]
                for s, n in p["statuses"].items():
                    done["statuses"][s] = done["statuses"].get(s, 0) + n
            if options == "[]" and name != "fixtures":
                plain.append(first)
                texts.extend(inputs)
                swi += sum(p["swi_seconds"] for p in parts)
        report[name] = done
        print(f"  {name}: {done['sentences']} sentences, {done['parses']} parses, all as SWI's",
              flush=True)
    return report, np.concatenate(plain), texts, swi


def edge_rows(chart, first, count):
    """Sentences with every kind of odd parse number, length and tail. All
    numbers are exact and every word is a word, so each row is a good row."""
    r = np.random.default_rng(11)
    trees = chart.run_cpu(first)[0][:, 2]
    some = np.concatenate([np.flatnonzero(trees > 1)[:count // 2],
                           r.permutation(len(first))[:count - count // 2]])
    parts = []
    for k in (0, trees[some] - 1, trees[some], trees[some] + 1, -1, 63, 64, -2 ** 24, 2 ** 24):
        rows = first[some].copy()
        rows[:, 0] = k
        parts.append(rows)
    for length in (-2 ** 24, -1, 0, 1, 15, 16, 17, 2 ** 24):
        rows = first[some].copy()
        rows[:, 1] = length
        parts.append(rows)
    rows = first[some].copy()
    past = np.arange(16)[None, :] >= rows[:, 1:2]
    rows[:, 2:][past] = r.integers(1, 129, size=int(past.sum()))
    parts.append(rows)
    return r.permutation(np.concatenate(parts))


def edges(chart, rows, want, dev):
    """Check 3 on rows that are all good, then on word numbers that aren't."""
    if dev.type == "cuda":
        raw = Raw(chart, dev, most=len(rows))
        same(raw(rows)[0], want, "edge rows")
        same(raw(rows[::-1].copy(), junk=False)[0][::-1], want, "edge rows, same buffers again")
        some = slice(None)
    else:
        some = slice(6)
    got = chart.run_torch(dev)(rows[some])
    same(got[0], want[some], "edge rows through the op")
    need(not got[1].any() and not got[2].any(), "edge rows through the op: not all good")
    wrong = rows[:4].copy()
    wrong[range(4), [2, 9, 17, 5]] = [0, 129, -7, 2 ** 40]
    got = chart.run_torch(dev)(wrong)
    same(got[1], [3, 10, 18, 6], "a number that is no word")
    need(not got[0].any(), "a number that is no word: outputs not 0")


def simulated_parses(chart, rows):
    """What check 4 must find: ``(first, sentence, k, more)`` as ``enumerate``
    gives them, from the simulator alone."""
    first = chart.run_cpu(rows)[0]
    trees = first[:, 2]
    asked = [(i, k) for i in np.flatnonzero(trees > 1).tolist() for k in range(1, int(trees[i]))]
    sentence, k = np.array(asked, np.int64).reshape(-1, 2).T
    again = rows[sentence].copy()
    again[:, 0] = k
    return first, sentence, k, chart.run_cpu(again)[0]


def two_launches(chart, rows, want, dev):
    """Check 4: against the simulator, and against one launch per parse number."""
    run = chart.run_torch(dev)
    first, sentence, k, more = (t.cpu().numpy() for t in
                                chart.enumerate(torch.tensor(rows, device=dev)))
    for name, got, w in zip(("first launch", "sentences", "parse numbers", "second launch"),
                            (first, sentence, k, more), want):
        same(got, w, f"every parse, against the simulator: {name}")
    same(first, run(rows)[0], "every parse: first launch")
    trees = np.minimum(first[:, 2], chart.max_rank)
    need(len(more) == int(np.maximum(trees - 1, 0).sum()), "every parse: wrong number of rows")
    for n in range(1, int(trees.max())):
        asked = rows[trees > n].copy()
        asked[:, 0] = n
        same(sentence[k == n], np.flatnonzero(trees > n), f"every parse: sentences with parse {n}")
        same(more[k == n], run(asked)[0], f"every parse: parse {n}")
    keys = np.concatenate([np.stack([sentence, *more[:, 5:].T], axis=1),
                           np.stack([np.arange(len(rows)), *first[:, 5:].T], axis=1)[trees > 0]])
    need(len(np.unique(keys, axis=0)) == len(keys), "every parse: a parse comes twice")
    if trees.max() > 1:
        most, chart.max_rank = chart.max_rank, int(trees.max()) - 1
        try:
            chart.enumerate(torch.tensor(rows, device=dev))
        except ValueError:
            pass
        else:
            raise Wrong("every parse: a list cut short was not reported")
        finally:
            chart.max_rank = most
    return len(more)


def no_sync(chart, rows, dev):
    x = torch.tensor(rows, device=dev)
    chart.op(x)
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        out = chart.op(x)[0]
    finally:
        torch.cuda.set_sync_debug_mode("default")
    same(out.cpu().numpy(), chart.run_cpu(rows)[0], "no host sync")


# -- the costs, one kernel per process -------------------------------------
def sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize()


def device_ms(f, dev):
    """The device time of what ``f`` queues."""
    if dev.type != "cuda":
        t0 = time.perf_counter()
        f()
        return (time.perf_counter() - t0) * 1e3
    a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    a.record()
    f()
    b.record()
    torch.cuda.synchronize()
    return a.elapsed_time(b)


def host_ms(f, dev):
    sync(dev)
    t0 = time.perf_counter()
    f()
    sync(dev)
    return (time.perf_counter() - t0) * 1e3


def median_of(steps, dev, rounds, warm):
    """``{name: [median, least, most]}`` in ms, the steps taking turns."""
    end = time.time() + warm
    while True:
        for measure, f in steps.values():
            f()
        sync(dev)
        if time.time() >= end:
            break
    took = {name: [] for name in steps}
    for i in range(rounds):
        for name in (list(steps) if i % 2 else list(steps)[::-1]):
            measure, f = steps[name]
            took[name].append(measure(f, dev))
    return {name: [round(v, 4) for v in (statistics.median(t), min(t), max(t))]
            for name, t in took.items()}


def in_use(dev):
    if dev.type != "cuda":
        return 0
    free, total = torch.cuda.mem_get_info(dev)
    return total - free


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def no_memory(e) -> str:
    return "out of GPU memory: " + " ".join(str(e).split())[:200]


def card_checks(chart, work, which, dev, report) -> None:
    """Loads the kernel, notes what that took, and repeats checks 3 and 4."""
    if dev.type != "cuda":
        return

    def host_mib():
        """This process's own peak. (ru_maxrss would start at the parent's.)"""
        line = re.search(r"VmHWM:\s+(\d+) kB", Path("/proc/self/status").read_text())
        return int(line[1]) / 1024

    torch.zeros(1, device=dev)
    sync(dev)
    before, used = host_mib(), in_use(dev)
    t0 = time.perf_counter()
    kernel = chart._op._kernel(dev)
    report["cold_load_s"] = round(time.perf_counter() - t0, 3)
    report["host_peak_mib"] = {"before": round(before), "after": round(host_mib())}
    attr = kernel.cu.CUfunction_attribute
    for name, a in (("registers", attr.CU_FUNC_ATTRIBUTE_NUM_REGS),
                    ("local_bytes_per_thread", attr.CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES)):
        report[name] = int(kernel._check(kernel.cu.cuFuncGetAttribute(a, kernel.fn)))
    edges(chart, work["edge"], work[f"want_{which}"], dev)
    if "pattern" in chart.names:
        two_launches(chart, work["mix"], [work[f"parses_{i}"] for i in range(4)], dev)
    report["card_mib_after_checks"] = round((in_use(dev) - used) / 2 ** 20)


def time_batch(chart, rows, dev, cell) -> None:
    """The times of one batch, written into ``cell``."""
    op = chart._op
    rounds, warm = (ROUNDS, 1.0) if dev.type == "cuda" else (1, 0.0)
    host = torch.from_numpy(rows)
    x = host.to(dev)
    out = op(x)[0]
    steps = {"op": (device_ms, lambda: op(x))}
    if dev.type == "cuda":
        xf, raw = x.to(torch.float32), Raw(chart, dev, most=len(rows))
        steps["kernel"] = (device_ms, lambda: raw.launch(xf))
    steps.update({
        "upload": (host_ms, lambda: host.to(dev)),
        "download": (host_ms, lambda: out.cpu()),
        "host to host": (host_ms, lambda: op(host.to(dev))[0].cpu()),
    })
    if "pattern" in chart.names:
        cell["further_parses"] = int((out[:, 2] - 1).clamp(min=0).sum())
        if cell["further_parses"] > MOST_PARSES:
            cell["stopped"] = f"every parse not launched: over {MOST_PARSES} further ones"
        else:
            steps["every parse, on the device"] = (host_ms, lambda: chart.enumerate(x))
            steps["every parse, host to host"] = (
                host_ms, lambda: [t.cpu() for t in chart.enumerate(host.to(dev))])
    cell["ms"] = median_of(steps, dev, rounds, warm)


def child(args) -> int:
    dev = torch.device(args.device)
    work = np.load(args.work)
    chart = G.GrammarChart(json.loads(Path(args.export).read_text()))
    level = None if args.level == "default" else int(args.level)
    chart._op = RowPredicateOp(chart.export, jit_opt_level=level)
    report = {"level": args.level, "answers_checked": False, "batches": {},
              "ops": len(chart.export["case"]["ops"]),
              "ptx_bytes": len(chart.ptx), "ptx_sha256": sha(chart.ptx),
              "case_sha256": sha(json.dumps(chart.export["case"], sort_keys=True))}
    try:
        card_checks(chart, work, args.which, dev, report)
    except torch.cuda.OutOfMemoryError as e:             # any other error still fails
        print(json.dumps(dict(report, stopped=no_memory(e))))
        return 0
    report["answers_checked"] = True
    print(CHECKED, flush=True)                   # the parent sees this even if it stops us
    for name in (("mix", "ambiguous") if "pattern" in chart.names else ("mix",)):
        pool = work[name]
        for n in args.batches:
            if name == "ambiguous" and n != sorted(args.batches)[len(args.batches) // 2]:
                continue
            cell = report["batches"][f"{name} {n}"] = {"ms": {}}
            if dev.type == "cuda":
                torch.cuda.reset_peak_memory_stats(dev)
            try:
                time_batch(chart, np.resize(pool, (n, pool.shape[1])), dev, cell)
            except torch.cuda.OutOfMemoryError as e:
                cell["stopped"] = no_memory(e)
            if dev.type == "cuda":
                cell["torch_peak_mib"] = round(torch.cuda.max_memory_allocated(dev) / 2 ** 20, 1)
                cell["card_mib_in_use"] = round(in_use(dev) / 2 ** 20)
    print(json.dumps(report))
    return 0


def costs(charts, work_file, out, dev, batches):
    """Each kernel at each JIT level (the simulator has none)."""
    report = []
    for which, chart in charts.items():
        export = out / f"{which.replace(' ', '_')}.json"
        export.write_text(json.dumps(chart.export))
        for level in ("default", "1") if dev.type == "cuda" else ("default",):
            try:
                done = subprocess.run(
                    [sys.executable, str(Path(__file__).resolve()), "--child", "--which",
                     which.replace(" ", "_"), "--level", level, "--device", str(dev), "--work",
                     str(work_file), "--export", str(export), "--batches", *map(str, batches)],
                    capture_output=True, text=True, cwd=str(REPO_ROOT), timeout=LIMIT_S,
                    env=dict(os.environ, CUDA_CACHE_DISABLE="1"))
            except subprocess.TimeoutExpired as e:
                checked = CHECKED.encode() in (e.stdout or b"")
                report.append({"kernel": which, "level": level, "answers_checked": checked,
                               "stopped": f"after {LIMIT_S} s"})
                print(f"  {which}, JIT level {level}: stopped after {LIMIT_S} s, answers "
                      f"{'right' if checked else 'not checked'}", flush=True)
                continue
            need(done.returncode == 0,
                 f"{which}, JIT level {level}: {(done.stderr or done.stdout)[-1500:]}")
            r = dict(json.loads(done.stdout.splitlines()[-1]), kernel=which)
            report.append(r)
            if "stopped" in r:
                print(f"  {which}, JIT level {level}: stopped, {r['stopped']}; answers not checked",
                      flush=True)
                continue
            print(f"  {which}, JIT level {level}: {r['ops']} ops"
                  + ("" if dev.type != "cuda" else
                     f", cold load {r['cold_load_s']} s, host peak "
                     f"{r['host_peak_mib']['after']} MiB ({r['host_peak_mib']['before']} before), "
                     f"{r['registers']} registers, {r['local_bytes_per_thread']} local bytes, "
                     f"{r['card_mib_after_checks']} MiB on the card"))
            for name, cell in r["batches"].items():
                print(f"    {name}: " + (f"stopped: {cell['stopped']}; " if "stopped" in cell else "")
                      + ", ".join(f"{k} {v[0]}" for k, v in cell["ms"].items())
                      + " ms" + (f"; {cell['further_parses']} further parses"
                                 if "further_parses" in cell else "")
                      + (f"; peak {cell['torch_peak_mib']} MiB" if "torch_peak_mib" in cell
                         else ""), flush=True)
    return report


# -- all of it -------------------------------------------------------------
def thinned(sets, step):
    return {name: [(options, inputs[::step]) for options, inputs in groups[:3]]
            for name, groups in sets.items()}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--out")
    ap.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    for name in ("--which", "--level", "--device", "--work", "--export"):
        ap.add_argument(name, help=argparse.SUPPRESS)
    ap.add_argument("--batches", nargs="+", type=int, help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.child:
        return child(args)
    if not args.cpu and not torch.cuda.is_available():
        print("no CUDA device")
        return 2
    import test_grammar_chart as T

    dev = torch.device("cpu" if args.cpu else "cuda:0")
    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True)                      # must be new
    else:
        out = Path(tempfile.mkdtemp(prefix="grammar_gpu_"))

    def git(*a):
        return subprocess.run(["git", *a], capture_output=True, text=True,
                              cwd=str(REPO_ROOT)).stdout.strip()

    receipt = {"answers_verdict": "FAIL", "costs_verdict": "NOT RUN", "device": "simulator" if args.cpu else
               torch.cuda.get_device_name(dev), "torch": torch.__version__,
               "cuda": torch.version.cuda, "commit": git("rev-parse", "HEAD"),
               "changed_files": git("status", "--porcelain", "--untracked-files=no"),
               "checks": {}}
    if not args.cpu:
        smi = shutil.which("nvidia-smi") or "/usr/lib/wsl/lib/nvidia-smi"
        receipt["driver"] = "unknown" if not Path(smi).exists() else subprocess.run(
            [smi, "--query-gpu=driver_version", "--format=csv,noheader"],
            capture_output=True, text=True).stdout.strip()

    def run_of(chart):
        return chart.run_cpu if args.cpu else Raw(chart, dev)

    try:
        sets = T.input_sets(T.load_cases())
        if args.cpu:
            sets = thinned(sets, 40)
        charts = {which: G.GrammarChart(options=options) for which, options in KERNELS.items()}
        full = charts["counts and parse K"]
        answers, plain, texts, swi_s = every_answer(run_of, sets)
        receipt["answers"] = answers
        print("PASS 1 and 2 every answer; the counting kernel agrees", flush=True)

        order = np.random.default_rng(7).permutation(len(plain))
        mix = plain[order]
        trees = full.run_cpu(mix)[0][:, 2]
        edge = edge_rows(full, mix, 40 if args.cpu else 400)
        wants = {}
        for which, chart in charts.items():
            wants[which], bad, status = chart.run_cpu(edge)
            need(not bad.any() and not status.any(), "edge rows: not all good")
            edges(chart, edge, wants[which], dev)
        print(f"PASS 3 {len(edge)} edge rows"
              + ("" if args.cpu else ", twice into buffers full of junk"), flush=True)
        few = mix[np.flatnonzero(trees > 1)[:2]] if args.cpu else mix
        parses = simulated_parses(full, few)
        further = two_launches(full, few, parses, dev)
        print(f"PASS 4 every parse in two launches: {len(few)} sentences, "
              f"{further} further parses", flush=True)
        if not args.cpu:
            for chart in charts.values():
                no_sync(chart, mix[:1000], dev)
            print("PASS 5 no host sync", flush=True)
        receipt["checks"] = {"edge_rows": len(edge), "further_parses": further}

        t0 = time.perf_counter()
        G.encode(texts)
        encode_s = time.perf_counter() - t0
        receipt["swi"] = {"sentences": len(texts), "parse_cpu_s": swi_s, "encode_s": encode_s}
        print(f"  SWI on one core: {len(texts)} sentences in {swi_s:.2f} s of CPU time; "
              f"splitting and numbering their words for the kernel took {encode_s:.2f} s")
        work = out / "work.npz"
        np.savez(work, **{f"parses_{i}": p for i, p in enumerate(parses)}, mix=mix, ambiguous=mix[trees > 1], edge=edge,
                 **{f"want_{which.replace(' ', '_')}": w for which, w in wants.items()})
        full_out = full.run_cpu(mix)[0]
        names = {code: name for name, code in full.export["statuses"]}
        receipt["batches_are_made_of"] = {
            "mix": "the sentences of the ordinary word table in random order, repeated or cut "
                   "to the size", "ambiguous": "those with more than one parse",
            "sentences": len(mix), "ambiguous_sentences": int((trees > 1).sum()),
            "parses": int(trees.sum()), "most_parses": int(trees.max()),
            "statuses": {names[int(c)]: int(n) for c, n in
                         zip(*np.unique(full_out[:, 0], return_counts=True))},
            "lengths": {int(c): int(n) for c, n in
                        zip(*np.unique(mix[:, 1], return_counts=True))}}
        receipt["answers_verdict"] = "PASS"
        # Each process below repeats the checks at its JIT level before it
        # times anything. A wrong answer there takes the PASS back.
        try:
            receipt["costs"] = costs(charts, work, out, dev, (1, 3) if args.cpu else BATCHES)
        except Wrong:
            receipt["answers_verdict"] = "FAIL"
            raise
        stopped = [r for r in receipt["costs"]
                   if "stopped" in r or any("stopped" in c for c in r["batches"].values())]
        receipt["costs_verdict"] = "INCOMPLETE" if stopped else "COMPLETE"
        if not all(r["answers_checked"] for r in receipt["costs"]):
            receipt["answers_verdict"] = "INCOMPLETE"
    except torch.cuda.OutOfMemoryError as e:             # before every answer was compared
        receipt.update(answers_verdict="INCOMPLETE", stopped=no_memory(e))
        print(f"STOPPED {receipt['stopped']}")
    except (Wrong, ValueError, RuntimeError) as e:
        receipt["failure"] = str(e)
        print(f"FAIL {e}")
    finally:
        (out / "receipt.json").write_text(json.dumps(receipt, indent=1) + "\n")
    print(f"GRAMMAR_{'CPU' if args.cpu else 'GPU'} answers {receipt['answers_verdict']}, "
          f"costs {receipt['costs_verdict']}, receipt in {out / 'receipt.json'}")
    return 0 if receipt["answers_verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
