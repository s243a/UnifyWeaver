#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""GPU check for sentences inside sentences, with times beside the CPU's.

    python3 examples/ptx_rows/gpu_check_nested_grammar.py --out DIR           # a small first run on a GPU
    python3 examples/ptx_rows/gpu_check_nested_grammar.py --full --out DIR    # then everything
    python3 examples/ptx_rows/gpu_check_nested_grammar.py --cpu               # without a GPU

It needs swipl, a C compiler (GCC or Clang), NumPy, PyTorch and, for the GPU,
cuda-python. The grammar is the repository's with ``nested(true)``: see
"Sentences inside sentences" in src/unifyweaver/grammar/README.md. The
sentences are those of ``tests/nested_grammar_cases.pl`` and some plain ones.

Answers first, stopping at the first that is wrong. SWI-Prolog's
``parse_sentence/3`` is what is right. On the GPU a kernel writes into buffers
full of junk, and every status, check and error value is looked at (``Raw``
in ``gpu_check_grammar.py``):

1. the kernel that only counts gives the simulator's numbers, for every
   sentence and for rows with odd parse numbers, lengths and tails;
2. the two kernels of ``LevelReader`` read every parse of every sentence, and
   the decoded results are SWI's whole terms: status, both counts, every tree.
   The kernels compiled as C, on all threads, give the same numbers. Both
   kernels also give the simulator's numbers for odd rows;
3. stopped after 1, 2, ... passes, the reading on the GPU has the same words
   and the same closed phrases as the simulator's, and ends the same when it
   goes on;
4. who did what (``NestedFactReader``): every fact of every parse is the one
   that ``bounded_grammar.pl`` writes, and both devices give the same columns.
   The PyTorch op, with its own checks, is used here and for the times;
5. text to rows on each device gives ``grammar_chart_encode/3``'s rows;
6. launches of 1 row, of one row less and more than a block of threads and than
   the largest launch, again in the same buffers, and on a CUDA stream of their
   own. No two rows near each other have the same answer, so a row that is lost
   or moved shows. The op names a number that is no word and still answers the
   rows beside it.

Then times, medians of 7 rounds with the steps taking turns, for batches of
nested sentences. All but the first go from host memory to host memory, so they
include the copies. Before a batch is timed, its answers are compared once:

* **counts, kernel alone**: rows already packed, or already on the card;
* **every parse**: rows to all numbers of all parses, level by level;
* **facts**: rows to the columns of who did what, for all parses;
* **text to facts**: the same from Python strings.

The CPU has one line with one thread for everything, and one with all threads:
``--threads`` for the C kernels and PyTorch's own number for its steps.

``--full`` ends with the kernel that follows a parse through every depth in one
launch, 25,896 operations, in a process of its own with a time limit. Its
compile alone may take too long for a card's driver, which is why
``LevelReader`` exists. If it is stopped, that is reported as such and changes
nothing about the answers above. If it finishes, its numbers have to be right.

**Everything runs in a watched process** that is stopped after ``--limit-s``
seconds. ``receipt.json`` is written after every step, so what was checked
before a stop is kept. ``answers_verdict`` is FAIL only for a wrong answer,
PASS only once checks 1 to 6 are through, and otherwise INCOMPLETE: a time
limit, a signal, too little memory, a driver that refuses a kernel.
``times_verdict`` and ``all_depths_verdict`` are separate. The exit code is 1
for FAIL, 3 if anything that was asked for is INCOMPLETE or the watched process
ended in a way of its own, and otherwise 0.

``--cpu`` goes through the same steps without the card's times. In the card's
place the printed PTX runs on the CPU, line by line as C (``ptx_text.py``), and
writes into the same buffers of junk.
``--spoil NAME`` then changes one number that this kernel gives, to show that
a check notices. ``--every N`` takes every Nth sentence.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from dataclasses import fields
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import gpu_check_grammar as C  # noqa: E402  (also sets the paths below)
import grammar_cpu_vs_gpu as V  # noqa: E402
from wam_circuit_py import grammar_chart as G  # noqa: E402
from wam_circuit_py.grammar_facts import NestedFactReader, facts_of  # noqa: E402
from wam_circuit_py.grammar_levels import LevelReader  # noqa: E402
from wam_circuit_py.grammar_text import TextEncoder  # noqa: E402
from wam_circuit_py.ptx_text import PtxText  # noqa: E402

NESTED = "[nested(true)]"
KERNELS = {"counts only": "[nested(true), parse(false)]",
           "first pass": "[nested(true), one_level(sentence)]",
           "each further pass": "[nested(true), one_level(phrase)]"}
LIMIT_S = 900                   # for the kernel of all depths, compile included
SMALL = {"every": 20, "batches": [1, 1024], "limit_s": 900}
FULL = {"every": 1, "batches": list(C.BATCHES), "limit_s": 3600}
KNOWN = 4                       # the watched process's exit code when its receipt says what happened
BLOCK = 128                     # threads in a block, as ``_CudaRowKernel.launch`` has it
WRONG = (C.Wrong, G.Refused, ValueError)        # what the readers and the checks raise for a wrong answer


class Receipt(dict):
    """What is known so far, in a file that is whole after every step."""

    def __init__(self, path, **known):
        super().__init__(answers_verdict="INCOMPLETE", times_verdict="INCOMPLETE", all_depths_verdict="NOT ASKED",
                         stage=None, passed=[], **known)
        self.path = Path(path)
        self.save()

    def save(self) -> None:
        part = self.path.with_suffix(".part")
        part.write_text(json.dumps(self, indent=1) + "\n")
        os.replace(part, self.path)

    @contextmanager
    def step(self, name):
        """One step. Its name is in the file before it starts."""
        self["stage"] = name
        self.save()
        began = time.perf_counter()
        yield
        self["passed"].append([name, round(time.perf_counter() - began, 2)])
        self["stage"] = None
        self.save()
        print(f"PASS {name}", flush=True)

    @contextmanager
    def outcome(self, verdict, done):
        """The verdict of several steps. A wrong answer is FAIL for the
        answers, wherever it shows. Any other end leaves them as they are."""
        self[verdict] = "INCOMPLETE"
        try:
            yield
            self[verdict] = done
        except WRONG as e:
            self.update({verdict: "FAIL", "answers_verdict": "FAIL", "failure": str(e)[:3000]})
            raise
        except Exception as e:
            why = C.no_memory(e) if isinstance(e, torch.cuda.OutOfMemoryError) else f"{type(e).__name__}: {e}"
            self["stopped"] = why[:3000]
            raise
        finally:
            self.save()


def watched(command, limit_s, env=None) -> str:
    """Runs a command with all that it starts. ``""`` if it ended by itself
    and its receipt says how."""
    def ended(*_):
        raise KeyboardInterrupt

    before = signal.signal(signal.SIGTERM, ended)
    process = subprocess.Popen(command, env=env, start_new_session=True)
    try:
        code = process.wait(timeout=limit_s)
        if code in (0, KNOWN):
            return ""
        return f"ended {f'by signal {-code}' if code < 0 else f'with code {code}'}, cause not known"
    except subprocess.TimeoutExpired:
        return f"stopped after {limit_s} s"
    finally:
        try:
            os.killpg(process.pid, signal.SIGKILL)      # the session is this command's own
        except ProcessLookupError:
            pass
        process.wait()
        signal.signal(signal.SIGTERM, before)


def same_columns(got, want, what) -> None:
    for c in fields(want):
        C.same(getattr(got, c.name).cpu(), getattr(want, c.name).cpu(), f"{what}: {c.name}")


class StandIn:
    """The printed PTX, run on the CPU, where ``Raw`` expects a kernel on a
    card. It writes into the same buffers and only what the text stores."""

    def __init__(self, chart, spoil=False, ptx=None):
        self.text, self.spoil = PtxText(ptx or chart.ptx), spoil

    def launch(self, x, out, status, viol, bad, tables, n, stream):
        x = x.contiguous()
        self.text.launch(*(t.data_ptr() for t in (x, out, status, viol, bad, tables)), n)
        if self.spoil:                          # one of the numbers in the middle, in the last row
            out[n - 1, out.shape[1] // 3] += 1


def as_tensors(run):
    """NumPy in and out, as what ``LevelReader`` expects of a kernel."""
    return lambda rows: tuple(torch.as_tensor(np.asarray(a, np.int64)).to(rows.device)
                              for a in run(rows.cpu().numpy()))


def noted(run, seen, right, name):
    """``run`` on NumPy rows, keeping the rows it was asked for. Each launch is
    held against ``right`` before a reader uses it, so a wrong number is
    reported with its kernel, column and row and not by what comes of it."""
    def asked(rows):
        seen.append(rows)
        got, want = run(rows), right(rows)
        wrong = np.flatnonzero((got[0] != want[0]).any(axis=0))
        if len(wrong):
            at = int(np.flatnonzero(got[0][:, wrong[0]] != want[0][:, wrong[0]])[0])
            raise C.Wrong(f"{name}, launch {len(seen)} of {len(rows)} rows: columns {wrong.tolist()} differ, "
                          f"first in row {at}: {got[0][at, wrong].tolist()} != {want[0][at, wrong].tolist()}, "
                          f"for {rows[at].tolist()}")
        return got
    return asked


def odd_rows(rows, words, count):
    """Rows with parse numbers and lengths that make no sense, and any words
    after the end. All numbers are exact and every word is a word, so each is
    a good row. The columns after the words stay."""
    r = np.random.default_rng(11)
    some = rows[r.permutation(len(rows))[:count]]
    parts = []
    for k in (0, 1, 2, -1, 1023, 1024, -2 ** 24, 2 ** 24):
        parts.append(some.copy())
        parts[-1][:, 0] = k
    for length in (-2 ** 24, -1, 0, 1, words - 1, words, words + 1, 2 ** 24):
        parts.append(some.copy())
        parts[-1][:, 1] = length
    parts.append(some.copy())
    past = np.arange(words)[None, :] >= some[:, 1:2]
    parts[-1][:, 2:2 + words][past] = r.integers(1, 129, size=int(past.sum()))
    return r.permutation(np.concatenate(parts))


def telling(rows, answers, most=97):
    """Rows of which no two have the same answer, an odd number of them, so
    that no power of two is a whole number of turns through them."""
    _, at = np.unique(answers, axis=0, return_index=True)
    at = np.sort(at)[:most]
    at = at[:len(at) - 1 + len(at) % 2]
    C.need(len(at) >= 5, f"only {len(at)} rows with different answers")
    return rows[at], answers[at]


def boundaries(raw, rows, want, what) -> int:
    """Check 6 on one kernel: every size at which a launch could lose, repeat
    or move a row. The buffers are the same all along, and every second time
    they still hold the answers of the launch before."""
    dev, checked = raw.dev, 0
    sizes = [1, BLOCK - 1, BLOCK, BLOCK + 1, raw.most - 1, raw.most, raw.most + 1]

    def go(n, at, junk, where):
        turn = (np.arange(n) + at) % len(rows)
        C.same(raw(rows[turn], junk=junk)[0], want[turn], f"{what}: {n} rows{where}")
        return n

    for at, n in enumerate(sizes + sizes[::-1]):
        checked += go(n, at, at % 2 == 0, "")
    if dev.type == "cuda":
        torch.cuda.synchronize()
        with torch.cuda.stream(torch.cuda.Stream(dev)):
            for at, n in enumerate(sizes):
                checked += go(n, at, at % 2 == 1, " on another stream")
        torch.cuda.synchronize()
    return checked


def in_parts(job, count, parts=4):
    with cf.ThreadPoolExecutor(parts) as pool:
        return list(pool.map(job, [range(i, count, parts) for i in range(parts)]))


# -- the kernel of all depths, in a process of its own ----------------------
def child(args) -> int:
    dev = torch.device(args.device)
    work = np.load(args.work)
    chart = G.GrammarChart(json.loads(Path(args.export).read_text()))
    report = {"answers_checked": False, "ops": len(chart.export["case"]["ops"]),
              "ptx_sha256": C.sha(chart.ptx), "ptx_lines": chart.ptx.count("\n"), "ms": {}}
    try:
        report.update(loaded(chart, dev) if dev.type == "cuda" else {})
        kernel = None if dev.type == "cuda" else StandIn(chart)
        C.same(C.Raw(chart, dev, kernel, most=16384)(work["rows"])[0], work["want"], "all depths in one launch")
        report["answers_checked"] = True
        print(C.CHECKED, flush=True)
        for n in args.batches:
            rows = np.resize(work["rows"], (n, work["rows"].shape[1]))
            x = torch.from_numpy(rows).to(dev).to(torch.float32)
            raw = C.Raw(chart, dev, kernel, most=n)
            C.same(raw(rows)[0], np.resize(work["want"], (n, work["want"].shape[1])),
                   f"all depths in one launch, {n} rows")
            report["ms"][f"{n} parses"] = C.median_of(
                {"kernel": (C.device_ms, lambda: raw.launch(x))}, dev, C.ROUNDS, 0.5)["kernel"]
    except WRONG as e:
        report["wrong"] = str(e)[:1500]
    except RuntimeError as e:                   # the card's memory or its driver
        report["stopped"] = C.no_memory(e) if isinstance(e, torch.cuda.OutOfMemoryError) else str(e)[:1500]
    print(json.dumps(report))
    return 0


def all_depths(rows, want, out, dev, batches) -> dict:
    export, work = out / "all_depths.json", out / "all_depths.npz"
    export.write_text(json.dumps(G.lower(NESTED)))
    np.savez(work, rows=rows, want=want)
    try:
        done = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--child", "--device", str(dev), "--work", str(work),
             "--export", str(export), "--batches", *map(str, batches)], capture_output=True, text=True,
            cwd=str(C.REPO_ROOT), timeout=LIMIT_S, env=dict(os.environ, CUDA_CACHE_DISABLE="1"))
    except subprocess.TimeoutExpired as e:
        return {"stopped": f"after {LIMIT_S} s", "answers_checked": C.CHECKED.encode() in (e.stdout or b"")}
    finally:
        export.unlink()
        work.unlink()
    checked = C.CHECKED in done.stdout
    if done.returncode:
        how = f"by signal {-done.returncode}" if done.returncode < 0 else f"with code {done.returncode}"
        return {"stopped": f"ended {how}, cause not known", "answers_checked": checked, "stderr": done.stderr[-1500:]}
    report = json.loads(done.stdout.splitlines()[-1])
    C.need("wrong" not in report, report.get("wrong"))
    return report


def loaded(chart, dev) -> dict:
    """Load a kernel, and what that took."""
    torch.zeros(1, device=dev)
    C.sync(dev)
    began = time.perf_counter()
    kernel = chart.op._kernel(dev)
    took = round(time.perf_counter() - began, 3)
    attr = kernel.cu.CUfunction_attribute
    return {"load_s": took, "jit_opt_level": chart.op.jit_opt_level,
            **{name: int(kernel._check(kernel.cu.cuFuncGetAttribute(a, kernel.fn)))
               for name, a in (("registers", attr.CU_FUNC_ATTRIBUTE_NUM_REGS),
                               ("local_bytes_per_thread", attr.CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES))}}


def sentences(every) -> tuple:
    """Nested ones and plain ones, as Python strings."""
    import test_grammar_chart as T

    done = subprocess.run(["swipl", "tests/nested_grammar_cases.pl"], capture_output=True, text=True,
                          cwd=str(C.REPO_ROOT), check=True)
    cases = json.loads(done.stdout)
    nested = [*cases["answers"], *cases["random"][::every], *cases["short"][::3 * every]]
    plain = [json.loads(s) for s in T.load_cases()["sentences"] if " that " not in s]
    order = np.random.default_rng(9)
    nested = [nested[i] for i in order.permutation(len(nested))]
    return nested, [plain[i] for i in order.permutation(len(plain))[:6000 // every]]


def positive(text) -> int:
    n = int(text)
    if n < 1:
        raise argparse.ArgumentTypeError(f"{text} is not a positive whole number")
    return n


def arguments(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--full", action="store_true", help="every sentence, up to 262,144 at once, and all depths")
    ap.add_argument("--threads", type=positive, default=len(os.sched_getaffinity(0)))
    ap.add_argument("--batches", nargs="+", type=positive)
    ap.add_argument("--every", type=positive)
    ap.add_argument("--limit-s", type=positive, help="for the whole run")
    ap.add_argument("--all-depths", action="store_true", help="also the kernel of all depths, as --full does")
    ap.add_argument("--out")
    ap.add_argument("--spoil", choices=list(KERNELS), help="with --cpu: change one number of this kernel")
    for name in ("work", "export", "device"):
        ap.add_argument(f"--{name}", help=argparse.SUPPRESS)
    for name in ("child", "worker"):
        ap.add_argument(f"--{name}", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    if args.spoil and not args.cpu:
        ap.error("--spoil is for --cpu")
    for name, value in (FULL if args.full else SMALL).items():
        if getattr(args, name) is None:
            setattr(args, name, value)
    args.all_depths |= args.full
    return args


def main() -> int:
    args = arguments()
    if args.child:
        return child(args)
    if args.worker:
        return worker(args)
    out = Path(args.out or tempfile.mkdtemp(prefix="nested_grammar_"))
    out.mkdir(parents=True, exist_ok=True)
    path = out / "receipt.json"
    if path.exists():
        print(f"{path} is there already: name another folder")
        return 2
    command = [sys.executable, str(Path(__file__).resolve()), *sys.argv[1:], "--worker", "--out", str(out)]
    end = watched(command, args.limit_s, dict(os.environ, CUDA_CACHE_DISABLE="1"))
    return verdict(path, end)


def verdict(path, end) -> int:
    """Adds how the watched process ended, prints the outcome, and gives the exit code."""
    receipt = json.loads(path.read_text()) if path.exists() else {
        "answers_verdict": "INCOMPLETE", "times_verdict": "INCOMPLETE", "stage": "before the first step"}
    if end:                                     # beside what the process itself had to say
        receipt["ended"] = end
    verdicts = [receipt.get(f"{part}_verdict", "INCOMPLETE") for part in ("answers", "times", "all_depths")]
    code = 1 if "FAIL" in verdicts else 3 if end or "INCOMPLETE" in verdicts else 0
    receipt["exit_code"] = code
    path.write_text(json.dumps(receipt, indent=1) + "\n")
    for what in ("failure", "stopped", "ended"):
        if what in receipt:
            print(f"{what.upper()} in {receipt['stage'] or 'no step'}: {receipt[what]}")
    print("NESTED_GRAMMAR answers {}, times {}, all depths {}, receipt in {}".format(*verdicts, path))
    return code


def machine(args, gpu, dev) -> dict:
    if gpu and not torch.cuda.is_available():
        raise RuntimeError("no CUDA device")
    git = lambda *a: V.text_of("git", *a)  # noqa: E731
    known = {"commit": git("rev-parse", "HEAD"),
             "changed_files": git("status", "--porcelain", "--untracked-files=no"),
             "every": args.every, "batches": args.batches, "limit_s": args.limit_s,
             "cpu": V.cpu_name(), "cpus_allowed": sorted(os.sched_getaffinity(0)), "threads_c": args.threads,
             "threads_torch": torch.get_num_threads(), "threads_torch_between_ops": torch.get_num_interop_threads(),
             "torch": torch.__version__, "swipl": V.text_of("swipl", "--version"), "gpu": None}
    if gpu:
        smi = shutil.which("nvidia-smi") or "/usr/lib/wsl/lib/nvidia-smi"
        card = torch.cuda.get_device_properties(dev)
        known.update(gpu=card.name, card_mib=round(card.total_memory / 2 ** 20), cuda=torch.version.cuda,
                     cuda_cache_disable=os.environ.get("CUDA_CACHE_DISABLE"),
                     driver=V.text_of(smi, "--query-gpu=driver_version", "--format=csv,noheader")
                     if Path(smi).exists() else "unknown")
    return known


def worker(args) -> int:
    gpu = not args.cpu
    dev = torch.device("cuda:0" if gpu else "cpu")
    receipt = Receipt(Path(args.out) / "receipt.json", kernels={}, checks={}, ms={})
    try:
        with receipt.outcome("answers_verdict", "PASS"):
            with receipt.step("the machine"):
                receipt.update(machine(args, gpu, dev))
            made = answers(args, gpu, dev, receipt)
        with receipt.outcome("times_verdict", "COMPLETE"):
            times(args, gpu, dev, receipt, *made)
        if args.all_depths:
            with receipt.outcome("all_depths_verdict", "PASS"), receipt.step("all depths in one launch"):
                last(args, gpu, dev, receipt, made[-1])
    except WRONG + (RuntimeError,):
        return KNOWN
    return 0


def answers(args, gpu, dev, receipt):
    """Checks 1 to 6. Gives what the times need."""
    pool = cf.ThreadPoolExecutor(args.threads)
    few = 40 if args.cpu else 400
    with receipt.step("compile the kernels"):
        charts = {name: G.GrammarChart(options=options) for name, options in KERNELS.items()}
        on_cpu = {name: V.OnCPU(chart, pool, args.threads) for name, chart in charts.items()}
        for name, chart in charts.items():
            c = on_cpu[name].c
            receipt["kernels"][name] = {
                "ops": len(chart.export["case"]["ops"]), "ptx_lines": chart.ptx.count("\n"),
                "export_sha256": C.sha(json.dumps(chart.export, sort_keys=True)), "ptx_sha256": C.sha(chart.ptx),
                "c_sha256": c.sha256, "compiler": c.compiler, "lanes": c.lanes, "c_compile_s": round(c.compile_s, 3)}
    if gpu:
        for name, chart in charts.items():
            with receipt.step(f"load on the card: {name}, {chart.ptx.count(chr(10))} lines of PTX"):
                receipt["kernels"][name].update(loaded(chart, dev))
    # Without a card, the PTX as C stands in for it, with smaller launches.
    raw = {name: C.Raw(chart, dev) if gpu else C.Raw(chart, dev, StandIn(chart, name == args.spoil), most=1024)
           for name, chart in charts.items()}
    counts, first_pass, further = charts.values()
    exports, words = (first_pass.export, further.export), first_pass.max_words

    with receipt.step("1 the counts"):
        nested, plain = sentences(args.every)
        said = nested + plain
        texts = [G.quoted(s) for s in said]
        codes = G.encode(texts, NESTED)
        rows = np.concatenate([np.zeros((len(codes), 1), np.int64), np.array(codes)], 1)
        receipt["inputs_sha256"] = hashlib.sha256("\n".join(texts).encode()).hexdigest()
        want = counts.run_cpu(rows)[0]
        odd = odd_rows(rows, words, few)
        for what, some, right in (("every sentence", rows, want), ("odd rows", odd, counts.run_cpu(odd)[0])):
            V.clean(raw["counts only"](some), right, f"counts only: {what}")
            V.clean(on_cpu["counts only"](some), right, f"counts only as C: {what}")
        receipt["checks"].update(sentences=len(texts), nested_sentences=len(nested), odd_rows=len(odd))

    asked = {name: [] for name in KERNELS}

    def levels_with(run, device):
        named = {"sentence": "first pass", "phrase": "each further pass"}
        return LevelReader(exports=exports, device=str(device),
                           run=lambda chart: run(named[chart.export["one_level"]["what"]]))

    x = torch.from_numpy(rows)
    direct = levels_with(lambda name: as_tensors(noted(raw[name], asked[name], on_cpu[name], name)), dev)
    simulated = levels_with(lambda name: as_tensors(charts[name].run_cpu), "cpu")
    as_c = levels_with(lambda name: as_tensors(on_cpu[name]), "cpu")
    with receipt.step("2 every parse, as SWI's"):
        first, reading, sentence = direct.every_parse(x)
        C.same(first[:, :5].cpu(), want, "the first pass against the counts")
        for what, other in ("the simulator", simulated), ("the kernels as C", as_c):
            first2, reading2, sentence2 = other.every_parse(x)
            C.same(first2[:, :5], want, f"{what}: the counts")
            C.same(sentence.cpu(), sentence2, f"{what}: whose parses")
            C.same(reading.answers.cpu(), reading2.answers, f"every parse, against {what}")
            same_columns(reading.opened, reading2.opened, f"the phrases, against {what}")
        answers = [[] for _ in texts]
        for s, a in zip(sentence.tolist(), reading.answers.tolist()):
            answers[s].append(a)
        for i, some in enumerate(answers):
            if not some:                                # no parse: its counts and status
                some.append(first[i].tolist())
        parts = in_parts(lambda some: first_pass.compare([texts[i] for i in some], [answers[i] for i in some]),
                         len(texts))
        wrong = [w for p in parts for w in p["wrong"]]
        C.need(not wrong, f"{len(wrong)} results differ from SWI's, first {wrong[:1]}")
        C.need(sum(p["same"] for p in parts) == len(texts), "results are missing")
        statuses = {}
        for p in parts:
            for s, n in p["statuses"].items():
                statuses[s] = statuses.get(s, 0) + n
        for name in ("first pass", "each further pass"):
            some = odd_rows(np.concatenate(asked[name]), words, few)
            V.clean(raw[name](some), charts[name].run_cpu(some)[0], f"{name}: odd rows")
            V.clean(on_cpu[name](some), charts[name].run_cpu(some)[0], f"{name} as C: odd rows")
            receipt["checks"]["odd_rows"] += len(some)
        receipt["checks"].update(
            parses=len(reading.rows), phrases=len(reading.opened), passes=reading.passes,
            most_parses=int(want[:, 2].max()), statuses=statuses, swi_parse_cpu_s=sum(p["swi_seconds"] for p in parts),
            decode_cpu_s=sum(p["decode_seconds"] for p in parts))
        met = {name: np.concatenate(some) for name, some in asked.items() if some}

    with receipt.step("3 stopping and going on"):
        all_rows, waiting = reading.rows, []
        for passes in range(1, reading.passes + 1):
            mine, theirs = direct.start(all_rows, passes), simulated.start(all_rows.cpu(), passes)
            C.same(mine.answers.cpu(), theirs.answers, f"after {passes} passes")
            same_columns(mine.phrases, theirs.phrases, f"closed phrases after {passes} passes")
            waiting.append(int(mine.unfinished().sum()))
            C.same(direct.go_on(mine).answers.cpu(), reading.answers.cpu(), f"going on after {passes} passes")
        C.need(waiting[-1] == 0 and waiting[0] > 0, f"unfinished parses by pass: {waiting}")
        receipt["checks"]["unfinished_after_each_pass"] = waiting

    with receipt.step("4 every fact, as bounded_grammar.pl's"):
        tables = G._swipl("facts_tables", {"options": NESTED})
        alone = levels_with(lambda name: as_tensors(lambda some: on_cpu[name](some, 1)), "cpu")
        readers = {"CPU, 1 thread": NestedFactReader(alone, tables), "CPU, all threads": NestedFactReader(as_c, tables)}
        card = NestedFactReader(LevelReader(exports=exports, device=str(dev)) if gpu else direct, tables)
        has = [i for i in range(len(texts)) if first[i, 2] > 0]
        parts = in_parts(lambda some: facts_of([texts[has[j]] for j in some], [answers[has[j]] for j in some],
                                               NESTED, export=first_pass.export), len(has))
        theirs = [None] * len(has)
        for i, part in enumerate(parts):
            theirs[i::len(parts)] = part
        theirs = [f for some in theirs for f in some]
        mine = readers["CPU, all threads"].every_parse(x)[1]
        got = readers["CPU, all threads"].terms(mine)
        C.need(len(got) == len(theirs) and all(sorted(a, key=repr) == sorted(b, key=repr) for a, b in zip(got, theirs)),
               "a parse's facts differ from bounded_grammar.pl's")
        same_columns(card.every_parse(x)[1], mine, "the columns on the GPU")
        same_columns(readers["CPU, 1 thread"].every_parse(x)[1], mine, "the columns with one thread")
        if gpu:
            readers["GPU"] = card

    with receipt.step("5 text to rows"):
        encoders = {name: TextEncoder(first_pass.export, device=dev if name == "GPU" else "cpu") for name in readers}
        for name, encoder in encoders.items():
            C.same(encoder(said).cpu(), rows, f"the text step: {name}")

    with receipt.step("6 sizes, buffers and streams"):
        met["counts only"] = rows
        checked = 0
        for name, chart in charts.items():
            few_rows, right = telling(met[name], chart.run_cpu(met[name])[0])
            checked += boundaries(raw[name], few_rows, right, name)
            V.no_word(chart.run_torch(dev), chart, few_rows, f"{name}: the op")
            if gpu:
                with torch.cuda.stream(torch.cuda.Stream(dev)):
                    V.clean(chart.run_torch(dev)(few_rows), right, f"{name}: the op on another stream")
        receipt["checks"]["rows_at_boundaries"] = checked
    return charts, on_cpu, pool, readers, encoders, nested, rows, want, reading


def with_threads(k):
    """``host_ms`` with ``k`` threads in PyTorch, which are there before the clock starts."""
    def measure(f, dev):
        torch.set_num_threads(k)
        torch.ones(1 << 18).sum()
        return C.host_ms(f, dev)
    return measure


def times(args, gpu, dev, receipt, charts, on_cpu, pool, readers, encoders, nested, rows, want, _) -> None:
    counts, usual = charts["counts only"], torch.get_num_threads()
    mix, right = rows[:len(nested)], want[:len(nested)]
    receipt["batches_are_made_of"] = {
        "sentences": len(nested), "with_a_parse": int((right[:, 2] > 0).sum()), "parses": int(right[:, 2].sum())}

    def home(answer):
        _, facts = answer
        return [getattr(facts, c.name).cpu() for c in fields(facts)]

    def parses_home(answer):
        got_first, got, whose = answer
        return got_first.cpu(), got.answers.cpu(), whose.cpu()

    for n in args.batches:
        with receipt.step(f"times of {n} sentences"):
            batch, some = np.resize(mix, (n, mix.shape[1])), (nested * (n // len(nested) + 1))[:n]
            host, answer = torch.from_numpy(batch), np.resize(right, (n, right.shape[1]))
            kernel = on_cpu["counts only"].c
            packed = kernel.pack(batch)
            buffers = kernel.buffers(len(packed))
            cell = receipt["ms"][f"{n} sentences"] = {"parses": int(answer[:, 2].sum())}
            steps, seen = {}, {}
            for k in sorted({1, args.threads}):
                steps[f"counts, kernel alone: CPU, {k} thread{'s' * (k > 1)}"] = (
                    C.host_ms, lambda k=k: kernel.launch(packed, *buffers, pool if k > 1 else None, k))
            if gpu:
                torch.cuda.reset_peak_memory_stats(dev)
                alone, on_card = C.Raw(counts, dev, most=n), host.to(dev).to(torch.float32)
                V.clean(alone(batch), answer, f"counts only, {n} rows")
                steps["counts, kernel alone: GPU"] = (C.device_ms, lambda: alone.launch(on_card))
            for name, reader in readers.items():
                clock = with_threads(1 if name == "CPU, 1 thread" else usual)
                encoder = encoders[name]
                seen[name] = home(reader.every_parse(encoder(some)))
                for got, first_got in zip(seen[name], next(iter(seen.values()))):
                    C.same(got, first_got, f"facts of {n} sentences: {name}")
                C.need(len(seen[name][0]) == cell["parses"], f"{n} sentences: a parse is missing")
                steps[f"every parse: {name}"] = (clock, lambda r=reader: parses_home(r.levels.every_parse(host)))
                steps[f"facts: {name}"] = (clock, lambda r=reader: home(r.every_parse(host)))
                steps[f"text to facts: {name}"] = (clock, lambda r=reader, e=encoder: home(r.every_parse(e(some))))
            try:
                cell["ms"] = C.median_of(dict(sorted(steps.items())), dev, C.ROUNDS, 0.5)
            finally:
                torch.set_num_threads(usual)
            if gpu:
                cell["torch_peak_mib"] = round(torch.cuda.max_memory_allocated(dev) / 2 ** 20, 1)
                cell["card_in_use_mib"] = round(C.in_use(dev) / 2 ** 20)       # by every program on it
            print(f"{n} sentences, {cell['parses']} parses (median ms)")
            for step, t in cell["ms"].items():
                print(f"  {step:44s} {t[0]}")


def last(args, gpu, dev, receipt, reading) -> None:
    """The kernel of all depths, and what became of it."""
    some = slice(None) if gpu else slice(300)
    if gpu:
        torch.cuda.empty_cache()
    done = all_depths(reading.rows.cpu().numpy()[some], reading.answers.cpu().numpy()[some], Path(args.out), dev,
                      args.batches if gpu else [1])
    receipt["all_depths_in_one_launch"] = done
    print(f"all depths in one launch: {json.dumps(done)}")
    if "stopped" in done:
        raise RuntimeError(f"all depths in one launch: {done['stopped']}")


if __name__ == "__main__":
    sys.exit(main())
