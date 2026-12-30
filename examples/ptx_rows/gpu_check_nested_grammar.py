#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""GPU check for sentences inside sentences, with times beside the CPU's.

    python3 examples/ptx_rows/gpu_check_nested_grammar.py --out DIR    # with a GPU
    python3 examples/ptx_rows/gpu_check_nested_grammar.py --cpu        # without one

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
5. text to rows on each device gives ``grammar_chart_encode/3``'s rows.

Then times, medians of 7 rounds with the steps taking turns, for batches of
nested sentences. All but the first go from host memory to host memory:

* **counts, kernel alone**: rows already packed, or already on the card;
* **every parse**: rows to all numbers of all parses, level by level;
* **facts**: rows to the columns of who did what, for all parses;
* **text to facts**: the same from Python strings.

SWI's CPU time for the same sentences is there for scale. It also builds the
trees, which no step here does.

Last, in a process of its own with a time limit: the kernel that follows a
parse through every depth in one launch, 25,896 operations. Its compile alone
may take too long for a card's driver, which is why ``LevelReader`` exists. If
it is stopped, that is reported as such and changes nothing about the answers
above. If it finishes, its numbers have to be the same too.

``--cpu`` goes through the same steps with the simulator in the card's place
(it writes into the same buffers of junk) and without the card's times.
``--spoil NAME`` then changes one number that this kernel gives, to show that
a check notices. ``--out DIR`` keeps ``receipt.json`` with every number, the hashes of the
inputs, exports, PTX and C, the driver and the compiler. ``--every N`` takes
every Nth sentence, for a quick run.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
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
from wam_circuit_py.ptx_batch_sim import simulate_rows  # noqa: E402
from wam_circuit_py.ptx_codegen import NO_VIOLATION  # noqa: E402

NESTED = "[nested(true)]"
KERNELS = {"counts only": "[nested(true), parse(false)]",
           "first pass": "[nested(true), one_level(sentence)]",
           "each further pass": "[nested(true), one_level(phrase)]"}
LIMIT_S = 900                   # for the kernel of all depths, compile included
PHRASE = ("row", "start", "length", "kind", "k", "place")


def same_columns(got, want, what) -> None:
    for c in fields(want):
        C.same(getattr(got, c.name).cpu(), getattr(want, c.name).cpu(), f"{what}: {c.name}")


class NotLoaded(Exception):
    """The driver would not compile or load a kernel. That says nothing about its answers."""


class StandIn:
    """The simulator where ``Raw`` expects a kernel on a card."""

    def __init__(self, chart, spoil=False):
        self.rp, self.spoil = chart.rp, spoil

    def launch(self, x, out, status, viol, bad, tables, n, stream):
        got, how, saw = simulate_rows(self.rp.prog, inputs=self.rp.kernel_inputs, rows=x.numpy(),
                                      outputs=self.rp.kernel_outputs, init=self.rp.init, tables=self.rp.host_tables)
        if self.spoil:                          # one of the numbers in the middle, in the last row
            got[-1, got.shape[1] // 3] += 1
        out[:n], status[:n] = torch.from_numpy(got), torch.from_numpy(np.asarray(how, np.int32))
        viol[:n] = torch.from_numpy(np.full(n, NO_VIOLATION, np.uint32).view(np.int32))
        bad[:n] = 0


def as_tensors(run):
    """NumPy in and out, as what ``LevelReader`` expects of a kernel."""
    return lambda rows: tuple(torch.as_tensor(np.asarray(a, np.int64)).to(rows.device)
                              for a in run(rows.cpu().numpy()))


def noted(run, seen):
    """``run``, keeping the rows it was asked for."""
    def asked(rows):
        seen.append(rows.cpu().numpy())
        return run(rows)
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
            report["ms"][f"{n} parses"] = C.median_of(
                {"kernel": (C.device_ms, lambda: raw.launch(x))}, dev, C.ROUNDS, 0.5)["kernel"]
    except torch.cuda.OutOfMemoryError as e:
        report["stopped"] = C.no_memory(e)
    except NotLoaded as e:
        report["stopped"] = str(e)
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
    if done.returncode < 0:                     # the system ended it, most likely for memory
        return {"stopped": f"by signal {-done.returncode}", "answers_checked": C.CHECKED in done.stdout}
    C.need(done.returncode == 0, f"all depths in one launch: {(done.stderr or done.stdout)[-1500:]}")
    return json.loads(done.stdout.splitlines()[-1])


def loaded(chart, dev) -> dict:
    """Load a kernel, and what that took."""
    torch.zeros(1, device=dev)
    C.sync(dev)
    began = time.perf_counter()
    try:
        kernel = chart.op._kernel(dev)
    except RuntimeError as e:
        raise NotLoaded(f"a kernel of {len(chart.export['case']['ops'])} operations: {e}"[:1500]) from e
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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--threads", type=int, default=len(os.sched_getaffinity(0)))
    ap.add_argument("--batches", nargs="+", type=int, default=list(C.BATCHES))
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--out")
    ap.add_argument("--spoil", choices=list(KERNELS), help="with --cpu: change one number of this kernel")
    for name in ("work", "export", "device"):
        ap.add_argument(f"--{name}", help=argparse.SUPPRESS)
    ap.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.child:
        return child(args)
    if args.spoil and not args.cpu:
        ap.error("--spoil is for --cpu")
    os.environ.setdefault("CUDA_CACHE_DISABLE", "1")        # so that load_s is a cold load
    gpu = not args.cpu
    if gpu and not torch.cuda.is_available():
        print("no CUDA device")
        return 2
    dev = torch.device("cuda:0" if gpu else "cpu")
    out = Path(args.out or tempfile.mkdtemp(prefix="nested_grammar_"))
    out.mkdir(parents=True, exist_ok=True)
    pool = cf.ThreadPoolExecutor(args.threads)
    git = lambda *a: V.text_of("git", *a)  # noqa: E731
    receipt = {"answers_verdict": "INCOMPLETE", "commit": git("rev-parse", "HEAD"),
               "changed_files": git("status", "--porcelain", "--untracked-files=no"),
               "cpu": V.cpu_name(), "threads": args.threads, "torch": torch.__version__,
               "torch_threads": torch.get_num_threads(), "swipl": V.text_of("swipl", "--version"),
               "every": args.every, "gpu": None, "kernels": {}, "checks": {}, "ms": {}}
    if gpu:
        smi = shutil.which("nvidia-smi") or "/usr/lib/wsl/lib/nvidia-smi"
        receipt.update(gpu=torch.cuda.get_device_name(dev), cuda=torch.version.cuda,
                       driver=V.text_of(smi, "--query-gpu=driver_version", "--format=csv,noheader")
                       if Path(smi).exists() else "unknown")
    try:
        check(args, gpu, dev, out, pool, receipt)
        receipt["answers_verdict"] = "PASS"
    except torch.cuda.OutOfMemoryError as e:
        receipt["stopped"] = C.no_memory(e)
        print(f"STOPPED {receipt['stopped']}")
    except NotLoaded as e:
        receipt["stopped"] = str(e)
        print(f"STOPPED {e}")
    except (C.Wrong, G.Refused, ValueError, RuntimeError) as e:
        receipt.update(answers_verdict="FAIL", failure=str(e)[:3000])
        print(f"FAIL {e}"[:3000])
    finally:
        (out / "receipt.json").write_text(json.dumps(receipt, indent=1) + "\n")
    print(f"NESTED_GRAMMAR_{'GPU' if gpu else 'CPU'} answers {receipt['answers_verdict']}, "
          f"receipt in {out / 'receipt.json'}")
    return 0 if receipt["answers_verdict"] == "PASS" else 1


def check(args, gpu, dev, out, pool, receipt) -> None:
    nested, plain = sentences(args.every)
    said = nested + plain
    texts = [G.quoted(s) for s in said]
    charts = {name: G.GrammarChart(options=options) for name, options in KERNELS.items()}
    counts, first_pass, further = charts.values()
    exports, words = (first_pass.export, further.export), first_pass.max_words
    codes = G.encode(texts, NESTED)
    rows = np.concatenate([np.zeros((len(codes), 1), np.int64), np.array(codes)], 1)
    receipt["inputs_sha256"] = hashlib.sha256("\n".join(texts).encode()).hexdigest()
    on_cpu = {name: V.OnCPU(chart, pool, args.threads) for name, chart in charts.items()}
    for name, chart in charts.items():
        c = on_cpu[name].c
        receipt["kernels"][name] = {
            "ops": len(chart.export["case"]["ops"]), "ptx_lines": chart.ptx.count("\n"),
            "export_sha256": C.sha(json.dumps(chart.export, sort_keys=True)), "ptx_sha256": C.sha(chart.ptx),
            "c_sha256": c.sha256, "compiler": c.compiler, "lanes": c.lanes, "c_compile_s": round(c.compile_s, 3)}
        if gpu:
            print(f"loading {name}, {chart.ptx.count(chr(10))} lines of PTX", flush=True)
            receipt["kernels"][name].update(loaded(chart, dev))
            print(f"  {receipt['kernels'][name]['load_s']} s", flush=True)
    raw = {name: C.Raw(chart, dev, None if gpu else StandIn(chart, name == args.spoil))
           for name, chart in charts.items()}

    # 1 -- the counts
    want = counts.run_cpu(rows)[0]
    odd = odd_rows(rows, words, 40 if args.cpu else 400)
    for what, some, right in (("every sentence", rows, want), ("odd rows", odd, counts.run_cpu(odd)[0])):
        V.clean(raw["counts only"](some), right, f"counts only: {what}")
        V.clean(on_cpu["counts only"](some), right, f"counts only as C: {what}")
    print(f"PASS 1 counts of {len(rows)} sentences and {len(odd)} odd rows", flush=True)

    # 2 -- every parse, level by level
    asked = {name: [] for name in KERNELS}

    def levels_with(run, device):
        named = {"sentence": "first pass", "phrase": "each further pass"}
        return LevelReader(exports=exports, device=str(device),
                           run=lambda chart: run(named[chart.export["one_level"]["what"]]))

    x = torch.from_numpy(rows)
    direct = levels_with(lambda name: noted(as_tensors(raw[name]), asked[name]), dev)
    simulated = levels_with(lambda name: as_tensors(charts[name].run_cpu), "cpu")
    as_c = levels_with(lambda name: as_tensors(on_cpu[name]), "cpu")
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
        if not some:                                    # no parse: its counts and status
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
    odd_too = 0
    for name in ("first pass", "each further pass"):
        met = np.concatenate(asked[name])
        some = odd_rows(met, words, 40 if args.cpu else 400)
        V.clean(raw[name](some), charts[name].run_cpu(some)[0], f"{name}: odd rows")
        V.clean(on_cpu[name](some), charts[name].run_cpu(some)[0], f"{name} as C: odd rows")
        odd_too += len(some)
    receipt["checks"].update(
        sentences=len(texts), nested_sentences=len(nested), parses=len(reading.rows), phrases=len(reading.opened),
        passes=reading.passes, most_parses=int(want[:, 2].max()), statuses=statuses,
        odd_rows=len(odd) + odd_too, swi_parse_cpu_s=sum(p["swi_seconds"] for p in parts),
        decode_cpu_s=sum(p["decode_seconds"] for p in parts))
    print(f"PASS 2 {len(reading.rows)} parses of {len(texts)} sentences in {reading.passes} passes, as SWI's",
          flush=True)

    # 3 -- stopping and going on
    all_rows, waiting = reading.rows, []
    for passes in range(1, reading.passes + 1):
        mine, theirs = direct.start(all_rows, passes), simulated.start(all_rows.cpu(), passes)
        C.same(mine.answers.cpu(), theirs.answers, f"after {passes} passes")
        same_columns(mine.phrases, theirs.phrases, f"closed phrases after {passes} passes")
        waiting.append(int(mine.unfinished().sum()))
        C.same(direct.go_on(mine).answers.cpu(), reading.answers.cpu(), f"going on after {passes} passes")
    C.need(waiting[-1] == 0 and waiting[0] > 0, f"unfinished parses by pass: {waiting}")
    receipt["checks"]["unfinished_after_each_pass"] = waiting
    print(f"PASS 3 unfinished parses after 1, 2, ... passes: {waiting}", flush=True)

    # 4 -- who did what
    tables = G._swipl("facts_tables", {"options": NESTED})
    readers = {"CPU": NestedFactReader(as_c, tables)}
    beside = {"card": NestedFactReader(LevelReader(exports=exports, device=str(dev)) if gpu else direct, tables)}
    has = [i for i in range(len(texts)) if first[i, 2] > 0]
    parts = in_parts(lambda some: facts_of([texts[has[j]] for j in some], [answers[has[j]] for j in some],
                                           NESTED, export=first_pass.export), len(has))
    theirs = [None] * len(has)
    for i, part in enumerate(parts):
        theirs[i::len(parts)] = part
    theirs = [f for some in theirs for f in some]
    columns = {}
    for where, reader in {**readers, **beside}.items():
        _, columns[where] = reader.every_parse(x)
    got = readers["CPU"].terms(columns["CPU"])
    C.need(len(got) == len(theirs) and all(sorted(a, key=repr) == sorted(b, key=repr) for a, b in zip(got, theirs)),
           "a parse's facts differ from bounded_grammar.pl's")
    same_columns(columns["card"], columns["CPU"], "the columns on the GPU")
    if gpu:
        readers["GPU"] = beside["card"]
    print(f"PASS 4 every fact of {len(theirs)} parses", flush=True)

    # 5 -- text
    encoders = {"CPU": TextEncoder(first_pass.export, device="cpu")}
    if gpu:
        encoders["GPU"] = TextEncoder(first_pass.export, device=dev)
    for where, encoder in encoders.items():
        C.same(encoder(said).cpu(), rows, f"the text step on the {where}")
    print(f"PASS 5 text to rows for {len(texts)} sentences", flush=True)
    receipt["answers_checked"] = True

    # -- the times ---------------------------------------------------------
    mix = rows[:len(nested)]
    receipt["batches_are_made_of"] = {
        "sentences": len(nested), "with_a_parse": int((want[:len(nested), 2] > 0).sum()),
        "parses": int(want[:len(nested), 2].sum())}

    def home(answer):
        _, facts = answer
        return [getattr(facts, c.name).cpu() for c in fields(facts)]

    def parses_home(answer):
        got_first, got, whose = answer
        return got_first.cpu(), got.answers.cpu(), whose.cpu()

    for n in args.batches:
        batch, some = np.resize(mix, (n, mix.shape[1])), (nested * (n // len(nested) + 1))[:n]
        host = torch.from_numpy(batch)
        kernel = on_cpu["counts only"].c
        packed = kernel.pack(batch)
        buffers = kernel.buffers(len(packed))
        steps = {}
        for k in sorted({1, args.threads}):
            steps[f"counts, kernel alone: CPU, {k} thread{'s' * (k > 1)}"] = (
                C.host_ms, lambda k=k: kernel.launch(packed, *buffers, pool if k > 1 else None, k))
        for where, reader in readers.items():
            steps[f"every parse: {where}"] = (
                C.host_ms, lambda r=reader: parses_home(r.levels.every_parse(host)))
            steps[f"facts: {where}"] = (C.host_ms, lambda r=reader: home(r.every_parse(host)))
            steps[f"text to facts: {where}"] = (
                C.host_ms, lambda r=reader, e=encoders[where]: home(r.every_parse(e(some))))
        cell = receipt["ms"][f"{n} sentences"] = {}
        try:
            if gpu:
                torch.cuda.reset_peak_memory_stats(dev)
                alone, on_card = C.Raw(counts, dev, most=n), host.to(dev).to(torch.float32)
                steps["counts, kernel alone: GPU"] = (C.device_ms, lambda: alone.launch(on_card))
            cell.update(C.median_of(dict(sorted(steps.items())), dev, C.ROUNDS, 0.5))
            if gpu:
                cell["torch_peak_mib"] = round(torch.cuda.max_memory_allocated(dev) / 2 ** 20, 1)
        except torch.cuda.OutOfMemoryError as e:
            cell["stopped"] = C.no_memory(e)
        print(f"{n} sentences (median ms)")
        for step, t in cell.items():
            print(f"  {step:44s} {t[0] if isinstance(t, list) else t}")
        sys.stdout.flush()

    # -- all depths in one launch ------------------------------------------
    some = slice(None) if gpu else slice(300)
    if gpu:
        torch.cuda.empty_cache()
    done = all_depths(all_rows.cpu().numpy()[some], reading.answers.cpu().numpy()[some], out, dev,
                      args.batches if gpu else [1])
    receipt["all_depths_in_one_launch"] = done
    print(f"all depths in one launch: {json.dumps(done)}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
