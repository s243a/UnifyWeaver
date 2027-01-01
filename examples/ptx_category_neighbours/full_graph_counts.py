#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Builds and runs full_graph_counts.cpp under limits: the distinct descendants of
every category of the full English graph, and how close sketches come (see
FULL_GRAPH_COUNTS.md). Processor only. From the repo root:

    F=examples/ptx_category_neighbours/full_graph_counts.py
    python3 $F run GRAPH.tsv --full --out NEW_FOLDER --commit HASH
    python3 $F report NEW_FOLDER                     # Markdown tables

The graph file is only read. The run is stopped, once and for good, when it uses
over --memory-gb or --minutes. Two bounds hold on memory: what it uses is looked
at ten times a second, and the system refuses it address space over the limit and
1.5 GB (a mapped file and thread stacks take address space and little memory).
It doesn't start if the folder exists, the code isn't the named commit, --full is
given and the file isn't the one full_graph_loops.py counted, less than the limit
and 2 GB are free, or the processor is busy. receipt.json says what ran, how it
ended, and whether everything was done and right: `complete`, `incomplete` or
`failed`. Needs g++.
"""

import argparse
import collections
import hashlib
import json
import os
import re
import resource
import signal
import statistics
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "full_graph_counts.cpp"
FLAGS = ["-std=c++17", "-O3", "-march=native", "-fopenmp"]
COMPILE_SECONDS, SPARE_GB, ADDRESS_GB = 300, 2.0, 1.5
# The full graph as full_graph_loops.py found it (PR #4676): its numbers, from code that shares nothing with this.
# It has 328 groups with a cycle: 323 of several categories, and 5 that are one category with a link to itself.
FULL = {
    "sha256": "ccb45f37bb4f09c42dd6c80e3d94995fc8d85f829dd2ee20c778fe0d229fbd6a", "bytes": 644735727,
    "read": {"categories": 2624238, "links": 9914840, "repeated_links": 0, "links_to_itself": 8},
    "graph": {"loops": 323, "categories_in_loops": 2903, "largest_loop": 1622},
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while block := fh.read(1 << 22):
            h.update(block)
    return h.hexdigest()


def git(*args):
    return subprocess.run(["git", "-C", str(HERE), *args], capture_output=True, text=True, check=True).stdout.strip()


def build(to, flags=FLAGS):
    subprocess.run(["g++", *flags, "-o", str(to), str(SOURCE)], check=True, timeout=COMPILE_SECONDS)
    return to


def field(path, name):
    m = re.search(rf"^{name}\s*:\s*(.+)$", Path(path).read_text(), re.M)
    return m[1].strip() if m else None


def used_gb(pid):
    try:
        return int((field(f"/proc/{pid}/status", "VmRSS") or "0").split()[0]) / 1e6
    except (FileNotFoundError, ProcessLookupError):
        return 0.0


def watched(command, log, memory_gb, seconds):
    """(exit code, why it was stopped or None, seconds). Stops the whole group. Errors go to a file beside the log."""
    most = int((memory_gb + ADDRESS_GB) * 1e9)

    def bound():
        resource.setrlimit(resource.RLIMIT_AS, (most, most))
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    begun, why = time.monotonic(), None
    env = dict(os.environ, OMP_PROC_BIND="false", MALLOC_ARENA_MAX="4")
    errors = Path(f"{log}.errors")
    with open(log, "x", encoding="utf-8") as out, open(errors, "x", encoding="utf-8") as err:
        p = subprocess.Popen(command, stdout=out, stderr=err, start_new_session=True, env=env, preexec_fn=bound)
        try:
            while p.poll() is None:
                if used_gb(p.pid) > memory_gb:
                    why = f"over {memory_gb:g} GB of memory"
                elif time.monotonic() - begun > seconds:
                    why = f"over {seconds:g} seconds"
                if why:
                    break
                time.sleep(0.1)
        finally:
            if p.poll() is None:
                os.killpg(p.pid, signal.SIGKILL)
            p.wait()
    said = errors.read_text(encoding="utf-8", errors="replace").strip()
    return p.returncode, why or (said or f"exit {p.returncode}" if p.returncode else None), time.monotonic() - begun


def read_log(path):
    stages = collections.defaultdict(list)
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        try:
            e = json.loads(line)
        except json.JSONDecodeError:                                   # cut off by a stop
            continue
        stages[e["stage"]].append(e)
    return stages


def judge(stages, counts, expected):
    """What is wrong, and what is missing. Exit 0 alone says neither."""
    wrong, missing = [], []
    for name, want in expected.items():
        for key, value in want.items():
            got = stages[name][0].get(key) if stages[name] else None
            if got != value:
                wrong.append(f"{name}: {key} is {got}, not {value}")
    wrong += [f"{e['wrong']} wrong walks ({e['which']})" for e in stages["walks"] if e["wrong"]]
    if not stages["walks"]:
        missing.append("walks")
    both = stages["dense_against_mixed"]
    if not both or both[0]["complete"] != "yes":
        missing.append("the check of one way of counting against the other")
    elif both[0]["wrong"]:
        wrong.append("the two ways of counting differ")
    if any(e["same_sums"] != "yes" for e in stages["hll_parts"]):
        wrong.append("HyperLogLog's parts don't add up")
    if not stages["hll_parts"]:
        missing.append("HyperLogLog in parts against in one go")
    size = counts.stat().st_size if counts.exists() else 0
    if stages["read"] and size != 4 * stages["read"][0]["categories"]:
        wrong.append(f"the counts file has {size} bytes")
    missing += sorted({f"{e['what']}: {e['why']}" for e in stages["left_out"]})
    if not stages["done"]:
        missing.append("the end of the run")
    return wrong, missing


def run(a):
    out, graph = Path(a.out), Path(a.graph)
    if min(a.memory_gb, a.minutes, a.max_load) <= 0:
        raise SystemExit("not started: a limit is not over 0")
    head, problems = git("rev-parse", "HEAD"), []
    if out.exists():
        problems.append(f"{out} exists")
    if head != a.commit:
        problems.append(f"the code is at {head}, not {a.commit}")
    if git("status", "--porcelain", "--", str(HERE)):
        problems.append("the example's files are changed")
    free, load = int(field("/proc/meminfo", "MemAvailable").split()[0]) / 1e6, os.getloadavg()[0]
    if free < a.memory_gb + SPARE_GB:
        problems.append(f"{free:.1f} GB of memory is free, under the limit of {a.memory_gb:g} and {SPARE_GB:g} to spare")
    if load > a.max_load:
        problems.append(f"the processor is busy: load {load:.2f}, over {a.max_load:g}")
    if a.full and graph.stat().st_size != FULL["bytes"]:
        problems.append(f"{graph} has {graph.stat().st_size} bytes, not {FULL['bytes']}")
    before = None
    if not problems:
        before = sha256(graph)
        if a.full and before != FULL["sha256"]:
            problems.append(f"{graph} has the hash {before}, not {FULL['sha256']}")
    if problems:
        raise SystemExit("not started: " + "; ".join(problems))
    out.mkdir(parents=True)
    program, log, counts = build(out / "full_graph_counts"), out / "log.jsonl", out / "counts.u32"
    command = [str(program), str(graph), "--counts", str(counts), "--soft-seconds", str(int(a.minutes * 40)), *a.options]
    code, why, seconds = watched(command, log, a.memory_gb, a.minutes * 60)
    same = sha256(graph) == before
    stages = read_log(log)
    wrong, missing = judge(stages, counts, {k: FULL[k] for k in ("read", "graph")} if a.full else {})
    if not same:
        wrong.append("the graph file changed")
    verdict = "failed" if code or why or wrong else "incomplete" if missing else "complete"
    receipt = {
        "verdict": verdict, "wrong": wrong, "missing": missing, "exit": code, "stopped": why, "seconds": round(seconds, 1),
        "commit": head, "command": command, "full_graph": a.full,
        "graph_sha256": before, "graph_unchanged": same, "graph_bytes": graph.stat().st_size,
        "cpu": field("/proc/cpuinfo", "model name"), "cpus_it_may_use": sorted(os.sched_getaffinity(0)),
        "load_before": load, "free_gb_before": round(free, 2),
        "compiler": subprocess.run(["g++", "--version"], capture_output=True, text=True).stdout.splitlines()[0], "flags": FLAGS,
        "sha256": {p.name: sha256(p) for p in sorted(out.iterdir()) if p.name != program.name},
        "limits": {"memory_gb": a.memory_gb, "address_space_gb": a.memory_gb + ADDRESS_GB, "minutes": a.minutes},
    }
    (out / "receipt.json").write_text(json.dumps(receipt, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=1))
    return 0 if verdict == "complete" else 1


def table(head, rows):
    print("| " + " | ".join(head) + " |\n|" + "---|" * len(head))
    for r in rows:
        print("| " + " | ".join(f"{x:,}" if isinstance(x, int) else str(x) for x in r) + " |")
    print()


def report(a):
    folder = Path(a.folder)
    receipt, stages = json.loads((folder / "receipt.json").read_text(encoding="utf-8")), read_log(folder / "log.jsonl")
    print(f"**{receipt['verdict'].capitalize()}**" + "".join(f"\n- {x}" for x in receipt["wrong"] + receipt["missing"]
                                                           + ([receipt["stopped"]] if receipt["stopped"] else [])) + "\n")
    if receipt["verdict"] == "failed":                                 # no times from a run that is wrong
        return 1
    for name in ("read", "graph", "spans", "picks_by_children", "done"):
        for e in stages[name]:
            table((name, ""), [(k, v) for k, v in e.items() if k != "stage" and not isinstance(v, list)])
    table(("walks", "checked", "wrong"), [(e["which"], e["checked"], e["wrong"]) for e in stages["walks"]])
    table(("rows", "rows", "levels", "links between rows", "seeds"),
          [(e["method"], e["rows"], e["levels"], e["links_between_rows"], e["seeds"]) for e in stages["rows"]])
    by = collections.defaultdict(list)
    for e in stages["sketch"]:
        by[e["method"]].append(e)

    def span(es, key, form="{:,}"):
        lo, hi = min(e[key] for e in es), max(e[key] for e in es)
        return form.format(lo) if lo == hi else form.format(lo) + " to " + form.format(hi)
    table(("sketch", "seeds", "rms error, large", "other pick", "tied", "larger", "over 5% larger", "merge, seconds"),
          [(m, len(es), span(es, "rms_error_on_large", "{:.2%}"), span(es, "other_pick"), span(es, "tied_with_the_right_one"),
            span(es, "larger"), span(es, "over_5_percent_larger"), f"{statistics.median(e['merge_seconds'] for e in es):.2f}") for m, es in by.items()])
    whole = collections.defaultdict(list)
    for e in stages["sketch_time"]:
        whole[e["method"], e["threads"]].append(e)
    table(("sketch, from the links on", "threads", "runs", "median seconds", "condense", "rows", "merge"),
          [(m, t, len(es), *(f"{statistics.median(e[k] for e in es):.2f}" for k in ("seconds", "condense", "rows", "merge")))
           for (m, t), es in whole.items()])
    times = collections.defaultdict(list)
    for e in stages["time"]:
        times[e["what"], e["method"], e["bits"], e["threads"], e["skip_empty"]].append(e)
    table(("exact counts", "method", "bits", "threads", "runs", "median seconds", "condense", "rows", "sweep", "row GB", "launches"),
          [(w, m, b, t, len(es), *(f"{statistics.median(e[k] for e in es):.2f}" for k in ("seconds", "condense", "rows", "sweep")),
            f"{es[0]['row_bytes'] / 1e9:.2f}", es[0]["launches"]) for (w, m, b, t, _), es in times.items()])
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="do", required=True)
    r = sub.add_parser("run")
    r.add_argument("graph")
    r.add_argument("--out", required=True)
    r.add_argument("--commit", required=True)
    r.add_argument("--full", action="store_true", help="the file must be the full English graph, by hash, and give its known numbers")
    r.add_argument("--memory-gb", type=float, default=5.0)
    r.add_argument("--minutes", type=float, default=20.0)
    r.add_argument("--max-load", type=float, default=1.0)
    r.add_argument("options", nargs="*", help="after --, options for the program")
    p = sub.add_parser("report")
    p.add_argument("folder")
    a = ap.parse_args(argv)
    return run(a) if a.do == "run" else report(a)


if __name__ == "__main__":
    sys.exit(main())
