#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Builds and runs full_graph_counts.cpp under limits: the distinct descendants of
every category of the full English graph, and how close sketches come (see
FULL_GRAPH_COUNTS.md). Processor only. From the repo root:

    F=examples/ptx_category_neighbours/full_graph_counts.py
    python3 $F run GRAPH.tsv --out NEW_FOLDER --commit HASH --bytes SIZE
    python3 $F report NEW_FOLDER/log.jsonl           # Markdown tables

The graph file is only read. The run is stopped, once and for good, when it uses
over --memory-gb or --minutes. It doesn't start if the folder exists, the code
isn't the named commit, the file has another size, memory is short, or the
processor is busy. receipt.json says what ran and how it ended. Needs g++.
"""

import argparse
import collections
import hashlib
import json
import os
import re
import signal
import statistics
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "full_graph_counts.cpp"
FLAGS = ["-std=c++17", "-O3", "-march=native", "-fopenmp"]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while block := fh.read(1 << 22):
            h.update(block)
    return h.hexdigest()


def git(*args):
    return subprocess.run(["git", "-C", str(HERE), *args], capture_output=True, text=True, check=True).stdout.strip()


def build(to, flags=FLAGS):
    subprocess.run(["g++", *flags, "-o", str(to), str(SOURCE)], check=True)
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
    """(exit code, why it was stopped or None, seconds). Stops the whole group."""
    begun, why = time.monotonic(), None
    env = dict(os.environ, OMP_PROC_BIND="false", MALLOC_ARENA_MAX="4")
    with open(log, "x", encoding="utf-8") as out:
        p = subprocess.Popen(command, stdout=out, stderr=subprocess.PIPE, text=True, start_new_session=True, env=env)
        try:
            while p.poll() is None:
                if used_gb(p.pid) > memory_gb:
                    why = f"over {memory_gb} GB of memory"
                elif time.monotonic() - begun > seconds:
                    why = f"over {seconds:g} seconds"
                if why:
                    break
                time.sleep(0.1)
        finally:
            if p.poll() is None:
                os.killpg(p.pid, signal.SIGKILL)
        errors = p.communicate()[1]
    return p.returncode, why or (errors.strip() or None if p.returncode else None), time.monotonic() - begun


def run(a):
    out, graph = Path(a.out), Path(a.graph)
    head = git("rev-parse", "HEAD")
    problems = []
    if out.exists():
        problems.append(f"{out} exists")
    if head != a.commit:
        problems.append(f"the code is at {head}, not {a.commit}")
    if git("status", "--porcelain", "--", str(HERE)):
        problems.append("the example's files are changed")
    if a.bytes is not None and graph.stat().st_size != a.bytes:
        problems.append(f"{graph} has {graph.stat().st_size} bytes, not {a.bytes}")
    free, load = int(field("/proc/meminfo", "MemAvailable").split()[0]) / 1e6, os.getloadavg()[0]
    if free < a.memory_gb:
        problems.append(f"{free:.1f} GB of memory is free, under the limit of {a.memory_gb}")
    if load > a.max_load:
        problems.append(f"the processor is busy: load {load:.2f}, over {a.max_load}")
    if problems:
        raise SystemExit("not started: " + "; ".join(problems))
    out.mkdir(parents=True)
    program = build(out / "full_graph_counts")
    before = sha256(graph)
    command = [str(program), str(graph), "--counts", str(out / "counts.u32"), "--soft-seconds", str(int(a.minutes * 30)), *a.options]
    code, why, seconds = watched(command, out / "log.jsonl", a.memory_gb, a.minutes * 60)
    receipt = {
        "commit": head, "command": command, "exit": code, "stopped": why, "seconds": round(seconds, 1),
        "graph_sha256": before, "graph_unchanged": sha256(graph) == before, "graph_bytes": graph.stat().st_size,
        "cpu": field("/proc/cpuinfo", "model name"), "cpus": os.cpu_count(), "load_before": load, "free_gb_before": round(free, 2),
        "compiler": subprocess.run(["g++", "--version"], capture_output=True, text=True).stdout.splitlines()[0], "flags": FLAGS,
        "sha256": {p.name: sha256(p) for p in sorted(out.iterdir()) if p.name != program.name},
        "limits": {"memory_gb": a.memory_gb, "minutes": a.minutes},
    }
    (out / "receipt.json").write_text(json.dumps(receipt, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=1))
    return 0 if code == 0 and why is None and receipt["graph_unchanged"] else 1


def table(head, rows):
    print("| " + " | ".join(head) + " |\n|" + "---|" * len(head))
    for r in rows:
        print("| " + " | ".join(f"{x:,}" if isinstance(x, int) else str(x) for x in r) + " |")
    print()


def report(a):
    stages = collections.defaultdict(list)
    for line in Path(a.log).read_text(encoding="utf-8").splitlines():
        e = json.loads(line)
        stages[e["stage"]].append(e)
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
    table(("sketch", "seeds", "rms error, large", "other pick", "tied", "larger", "over 5% larger", "seconds"),
          [(m, len(es), span(es, "rms_error_on_large", "{:.2%}"), span(es, "other_pick"), span(es, "tied_with_the_right_one"),
            span(es, "larger"), span(es, "over_5_percent_larger"), f"{statistics.median(e['seconds'] for e in es):.2f}") for m, es in by.items()])
    times = collections.defaultdict(list)
    for e in stages["time"]:
        times[e["what"], e["method"], e["bits"], e["threads"], e["skip_empty"]].append(e)
    table(("exact counts", "method", "bits", "threads", "runs", "seconds", "condense", "rows", "sweep", "row GB", "launches"),
          [(w, m, b, t, len(es), *(f"{statistics.median(e[k] for e in es):.2f}" for k in ("seconds", "condense", "rows", "sweep")),
            f"{es[0]['row_bytes'] / 1e9:.2f}", es[0]["launches"]) for (w, m, b, t, _), es in times.items()])
    for e in stages["left_out"]:
        print("Left out:", json.dumps({k: v for k, v in e.items() if k != "stage"}))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="do", required=True)
    r = sub.add_parser("run")
    r.add_argument("graph")
    r.add_argument("--out", required=True)
    r.add_argument("--commit", required=True)
    r.add_argument("--bytes", type=int)
    r.add_argument("--memory-gb", type=float, default=6.0)
    r.add_argument("--minutes", type=float, default=20.0)
    r.add_argument("--max-load", type=float, default=1.0)
    r.add_argument("options", nargs="*", help="after --, options for the program")
    p = sub.add_parser("report")
    p.add_argument("log")
    a = ap.parse_args(argv)
    return run(a) if a.do == "run" else report(a)


if __name__ == "__main__":
    sys.exit(main())
