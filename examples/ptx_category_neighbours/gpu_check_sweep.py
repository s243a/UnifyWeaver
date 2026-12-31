#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Check and time span.pl's sweep, on NumPy or on a card. See
docs/proposals/PTX_CLOSURE_SWEEP_DESIGN.md.

  gpu_check_sweep.py cpu                         no GPU: small graphs and both slices
  gpu_check_sweep.py gpu --out NEW.jsonl         the same on the card, with times
  gpu_check_sweep.py gpu --out NEW.jsonl --full GRAPH.tsv --sha256 .. --want-sha256 ..
                                                 .. and then a large graph, once, if all matched

Every count is compared: with walks down and up on small graphs, with
descendants.py on the slices, and with the hash of another program's counts
(u32 per category, in the order the names first appear) on the large graph.
Any difference, or a write outside a buffer, ends the run with an error.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import statistics
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path[:0] = [str(HERE), str(REPO / "src" / "unifyweaver" / "targets")]

import categories as C  # noqa: E402
import descendants as D  # noqa: E402
from wam_circuit_py import ptx_sweep as S  # noqa: E402

PROGRAM = [HERE / "span.pl"]
SLICES = ("wide_enwiki", "wide_simplewiki")
GB = 2 ** 30


def small_graphs() -> Iterator[Tuple[str, int, List[Tuple[int, int]]]]:
    """(name, nodes, (child, parent) links): the shapes that a sweep could get wrong."""
    yield "no links", 300, []
    yield "chain", 700, [(i + 1, i) for i in range(1, 700)]
    yield "many children", 5000, [(i, 1) for i in range(2, 4900)] + [(1, 4900)]
    diamond = [(i, 1) for i in range(2, 600)] + [(600, i) for i in range(2, 600)]
    yield "wide diamond", 700, diamond + [(i, 600) for i in range(601, 701)]
    ring = [(i, i % 400 + 1) for i in range(1, 401)]
    yield "loop with parents and children", 600, ring + [(i, 401) for i in (1, 7)] + [(402, 9), (401, 403), (403, 401)]
    for n in (255, 256, 257, 512, 1000):
        rng = random.Random(n)
        yield f"random, {n}", n, [(rng.randint(1, n), rng.randint(1, n)) for _ in range(n * 6 // 5)]


def walked(n: int, links: List[Tuple[int, int]]) -> np.ndarray:
    down: Dict[int, List[int]] = defaultdict(list)
    for c, p in set(links):
        down[p].append(c)
    return np.array(D.walked_spans(n, down)[1:])


def layout(sweep: Dict[str, Any], n: int, links: Any) -> S.Layout:
    """``links`` as the rows of broader(Child, Parent), numbered from 1."""
    columns = np.asarray(links, np.int64).reshape(-1, 2) - 1
    return S.Layout(n, columns[:, sweep["node"] - 1], columns[:, sweep["next"] - 1])


def cases() -> Iterator[Tuple[str, int, Any, np.ndarray]]:
    for name, n, links in small_graphs():
        yield name, n, links, walked(n, links)
    for name in SLICES:
        g = C.load(name)
        yield name, g.n, g.links, np.array(D.spans(g.n, g.down)[1:])


def same(name: str, got: np.ndarray, want: np.ndarray) -> None:
    wrong = np.flatnonzero(got != want)
    if len(got) != len(want) or len(wrong):
        first = [(int(i) + 1, int(got[i]), int(want[i])) for i in wrong[:5]]
        sys.exit(f"{name}: {len(wrong)} counts differ; (node, got, want): {first}")


class Log:
    def __init__(self, path: Optional[str]) -> None:
        self.file = open(path, "x", encoding="utf-8") if path else None

    def __call__(self, stage: str, **more: Any) -> None:
        line = json.dumps({"stage": stage, **more})
        print(line, flush=True)
        if self.file:
            self.file.write(line + "\n")
            self.file.flush()


def rounded(seconds: Dict[str, float]) -> Dict[str, float]:
    return {k: round(v, 4) for k, v in seconds.items()}


def cpu(sweep: Dict[str, Any], log: Log) -> None:
    for name, n, links, want in cases():
        lay = layout(sweep, n, links)
        for slices in (1, 3, 64):
            same(name, lay.answers(S.simulate(sweep, lay, slices), sweep["own_loop"]), want)
        log("simulated", graph=name, nodes=n, links=lay.links, rows=lay.rows,
            levels=len(lay.first_row) - 1, wrong=0)


def gpu(sweep: Dict[str, Any], log: Log, repeats: int) -> None:
    from cuda.bindings import driver as cu

    for name, n, links, want in cases():
        lay = layout(sweep, n, links)
        for slices in (1, 3, 64):                        # 3: the last launch is another size
            op = S.SweepOp(sweep, lay, slices=slices)
            try:
                times = []
                for _ in range(repeats if name in SLICES else 2):          # the same op again: nothing left over
                    same(name, lay.answers(op.run(limit=60), sweep["own_loop"]), want)
                    if not op.state_is_clear():
                        sys.exit(f"{name}: the kernel left bits behind")
                    times.append(sum(op.launch_ms))
                log("card", graph=name, nodes=n, links=lay.links, rows=lay.rows, wrong=0,
                    levels=len(lay.first_row) - 1, slices=op.slices, launches=len(op.launch_ms),
                    runs=len(times), median_ms=round(statistics.median(times), 3),
                    compile_seconds=round(op.seconds["compile"], 3))
            finally:
                op.close()
    log("driver", version=int(cu.cuDriverGetVersion()[1]), device=str(cu.cuDeviceGetName(128, 0)[1]))


def read_links(path: Path, sha256: str, log: Log) -> Tuple[int, np.ndarray]:
    """The links of a child<TAB>parent file, the names numbered as they come."""
    t = time.perf_counter()
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        while chunk := fh.read(2 ** 24):
            digest.update(chunk)
    found = digest.hexdigest()
    if found != sha256:
        sys.exit(f"{path} is another file: its sha256 is {found}")
    ids: Dict[bytes, int] = {}
    flat: List[int] = []
    with open(path, "rb") as fh:
        if fh.readline().rstrip(b"\r\n") != b"child\tparent":
            sys.exit("the first line is not child<TAB>parent")
        for line in fh:
            c, p = line.rstrip(b"\r\n").split(b"\t")
            flat.append(ids.setdefault(c, len(ids) + 1))
            flat.append(ids.setdefault(p, len(ids) + 1))
    links = np.array(flat, np.int32).reshape(-1, 2)
    log("read", seconds=round(time.perf_counter() - t, 2), categories=len(ids), lines=len(links), sha256=found)
    return len(ids), links


def full(sweep: Dict[str, Any], log: Log, args: argparse.Namespace, simulated: bool) -> None:
    n, links = read_links(Path(args.full), args.sha256, log)
    began = time.perf_counter()
    lay = layout(sweep, n, links)
    log("layout", seconds=round(time.perf_counter() - began, 2), parts=rounded(lay.seconds), nodes=lay.n, links=lay.links,
        components=lay.comps, rows=lay.rows, levels=len(lay.first_row) - 1, pushes=len(lay.push),
        seeds=len(lay.seed_row))
    del links
    if simulated:
        t = time.perf_counter()
        counts = S.simulate(sweep, lay, args.slices)
        more: Dict[str, Any] = {"simulated_seconds": round(time.perf_counter() - t, 1)}
    else:
        op = S.SweepOp(sweep, lay, slices=args.slices, spare=GB)
        try:
            counts = op.run(limit=args.limit)
            ms = op.launch_ms
            more = {"parts": rounded(op.seconds), "slices": op.slices, "launches": len(ms),
                    "free_bytes": op.free, "state_bytes": op.buffers["state"][1],
                    "launch_ms": {"median": round(statistics.median(ms), 2), "most": round(max(ms), 2)}}
        finally:
            op.close()
    spans = lay.answers(counts, sweep["own_loop"])
    finished = time.perf_counter()
    found = hashlib.sha256(spans.astype("<u4").tobytes()).hexdigest()
    log("full", seconds_from_links=round(finished - began, 2), **more,
        sum=int(spans.sum()), largest=int(spans.max()), sha256=found, matches=found == args.want_sha256)
    if found != args.want_sha256:
        sys.exit("the counts are not the ones expected")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("where", choices=("cpu", "gpu"))
    ap.add_argument("--out", help="a new file for the log")
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--full", help="a large graph, after everything else has matched")
    ap.add_argument("--sha256", help="of that file")
    ap.add_argument("--want-sha256", help="of its counts, u32 each, in the order of the names")
    ap.add_argument("--slices", type=int, default=64, help="thread blocks a launch, if they fit (large graph)")
    ap.add_argument("--limit", type=float, default=300, help="seconds for the launches of the large graph")
    args = ap.parse_args()
    if args.full and not (args.sha256 and args.want_sha256):
        ap.error("--full needs --sha256 and --want-sha256")
    if min(args.repeats, args.slices, args.limit) <= 0:
        ap.error("--repeats, --slices and --limit are above 0")
    log = Log(args.out)
    head = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    sweep = S.lower(PROGRAM, "span/2")
    kernel = hashlib.sha256(S.emit_sweep_ptx(sweep).encode()).hexdigest()
    log("start", commit=head, kernel_sha256=kernel, sweep=sweep)
    if args.where == "cpu":
        cpu(sweep, log)
    else:
        gpu(sweep, log, args.repeats)
    if args.full:
        full(sweep, log, args, args.where == "cpu")
    log("done")


if __name__ == "__main__":
    main()
