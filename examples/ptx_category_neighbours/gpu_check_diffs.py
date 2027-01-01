#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Check and time the updates by diffs of closest.pl's counts and picks, on a card.
See docs/proposals/PTX_SWEEP_DIFFS_DESIGN.md. From the repo root:

    G=examples/ptx_category_neighbours/gpu_check_diffs.py
    python3 $G run GRAPH.tsv --out NEW_FOLDER --commit HASH          the card, once
    python3 $G run GRAPH.tsv --out NEW_FOLDER --commit HASH --cpu    a rehearsal without one

One run has three parts, and a part starts only if the one before was right.

1. *Small graphs:* random edits, both answers compared with walks after each.
2. *The start:* the full graph's counts and picks, by the hashes that are known.
3. *The edits:* a list fixed by its seed. Categories are moved, one at a time and up
   to 1,000 together. Each update's parts are timed. One whose changed part is too
   large is a whole recount, and is logged like the others. At the end the card's
   tables are compared with the host's, the counts with a recount of the changed
   graph by the sweep as it was merged, and the picks with picks worked out from
   the facts.

It runs in a process of its own under the limits and guards of gpu_check_sweep.py:
it doesn't start if the folder exists, the code isn't the named commit, or the
machine or the card is busy, and it is stopped over --minutes or --memory-gb. The
verdict is ``failed`` for a wrong answer, ``incomplete`` for any other early end,
else ``complete``. No retry. Nothing is installed, and the graph is only read.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import statistics
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

import gpu_check_sweep as G
from wam_circuit_py import ptx_sweep_diffs as D

S = G.S
SEED = 20270101
SMALL = 60                                            # graphs, with EDITS updates each
EDITS = 5
# (categories moved together, how often, only those with at most so many below them)
PLAN = [(1, 200, None), (10, 10, None), (100, 5, None), (1000, 3, 512)]
PICKS_SHA256 = "210d1ff6aded5840931af0f1aa40457c860ad56094f3ba91ea524ac38ea0c3e2"      # of the run of 1 January 2027


def digest(answers: np.ndarray) -> str:
    return hashlib.sha256(np.asarray(answers).astype("<u4").tobytes()).hexdigest()


def moves(rng: np.random.Generator, live: D.Live, links: np.ndarray, pool: np.ndarray, many: int) -> Tuple[List, List]:
    """(add, remove): ``many`` links out of ``pool``, both as the facts were at the start,
    and for each its child under the parent of another link. Those that are gone are left out."""
    add, remove, taken = [], [], set()
    for a, b in zip(rng.integers(0, len(pool), many).tolist(), rng.integers(0, len(links), many).tolist()):
        fact, parent = tuple(pool[a].tolist()), int(links[b, 1])
        if fact not in taken and parent != fact[0] and live.has(*fact):
            taken.add(fact)
            remove.append(fact)
            add.append((fact[0], parent))
    return add, remove


def small(log: G.Log, pick: Dict[str, Any], engine: Any) -> None:
    rng, ways = random.Random(SEED), Counter()
    for g in range(SMALL):
        n = rng.randint(2, 300)
        facts = [(rng.randint(1, n), rng.randint(1, n)) for _ in range(rng.randint(0, 2 * n))]
        if g % 2:
            facts = [(max(f), min(f)) for f in facts]
        # tables with little room, and every third graph swept whole each time
        live = D.Live(pick, n, facts, engine, share=0 if g % 3 == 2 else 1e9, slots=2, spare=9)
        for _ in range(EDITS):
            remove = rng.sample(facts, min(len(facts), rng.randint(0, 4)))
            add = [(rng.randint(1, n), rng.randint(1, n)) for _ in range(rng.randint(0, 4))] + remove[:1]
            for f in remove:
                facts.remove(f)
            facts += add
            stats = G.outside(live.update, add=add, remove=remove)
            ways[stats["way"]] += 1
            ways["tables made anew"] += stats["anew"]
            counts = G.reached(n, facts)
            G.same(f"graph {g}, counts", live.counts(), counts)
            G.same(f"graph {g}, picks", live.picks(), G.picked(n, facts, counts))
            G.outside(live.check)
    log("small", graphs=SMALL, updates=SMALL * EDITS, wrong=0, ways=dict(ways))


def whole(pick: Dict[str, Any], n: int, links: np.ndarray, card: bool) -> np.ndarray:
    """The counts by the sweep as it ran before, on a layout and an op of its own."""
    lay = G.layout(pick["sweep"], n, links)
    if not card:
        return lay.answers(S.simulate(pick["sweep"], lay, 64), "excluded")
    op = S.SweepOp(pick["sweep"], lay, spare=G.CARD_SPARE)
    try:
        return lay.answers(G.outside(op.run), "excluded")
    finally:
        op.close()


def full(log: G.Log, pick: Dict[str, Any], engine: Any, a: argparse.Namespace, want: Dict[str, Any]) -> None:
    t = time.perf_counter()
    n, links, found = G.read_links(Path(a.graph))
    log("read", seconds=round(time.perf_counter() - t, 2), categories=n, lines=len(links), sha256=found)
    if found != want["sha256"]:
        raise ValueError("this isn't the graph that was asked for")
    t = time.perf_counter()
    known = np.fromfile(a.counts, "<u4") if a.counts else None
    live = D.Live(pick, n, links, engine, counts=known)
    log("started", seconds=round(time.perf_counter() - t, 2), counts_sha256=digest(live.counts()),
        picks_sha256=digest(live.picks()), up_words=live.up.end, down_words=live.down.end,
        most_parents=int(live.up.used.max()), most_children=int(live.down.used.max()))
    if digest(live.counts()) != want["counts_sha256"] or digest(live.picks()) != want["picks_sha256"]:
        raise G.Wrong("the counts or picks at the start aren't the ones that are known")
    below, rng = live.counts(), np.random.default_rng(SEED)
    for many, times, most in want["plan"]:
        pool = links if most is None else links[below[links[:, 0] - 1] <= most]
        for _ in range(times):
            add, remove = moves(rng, live, links, pool, many)
            stats = G.outside(live.update, add=add, remove=remove)
            ms = {k: round(1000 * v, 3) for k, v in stats.pop("seconds").items()}
            log("update", many=many, moved=len(add), **stats, ms=ms, pick_launch_ms=round(engine.pick_ms, 3))
    G.outside(live.check)
    facts = live.facts()
    counts, picks = live.counts(), live.picks()
    live.release()                                    # room on the card for the recount
    out = Path(a.out)
    counts.astype("<u4").tofile(out / "counts.u32")
    picks.astype("<u4").tofile(out / "picks.u32")
    facts.astype("<u4").tofile(out / "facts.u32")
    t = time.perf_counter()
    again = whole(pick, n, facts, not a.cpu) if not a.counts else counts      # a rehearsal leaves it to the C++ program
    G.same("the counts at the end", counts, again)
    G.same("the picks at the end", picks, G.picked(n, facts, again))
    log("end", seconds=round(time.perf_counter() - t, 2), recounted=not a.counts, updates=live.number, facts=len(facts),
        counts_changed=int((counts != below).sum()), counts_sha256=digest(counts), picks_sha256=digest(picks))


def child(a: argparse.Namespace) -> int:
    log = G.Log(Path(a.out) / "log.jsonl")
    try:
        pick, want = S.lower_pick(G.PICKS, G.CLOSEST), json.loads(a.want)
        kernels = "".join((S.emit_sweep_ptx(pick["sweep"]), S.emit_pick_ptx(pick, live=True), D.emit_write_ptx()))
        log("start", kernels_sha256=hashlib.sha256(kernels.encode()).hexdigest(), numpy=np.__version__,
            python=sys.version.split()[0])
        if not a.cpu:
            G.the_card(log, a.card)
        engine = D.NumpyEngine(pick) if a.cpu else D.CardEngine(pick, spare=G.CARD_SPARE)
        try:
            small(log, pick, engine)
            full(log, pick, engine, a, want)
        finally:
            engine.close()
        log("done")
        return 0
    except G.Wrong as e:
        log("wrong", what=str(e)[:3000])
        return G.WRONG
    except Exception as e:                            # the driver, memory, a file: says nothing about answers
        cause = f" ({type(e.__cause__).__name__}: {e.__cause__})" if e.__cause__ else ""
        if isinstance(e.__cause__, AssertionError):   # something outside a buffer was written
            log("wrong", what=f"{e}{cause}"[:3000])
            return G.WRONG
        log("stopped", why=f"{type(e).__name__}: {e}{cause}"[:3000])
        return G.STOPPED


def judge(a: argparse.Namespace, log: List[Dict[str, Any]], want: Dict[str, Any], code: int,
          why: Optional[str]) -> Tuple[str, List[str]]:
    """The verdict and what is behind it. A clean exit alone is not enough."""
    stages = Counter(e["stage"] for e in log)
    wrong = [e["what"] for e in log if e["stage"] == "wrong"]
    short = [e["why"] for e in log if e["stage"] == "stopped"] + ([why] if why else [])
    due = {"start": 1, "small": 1, "read": 1, "started": 1, "update": sum(t for _m, t, _ in want["plan"]), "end": 1, "done": 1,
           **({} if a.cpu else {"card": 1})}
    if stages != due:
        short.append(f"the log has {dict(stages)}, not {due}")
    else:
        by = {e["stage"]: e for e in log}
        if (by["started"]["counts_sha256"], by["started"]["picks_sha256"]) != (want["counts_sha256"], want["picks_sha256"]):
            wrong.append("the start in the log isn't the one that is known")
        if Counter(e["many"] for e in log if e["stage"] == "update") != Counter({m: t for m, t, _ in want["plan"]}):
            short.append("the updates aren't those of the plan")
        for name in ("counts", "picks"):
            path = Path(a.out) / f"{name}.u32"
            if not path.exists() or G.sha256(path) != by["end"][f"{name}_sha256"]:
                short.append(f"the {name} file isn't what the log says")
        if not by["end"]["recounted"] and not a.cpu:
            short.append("the end wasn't recounted")
    if G.sha256(Path(a.graph)) != want["sha256"]:
        short.append("the graph file changed during the run")
    if G.git("rev-parse", "HEAD") != a.commit or G.git("status", "--porcelain", "--", *G.CODE):
        short.append("the code changed during the run")
    if wrong:
        return "failed", wrong + short
    if code or short:
        return "incomplete", short or [f"ended with code {code}, cause not known"]
    return "complete", []


def times(log: List[Dict[str, Any]]) -> Dict[str, Any]:
    """For each size of update: how many went which way, and the milliseconds."""
    out = {}
    for many in sorted({e["many"] for e in log if e["stage"] == "update"}):
        here = [e for e in log if e["stage"] == "update" and e["many"] == many]
        ms = sorted(e["ms"]["all"] for e in here)
        out[str(many)] = {"ways": dict(Counter(e["way"] for e in here)), "median_ms": round(statistics.median(ms), 1),
                          "90%_ms": ms[math.ceil(.9 * len(ms)) - 1], "most_ms": ms[-1]}
    return out


def watch(a: argparse.Namespace) -> int:
    want = {**G.FULL, "picks_sha256": PICKS_SHA256, "plan": PLAN}
    if (a.want or a.counts) and not a.cpu:
        raise SystemExit("not started: --want and --counts are for --cpu")
    want.update(json.loads(a.want) if a.want else {})
    if not all(math.isfinite(x) and x > 0 for x in (a.memory_gb, a.minutes, a.max_load, a.card_free_mib)):
        raise SystemExit("not started: a limit is not a number over 0")
    bad, before = G.problems(a, want)
    graph = Path(a.graph)
    if not graph.is_file() or graph.stat().st_size != want["bytes"]:
        bad.append(f"{graph} isn't a file of {want['bytes']} bytes")
    elif not bad and G.sha256(graph) != want["sha256"]:
        bad.append(f"{graph} is another file")
    if bad:
        raise SystemExit("not started: " + "; ".join(bad))
    out = Path(a.out)
    out.mkdir(parents=True)
    receipt = {"verdict": "incomplete", "why": ["not ended"], "do": "diffs", "cpu": a.cpu, **before,
               "limits": {"minutes": a.minutes, "memory_gb": a.memory_gb, "card_spare_bytes": G.CARD_SPARE}}

    def save() -> None:
        (out / "part").write_text(json.dumps(receipt, indent=1) + "\n", encoding="utf-8")
        os.replace(out / "part", out / "receipt.json")
    save()                                            # before anything touches the card
    command = [sys.executable, str(Path(__file__).resolve()), "run", a.graph, "--child", "--out", str(out),
               "--commit", a.commit, "--want", json.dumps(want)]
    command += ["--cpu"] if a.cpu else ["--card", before["card"]["name"]]
    command += ["--counts", a.counts] if a.counts else []
    begun = time.monotonic()
    code, why, most = G.watched(command, out / "errors.txt", a.memory_gb, a.minutes * 60)
    log = G.read_log(out / "log.jsonl")
    receipt["verdict"], receipt["why"] = judge(a, log, want, code, why)
    receipt.update(exit=code, seconds=round(time.monotonic() - begun, 1), most_memory_gb=round(most, 2), times=times(log),
                   kernels_sha256=next((e["kernels_sha256"] for e in log if e["stage"] == "start"), None),
                   sha256={p.name: G.sha256(p) for p in sorted(out.iterdir()) if p.name not in ("receipt.json", "part")})
    save()
    print(json.dumps(receipt, indent=1))
    return {"complete": 0, "failed": G.WRONG}.get(receipt["verdict"], G.STOPPED)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p = ap.add_subparsers(dest="do", required=True).add_parser("run")
    p.add_argument("graph")
    p.add_argument("--out", required=True, help="a new folder")
    p.add_argument("--commit", required=True, help="the code that was reviewed")
    p.add_argument("--minutes", type=float, default=10.0)
    p.add_argument("--memory-gb", type=float, default=6.0)
    p.add_argument("--max-load", type=float, default=1.0)
    p.add_argument("--card-free-mib", type=int, default=2500)
    p.add_argument("--cpu", action="store_true", help="a rehearsal, the simulator in the card's place")
    p.add_argument("--counts", help="for --cpu: the counts at the start, which take the simulator minutes")
    for hidden in ("--want", "--card"):
        p.add_argument(hidden, help=argparse.SUPPRESS)
    p.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    return child(a) if a.child else watch(a)


if __name__ == "__main__":
    sys.exit(main())
