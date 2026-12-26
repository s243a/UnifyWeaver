#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Markdown tables from findall_trace.py's JSON lines (size and gpu records).

    python3 benchmarks/ptx_findall_trace/report.py size.jsonl [gpu.jsonl ...]
"""

from __future__ import annotations

import json
import sys
from typing import Any, Dict, List


def load(paths: List[str]) -> List[Dict[str, Any]]:
    out = []
    for p in paths:
        with open(p) as fh:
            out += [json.loads(line) for line in fh if line.strip().startswith("{")]
    return out


def name(r: Dict[str, Any]) -> str:
    n = r["workload"]
    if r.get("trimmed"):
        n += f", trimmed {r['trimmed']}"
    if r.get("hub"):
        n += f", hub {r['hub']}"
    return n


def size_table(recs: List[Dict[str, Any]]) -> str:
    rows = ["| workload | pred | S | M | rows over M | findall IR ops | count IR ops | findall PTX instr | count PTX instr | lower s | parity |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for r in recs:
        if r.get("kind") != "size":
            continue
        f, c = r["findall"], r["count"]
        par = r.get("parity", {})
        rows.append(f"| {name(r)} | {r['pred']} | {f.get('S_classifier')} | {r['M']} | "
                    f"{100 * r['share_over_M']:.2f}% | {f.get('ir_ops', f.get('error'))} | "
                    f"{c.get('ir_ops', c.get('error'))} | {f.get('ptx_instr', '')} | {c.get('ptx_instr', '')} | "
                    f"{f.get('lower_s', '')} | {'ok' if par.get('ok') else par.get('ok', '-')} |")
    return "\n".join(rows)


def gpu_table(recs: List[Dict[str, Any]]) -> str:
    rows = ["| workload | pred | M | findall ops | outcome | JIT s findall / count | peak RSS MB | R | kernel ms findall / count | op ms findall / count | e2e ms findall / count | dense / CSR bytes |",
            "|---|---|---:|---:|---|---|---:|---:|---|---|---|---|"]
    for r in recs:
        if r.get("kind") != "gpu":
            continue
        cold = r.get("cold", {})
        jit = "/".join(str(cold.get(k, {}).get("jit_s", "-")) for k in ("findall", "count"))
        warm = r.get("warm") or {"-": None}
        for R, st in warm.items():
            if st is None:
                rows.append(f"| {name(r)} | {r['pred']} | {r['M']} | {r.get('findall_ir_ops')} | "
                            f"{r['outcome']} ({r.get('last_phase', '')}) | {jit} | {r.get('peak_host_rss_mb', '')} | - | - | - | - | - |")
                continue
            def pair(k):
                def one(role):
                    v = st.get(f"{role}_{k}")
                    return f"{v['median']:.3f}" if v else "-"
                return f"{one('findall')} / {one('count')}"
            b = st["bytes"]
            rows.append(f"| {name(r)} | {r['pred']} | {r['M']} | {r.get('findall_ir_ops')} | {r['outcome']} | "
                        f"{jit} | {r.get('peak_host_rss_mb')} | {R} | {pair('kernel_ms')} | {pair('op_ms')} | "
                        f"{pair('e2e_ms')} | {b['findall_dense_out']:,} / {b['csr_equivalent']:,} |")
    return "\n".join(rows)


def compared(r: Dict[str, Any]) -> bool:
    """A ``--compare``, ``--consumers``, ``--folds`` or ``--items`` record: more
    roles than the pair."""
    return any(f"{role}_ir_ops" in r for role in ("select", "length", "total", "kept"))


def compare_table(recs: List[Dict[str, Any]]) -> str:
    """``--compare`` runs (step 4): one line per role, JIT level and batch."""
    rows = ["| workload | pred | M | role | IR ops | JIT level | JIT s alone | RSS MB alone | R | kernel ms | op ms | e2e ms |",
            "|---|---|---:|---|---:|---|---:|---:|---:|---:|---:|---:|"]
    label = {"findall": "store", "select": "select", "count": "count",
             "findall_all": "store, all reads", "select_all": "select, all reads",
             "length": "length read", "last": "last item read",
             "span": "two items read",
             "sum": "sum, by aggregate_all", "total": "sum, by foldl over pairs",
             "nearest": "nearest, by foldl over pairs", "pairs": "store, pairs",
             "scan": "under 0, from the facts", "kept": "under 0, by member/2",
             "first": "first under 0, by member/2"}
    for r in recs:
        if r.get("kind") != "gpu" or not compared(r):
            continue
        if r["outcome"] != "ok":
            rows.append(f"| {name(r)} | {r['pred']} | {r['M']} | {r['outcome']} "
                        f"({r.get('last_phase', '')}) | | | | | | | | |")
        for R, st in r.get("warm", {}).items():
            for role, cold in r["cold"].items():
                if not isinstance(cold, dict):
                    continue
                base = role.split("@")[0]
                alone = r.get("cold_alone", {}).get(role, {})
                level = cold.get("jit_opt_level")
                ms = [f"{st[f'{role}_{k}']['median']:.3f}" for k in ("kernel_ms", "op_ms", "e2e_ms")]
                rows.append(f"| {name(r)} | {r['pred']} | {r['M']} | {label[base]} | "
                            f"{r.get(base + '_ir_ops')} | {'default' if level is None else level} | "
                            f"{alone.get('jit_s', '-')} | {alone.get('peak_host_rss_mb', '-')} | {R} | "
                            + " | ".join(ms) + " |")
    return "\n".join(rows)


def main() -> None:
    recs = load(sys.argv[1:])
    if any(r.get("kind") == "size" for r in recs):
        print(size_table(recs))
        print()
    if any(r.get("kind") == "gpu" for r in recs):
        print(gpu_table(recs))
    if any(map(compared, recs)):
        print()
        print(compare_table(recs))


if __name__ == "__main__":
    main()
