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


def main() -> None:
    recs = load(sys.argv[1:])
    if any(r.get("kind") == "size" for r in recs):
        print(size_table(recs))
        print()
    if any(r.get("kind") == "gpu" for r in recs):
        print(gpu_table(recs))


if __name__ == "__main__":
    main()
