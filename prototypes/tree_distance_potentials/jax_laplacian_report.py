# SPDX-License-Identifier: MIT OR Apache-2.0
"""Merge jax_laplacian.py results (JSON lines) into Markdown tables.

    python3 jax_laplacian_report.py results_cpu.jsonl results_gpu.jsonl
"""
import json
import sys
from collections import defaultdict

ORDER = {"tree": 0, "dag10": 1, "dag13": 2, "path": 3}
LABEL = {"tree": "random tree", "dag10": "DAG, ~5% two parents",
         "dag13": "DAG, 1–3 parents", "path": "chain"}


def load(paths):
    rows = defaultdict(dict)
    for path in paths:
        for line in open(path):
            r = json.loads(line)
            key = (r["dtype"], r["kind"], r["n"], r["k"], r["problem"])
            rows[key][r["device"]] = r
    return rows


def fmt_ms(x):
    return f"{x:,.1f}" if x >= 10 else f"{x:.2f}"


def check(r):
    if "tree_max_abs_err" in r:
        return f"hops ±{r['tree_max_abs_err']:.1e}"
    if "dag_pinv_max_abs_err" in r:
        return f"pinv ±{r['dag_pinv_max_abs_err']:.1e}"
    if "exact" in r:
        return "exact" if r["exact"] else "MISMATCH"
    return ""


def main():
    rows = load(sys.argv[1:])
    print("† Elapsed time only: at least one device stopped with a true residual more than")
    print("10× above the requested tolerance, so the two times are not for the same answer.\n")
    keys = sorted(rows, key=lambda k: (k[0], ORDER[k[1]], k[2], k[4].startswith("lca"), k[4], k[3]))
    print("| dtype | Graph | N | k | Problem | CPU solve ms | GPU solve ms | GPU speedup "
          "| CPU residual | GPU residual | GPU col. error | GPU check | GPU upload ms | GPU compile ms |")
    print("|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---|---:|---:|")
    for key in keys:
        dtype, kind, n, k, problem = key
        cpu, gpu = rows[key].get("cpu"), rows[key].get("gpu")
        ref = gpu or cpu
        lca = problem.startswith("lca")
        speed = f"{cpu['solve_ms'] / gpu['solve_ms']:.1f}×" if cpu and gpu else "—"
        if cpu and gpu and not lca and max(cpu["residual"], gpu["residual"]) > 10 * ref["tol"]:
            speed += "†"  # elapsed time only: a device missed the requested residual
        res = lambda r: "—" if r is None or lca else f"{r['residual']:.1e}"
        print(f"| {dtype} | {LABEL[kind]} | {n:,} | {k} | {problem} | "
              f"{fmt_ms(cpu['solve_ms']) if cpu else '—'} | {fmt_ms(gpu['solve_ms']) if gpu else '—'} | "
              f"{speed} | {res(cpu)} | {res(gpu)} | "
              f"{'—' if lca or gpu is None else format(gpu['col_error'], '.1e')} | "
              f"{check(gpu) if gpu else check(cpu)} | "
              f"{fmt_ms(ref['upload_ms'])} | {fmt_ms(ref['compile_ms'])} |")


if __name__ == "__main__":
    main()
