# SPDX-License-Identifier: MIT OR Apache-2.0
"""Merge potential_lookup.py results (JSON lines) into Markdown tables.

    python3 potential_lookup_report.py lookup_cpu.jsonl lookup_gpu.jsonl
"""
import json
import sys
from collections import defaultdict

LABEL = {"tree": "random tree", "dag10": "DAG, ~5% two parents", "dag13": "DAG, 1–3 parents"}
ORDER = {"tree": 0, "dag10": 1, "dag13": 2}


def ms(x):
    return "—" if x is None else (f"{x:,.1f}" if x >= 10 else f"{x:.3f}")


def rate(x):
    return "—" if x is None else f"{x:.3g}"


def main():
    rows = [json.loads(line) for path in sys.argv[1:] for line in open(path)]
    pre = [r for r in rows if r["phase"] == "precompute"]
    look = defaultdict(dict)
    for r in rows:
        if r["phase"] == "lookup":
            look[(r["kind"], r["n"], r["method"], r["k"], r["shape"])][r["device"]] = r

    print("### Precompute\n")
    print("| Graph | N | Method | k | Device | Host prep ms | Upload ms | Compile ms | Solve ms "
          "| Residual | Z upload ms | Stored bytes | Error median | Error p95 | Error max |")
    print("|---|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in sorted(pre, key=lambda r: (ORDER[r["kind"]], r["method"], r["k"] or 0, r["device"])):
        lca = r["method"].startswith("lca")
        loaded = r.get("precompute") == "loaded"
        err = ("exact" if r.get("exact") else "MISMATCH", "", "") if lca else \
            (f"{r['err_median']:.3f}", f"{r['err_p95']:.3f}", f"{r['err_max']:.3f}")
        print(f"| {LABEL[r['kind']]} | {r['n']:,} | {r['method']} | {r['k'] or '—'} | {r['device']} | "
              f"{ms(r.get('host_prep_ms'))} | {ms(r.get('upload_ms'))} | "
              f"{'loaded' if loaded else ms(r.get('compile_ms'))} | {'loaded' if loaded else ms(r.get('solve_ms'))} | "
              f"{'—' if 'residual' not in r else format(r['residual'], '.1e')} | {ms(r.get('z_upload_ms'))} | "
              f"{r.get('z_bytes', r.get('table_bytes', 0)):,} | {err[0]} | {err[1]} | {err[2]} |")

    print("\n### Lookup (warm, ids resident on the device)\n")
    print("| Graph | Method | k | Shape | CPU ms | GPU ms | CPU pairs/s | GPU pairs/s |")
    print("|---|---|---:|---|---:|---:|---:|---:|")
    def order(key):
        kind, n, method, k, shape = key
        kind_shape, size = shape.split()
        return (ORDER[kind], kind_shape == "block", int(size.split("x")[0]), method.startswith("lca"), k or 0)
    for key in sorted(look, key=order):
        kind, n, method, k, shape = key
        cpu, gpu = look[key].get("cpu"), look[key].get("gpu")
        print(f"| {LABEL[kind]} | {method} | {k or '—'} | {shape} | {ms(cpu and cpu['ms'])} | "
              f"{ms(gpu and gpu['ms'])} | {rate(cpu and cpu['pairs_per_s'])} | {rate(gpu and gpu['pairs_per_s'])} |")


if __name__ == "__main__":
    main()
