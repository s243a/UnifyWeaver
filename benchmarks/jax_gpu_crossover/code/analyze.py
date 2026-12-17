# SPDX-License-Identifier: MIT OR Apache-2.0
"""Summarise raw/jax.jsonl + raw/swi.jsonl -> summary.md and cells.csv."""
import json, os, csv, statistics as st
from collections import defaultdict
from pathlib import Path
# Results directory: XBENCH_OUT, or the benchmark folder itself. raw/ and cells.csv are not committed.
X = Path(os.environ.get("XBENCH_OUT", Path(__file__).resolve().parent.parent)); RAW = X / "raw"
cells, metas, skips = [], [], []
for l in open(RAW / "jax.jsonl"):
    r = json.loads(l); {"cell": cells, "meta": metas, "skip": skips}[r["kind"]].append(r)
swi = {r["config"]: r for r in map(json.loads, open(RAW / "swi.jsonl"))} if (RAW / "swi.jsonl").exists() else {}
med = st.median
def rng(v): return (med(v), min(v), max(v))
# per run: medians of rep-aligned sums
per = defaultdict(lambda: defaultdict(list))  # (cfg,dev,B,arm) -> metric -> [per-run medians]
for c in cells:
    k = (c["config"], c["device"], c["B"], c["arm"]); R = len(c["compute"])
    dev_only = [c["send"][i] + c["compute"][i] + c["copy"][i] for i in range(R)]
    e2e_np = [c["pack_np"][i] + dev_only[i] + c["dec_np"][i] for i in range(R)]
    m = per[k]
    for s in ("pack_py", "pack_np", "send", "compute", "copy", "dec_py", "dec_np"):
        if c[s]: m[s].append(med(c[s]))
    m["dev_only"].append(med(dev_only)); m["e2e_np"].append(med(e2e_np))
    if c["python"]:
        m["e2e_py"].append(med([c["pack_py"][i] + dev_only[i] + c["dec_py"][i] for i in range(R)]))
    m["compile"].append(c["first_ms"] - med(c["compute"]))
def get(cfg, dev, B, arm, metric):
    v = per.get((cfg, dev, B, arm), {}).get(metric)
    return rng(v) if v else None
def swi_ms(cfg, B, arm):
    r = swi.get(cfg)
    if not r: return None, False
    mode = "integer" if arm == "integer" else "decoded"
    rows = {x["size"]: med(x["ms"]) for x in r["rows"] if x["mode"] == mode}
    if B in rows: return rows[B], False
    top = max(rows); return rows[top] * B / top, True  # linear extrapolation (SWI is sequential per pair)
configs = list(dict.fromkeys(c["config"] for c in cells))
sizes = lambda cfg: sorted({c["B"] for c in cells if c["config"] == cfg})
f = lambda x: "–" if x is None else (f"{x:,.0f}" if x >= 100 else f"{x:.3g}")
def fr(t): return "–" if t is None else f"{f(t[0])} [{f(t[1])}–{f(t[2])}]"
def nruns(cfg, dev): return len({c["run"] for c in cells if c["config"] == cfg and c["device"] == dev})

def crossing(cfg, arm, metric, comp):
    """Smallest grid B from which GPU <= comparator at every larger measured B; plus first win."""
    Bs = [B for B in sizes(cfg) if get(cfg, "gpu", B, arm, metric)]
    wins = []
    for B in Bs:
        g = get(cfg, "gpu", B, arm, metric)[0]
        if comp == "jaxcpu":
            o = get(cfg, "cpu", B, arm, metric); o = o and o[0]
        else:
            o, _ = swi_ms(cfg, B, arm)
            if metric == "e2e_py" and B > 16384 and cfg not in ("headline_bin1M_random", "small_bin255_random"): o = None
        if o is None: continue
        wins.append((B, g <= o))
    if not wins: return "n/a"
    if all(w for _, w in wins): return f"≤{wins[0][0]:,} (wins at every size)"
    if not any(w for _, w in wins): return f">{wins[-1][0]:,} (never)"
    last_loss = max(B for B, w in wins if not w)
    after = [B for B, w in wins if B > last_loss]
    first_win = min(B for B, w in wins if w)
    s = f"{last_loss:,}–{after[0]:,}" if after else f">{last_loss:,} (never stays ahead)"
    if first_win < last_loss: s += f" (first win {first_win:,}, not monotone)"
    return s

out = ["# GPU crossover: #4469 resident JAX tree distance (scratch benchmark)", ""]
m0 = [m for m in metas if m["device"] == "gpu"][:1]
out.append(f"Device: {m0[0]['device_kind'] if m0 else '?'}; JAX {m0[0]['jax'] if m0 else '?'}. Times are ms per batch (one call per batch), "
           "median across runs [min–max of per-run medians]. `py` = PR's Python pack loop + `readout`; `np` = NumPy pack/decode (scratch). "
           "SWI = #4468 `distance_batch/4` (integer / decoded) on the same tree and pairs; sizes above 65,536 are linear extrapolations (marked *).")
out.append("")
out.append("## Setup per configuration")
out.append("| config | nodes | max depth | table bytes | prepare (NumPy) ms | PR prepare ms | placement cold ms (GPU) | repeat placement ms (GPU) | placement cold ms (CPU) | runs gpu/cpu | SWI prepare ms | SWI parity |")
out.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---|")
for cfg in configs:
    g = [m for m in metas if m["config"] == cfg and m["device"] == "gpu"]; cp = [m for m in metas if m["config"] == cfg and m["device"] == "cpu"]
    if not g: continue
    a = g[0]; pr = [m["prepare_pr_ms"] for m in g + cp if m.get("prepare_pr_ms")]
    chk = [v for m in g + cp for k, v in m.items() if k.startswith("swi_check_")]
    full = sum(v["checked"] for m in g + cp for k, v in m.items() if k.endswith("_full"))
    mism = sum(c["mismatches"] for c in chk); tot = sum(c["checked"] for c in chk)
    out.append(f"| {cfg} | {a['nodes']:,} | {a['max_depth']} | {a['table_bytes']:,} | {fr(rng([m['prepare_np_ms'] for m in g+cp]))} | "
               f"{fr(rng(pr)) if pr else '–'} | {fr(rng([m['place_cold_ms'] for m in g]))} | {fr(rng([med(m['place_repeat_ms']) for m in g]))} | "
               f"{fr(rng([m['place_cold_ms'] for m in cp])) if cp else '–'} | {nruns(cfg,'gpu')}/{nruns(cfg,'cpu')} | "
               f"{f(swi[cfg]['prepare_ms']) if cfg in swi else '–'} | {tot:,} checks ({full:,} in full-batch checks), {mism} mismatches |")
out.append("")
def stage_table(cfg):
    out.append(f"### {cfg}")
    out.append("| B | arm | dev | pack py | pack np | send | compute | copy | decode py | decode np | compile≈ | e2e py | e2e np | SWI |")
    out.append("|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for B in sizes(cfg):
        for arm in ("integer", "phase"):
            for dev in ("gpu", "cpu"):
                g = lambda m: get(cfg, dev, B, arm, m)
                if not g("compute"): continue
                s, ex = swi_ms(cfg, B, arm)
                sw = "" if dev == "cpu" else ("–" if s is None else f(s) + ("*" if ex else ""))
                out.append(f"| {B:,} | {arm} | {dev} | " + " | ".join(
                    f(g(m)[0]) if g(m) else "–" for m in ("pack_py", "pack_np", "send", "compute", "copy", "dec_py", "dec_np", "compile")) +
                    f" | {fr(g('e2e_py'))} | {fr(g('e2e_np'))} | {sw} |")
    out.append("")
# headline speedups
H = "headline_bin1M_random"; HB = 16384
out.append(f"## Headline: complete binary tree, {1048575:,} nodes, {HB:,} random pairs")
out.append("| arm | host | GPU ms | JAX-CPU ms | SWI ms | GPU vs SWI | GPU vs JAX-CPU |")
out.append("|---|---|---:|---:|---:|---:|---:|")
for arm in ("integer", "phase"):
    for host in ("py", "np"):
        g = get(H, "gpu", HB, arm, "e2e_" + host); c = get(H, "cpu", HB, arm, "e2e_" + host); s, _ = swi_ms(H, HB, arm)
        if g:
            out.append(f"| {arm} | {host} | {fr(g)} | {fr(c)} | {f(s)} | {s / g[0]:.1f}× [{s/g[2]:.1f}–{s/g[1]:.1f}] | {c[0] / g[0]:.2f}× |" if s and c else f"| {arm} | {host} | {fr(g)} | {fr(c)} | {f(s)} | – | – |")
out.append("")
out.append("## Break-even batch size (GPU end-to-end ≤ comparator), bracketed on the grid")
out.append("Bracket `a–b`: GPU loses at `a` and wins at every measured size from `b` up. Medians across runs.")
out.append("")
out.append("| config | arm | GPU vs JAX-CPU (py host) | GPU vs JAX-CPU (np host) | GPU vs JAX-CPU (device stages only) | GPU vs SWI (py host) | GPU vs SWI (np host) |")
out.append("|---|---|---|---|---|---|---|")
for cfg in configs:
    for arm in ("integer", "phase"):
        out.append(f"| {cfg} | {arm} | {crossing(cfg, arm, 'e2e_py', 'jaxcpu')} | {crossing(cfg, arm, 'e2e_np', 'jaxcpu')} | "
                   f"{crossing(cfg, arm, 'dev_only', 'jaxcpu')} | {crossing(cfg, arm, 'e2e_py', 'swi')} | {crossing(cfg, arm, 'e2e_np', 'swi')} |")
out.append("")
if skips:
    out.append("Skipped cells (memory estimate over budget): " + ", ".join(sorted({f"{s['config']} B={s['B']:,}" for s in skips})))
    out.append("")
out.append("## Stage tables (medians across runs, ms per batch)")
for cfg in configs: stage_table(cfg)
(X / "summary.md").write_text("\n".join(out) + "\n")
with (X / "cells.csv").open("w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["config", "device", "B", "arm", "metric", "median", "min", "max", "runs"])
    for (cfg, dev, B, arm), mm in sorted(per.items()):
        for k, v in mm.items(): w.writerow([cfg, dev, B, arm, k, *rng(v), len(v)])
print("wrote summary.md, cells.csv")
