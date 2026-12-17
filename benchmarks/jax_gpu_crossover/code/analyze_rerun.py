# SPDX-License-Identifier: MIT OR Apache-2.0
"""Clean large-batch rerun (raw/jax_large_rerun.jsonl) -> summary_large_rerun.md"""
import json, os, statistics as st
from collections import defaultdict
from pathlib import Path
# Results directory: XBENCH_OUT, or the benchmark folder itself. raw/ and cells.csv are not committed.
X = Path(os.environ.get("XBENCH_OUT", Path(__file__).resolve().parent.parent))
d = defaultdict(lambda: defaultdict(list)); checks = [0, 0]
for l in open(X / "raw/jax_large_rerun.jsonl"):
    r = json.loads(l)
    if r["kind"] == "meta":
        for k, v in r.items():
            if k.startswith("swi_check_"): checks[0] += v["checked"]; checks[1] += v["mismatches"]
    if r["kind"] != "cell": continue
    n = len(r["compute"]); dev = [r["send"][i] + r["compute"][i] + r["copy"][i] for i in range(n)]
    m = d[(r["config"], r["arm"], r["B"], r["device"])]
    m["compute"].append(st.median(r["compute"])); m["dev"].append(st.median(dev))
    m["e2e_np"].append(st.median([r["pack_np"][i] + dev[i] + r["dec_np"][i] for i in range(n)]))
f = lambda v: f"{st.median(v):.2f} [{min(v):.2f}–{max(v):.2f}]"
out = ["# Clean large-batch rerun (3 interleaved runs, 9 reps, no Python host work between reps)", "",
       f"SWI sample checks: {checks[0]:,} comparisons, {checks[1]} mismatches. ms per batch, median [range of per-run medians].", ""]
cross = []
for cfg in dict.fromkeys(k[0] for k in d):
    for arm in ("integer", "phase"):
        out += [f"### {cfg} — {arm}", "| B | GPU compute | CPU compute | GPU send+compute+copy | CPU send+compute+copy | GPU e2e (NumPy host) | CPU e2e (NumPy host) | GPU/CPU device ratio |",
                "|---:|---:|---:|---:|---:|---:|---:|---:|"]
        wins = {"dev": [], "e2e_np": []}
        for B in sorted({k[2] for k in d if k[0] == cfg and k[1] == arm}):
            g, c = d[(cfg, arm, B, "gpu")], d[(cfg, arm, B, "cpu")]
            out.append(f"| {B:,} | {f(g['compute'])} | {f(c['compute'])} | {f(g['dev'])} | {f(c['dev'])} | {f(g['e2e_np'])} | {f(c['e2e_np'])} | {st.median(c['dev'])/st.median(g['dev']):.2f}× |")
            for k in wins: wins[k].append((B, st.median(g[k]) <= st.median(c[k])))
        out.append("")
        cross.append((cfg, arm, {k: ", ".join(f"{B//1024}k:{'GPU' if w else 'CPU'}" for B, w in v) for k, v in wins.items()}))
out += ["## Who wins at each size (median)", "| config | arm | device stages | end-to-end, NumPy host |", "|---|---|---|---|"]
out += [f"| {c} | {a} | {w['dev']} | {w['e2e_np']} |" for c, a, w in cross]
(X / "summary_large_rerun.md").write_text("\n".join(out) + "\n"); print("\n".join(out[-8:]))
