# SPDX-License-Identifier: MIT OR Apache-2.0
"""Runs every (run, config, device) as its own process, one at a time, then SWI timings."""
import json, os, subprocess, sys, time
from pathlib import Path
from common import parents_of, prepare_np, make_pairs, demo
# Results directory: XBENCH_OUT, or the benchmark folder itself. raw/ and cells.csv are not committed.
X = Path(os.environ.get("XBENCH_OUT", Path(__file__).resolve().parent.parent)); RAW = X / "raw"; CODE = Path(__file__).resolve().parent
RAW.mkdir(parents=True, exist_ok=True)
GRID = [256, 384, 512, 768, 1024, 1536, 2048, 3072, 4096, 6144, 8192, 12288, 16384,
        24576, 32768, 49152, 65536, 131072, 262144, 524288, 1048576]
M = 1048575
def kary(name, n, k, **kw): return {**dict(name=name, shape=dict(kind="kary", n=n, k=k), pairs="random", sizes=GRID, py_max=16384, runs=3), **kw}
CONFIGS = [
    kary("headline_bin1M_random", M, 2, py_max=M + 1, runs=5, full_ref_B=16384, time_pr_prepare=True),
    kary("small_bin255_random", 255, 2, py_max=M + 1, runs=5, full_ref_B=16384),
    dict(kary("bin1M_subtree", M, 2, runs=5), pairs="subtree"),
    kary("n1M_k4", M, 4), kary("n1M_k16", M, 16), kary("n1M_k1024", M, 1024),
    kary("d7_k4", 21845, 4), kary("d7_k6", 335923, 6), kary("d7_k7", 960800, 7),
    dict(kary("broom_h498_200k", 200000, 1), shape=dict(kind="broom", n=200000, h=498)),
]
SWI_SIZES = [256, 512, 1024, 2048, 4096, 8192, 16384, 65536]
def log(msg):
    with (RAW / "progress.log").open("a") as f: f.write(time.strftime("%H:%M:%S ") + msg + "\n")
phase = sys.argv[1] if len(sys.argv) > 1 else "all"
if phase in ("all", "jax"):
    for run in range(1, 6):
        for c in CONFIGS:
            if run > c["runs"]: continue
            for dev in (("gpu", "cpu") if run % 2 else ("cpu", "gpu")):
                smi = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader"], text=True, stdout=subprocess.PIPE).stdout.strip()
                log(f"start run{run} {c['name']} {dev} [gpu {smi}]")
                t = time.time()
                p = subprocess.run([sys.executable, "-s", str(CODE / "xbench.py"), json.dumps(c), dev, str(run), str(RAW / "jax.jsonl")],
                                   text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
                log(f"  exit={p.returncode} {time.time() - t:.0f}s {p.stdout.strip().splitlines()[-1] if p.stdout.strip() else ''}")
                if p.returncode: (RAW / f"fail_{c['name']}_{dev}_{run}.log").write_text(p.stdout)
if phase in ("all", "swi"):
    codec = demo.load_codec()
    for c in CONFIGS:
        sizes = [s for s in SWI_SIZES if c["shape"]["kind"] != "broom" or s <= 16384]
        P, D, _ = prepare_np(parents_of(c["shape"]), codec)
        pairs = make_pairs(c["pairs"], P, D, max(c["sizes"]), seed=4469)[:max(sizes)]
        del P, D
        log(f"swi {c['name']}")
        t = time.time()
        p = subprocess.run(["swipl", "--stack-limit=8g", "-q", str(CODE / "swi_bench.pl"), "time"], text=True,
                           input=json.dumps({"shape": c["shape"], "pairs": pairs.tolist(), "sizes": sizes, "reps": 5}),
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        log(f"  swi exit={p.returncode} {time.time() - t:.0f}s {p.stderr[-300:]}")
        if p.returncode == 0:
            r = json.loads(p.stdout); r["config"] = c["name"]
            with (RAW / "swi.jsonl").open("a") as f: f.write(json.dumps(r) + "\n")
log("done " + phase)
