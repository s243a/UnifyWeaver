# SPDX-License-Identifier: MIT OR Apache-2.0
"""Clean large-batch rerun: no Python host work between reps (py_max below the sizes), 9 reps."""
import json, os, subprocess, sys, time
from pathlib import Path
# Results directory: XBENCH_OUT, or the benchmark folder itself. raw/ and cells.csv are not committed.
X = Path(os.environ.get("XBENCH_OUT", Path(__file__).resolve().parent.parent)); RAW = X / "raw"; CODE = Path(__file__).resolve().parent
RAW.mkdir(parents=True, exist_ok=True)
SIZES = [16384, 32768, 65536, 131072, 262144, 524288, 1048576]
M = 1048575
C = [dict(name="headline_bin1M_random", shape=dict(kind="kary", n=M, k=2), pairs="random"),
     dict(name="bin1M_subtree", shape=dict(kind="kary", n=M, k=2), pairs="subtree"),
     dict(name="small_bin255_random", shape=dict(kind="kary", n=255, k=2), pairs="random")]
def log(m):
    with (RAW / "rerun_progress.log").open("a") as f: f.write(time.strftime("%H:%M:%S ") + m + "\n")
for run in (1, 2, 3):
    for c in C:
        c = dict(c, sizes=SIZES, py_max=1, reps=9, reps_big=9)
        for dev in (("gpu", "cpu") if run % 2 else ("cpu", "gpu")):
            smi = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,clocks.sm,clocks.mem,pstate", "--format=csv,noheader"], text=True, stdout=subprocess.PIPE).stdout.strip()
            log(f"start run{run} {c['name']} {dev} [gpu {smi}]")
            p = subprocess.run([sys.executable, "-s", str(CODE / "xbench.py"), json.dumps(c), dev, str(run), str(RAW / "jax_large_rerun.jsonl")], text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            log(f"  exit={p.returncode} {p.stdout.strip().splitlines()[-1] if p.stdout.strip() else ''}")
log("done")
