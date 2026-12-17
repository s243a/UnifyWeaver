#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Throughput of the resident training loop on a larger synthetic forest.

Correctness is checked by test_resident_train.py on the small fixture.
This script only times the loop, because SWI's expert export is too slow
at this size (512 queries x 500 folders did not finish in 10 minutes):

  * the forest and the generated step come from SWI as usual
    (demo_main.pl loop_export batch_256 ..., anc_gen_forest/5, B = 256);
  * the frozen expert rows are generated here with NumPy, by the same
    generative model as demo_data.pl (latent per folder, child = parent +
    noise, title and contents views, query = true folder's latent +
    noise, log((1 + cos) / 2) clipped at 1e-6). Public, synthetic, seeded.

Each configuration runs resident_train.py in its own process, one at a
time; CPU runs use JAX_PLATFORMS=cpu. GPU memory is read twice: XLA's
own peak (device.memory_stats) and nvidia-smi sampled every 50 ms while
the process runs, minus the reading before it started.
"""

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MAIN = HERE / "demo_main.pl"
TRAIN = HERE / "resident_train.py"
# This process only builds and checks tables; the timed runs are separate
# processes. Keep it off the GPU it is about to measure.
if __name__ == "__main__":
    os.environ["JAX_PLATFORMS"] = "cpu"
sys.path.insert(0, str(HERE))
import jax  # noqa: E402
import resident_train as rt  # noqa: E402


def log_scores(emb, views):
    """clip_log(cosine(e, v)) for every row pair, as the builtins define it."""
    v = views / np.linalg.norm(views, axis=1, keepdims=True)
    e = emb / np.linalg.norm(emb, axis=1, keepdims=True)
    return np.log(np.maximum(1e-6, (1 + e @ v.T) / 2))


def spot_check(out, parents, emb, views, tables, true, seed, samples=500):
    """SWI's own score and distance for sampled (query, folder) pairs.

    Reads the expert values back from the tables as stored, so a swapped,
    shifted or transposed table fails here. Returns the largest error.
    """
    rng = np.random.default_rng(seed + 1)
    q = rng.integers(0, len(true), samples)
    c = rng.integers(0, len(parents), samples)          # row index = ID - 1
    req, res = out / "spot_in.json", out / "spot_out.json"
    req.write_text(json.dumps({
        "parents": parents,
        "pairs": [[int(j) + 1, int(true[i])] for i, j in zip(q, c)],
        "vectors": {f: [[emb[i].tolist(), v[j].tolist()] for i, j in zip(q, c)]
                    for f, v in views.items()}}))
    subprocess.run(["swipl", str(MAIN), "loop_spot_check", str(req), str(res)],
                   check=True)
    swi = json.loads(res.read_text())
    err = max(float(np.abs(tables[f][q, c] - np.asarray(swi["scores"][f])).max())
              for f in views)
    paths, depths = rt.prepare_forest_integer(parents)
    n = len(parents)
    d, bad = jax.device_get(jax.jit(rt.tree_distance)(
        paths, depths, rt.shift_ids(c + 1, n), rt.shift_ids(true[q], n)))
    if bad.any() or not np.array_equal(d, swi["distances"]):
        raise RuntimeError("sampled distances disagree with anc_spec_dist/4")
    if not err <= 1e-12:
        raise RuntimeError(f"sampled expert rows disagree with SWI by {err}")
    return {"samples": samples, "expert_abs_err": err, "distance_mismatches": 0}


def build_fixture(out, folders, roots, max_depth, queries, heldout, dim, seed):
    out = Path(out)
    t0 = time.perf_counter()
    subprocess.run(["swipl", str(MAIN), "loop_export", "batch_256", str(seed), "1",
                    str(out), f"folders={folders}", f"roots={roots}",
                    f"max_depth={max_depth}", "queries=2", f"dim={dim}"],
                   check=True)
    swi_s = time.perf_counter() - t0
    data = json.loads((out / "loop_data.json").read_text())
    parents = data["parents"]
    rng = np.random.default_rng(seed)
    lat = np.zeros((folders + 1, dim))
    for v, p in enumerate(parents, 1):
        lat[v] = (rng.normal(0, 1.0, dim) if p == 0
                  else lat[p] + rng.normal(0, 0.6, dim))
    title = lat + rng.normal(0, 0.5, lat.shape)
    content = lat + rng.normal(0, 0.5, lat.shape)
    total = queries + heldout
    true = rng.integers(1, folders + 1, total)
    emb = lat[true] + rng.normal(0, 0.7, (total, dim))

    views = {"log_title": title[1:], "log_content": content[1:]}
    scores = {f: log_scores(emb, v) for f, v in views.items()}
    lt, lc = scores["log_title"], scores["log_content"]
    cand = np.tile(np.arange(1, folders + 1), (total, 1))
    tr, ho = slice(0, queries), slice(queries, total)
    data.update(
        fixture={"generator": "bench_resident_train.build_fixture", "seed": seed,
                 "folders": folders, "roots": roots, "max_depth": max_depth,
                 "queries": queries, "heldout": heldout, "dim": dim},
        k=folders,
        train_queries=[f"q{i}" for i in range(1, queries + 1)],
        heldout_queries=[f"q{i}" for i in range(queries + 1, total + 1)],
        candidates=[], true_folder=[], features={},
        heldout_candidates=[], heldout_true_folder=[], heldout_features={},
        swi_teacher_logits=[], reference={})
    npz = out / "loop_tables.npz"
    np.savez(npz,
             candidates=cand[tr], true_folder=true[tr],
             feat_log_title=lt[tr], feat_log_content=lc[tr],
             heldout_candidates=cand[ho], heldout_true_folder=true[ho],
             heldout_feat_log_title=lt[ho], heldout_feat_log_content=lc[ho])
    data["tables_npz"] = {"file": npz.name, "sha256": rt.file_sha256(npz)}
    (out / "loop_data.json").write_text(json.dumps(data))
    with np.load(npz) as z:
        stored = {f: np.concatenate([z["feat_" + f], z["heldout_feat_" + f]])
                  for f in views}
        stored_true = np.concatenate([z["true_folder"], z["heldout_true_folder"]])
    spot = spot_check(out, parents, emb, views, stored, stored_true, seed)
    depth = [0] * (folders + 1)
    for v, p in enumerate(parents, 1):
        depth[v] = depth[p] + 1 if p else 0
    return {"swi_forest_and_model_s": swi_s, "max_depth_seen": max(depth),
            "swi_spot_check": spot,
            "roots": sum(1 for p in parents if p == 0)}


def gpu_used_mib():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used",
                              "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, check=True).stdout
        return int(out.split()[0])
    except (OSError, subprocess.CalledProcessError, ValueError, IndexError):
        return None


def run(py, data, device, dtype, steps, report_every, eval_at, seed, out_json):
    env = dict(os.environ)
    env.pop("JAX_PLATFORMS", None)
    if device == "cpu":
        env["JAX_PLATFORMS"] = "cpu"
    cmd = [py, str(TRAIN), "train", "--data", str(data), "--device", device,
           "--steps", str(steps), "--seed", str(seed), "--report-every",
           str(report_every), "--eval-at", ",".join(map(str, eval_at)),
           "--dtype", dtype, "--json", str(out_json)]
    base = gpu_used_mib()
    peak = [base]
    stop = threading.Event()

    def sample():
        while not stop.is_set():
            u = gpu_used_mib()
            if u is not None and (peak[0] is None or u > peak[0]):
                peak[0] = u
            stop.wait(0.05)

    th = threading.Thread(target=sample)
    th.start()
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env)
    wall = time.perf_counter() - t0
    stop.set()
    th.join()
    if proc.returncode:
        raise RuntimeError(proc.stderr[-3000:])
    r = json.loads(Path(out_json).read_text())
    r["process_wall_s"] = wall
    r["nvidia_smi_mib"] = {"before": base, "peak": peak[0],
                           "delta": None if base is None else peak[0] - base}
    return r


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--workdir", required=True)
    ap.add_argument("--folders", type=int, default=2000)
    ap.add_argument("--roots", type=int, default=8)
    ap.add_argument("--max-depth", type=int, default=8)
    ap.add_argument("--queries", type=int, default=4096)
    ap.add_argument("--heldout", type=int, default=512)
    ap.add_argument("--dim", type=int, default=8)
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--report-every", default="10,100,1000")
    ap.add_argument("--devices", default="gpu,cpu")
    ap.add_argument("--dtypes", default="float32,float64")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--json")
    a = ap.parse_args()
    work = Path(a.workdir)
    data = work / "fixture"
    info = build_fixture(data, a.folders, a.roots, a.max_depth, a.queries,
                         a.heldout, a.dim, a.seed)
    print("fixture:", json.dumps(info), flush=True)
    every = [int(x) for x in a.report_every.split(",")]
    evals = sorted({0, a.steps // 2, a.steps})
    rows = []
    devices = a.devices.split(",")
    for dtype in a.dtypes.split(","):
        for i, k in enumerate(every):
            # Alternate which device goes first.
            order = devices if i % 2 == 0 else devices[::-1]
            for device in order:
                at = [e for e in evals if e % k == 0]
                r = run(a.python, data, device, dtype, a.steps, k, at, a.seed,
                        work / f"{device}_{dtype}_{k}.json")
                row = {"device": device, "dtype": dtype, "report_every": k,
                       **r["throughput"], "compile_ms": r["timings_ms"]["compile_ms"],
                       "upload_ms": r["timings_ms"]["upload_ms"],
                       "train_ms": r["timings_ms"]["train_ms"],
                       "eval_ms": r["timings_ms"]["eval_ms"],
                       "heldout_kl": r["heldout_kl"], "params": r["params"],
                       "table_bytes": r["table_bytes"],
                       "xla_peak_bytes": (r["device_memory"]["after_run"] or {}).get(
                           "peak_bytes_in_use"),
                       "nvidia_smi_mib": r["nvidia_smi_mib"]}
                rows.append(row)
                print(json.dumps(row), flush=True)
    if a.json:
        Path(a.json).write_text(json.dumps({"fixture": info, "args": vars(a),
                                            "rows": rows}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
