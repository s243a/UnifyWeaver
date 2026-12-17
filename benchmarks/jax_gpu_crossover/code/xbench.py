# SPDX-License-Identifier: MIT OR Apache-2.0
"""One (config, device, run): resident #4469 JAX plan, stage timings -> JSONL.
Scratch (NOT PR code). Device functions are the PR's integer_batch/phase_batch."""
import json, subprocess, sys, time, statistics as st
from pathlib import Path
import numpy as np
import jax
from common import demo, parents_of, prepare_np, make_pairs, pack_python, pack_numpy, make_np_decoder

cfg = json.loads(sys.argv[1]); device = sys.argv[2]; run = int(sys.argv[3]); out = Path(sys.argv[4])
CODE = Path(__file__).parent
def emit(row):
    row.update(config=cfg["name"], device=device, run=run)
    with out.open("a") as f: f.write(json.dumps(row) + "\n")
def ms(t0): return 1000 * (time.perf_counter() - t0)

dev = demo.select_device(device)
t = time.perf_counter(); codec = demo.load_codec(); codec_ms = ms(t)
decode_phase, decode_integer, to_strings = make_np_decoder(codec)
parents = parents_of(cfg["shape"])
t = time.perf_counter(); host = prepare_np(parents, codec); prep_np_ms = ms(t)
prep_pr_ms = None
if cfg.get("time_pr_prepare"):
    t = time.perf_counter(); ref = demo.prepare(parents.tolist(), codec); prep_pr_ms = ms(t)
    assert all(np.array_equal(a, b) for a, b in zip(ref, host)); del ref
P_h, D_h, C_h = host
W = P_h.shape[1]
t = time.perf_counter(); tree = demo.ResidentTree(host, dev)
jax.block_until_ready((tree.paths, tree.depths, tree.codes)); place_cold = ms(t)
reps_place = []
for _ in range(5):
    t = time.perf_counter(); x = jax.device_put(host, dev); jax.block_until_ready(x); reps_place.append(ms(t)); del x
P, D, C = tree.paths, tree.depths, tree.codes
sizes = cfg["sizes"]; maxB = max(sizes)
allpairs = make_pairs(cfg["pairs"], P_h, D_h, maxB, seed=cfg.get("seed", 4469))
py_max = cfg.get("py_max", maxB)
pylist = allpairs[:min(py_max, maxB)].tolist()
budget = cfg.get("budget_bytes", 2.5e9)
meta = dict(kind="meta", device_kind=dev.device_kind, jax=jax.__version__, nodes=len(parents),
            max_depth=int(D_h.max()), width=W, table_bytes=int(sum(a.nbytes for a in host)),
            codec_ms=codec_ms, prepare_np_ms=prep_np_ms, prepare_pr_ms=prep_pr_ms,
            place_cold_ms=place_cold, place_repeat_ms=reps_place)
FN = {"integer": lambda ids: demo.integer_batch(P, D, ids), "phase": lambda ids: demo.phase_batch(P, C, ids)}
DEC = {"integer": decode_integer, "phase": decode_phase}
keep = {}; fullkeep = {}
for B in sizes:
    est = 6 * B * W * 4 + B * 64
    if est > budget:
        emit(dict(kind="skip", B=B, est_bytes=est)); continue
    arr = allpairs[:B]; lst = pylist[:B] if B <= py_max else None
    for arm in ("integer", "phase"):
        fn = FN[arm]
        ids0 = jax.device_put(pack_numpy(arr), dev).block_until_ready()
        t = time.perf_counter()
        with jax.transfer_guard("disallow"):
            o = fn(ids0); jax.block_until_ready(o)
        first = ms(t); del o, ids0
        R = cfg.get("reps", 7) if B <= 65536 else cfg.get("reps_big", 3)
        S = {k: [] for k in ("pack_py", "pack_np", "send", "compute", "copy", "dec_py", "dec_np")}
        for r in range(R):
            if lst is not None:
                t = time.perf_counter(); pp = pack_python(lst); S["pack_py"].append(ms(t))
            t = time.perf_counter(); pn = pack_numpy(arr); S["pack_np"].append(ms(t))
            t = time.perf_counter(); ids = jax.device_put(pn, dev); ids.block_until_ready(); S["send"].append(ms(t))
            t = time.perf_counter()
            with jax.transfer_guard("disallow"):
                o = fn(ids); jax.block_until_ready(o)
            S["compute"].append(ms(t))
            t = time.perf_counter(); h = jax.device_get(o); S["copy"].append(ms(t))
            if lst is not None:
                t = time.perf_counter(); res_py = demo.readout(lst, h, codec); S["dec_py"].append(ms(t))
            t = time.perf_counter(); res_np = DEC[arm](h); S["dec_np"].append(ms(t))
            if r == 0:  # correctness, outside timers
                assert ids.device == dev and all(a.device == dev for a in o)
                np_str = to_strings(arr, h[0], res_np, arm == "phase")
                if lst is not None:
                    assert np.array_equal(pp, pn), "pack mismatch"
                    assert np_str == res_py, f"np vs py decode mismatch {arm} B={B}"
                keep[arm] = (B, np_str)
                if cfg.get("full_ref_B") == B: fullkeep[arm] = (B, np_str)
            del o, ids
        emit(dict(kind="cell", B=B, arm=arm, reps=R, first_ms=first, python=lst is not None, **S))
# SWI check on a sample of the largest batch (or the full headline batch), outside timers.
check = {}
for arm, (B, strs) in keep.items():
    idx = np.unique(np.concatenate([np.arange(min(16, B)),
          np.random.default_rng(run).choice(B, size=min(512, B), replace=False)]))
    check[arm] = (B, idx, strs)
for arm, (B, strs) in fullkeep.items():
    check[arm + "_full"] = (B, np.arange(B), strs)
need = sorted({tuple(map(int, allpairs[i])) for _, (B, idx, _) in check.items() for i in idx})
ref_in = json.dumps({"shape": cfg["shape"], "pairs": [list(p) for p in need]})
ref = json.loads(subprocess.run(["swipl", "--stack-limit=8g", "-q", str(CODE / "swi_bench.pl"), "ref"],
                 input=ref_in, text=True, stdout=subprocess.PIPE, check=True).stdout)
lut = {"integer": dict(zip(need, ref["integer"])), "phase": dict(zip(need, ref["phase"]))}
lut["integer_full"], lut["phase_full"] = lut["integer"], lut["phase"]
for arm, (B, idx, strs) in check.items():
    bad = [int(i) for i in idx if lut[arm][tuple(map(int, allpairs[i]))] != strs[i]]
    meta[f"swi_check_{arm}"] = dict(B=B, checked=len(idx), mismatches=len(bad), first_bad=bad[:5])
    assert not bad, (arm, bad[:5])
emit(meta)
print(f"{cfg['name']} {device} run{run}: ok, SWI-checked " +
      ", ".join(f"{a} {m['checked']}@B={m['B']}" for a, m in ((a, meta[f'swi_check_{a}']) for a in check)))
