#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Checks for the opt-in distance cache of resident_train.py.

Fixtures, all synthetic:
  * base: the demo fixture SWI exports (15 folders, 16 training queries, K = 15);
  * all_folders: bench_resident_train.build_fixture at 300 folders, 4 roots,
    depth 8, 512 training + 64 held-out queries, every folder a candidate
    (K = 300);
  * shortlist: the same tables cut to 32 fixed candidates per query (the
    true folder and 31 others, seeded).

For each fixture, mode ("cpu", "gpu") and dtype (float32, float64), against
the default (distances recomputed every step), same seed, 200 steps:
  1  distance labels: the cache table equals tree_distance on every
     (query, candidate) pair, exactly; every step samples the same rows
     and its teacher distance sum is identical;
  2  parameter updates: the parameters before every step, the final
     parameters and the losses agree within FLOAT64_TOL / FLOAT32_TOL
     (relative, floor 1). The cached step is a different XLA program, so
     it can round differently in the last place;
  3  the two cache modes give identical runs (same step program, same table);
  4  held-out KL (still recomputed) agrees within tolerance.
Guards: the int16 bound refuses deep trees; a prebuilt cache for another
tree or another candidate or true-folder order is refused; a matching one
is accepted; an unknown mode is refused; the CLI flag runs.

Usage: test_resident_distance_cache.py --device gpu|cpu [--json OUT]
"""

import os

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MAIN = HERE / "demo_main.pl"
TRAIN = HERE / "resident_train.py"
sys.path.insert(0, str(HERE))
import resident_train as rt  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

SEED = 7
HELDOUT = 8
STEPS = 200
REPORT_EVERY = 50
FLOAT64_TOL = 1e-12
FLOAT32_TOL = 1e-5


class Report:
    def __init__(self):
        self.checks = []

    def add(self, name, ok, **detail):
        self.checks.append({"check": name, "ok": bool(ok), **detail})
        extra = json.dumps(detail, default=float) if detail else ""
        print("%s  %s  %s" % ("PASS" if ok else "FAIL", name, extra), flush=True)


def swipl(*args):
    proc = subprocess.run(["swipl", str(MAIN), *map(str, args)],
                          capture_output=True, text=True)
    if proc.returncode:
        raise RuntimeError("swipl %s failed: %s" % (args[0], proc.stderr))


def max_rel(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.max(np.abs(a - b) / np.maximum(1.0, np.abs(b))))


def build_all_folders(out):
    import bench_resident_train as bench
    bench.build_fixture(out, 300, 4, 8, 512, 64, 8, SEED)


def build_shortlist(src, out, k=32):
    """src's tables cut to k fixed candidates per query: the true folder
    and k - 1 others, seeded, sorted. The expert columns follow."""
    out.mkdir(parents=True, exist_ok=True)
    (out / "model_jax.py").write_bytes((src / "model_jax.py").read_bytes())
    data = json.loads((src / "loop_data.json").read_text())
    rng = np.random.default_rng(32)
    with np.load(src / "loop_tables.npz") as z:
        z = dict(z)
    tables = {}
    for pre in ("", "heldout_"):
        cand, true = z[pre + "candidates"], z[pre + "true_folder"]
        folders = cand.shape[1]
        pick = np.empty((len(true), k), dtype=np.int64)
        for i, t in enumerate(true):
            others = rng.choice(np.setdiff1d(np.arange(1, folders + 1), [t]), k - 1,
                                replace=False)
            pick[i] = np.sort(np.concatenate([[t], others]))
        tables[pre + "candidates"] = pick
        tables[pre + "true_folder"] = true
        for f in ("log_title", "log_content"):
            tables[pre + "feat_" + f] = np.take_along_axis(z[pre + "feat_" + f],
                                                           pick - 1, axis=1)
    np.savez(out / "loop_tables.npz", **tables)
    data["k"] = k
    data["tables_npz"] = {"file": "loop_tables.npz",
                          "sha256": rt.file_sha256(out / "loop_tables.npz")}
    (out / "loop_data.json").write_text(json.dumps(data))


def recompute_table(device, tree_h, table):
    """tree_distance on every (query, candidate) pair, on the device."""
    dev = rt.select_device(device)
    cand = table["candidates"]
    true = np.broadcast_to(table["true"][:, None], cand.shape)
    with jax.default_device(dev):
        d, bad = jax.device_get(jax.jit(rt.tree_distance)(
            *jax.device_put((tree_h["paths"], tree_h["depths"], cand, true), dev)))
    assert not bad.any()
    return np.asarray(d)


def compare(label, base, cached, tol, report):
    tb, tc = base["trace"], cached["trace"]
    names = list(base["params"])
    report.add(f"{label}: same rows and identical teacher distance sum on every step",
               np.array_equal(tb["rows"], tc["rows"])
               and np.array_equal(tb["distance_sum"], tc["distance_sum"]),
               steps=len(tb["rows"]))
    p_err = max(max_rel(tc["params_before"][n], tb["params_before"][n]) for n in names)
    f_err = max_rel([cached["params"][n] for n in names], [base["params"][n] for n in names])
    l_err = max_rel(cached["losses"], base["losses"])
    report.add(f"{label}: parameter updates and losses within {tol:g} of recomputation",
               max(p_err, f_err, l_err) <= tol,
               params_every_step=p_err, final_params=f_err, losses=l_err,
               losses_bitwise=bool(np.array_equal(cached["losses"], base["losses"])))
    hb, hc = base["heldout_kl"], cached["heldout_kl"]
    h_err = max_rel([hc[k] for k in sorted(hb)], [hb[k] for k in sorted(hb)])
    report.add(f"{label}: held-out KL within {tol:g}", h_err <= tol, abs_rel=h_err)


def raises(fn, text):
    try:
        fn()
    except ValueError as exc:
        return text in str(exc)
    return False


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--device", choices=("gpu", "cpu"), required=True)
    ap.add_argument("--workdir")
    ap.add_argument("--json")
    a = ap.parse_args()
    rt.select_device(a.device)
    work = Path(a.workdir or tempfile.mkdtemp(prefix="dm_cache_"))
    rep = Report()

    fixtures = {"base": work / "base", "all_folders": work / "all_folders",
                "shortlist": work / "shortlist"}
    swipl("loop_export", "base", SEED, HELDOUT, fixtures["base"])
    build_all_folders(fixtures["all_folders"])
    build_shortlist(fixtures["all_folders"], fixtures["shortlist"])

    for fname, data in fixtures.items():
        for dtype, tol in (("float64", FLOAT64_TOL), ("float32", FLOAT32_TOL)):
            model = rt.load_model(data)
            _, tree_h, train_h, _ = rt.load_tables(data, model, np.dtype(dtype))
            ref = recompute_table(a.device, tree_h, train_h)
            kw = dict(report_every=REPORT_EVERY, eval_at=(0, 100, STEPS),
                      dtype=dtype, trace=True)
            base = rt.train(data, a.device, STEPS, SEED, distance_cache="none", **kw)
            runs = {}
            for mode in ("cpu", "gpu"):
                label = f"{fname} K={train_h['candidates'].shape[1]} {dtype} {mode}"
                r = rt.train(data, a.device, STEPS, SEED, distance_cache=mode, **kw)
                runs[mode] = r
                table = r["cache_table"]
                rep.add(f"{label}: int16 cache equals recomputed distances on every pair",
                        table.dtype == np.int16 and np.array_equal(table.astype(np.int64), ref),
                        pairs=int(ref.size), max_distance=int(ref.max()),
                        cache_bytes=r["distance_cache"]["bytes"])
                compare(label, base, r, tol, rep)
            rep.add(f"{fname} {dtype}: cpu and gpu cache modes give identical runs",
                    np.array_equal(runs["cpu"]["losses"], runs["gpu"]["losses"])
                    and runs["cpu"]["params"] == runs["gpu"]["params"])

    # --- guards ---------------------------------------------------------------
    rep.add("int16: depth 16383 accepted (bound 32766), depth 16384 refused",
            rt.check_int16_range(np.array([0, 16383])) == 32766
            and raises(lambda: rt.check_int16_range(np.array([0, 16384])), "int16"))

    data = fixtures["shortlist"]
    model = rt.load_model(data)
    _, tree_h, train_h, _ = rt.load_tables(data, model, np.float64)
    good = rt.build_cpu_cache(tree_h, train_h)
    r_pre = rt.train(data, a.device, 50, SEED, report_every=50, distance_cache="cpu",
                     cache=good)
    r_own = rt.train(data, a.device, 50, SEED, report_every=50, distance_cache="cpu")
    rep.add("binding: a prebuilt cache for the same tables is accepted and gives the same run",
            np.array_equal(r_pre["losses"], r_own["losses"]))

    flipped = dict(train_h, candidates=train_h["candidates"][:, ::-1].copy())
    rep.add("binding: a cache built for another candidate order is refused",
            raises(lambda: rt.train(data, a.device, 50, SEED, report_every=50,
                                    distance_cache="cpu",
                                    cache=rt.build_cpu_cache(tree_h, flipped)),
                   "another tree or another order"))
    rolled = dict(train_h, true=np.roll(train_h["true"], 1))
    rep.add("binding: a cache built for another true-folder order is refused",
            raises(lambda: rt.train(data, a.device, 50, SEED, report_every=50,
                                    distance_cache="cpu",
                                    cache=rt.build_cpu_cache(tree_h, rolled)),
                   "another tree or another order"))
    other = rt.load_tables(fixtures["base"], rt.load_model(fixtures["base"]), np.float64)[1]
    rep.add("binding: a cache bound to another tree is refused",
            raises(lambda: rt.check_cache(dict(good, binding=rt.cache_binding(other, train_h)),
                                          tree_h, train_h),
                   "another tree or another order"))
    rep.add("an unknown cache mode is refused, and a prebuilt cache needs mode 'cpu'",
            raises(lambda: rt.train(data, a.device, 50, SEED, distance_cache="disk"),
                   "distance_cache must be")
            and raises(lambda: rt.train(data, a.device, 50, SEED, distance_cache="gpu",
                                        cache=good), "only used with"))

    out = work / "cli.json"
    proc = subprocess.run([sys.executable, str(TRAIN), "train", "--data", str(data),
                           "--device", a.device, "--steps", "50", "--seed", str(SEED),
                           "--report-every", "50", "--distance-cache", "gpu",
                           "--json", str(out)], capture_output=True, text=True)
    cli = json.loads(out.read_text()) if proc.returncode == 0 else {}
    rep.add("CLI: --distance-cache gpu runs and records the mode",
            cli.get("distance_cache", {}).get("mode") == "gpu"
            and cli.get("record", {}).get("distance_cache") == "gpu",
            rc=proc.returncode)

    ok = all(c["ok"] for c in rep.checks)
    print("%d/%d checks passed on %s" % (sum(c["ok"] for c in rep.checks),
                                         len(rep.checks), a.device))
    if a.json:
        Path(a.json).write_text(json.dumps({"device": a.device, "ok": ok,
                                            "checks": rep.checks}, indent=2, default=float))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
