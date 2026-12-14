#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Checks for the resident training loop (resident_train.py).

The checks of RESIDENT_TRAINING_LOOP_PROPOSAL.md on the small synthetic
fixture (15 folders in a 2-root forest, 16 training + 8 held-out queries):

  1  CPU baseline, step for step: the same loop on the CPU in its own
     process (JAX_PLATFORMS=cpu). Sampled rows and teacher distances are
     equal; losses and parameters agree within FLOAT64_TOL at every step.
  2  Reporting does not change training: --report-every 1, 25 and 200 on
     one device, held-out evaluation on and off, give identical rows,
     losses and parameters (bit for bit).
  3  SWI oracle: SWI replays the device's sampled rows at the device's
     parameters: subset loss, central-difference gradient, and the next
     parameters clamp(p - lr * g).
  4  Distances: every ordered pair of two forests against anc_spec_dist/4,
     same tree and across trees, on original IDs.
  6  Held-out split: disjoint, never sampled, held-out KL matches SWI.
  7  Spec sensitivity: temperature(0.5) and learning_rate(0.05) change
     the run, which still matches SWI.
  8  Inference boundary: infer's logits match SWI's at the fitted values;
     its signature takes expert rows only.
  9  Round trip: fitted/3 reloads in SWI under the run name; init is
     unchanged.
  +  Residency: a chunk with a host array under transfer_guard("disallow")
     is refused, so the guarded calls in train() really stay on device.

  5' Clamp exercised: learning_rate(100.0) drives both weights to exactly
     0.0 on many steps; SWI replays those steps, so clamp(p - lr * g) is
     checked where it is active. (The proposal's full check 5, a fixture
     whose constrained optimum sits on the boundary, is not built yet.)
  +  The untraced chunk (the one timing runs use) gives the same losses
     and parameters as the traced one.

Usage: test_resident_train.py --device gpu|cpu [--python PY] [--json OUT]
--device names the device under test. The baseline arm is always the CPU,
in a subprocess run with --python (default: this interpreter).
"""

import os

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import argparse
import inspect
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
TOL = 1e-12          # same float64 arithmetic, different order or device
GRAD_TOL = 1e-7      # autograd vs. central difference with h = 1e-6
FLOAT64_TOL = 1e-12  # CPU vs GPU, float64, measured first (see README)


def swipl(*args):
    proc = subprocess.run(["swipl", str(MAIN), *map(str, args)],
                          capture_output=True, text=True)
    if proc.returncode:
        raise RuntimeError("swipl %s failed: %s" % (args[0], proc.stderr))
    return proc


class Report:
    def __init__(self):
        self.checks = []

    def add(self, name, ok, **detail):
        self.checks.append({"check": name, "ok": bool(ok), **detail})
        extra = json.dumps(detail, default=float) if detail else ""
        print("%s  %s  %s" % ("PASS" if ok else "FAIL", name, extra), flush=True)


def run_cli(py, device, data, out_json, trace, env_cpu, **kw):
    cmd = [py, str(TRAIN), "train", "--data", str(data), "--device", device,
           "--steps", str(kw.get("steps", STEPS)), "--seed", str(SEED),
           "--report-every", str(kw.get("report_every", 1)),
           "--trace", str(trace), "--json", str(out_json)]
    env = dict(os.environ)
    if env_cpu:
        env["JAX_PLATFORMS"] = "cpu"
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env)
    if proc.returncode:
        raise RuntimeError("train failed: %s" % proc.stderr[-2000:])
    return json.loads(Path(out_json).read_text()), dict(np.load(trace))


def param_names(model):
    return [n for n, _, _ in model.PARAMS]


def max_rel(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.max(np.abs(a - b) / np.maximum(1.0, np.abs(b))))


def same_run(r1, r2, names):
    t1, t2 = r1["trace"], r2["trace"]
    return (np.array_equal(t1["rows"], t2["rows"])
            and np.array_equal(r1["losses"], r2["losses"])
            and all(np.array_equal(t1["params_before"][n], t2["params_before"][n])
                    for n in names)
            and r1["params"] == r2["params"])


def replay(data_dir, variant, result, names, report, label, eval_points=()):
    """Check 3: SWI replays every traced step."""
    t = result["trace"]
    steps = len(t["loss"])
    trace = {"build": [],
             "params_before": [{n: float(t["params_before"][n][i]) for n in names}
                               for i in range(steps)],
             "rows": t["rows"].tolist(),
             "heldout_params": []}
    with tempfile.TemporaryDirectory() as tmp:
        tin, tout = Path(tmp) / "trace.json", Path(tmp) / "replay.json"
        tin.write_text(json.dumps(trace))
        swipl("loop_replay", variant, SEED, HELDOUT, tin, tout)
        swi = json.loads(tout.read_text())["steps"]
    loss_err = max(abs(float(t["loss"][i]) - swi[i]["loss"]) for i in range(steps))
    grad_err = max(abs(float(t["grads"][n][i]) - swi[i]["fd_grad"][n])
                   for i in range(steps) for n in names)
    # Next parameters: the device's own next step, and the final values.
    after = [{n: float(t["params_before"][n][i + 1]) for n in names}
             for i in range(steps - 1)] + [result["params"]]
    next_err = max(abs(after[i][n] - swi[i]["next_params"][n])
                   for i in range(steps) for n in names)
    lr = result["model"].LEARNING_RATE
    report.add(f"{label}: SWI replays {steps} steps (loss, gradient, next params)",
               loss_err <= TOL and grad_err <= GRAD_TOL
               and next_err <= lr * GRAD_TOL + TOL,
               loss_abs_err=loss_err, grad_abs_err=grad_err,
               next_params_abs_err=next_err)
    return swi


def heldout_vs_swi(data_dir, variant, points, names):
    trace = {"build": [], "params_before": [], "rows": [],
             "heldout_params": [p for _, p in points]}
    with tempfile.TemporaryDirectory() as tmp:
        tin, tout = Path(tmp) / "trace.json", Path(tmp) / "replay.json"
        tin.write_text(json.dumps(trace))
        swipl("loop_replay", variant, SEED, HELDOUT, tin, tout)
        return json.loads(tout.read_text())["heldout_kl"]


def distances_check(device, work, report, build, label):
    out = work / f"dist_{label}.json"
    swipl("loop_distances", SEED, out, *build)
    ref = json.loads(out.read_text())
    data = work / f"forest_{label}"
    swipl("loop_export", "base", SEED, 1, data, *build, "queries=2")
    parents = json.loads((data / "loop_data.json").read_text())["parents"]
    n = ref["folders"]
    paths, depths = rt.prepare_forest_integer(parents)
    rows = np.asarray(ref["rows"], dtype=np.int64)
    a = rt.shift_ids(rows[:, 0], n)
    b = rt.shift_ids(rows[:, 1], n)
    dev = rt.select_device(device)
    with jax.default_device(dev):
        p, d, ja, jb = jax.device_put((paths, depths, a, b), dev)
        dist, bad = jax.device_get(jax.jit(rt.tree_distance)(p, d, ja, jb))

    def root(v):
        while parents[v - 1]:
            v = parents[v - 1]
        return v
    same = np.array([root(x) == root(y) for x, y in rows[:, :2].tolist()])
    ok = (not bad.any()) and np.array_equal(dist, rows[:, 2])
    report.add(f"distances vs anc_spec_dist/4, {label}: every ordered pair",
               ok, pairs=len(rows), same_tree=int(same.sum()),
               cross_tree=int((~same).sum()),
               mismatches=int((dist != rows[:, 2]).sum()))


def residency_check(device, data_dir, report):
    """A host array handed to a guarded chunk call must be refused."""
    dev = rt.select_device(device)
    model = rt.load_model(data_dir)
    _, tree_h, train_h, _ = rt.load_tables(data_dir, model, np.float64)
    with jax.default_device(dev):
        tree, train_t = jax.device_put((tree_h, train_h), dev)
        state = jax.device_put((jax.random.PRNGKey(SEED), model.init_params(np.float64),
                                jnp.int32(0), jnp.bool_(False)), dev)
        chunk = rt.make_chunk(model, train_h["candidates"].shape[0], 4, False)
        compiled = chunk.lower(state, tree, train_t).compile()
        with jax.transfer_guard("disallow"):
            compiled(state, tree, train_t)          # resident: allowed
            try:
                compiled(state, tree_h, train_t)    # host tree: refused
                refused = False
            except Exception as exc:  # noqa: BLE001 - the guard's error type varies
                refused = "transfer" in str(exc).lower() or "disallow" in str(exc).lower()
    report.add("residency: guarded chunk runs on resident tables, refuses a host table",
               refused)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--device", choices=("gpu", "cpu"), required=True)
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--workdir")
    ap.add_argument("--json")
    a = ap.parse_args()
    rt.select_device(a.device)
    work = Path(a.workdir or tempfile.mkdtemp(prefix="dm_resident_"))
    rep = Report()

    # --- fixture -------------------------------------------------------------
    data = work / "base"
    swipl("loop_export", "base", SEED, HELDOUT, data)
    exported = json.loads((data / "loop_data.json").read_text())
    model = rt.load_model(data)
    names = param_names(model)

    # --- 4: distances ----------------------------------------------------------
    distances_check(a.device, work, rep, [], "demo forest (15 folders, 2 roots)")
    distances_check(a.device, work, rep,
                    ["folders=60", "roots=4", "max_depth=6"],
                    "60 folders, 4 roots, depth 6")

    # teacher distances on the device equal SWI's exported teacher tensor
    paths, depths = rt.prepare_forest_integer(exported["parents"])
    n = len(exported["parents"])
    cand = rt.shift_ids(np.asarray(exported["candidates"]), n)
    true = np.broadcast_to(rt.shift_ids(np.asarray(exported["true_folder"]), n)[:, None],
                           cand.shape)
    dev = rt.select_device(a.device)
    with jax.default_device(dev):
        d, bad = jax.device_get(jax.jit(rt.tree_distance)(
            *jax.device_put((paths, depths, cand, true), dev)))
    rep.add("teacher: device -d equals SWI teacher_logit/3 for every training pair",
            not bad.any() and np.array_equal(-d, np.asarray(exported["swi_teacher_logits"])),
            pairs=int(d.size))

    # --- 1: CPU baseline, step for step ----------------------------------------
    gpu_json, gpu_tr = run_cli(a.python, a.device, data, work / "dev.json",
                               work / "dev.npz", env_cpu=(a.device == "cpu"))
    cpu_json, cpu_tr = run_cli(a.python, "cpu", data, work / "cpu.json",
                               work / "cpu.npz", env_cpu=True)
    rows_equal = np.array_equal(gpu_tr["rows"], cpu_tr["rows"])
    dist_equal = np.array_equal(gpu_tr["distance_sum"], cpu_tr["distance_sum"])
    loss_err = max_rel(gpu_tr["loss"], cpu_tr["loss"])
    param_err = max(max_rel(gpu_tr["before_" + k], cpu_tr["before_" + k]) for k in names)
    final_err = max(abs(gpu_json["params"][k] - cpu_json["params"][k]) for k in names)
    rep.add(f"CPU baseline: {a.device} vs CPU process, {STEPS} steps, report-every 1",
            rows_equal and dist_equal and loss_err <= FLOAT64_TOL
            and param_err <= FLOAT64_TOL and final_err <= FLOAT64_TOL,
            device=gpu_json["record"]["device"], baseline=cpu_json["record"]["device"],
            rows_equal=rows_equal, distances_equal=dist_equal,
            loss_max_rel_err=loss_err, params_max_rel_err=param_err,
            final_params_abs_err=final_err)

    # --- 2: reporting does not change training --------------------------------
    r1 = rt.train(data, a.device, STEPS, SEED, report_every=1, trace=True)
    r25 = rt.train(data, a.device, STEPS, SEED, report_every=25, trace=True)
    r200 = rt.train(data, a.device, STEPS, SEED, report_every=200, trace=True)
    r25e = rt.train(data, a.device, STEPS, SEED, report_every=25,
                    eval_at=[0, 25, 100, 200], trace=True)
    rep.add("reporting: report-every 1 / 25 / 200, eval on and off: identical runs",
            same_run(r1, r25, names) and same_run(r1, r200, names)
            and same_run(r1, r25e, names))
    plain = rt.train(data, a.device, STEPS, SEED, report_every=25, trace=False)
    rep.add("untraced chunk: same losses and parameters as the traced one",
            np.array_equal(plain["losses"], r1["losses"])
            and plain["params"] == r1["params"])

    # --- 3: SWI oracle ----------------------------------------------------------
    replay(data, "base", r1, names, rep, "base")

    # --- 6: held-out split --------------------------------------------------------
    train_q, held_q = exported["train_queries"], exported["heldout_queries"]
    sampled = {train_q[i] for i in r1["trace"]["rows"].ravel().tolist()}
    rep.add("held-out: disjoint from training, never sampled",
            not set(train_q) & set(held_q) and not sampled & set(held_q)
            and int(r1["trace"]["rows"].max()) < len(train_q),
            train=len(train_q), heldout=len(held_q),
            distinct_rows_sampled=len(sampled))
    points = []
    for s in (0, 25, 100, 200):
        if s == 0:
            p = {k: float(model.init_params(np.float64)[k]) for k in names}
        elif s == STEPS:
            p = r25e["params"]
        else:
            p = {k: float(r25e["trace"]["params_before"][k][s]) for k in names}
        points.append((s, p))
    swi_kl = heldout_vs_swi(data, "base", points, names)
    dev_kl = [r25e["heldout_kl"][str(s)] for s, _ in points]
    err = max(abs(x - y) for x, y in zip(dev_kl, swi_kl))
    rep.add("held-out KL vs SWI at steps 0, 25, 100, 200", err <= TOL,
            device=dev_kl, swi=swi_kl, abs_err=err)

    # --- 7: spec sensitivity ------------------------------------------------------
    big = work / "lr_large"
    swipl("loop_export", "lr_large", SEED, HELDOUT, big)
    rb = rt.train(big, a.device, 50, SEED, report_every=50, trace=True)
    zeros = {k: int((rb["trace"]["params_before"][k] == 0.0).sum()) for k in names}
    rep.add("clamp active: learning_rate(100.0) puts weights exactly at 0.0",
            all(v > 0 for v in zeros.values()), steps_at_zero=zeros)
    replay(big, "lr_large", rb, names, rep, "lr_large (clamp active)")

    for variant in ("tau_half", "lr_half"):
        vdata = work / variant
        swipl("loop_export", variant, SEED, HELDOUT, vdata)
        rv = rt.train(vdata, a.device, 50, SEED, report_every=50, trace=True)
        vm = rv["model"]
        changed = (np.array_equal(rv["trace"]["rows"], r1["trace"]["rows"][:50])
                   and any(rv["params"][k] != float(r1["trace"]["params_before"][k][50])
                           for k in names))
        rep.add(f"spec sensitivity, {variant}: generated constants follow the spec, "
                "same rows, different run",
                changed and (vm.TEMPERATURE, vm.LEARNING_RATE)
                == ((0.5, 0.1) if variant == "tau_half" else (1.0, 0.05)),
                temperature=vm.TEMPERATURE, learning_rate=vm.LEARNING_RATE,
                params=rv["params"])
        replay(vdata, variant, rv, names, rep, variant)

    # --- 9: round trip, 8: inference ------------------------------------------------
    run = "demo_s7"
    rt.write_run(r1, work / "run", run)
    fitted = work / "run" / "fitted.pl"
    ev = work / "eval_run.json"
    swipl("loop_evaluate", "base", SEED, HELDOUT, run, fitted, ev)
    ev = json.loads(ev.read_text())
    rep.add("round trip: fitted/3 reloads in SWI under the run name, exactly",
            ev["params"] == r1["params"], values=r1["params"])
    ev0 = work / "eval_init.json"
    swipl("loop_evaluate", "base", SEED, HELDOUT, "init", fitted, ev0)
    ev0 = json.loads(ev0.read_text())
    rep.add("round trip: init/2 is unchanged",
            ev0["params"] == exported["reference"]["params"]
            and ev0["loss"] == exported["reference"]["loss"])
    record = json.loads((work / "run" / "run_record.json").read_text())
    need = {"spec_hash", "fixture", "query_order", "prng", "seed", "steps",
            "start", "device", "dtype", "run"}
    rep.add("run record: every field the proposal lists",
            need <= set(record) and record["spec_hash"] == model.SPEC_HASH,
            missing=sorted(need - set(record)))

    logits = rt.infer(data, a.device, rt.read_fitted(fitted, run))
    e_train = float(np.max(np.abs(np.asarray(logits["train"]) - np.asarray(ev["student_logits"]))))
    e_held = float(np.max(np.abs(np.asarray(logits["heldout"])
                                 - np.asarray(ev["heldout_student_logits"]))))
    sig = list(inspect.signature(rt.make_infer(model).__wrapped__).parameters)
    rep.add("inference: logits match SWI dm_scores/5 at the fitted values; "
            "signature is (params, expert_rows)",
            e_train <= TOL and e_held <= TOL and sig == ["params", "expert_rows"],
            train_abs_err=e_train, heldout_abs_err=e_held, signature=sig)

    # --- residency -----------------------------------------------------------------
    residency_check(a.device, data, rep)

    ok = all(c["ok"] for c in rep.checks)
    print("%d/%d checks passed (%s, seed %d)" % (
        sum(c["ok"] for c in rep.checks), len(rep.checks), a.device, SEED))
    if a.json:
        Path(a.json).write_text(json.dumps(
            {"device": a.device, "ok": ok, "checks": rep.checks,
             "device_json": gpu_json, "cpu_json": cpu_json}, indent=2, default=float))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
