#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Student-teacher training loop resident on one JAX device.

First slice of docs/proposals/RESIDENT_TRAINING_LOOP_PROPOSAL.md. The
teacher is the exact integer tree distance; no Laplacian features.

What comes from where:
  * the student formula, the KL + L2 objective, the temperature, the SGD
    learning rate, the nonneg clamp and the batch size are generated from
    filing_spec.pl by declarative_model_jax.pl (OUTDIR/model_jax.py);
  * the frozen expert rows, candidates, true folders and the forest are
    exported by SWI (demo_main.pl loop_export, OUTDIR/loop_data.json);
  * this file only places those tables on the device once and runs the
    generic loop: sample rows, gather, integer tree distance, loss,
    gradient, update, all inside one jit per chunk of steps.

Usage:
  resident_train.py train --data DIR --device gpu|cpu --steps N --seed S
      [--report-every K] [--eval-at 100,500] [--run NAME] [--dtype float64]
      [--trace OUT.npz] [--out DIR]
  resident_train.py infer --data DIR --device gpu|cpu --fitted FILE --run NAME
      --json OUT.json

The CPU arm of a CPU/GPU comparison should run in its own process with
JAX_PLATFORMS=cpu, so nothing in it can land on the GPU by default.
"""

import os

# Before importing jax: allocate on demand, so the memory figures mean
# something and the 6 GB card is not 75% reserved at start-up.
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import argparse
import importlib.util
import json
import re
import sys
import time
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "declarative_phase_distance_demo"))
from resident_jax import _lookup, select_device  # noqa: E402

INT32 = np.iinfo(np.int32)


# ---------------------------------------------------------------------------
# Integer-only tree preparation with an explicit super-root
# ---------------------------------------------------------------------------

def prepare_forest_integer(parents):
    """Forest -> resident root-first paths and depths, with a super-root.

    parents[v - 1] is the parent of original node v, 0 for a root. Parents
    must precede children. Resident IDs: 0 stays the invalid ID and path
    padding, 1 is the synthetic super-root (depth 0, never a candidate or
    a home), original v becomes v + 1. No codec and no codec range: the
    only range check is that IDs, depths and 2 * depth fit int32.
    Returns (paths [N + 1, H + 2] int32, depths [N + 1] int32).
    """
    n = len(parents)
    if n == 0:
        raise ValueError("empty forest")
    if n + 1 > INT32.max:
        raise ValueError("forest too large for int32 IDs")
    paths = [[1]]                      # resident node 1: the super-root
    for v, p in enumerate(parents, 1):
        if type(p) is not int:
            raise TypeError("integer parent required")
        if not 0 <= p < v:
            raise ValueError(f"parent {p} of node {v} must precede it")
        paths.append(paths[p] + [v + 1])   # resident parent of a root is 1
    depths = np.array([len(path) - 1 for path in paths], dtype=np.int64)
    if 2 * int(depths.max()) > INT32.max:
        raise ValueError("depth too large for int32")
    padded = np.zeros((len(paths), int(depths.max()) + 1), dtype=np.int32)
    for row, path in zip(padded, paths):
        row[:len(path)] = path
    return padded, depths.astype(np.int32)


def shift_ids(ids, n):
    """Original folder IDs 1..n -> resident IDs 2..n+1, validated on the host."""
    ids = np.asarray(ids)
    if ids.dtype.kind not in "iu":
        raise TypeError("integer folder IDs required")
    if ids.size and (ids.min() < 1 or ids.max() > n):
        raise ValueError("folder ID outside 1..%d" % n)
    out = (ids + 1).astype(np.int32)
    if out.size and out.min() < 2:   # 0 is invalid, 1 the super-root
        raise ValueError("candidate or true folder maps to 0 or 1")
    return out


def tree_distance(paths, depths, a, b):
    """Exact integer distance between resident IDs a and b (same shape).

    Returns (distance int32, bad bool) with the shape of a. Reuses #4469's
    LCA rule (resident_jax._lookup) unchanged.
    """
    pairs = jnp.stack([a.reshape(-1), b.reshape(-1)], axis=1)
    ia, ib, lca, bad = _lookup(paths, pairs)
    d = depths[ia] + depths[ib] - 2 * depths[lca]
    return d.reshape(a.shape), (bad != 0).reshape(a.shape)


# ---------------------------------------------------------------------------
# Loading the generated model and the exported tables
# ---------------------------------------------------------------------------

def load_model(data_dir):
    path = Path(data_dir) / "model_jax.py"
    spec = importlib.util.spec_from_file_location(
        "dm_jax_%x" % (hash(str(path)) & 0xFFFFFFFF), path)
    model = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(model)
    return model


def load_tables(data_dir, model, dtype):
    """Host tables, all validated before anything is uploaded."""
    data = json.loads((Path(data_dir) / "loop_data.json").read_text())
    if data["spec_hash"] != model.SPEC_HASH:
        raise ValueError("model_jax.py and loop_data.json come from different specs")
    n = len(data["parents"])
    paths, depths = prepare_forest_integer(data["parents"])

    def split(cands, trues, feats):
        cands = np.asarray(cands, dtype=np.int64).reshape(len(trues), -1)
        out = {"candidates": shift_ids(cands, n),
               "true": shift_ids(np.asarray(trues, dtype=np.int64), n)}
        for f in model.FEATURES:
            arr = np.asarray(feats[f], dtype=dtype).reshape(cands.shape)
            if not np.isfinite(arr).all():
                raise ValueError(f"non-finite frozen expert {f}")
            out["feat_" + f] = arr
        return out

    big = Path(data_dir) / "loop_tables.npz"
    if big.exists():
        # Large fixtures (bench_resident_train.py) keep their tables in
        # NumPy form; loop_data.json then holds only the metadata.
        z = np.load(big)
        for pre, kc, kt, kf in (("", "candidates", "true_folder", "features"),
                                ("heldout_", "heldout_candidates",
                                 "heldout_true_folder", "heldout_features")):
            data[kc], data[kt] = z[pre + "candidates"], z[pre + "true_folder"]
            data[kf] = {f: z[pre + "feat_" + f] for f in model.FEATURES}
    train = split(data["candidates"], data["true_folder"], data["features"])
    held = None
    if len(data["heldout_queries"]):
        held = split(data["heldout_candidates"], data["heldout_true_folder"],
                     data["heldout_features"])
        if set(data["heldout_queries"]) & set(data["train_queries"]):
            raise ValueError("a query is both training and held-out")
    return data, {"paths": paths, "depths": depths}, train, held


def features(model, table, rows=None):
    return {f: (table["feat_" + f] if rows is None else table["feat_" + f][rows])
            for f in model.FEATURES}


# ---------------------------------------------------------------------------
# The device step and the scanned chunk
# ---------------------------------------------------------------------------

def make_chunk(model, n_train, length, trace):
    """jit(state, tree, train) -> (state, per-step outputs), `length` steps.

    state = (key, params, step, error). Each step splits the key, draws
    BATCH_SIZE training rows with replacement, gathers their tables,
    computes integer tree distances, the declared loss and its gradient,
    and applies the generated SGD update and clamp. Only the training
    tables are passed in, so a held-out row cannot be drawn.
    """
    B = model.BATCH_SIZE

    def step(carry, tree, train):
        key, params, count, err = carry
        key, sub = jax.random.split(key)
        rows = jax.random.randint(sub, (B,), 0, n_train, dtype=jnp.int32)
        cand = train["candidates"][rows]
        true = jnp.broadcast_to(train["true"][rows][:, None], cand.shape)
        d, bad = tree_distance(tree["paths"], tree["depths"], cand, true)
        feats = features(model, train, rows)
        dtype = feats[model.FEATURES[0]].dtype
        teacher = -d.astype(dtype)     # integer until here

        def objective(p):
            return model.loss(p, model.student_logits(p, **feats), teacher)

        loss, grads = jax.value_and_grad(objective)(params)
        new = model.sgd_update(params, grads)
        out = {"loss": loss}
        if trace:
            out.update(rows=rows, params_before=params, grads=grads,
                       distance_sum=d.sum())
        return (key, new, count + 1, err | bad.any()), out

    def chunk(state, tree, train):
        return jax.lax.scan(lambda c, _: step(c, tree, train), state, None,
                            length=length)

    return jax.jit(chunk)


def make_heldout(model):
    @jax.jit
    def heldout_kl(params, tree, held):
        cand = held["candidates"]
        true = jnp.broadcast_to(held["true"][:, None], cand.shape)
        d, bad = tree_distance(tree["paths"], tree["depths"], cand, true)
        feats = features(model, held)
        teacher = -d.astype(feats[model.FEATURES[0]].dtype)
        kl = model.kl_per_query(model.student_logits(params, **feats), teacher)
        return kl.mean(), bad.any()
    return heldout_kl


def make_infer(model):
    """Student logits only. No tree and no true-folder table in the signature."""
    @jax.jit
    def infer(params, expert_rows):
        return model.student_logits(params, **expert_rows)
    return infer


# ---------------------------------------------------------------------------
# Training run
# ---------------------------------------------------------------------------

def device_bytes(device):
    stats = device.memory_stats() if hasattr(device, "memory_stats") else None
    if not stats:
        return None
    return {k: int(stats[k]) for k in ("bytes_in_use", "peak_bytes_in_use",
                                       "bytes_limit") if k in stats}


def train(data_dir, device_name, steps, seed, report_every=100, eval_at=(),
          dtype="float64", trace=False):
    if steps <= 0 or report_every <= 0:
        raise ValueError("steps and --report-every must be positive")
    if steps % report_every:
        raise ValueError("steps must be a multiple of --report-every "
                         "(no remainder chunk in the first slice)")
    for e in eval_at:
        if e < 0 or e > steps or e % report_every:
            raise ValueError(f"eval step {e} is not a multiple of --report-every in [0, steps]")
    device = select_device(device_name)
    np_dtype = np.dtype(dtype)
    model = load_model(data_dir)
    data, tree_h, train_h, held_h = load_tables(data_dir, model, np_dtype)
    if eval_at and held_h is None:
        raise ValueError("--eval-at needs held-out queries")
    n_train = train_h["candidates"].shape[0]
    timings = {}

    mem0 = device_bytes(device)
    t0 = time.perf_counter()
    tree, train_t = jax.device_put((tree_h, train_h), device)
    held_t = jax.device_put(held_h, device) if held_h is not None else None
    state = jax.device_put((jax.random.PRNGKey(seed), model.init_params(np_dtype),
                            jnp.int32(0), jnp.bool_(False)), device)
    jax.block_until_ready((tree, train_t, held_t, state))
    timings["upload_ms"] = 1000 * (time.perf_counter() - t0)
    table_bytes = sum(a.nbytes for t in (tree_h, train_h, held_h or {})
                      for a in t.values())

    with jax.default_device(device):
        t0 = time.perf_counter()
        chunk = make_chunk(model, n_train, report_every, trace).lower(
            state, tree, train_t).compile()
        heldout = None
        if held_t is not None:
            heldout = make_heldout(model).lower(state[1], tree, held_t).compile()
        timings["compile_ms"] = 1000 * (time.perf_counter() - t0)

        evals, eval_ms = {}, 0.0

        def evaluate(step_count, params):
            nonlocal eval_ms
            t = time.perf_counter()
            kl, bad = jax.device_get(heldout(params, tree, held_t))
            eval_ms += 1000 * (time.perf_counter() - t)
            if bad:
                raise RuntimeError("bad ID in held-out distances")
            evals[step_count] = float(kl)

        if 0 in eval_at:
            evaluate(0, state[1])
        eval_ms = 0.0                  # the step-0 point is outside the run
        losses, traces, chunk_ms = [], [], []
        t_run = time.perf_counter()
        for c in range(steps // report_every):
            t = time.perf_counter()
            with jax.transfer_guard("disallow"):
                state, out = chunk(state, tree, train_t)
            host, err = jax.device_get((out, state[3]))   # one readback per chunk
            chunk_ms.append(1000 * (time.perf_counter() - t))
            if err:
                raise RuntimeError(f"device error flag set by chunk {c}")
            losses.append(np.asarray(host["loss"]))
            if trace:
                traces.append(host)
            done = (c + 1) * report_every
            if done in eval_at:
                evaluate(done, state[1])
        run_ms = 1000 * (time.perf_counter() - t_run)
        params = {k: float(v) for k, v in jax.device_get(state[1]).items()}
        on = {d.platform for leaf in jax.tree_util.tree_leaves(state)
              for d in leaf.devices()}
        if on != {device.platform}:
            raise RuntimeError(f"state left {device.platform}: {on}")
    mem1 = device_bytes(device)

    timings.update(run_ms=run_ms, eval_ms=eval_ms,
                   train_ms=run_ms - eval_ms,
                   chunk_ms_median=float(np.median(chunk_ms)))
    B, K = model.BATCH_SIZE, train_h["candidates"].shape[1]
    train_s = timings["train_ms"] / 1000
    result = {
        "params": params,
        "losses": np.concatenate(losses),
        "heldout_kl": {str(k): v for k, v in sorted(evals.items())},
        "record": {
            "spec_hash": model.SPEC_HASH,
            "fixture": data["fixture"],
            "query_order": data["train_queries"],
            "heldout_queries": data["heldout_queries"],
            "prng": {"impl": str(jax.config.jax_default_prng_impl),
                     "jax": jax.__version__},
            "seed": seed, "steps": steps, "start": "init",
            "device": f"{device.platform}:{device.device_kind}",
            "dtype": dtype,
        },
        "throughput": {
            "batch": B, "candidates": K, "report_every": report_every,
            "queries_per_s": steps * B / train_s,
            "candidate_pairs_per_s": steps * B * K / train_s,
        },
        "timings_ms": timings,
        "table_bytes": int(table_bytes),
        "device_memory": {"before_upload": mem0, "after_run": mem1},
    }
    if trace:
        def cat(key):
            return np.concatenate([t[key] for t in traces])
        result["trace"] = {
            "rows": cat("rows"), "loss": cat("loss"),
            "distance_sum": cat("distance_sum"),
            "params_before": {n: np.concatenate([t["params_before"][n] for t in traces])
                              for n, _, _ in model.PARAMS},
            "grads": {n: np.concatenate([t["grads"][n] for t in traces])
                      for n, _, _ in model.PARAMS},
        }
    result["model"] = model
    return result


def write_run(result, out_dir, run):
    """fitted/3 facts plus the run record beside them."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    model = result["model"]
    (out / "fitted.pl").write_text(model.fitted_facts(result["params"], run))
    record = dict(result["record"], run=run, fitted="fitted.pl")
    (out / "run_record.json").write_text(json.dumps(record, indent=2))


def save_trace(result, path):
    t = result["trace"]
    arrays = {"rows": t["rows"], "loss": t["loss"], "distance_sum": t["distance_sum"],
              "losses": result["losses"]}
    for n, v in t["params_before"].items():
        arrays["before_" + n] = v
    for n, v in t["grads"].items():
        arrays["grad_" + n] = v
    for n, v in result["params"].items():
        arrays["final_" + n] = np.asarray(v)
    np.savez(path, **arrays)


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------

FITTED = re.compile(r"^fitted\((\w+),\s*([^,]+),\s*run\((\w+)\)\)\.\s*$")


def read_fitted(path, run):
    params = {}
    for line in Path(path).read_text().splitlines():
        m = FITTED.match(line)
        if not m:
            raise ValueError(f"not a fitted/3 fact: {line!r}")
        if m.group(3) == run:
            params[m.group(1)] = float(m.group(2))
    return params


def infer(data_dir, device_name, params, dtype="float64"):
    """Student logits for every training and held-out query."""
    device = select_device(device_name)
    model = load_model(data_dir)
    _, _, train_h, held_h = load_tables(data_dir, model, np.dtype(dtype))
    names = [n for n, _, _ in model.PARAMS]
    if sorted(params) != sorted(names):
        raise ValueError(f"expected values for {names}, got {sorted(params)}")
    fn = make_infer(model)
    p = jax.device_put({n: jnp.asarray(params[n], dtype=dtype) for n in names}, device)
    out = {}
    with jax.default_device(device):
        for name, table in (("train", train_h), ("heldout", held_h)):
            if table is None:
                out[name] = []
                continue
            rows = jax.device_put(features(model, table), device)
            out[name] = np.asarray(jax.device_get(fn(p, rows))).tolist()
    return out


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--data", required=True)
    t.add_argument("--device", choices=("gpu", "cpu"), required=True)
    t.add_argument("--steps", type=int, required=True)
    t.add_argument("--seed", type=int, required=True)
    t.add_argument("--report-every", type=int, default=100)
    t.add_argument("--eval-at", default="")
    t.add_argument("--dtype", choices=("float64", "float32"), default="float64")
    t.add_argument("--run")
    t.add_argument("--out")
    t.add_argument("--trace")
    t.add_argument("--json")
    i = sub.add_parser("infer")
    i.add_argument("--data", required=True)
    i.add_argument("--device", choices=("gpu", "cpu"), required=True)
    i.add_argument("--fitted", required=True)
    i.add_argument("--run", required=True)
    i.add_argument("--json", required=True)
    a = ap.parse_args()

    if a.cmd == "infer":
        out = infer(a.data, a.device, read_fitted(a.fitted, a.run))
        Path(a.json).write_text(json.dumps(out))
        return 0

    eval_at = [int(x) for x in a.eval_at.split(",") if x]
    r = train(a.data, a.device, a.steps, a.seed, a.report_every, eval_at,
              a.dtype, trace=bool(a.trace))
    if a.out:
        write_run(r, a.out, a.run or f"s{a.seed}")
    if a.trace:
        save_trace(r, a.trace)
    summary = {k: r[k] for k in ("params", "heldout_kl", "record", "throughput",
                                 "timings_ms", "table_bytes", "device_memory")}
    summary["loss_first"] = float(r["losses"][0])
    summary["loss_last"] = float(r["losses"][-1])
    text = json.dumps(summary, indent=2)
    if a.json:
        Path(a.json).write_text(text)
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
