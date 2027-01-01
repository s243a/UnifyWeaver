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
      [--trace OUT.npz] [--out DIR] [--distance-cache none|cpu|gpu]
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
import hashlib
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
# Opt-in distance cache
# ---------------------------------------------------------------------------
#
# Each training row has fixed candidates and a fixed true folder, so its
# teacher distances never change. By default every step recomputes them
# (tree_distance on the sampled rows). Two opt-in modes compute them once,
# as an int16 [queries, K] table, and each step gathers the sampled rows:
#
#   "cpu": NumPy on the host, then one upload. For fixed candidate
#          shortlists, where the table is small.
#   "gpu": built on the device inside the training chunk's own compile
#          (on the first chunk only), so there is no separate build
#          program to compile. For fixed all-folder runs.
#
# Neither is chosen automatically. Distances must fit int16 (refused
# otherwise), and a table is bound to the tree and the ordered candidate
# and true-folder IDs it was built from (cache_binding).

CACHE_MODES = ("none", "cpu", "gpu")
INT16 = np.iinfo(np.int16)


def cache_binding(tree, table):
    """SHA-256 of the tree (paths, depths) and the ordered candidate and
    true-folder IDs: what a distance table depends on, in order."""
    digest = hashlib.sha256()
    for a in (tree["paths"], tree["depths"], table["candidates"], table["true"]):
        a = np.ascontiguousarray(a)
        digest.update(repr((a.dtype.str, a.shape)).encode())
        digest.update(a.tobytes())
    return digest.hexdigest()


def check_int16_range(depths):
    """Refuse a tree whose distances might not fit int16.

    A distance is at most 2 * the largest depth, so the bound covers every
    pair before any table is built. Returns the bound.
    """
    bound = 2 * int(np.max(depths))
    if bound > INT16.max:
        raise ValueError(f"distances up to {bound} do not fit int16 "
                         f"(max {INT16.max}); use distance_cache='none'")
    return bound


def cpu_distance_table(paths, depths, cand, true):
    """[Q, K] int16 distances on the host, by #4469's rule (resident_jax._lookup).

    Row of ID v is v - 1; the LCA is the largest ID the two root-first paths
    hold at the same position; d = depth[a] + depth[b] - 2 * depth[lca].
    IDs must be valid (1..rows); every value is checked against int16
    before it is stored.
    """
    paths, depths = np.asarray(paths), np.asarray(depths).astype(np.int64)
    cand, true = np.asarray(cand), np.asarray(true)
    if cand.ndim != 2 or true.shape != (cand.shape[0],):
        raise ValueError("expected candidates [Q, K] and true folders [Q]")
    rows = paths.shape[0]
    if cand.size and (cand.min() < 1 or cand.max() > rows
                      or true.min() < 1 or true.max() > rows):
        raise ValueError("distance cache: a candidate or true folder ID is out of range")
    check_int16_range(depths)
    out = np.empty(cand.shape, dtype=np.int16)
    for i in range(0, cand.shape[0], 256):
        a = cand[i:i + 256].astype(np.int64) - 1
        b = true[i:i + 256].astype(np.int64) - 1
        pa, pb = paths[a], paths[b][:, None, :]
        lca = np.where(pa == pb, pa, 0).max(axis=2) - 1
        d = depths[a] + depths[b][:, None] - 2 * depths[lca]
        if d.size and (d.min() < 0 or d.max() > INT16.max):
            raise ValueError("distance cache: a distance does not fit int16")
        out[i:i + 256] = d
    return out


def build_cpu_cache(tree, table):
    """The "cpu" mode's table with its binding, from host tables."""
    return {"mode": "cpu", "binding": cache_binding(tree, table),
            "table": cpu_distance_table(tree["paths"], tree["depths"],
                                        table["candidates"], table["true"])}


def check_cache(cache, tree, table):
    """Refuse a cache built for another tree or candidate/true-folder order."""
    if cache.get("binding") != cache_binding(tree, table):
        raise ValueError("distance cache was built for another tree or another "
                         "order of candidates or true folders")
    shape = np.asarray(table["candidates"]).shape
    if np.asarray(cache["table"]).shape != shape:
        raise ValueError(f"distance cache shape {np.asarray(cache['table']).shape} "
                         f"!= candidates {shape}")
    return cache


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


def _ids(name, values, shape):
    """Folder IDs as given: integers of exactly this shape, never rounded."""
    arr = np.asarray(values)
    if arr.dtype.kind not in "iu":
        raise TypeError(f"{name}: integer folder IDs required, got {arr.dtype}")
    if arr.shape != shape:
        raise ValueError(f"{name}: expected shape {shape}, got {arr.shape}")
    return arr.astype(np.int64)


def _read_tables(data_dir, data, model):
    """The raw tables loop_data.json names, and from nowhere else.

    Without a "tables_npz" entry they are inline in the JSON, and an .npz
    that happens to lie in the directory is not read. With one, the file
    must have the SHA-256 the JSON gives.
    """
    ref = data.get("tables_npz")
    if ref is None:
        raw = {pre: (data[pre + "candidates"], data[pre + "true_folder"],
                     data[pre + "features"]) for pre in ("", "heldout_")}
    else:
        path = Path(data_dir) / ref["file"]
        if file_sha256(path) != ref["sha256"]:
            raise ValueError(f"{path.name} is not the file loop_data.json was "
                             "written with (SHA-256 differs)")
        with np.load(path) as z:
            raw = {pre: (z[pre + "candidates"], z[pre + "true_folder"],
                         {k[len(pre + "feat_"):]: z[k] for k in z.files
                          if k.startswith(pre + "feat_")})
                   for pre in ("", "heldout_")}
    return raw


def file_sha256(path):
    with open(path, "rb") as f:
        digest = hashlib.sha256()
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_tables(data_dir, model, dtype):
    """Host tables, all validated before anything is uploaded.

    data["tables_sha256"] is a digest of the values in use (forest, query
    order, candidates, true folders, experts by name), the same however
    they were stored and whatever the dtype. It goes in the run record.
    """
    data = json.loads((Path(data_dir) / "loop_data.json").read_text())
    if data["spec_hash"] != model.SPEC_HASH:
        raise ValueError("model_jax.py and loop_data.json come from different specs")
    n, k = len(data["parents"]), data["k"]
    paths, depths = prepare_forest_integer(data["parents"])
    raw = _read_tables(data_dir, data, model)
    digest = hashlib.sha256(json.dumps(
        [data["parents"], data["train_queries"], data["heldout_queries"],
         list(model.FEATURES)]).encode())

    def split(pre, queries):
        cands, trues, feats = raw[pre]
        q = len(queries)
        if len(set(queries)) != q:
            raise ValueError(f"{pre or 'train_'}queries: a query is listed twice")
        cands = _ids(pre + "candidates", cands, (q, k))
        trues = _ids(pre + "true_folder", trues, (q,))
        order = np.sort(cands, axis=1)
        if (order[:, 1:] == order[:, :-1]).any():
            raise ValueError(f"{pre}candidates: a folder is listed twice for a query")
        if set(feats) != set(model.FEATURES):
            raise ValueError(f"{pre}features: expected {sorted(model.FEATURES)}, "
                             f"got {sorted(feats)}")
        out = {"candidates": shift_ids(cands, n), "true": shift_ids(trues, n)}
        digest.update(cands.tobytes() + trues.tobytes())
        for f in model.FEATURES:
            full = np.asarray(feats[f], dtype=np.float64)
            if full.shape != (q, k):     # a transposed table must not be reshaped
                raise ValueError(f"{pre}{f}: expected shape {(q, k)}, got {full.shape}")
            with np.errstate(over="ignore"):
                arr = full.astype(dtype)
            if not np.isfinite(arr).all():
                raise ValueError(f"non-finite frozen expert {pre}{f}")
            digest.update(full.tobytes())
            out["feat_" + f] = arr
        return out

    if not data["train_queries"]:
        raise ValueError("no training queries")
    if set(data["heldout_queries"]) & set(data["train_queries"]):
        raise ValueError("a query is both training and held-out")
    train = split("", data["train_queries"])
    held = split("heldout_", data["heldout_queries"]) if data["heldout_queries"] else None
    data["tables_sha256"] = digest.hexdigest()
    return data, {"paths": paths, "depths": depths}, train, held


def features(model, table, rows=None):
    return {f: (table["feat_" + f] if rows is None else table["feat_" + f][rows])
            for f in model.FEATURES}


# ---------------------------------------------------------------------------
# The device step and the scanned chunk
# ---------------------------------------------------------------------------

# Bits of the sticky error flag. Each step tests its own loss, its
# gradient and the raw update p - lr * g, before the nonneg clamp. After
# the clamp is too late: max(-inf, 0) is a valid-looking 0.0, and lr * g can
# overflow with both factors finite. A finite raw update stays finite when
# clamped, so the new parameters need no test of their own.
ERRORS = ((1, "bad folder ID"), (2, "non-finite loss"),
          (4, "non-finite gradient"), (8, "non-finite update"))


def describe_errors(bits):
    return ", ".join(text for bit, text in ERRORS if bits & bit)


def initial_state(model, seed, dtype):
    """(key, params, step, error bits, first failing step or -1)."""
    return (jax.random.PRNGKey(seed), model.init_params(dtype),
            jnp.int32(0), jnp.int32(0), jnp.int32(-1))


def _non_finite(tree):
    return ~jnp.all(jnp.stack([jnp.isfinite(x).all()
                               for x in jax.tree_util.tree_leaves(tree)]))


def make_chunk(model, n_train, length, trace, cache="none"):
    """jit(state, tree, train) -> (state, per-step outputs), `length` steps.

    state is initial_state's tuple. Each step splits the key, draws
    BATCH_SIZE training rows with replacement, gathers their tables,
    computes integer tree distances, the declared loss and its gradient,
    and applies the generated SGD update and clamp. Only the training
    tables are passed in, so a held-out row cannot be drawn.

    cache selects where the distances come from (see CACHE_MODES); the
    rest of the step is the same in every mode:
      "none": jit(state, tree, train), recomputed every step (default);
      "cpu":  jit(state, table, train), gathered from an uploaded table;
      "gpu":  jit(state, table, tree, train) -> (state, out, table). On the
              chunk that starts at step 0 the table is built from tree and
              train (lax.cond, in this same compile); later chunks pass the
              returned table back in.
    """
    if cache not in CACHE_MODES:
        raise ValueError(f"distance cache must be one of {CACHE_MODES}, not {cache!r}")
    B = model.BATCH_SIZE

    def step(carry, tree, train, table=None, table_bad=None):
        key, params, count, err, first = carry
        key, sub = jax.random.split(key)
        rows = jax.random.randint(sub, (B,), 0, n_train, dtype=jnp.int32)
        if table is None:
            cand = train["candidates"][rows]
            true = jnp.broadcast_to(train["true"][rows][:, None], cand.shape)
            d, bad = tree_distance(tree["paths"], tree["depths"], cand, true)
        else:
            d = table[rows].astype(jnp.int32)
            bad = table_bad
        feats = features(model, train, rows)
        dtype = feats[model.FEATURES[0]].dtype
        teacher = -d.astype(dtype)     # integer until here

        def objective(p):
            return model.loss(p, model.student_logits(p, **feats), teacher)

        loss, grads = jax.value_and_grad(objective)(params)
        raw = model.sgd_raw(params, grads)
        new = model.project(raw)
        out = {"loss": loss}
        if trace:
            out.update(rows=rows, params_before=params, grads=grads,
                       distance_sum=d.sum())
        now = sum(bit * test.astype(jnp.int32) for (bit, _), test in zip(
            ERRORS, (bad.any(), _non_finite(loss), _non_finite(grads),
                     _non_finite(raw))))
        # Keep the first failing step and only its bits: what follows is
        # fallout from it.
        fresh = (first < 0) & (now != 0)
        return (key, new, count + 1, jnp.where(fresh, now, err),
                jnp.where(fresh, count, first)), out

    if cache == "none":
        def chunk(state, tree, train):
            return jax.lax.scan(lambda c, _: step(c, tree, train), state, None,
                                length=length)
        return jax.jit(chunk)

    no_bad = jnp.zeros((), dtype=bool)
    if cache == "cpu":
        # IDs were range-checked on the host when the table was built.
        def chunk(state, table, train):
            return jax.lax.scan(lambda c, _: step(c, None, train, table, no_bad),
                                state, None, length=length)
        return jax.jit(chunk)

    def build(tree, train):
        cand = train["candidates"]
        true = jnp.broadcast_to(train["true"][:, None], cand.shape)
        d, bad = tree_distance(tree["paths"], tree["depths"], cand, true)
        return d.astype(jnp.int16), bad.any()

    def chunk(state, table, tree, train):
        # Built on the chunk that starts at step 0; check_int16_range ran
        # on the host before this was compiled.
        table, bad = jax.lax.cond(state[2] == 0, lambda t: build(tree, train),
                                  lambda t: (t, no_bad), table)
        state, out = jax.lax.scan(lambda c, _: step(c, None, train, table, bad),
                                  state, None, length=length)
        return state, out, table

    return jax.jit(chunk, donate_argnums=(1,))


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
          dtype="float64", trace=False, distance_cache="none", cache=None):
    """Train from init. distance_cache is one of CACHE_MODES ("none", the
    default, recomputes distances every step). With "cpu", cache may be a
    table from build_cpu_cache; it is checked against these tables'
    binding and refused if it was built for another tree or order."""
    if distance_cache not in CACHE_MODES:
        raise ValueError(f"distance_cache must be one of {CACHE_MODES}, "
                         f"not {distance_cache!r}")
    if cache is not None and distance_cache != "cpu":
        raise ValueError("a prebuilt cache is only used with distance_cache='cpu'")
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
    cache_info = {"mode": distance_cache}
    if distance_cache != "none":
        cache_info["max_distance_bound"] = check_int16_range(tree_h["depths"])
        cache_info["binding"] = cache_binding(tree_h, train_h)
        cache_info["bytes"] = int(np.prod(train_h["candidates"].shape)) * 2
    if distance_cache == "cpu":
        t0 = time.perf_counter()
        if cache is None:
            cache = build_cpu_cache(tree_h, train_h)
        check_cache(cache, tree_h, train_h)
        timings["cache_build_ms"] = 1000 * (time.perf_counter() - t0)

    mem0 = device_bytes(device)
    t0 = time.perf_counter()
    tree, train_t = jax.device_put((tree_h, train_h), device)
    if distance_cache == "cpu":
        table = jax.device_put(np.asarray(cache["table"], dtype=np.int16), device)
    elif distance_cache == "gpu":
        # Filled on the first chunk; created on the device, not uploaded.
        with jax.default_device(device):
            table = jnp.zeros(train_h["candidates"].shape, dtype=jnp.int16)
    else:
        table = None
    held_t = jax.device_put(held_h, device) if held_h is not None else None
    state = jax.device_put(initial_state(model, seed, np_dtype), device)
    jax.block_until_ready((tree, train_t, held_t, state, table))
    timings["upload_ms"] = 1000 * (time.perf_counter() - t0)
    table_bytes = sum(a.nbytes for t in (tree_h, train_h, held_h or {})
                      for a in t.values())

    with jax.default_device(device):
        t0 = time.perf_counter()
        maker = make_chunk(model, n_train, report_every, trace, distance_cache)
        if distance_cache == "none":
            chunk = maker.lower(state, tree, train_t).compile()
            run_chunk = lambda s: chunk(s, tree, train_t)  # noqa: E731
        elif distance_cache == "cpu":
            chunk = maker.lower(state, table, train_t).compile()
            run_chunk = lambda s: chunk(s, table, train_t)  # noqa: E731
        else:
            chunk = maker.lower(state, table, tree, train_t).compile()
            held_table = {"t": table}

            def run_chunk(s):
                s, o, held_table["t"] = chunk(s, held_table["t"], tree, train_t)
                return s, o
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
            if not np.isfinite(kl):
                raise FloatingPointError(f"non-finite held-out KL at step {step_count}")
            evals[step_count] = float(kl)

        if 0 in eval_at:
            evaluate(0, state[1])
        eval_ms = 0.0                  # the step-0 point is outside the run
        losses, traces, chunk_ms = [], [], []
        t_run = time.perf_counter()
        for c in range(steps // report_every):
            t = time.perf_counter()
            with jax.transfer_guard("disallow"):
                state, out = run_chunk(state)
            # One readback per chunk: the losses and the error flag.
            host, err, first = jax.device_get((out, state[3], state[4]))
            chunk_ms.append(1000 * (time.perf_counter() - t))
            if err:
                raise FloatingPointError(
                    f"training failed at step {int(first)} (0-based): "
                    f"{describe_errors(int(err))}")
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
            "tables_sha256": data["tables_sha256"],
            "query_order": data["train_queries"],
            "heldout_queries": data["heldout_queries"],
            "prng": {"impl": str(jax.config.jax_default_prng_impl),
                     "jax": jax.__version__},
            "seed": seed, "steps": steps, "start": "init",
            "device": f"{device.platform}:{device.device_kind}",
            "dtype": dtype,
            "distance_cache": distance_cache,
        },
        "throughput": {
            "batch": B, "candidates": K, "report_every": report_every,
            "queries_per_s": steps * B / train_s,
            "candidate_pairs_per_s": steps * B * K / train_s,
        },
        "timings_ms": timings,
        "table_bytes": int(table_bytes),
        "device_memory": {"before_upload": mem0, "after_run": mem1},
        "distance_cache": cache_info,
    }
    if trace and distance_cache != "none":
        result["cache_table"] = np.asarray(jax.device_get(
            table if distance_cache == "cpu" else held_table["t"]))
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


RUN_NAME = re.compile(r"[a-z][A-Za-z0-9_]*")
NUMBER = re.compile(r"-?[0-9]+(\.[0-9]+([eE][+-]?[0-9]+)?)?")
FITTED = re.compile(r"fitted\(([a-z][A-Za-z0-9_]*),\s*([^,\s]+),"
                    r"\s*run\(([a-z][A-Za-z0-9_]*)\)\)\.")


def check_run_name(run):
    if not RUN_NAME.fullmatch(run):
        raise ValueError(f"run name {run!r} is not a plain Prolog atom")
    return run


def check_params(model, params, dtype="float64"):
    """One value per declared parameter: finite in dtype, constraint held.

    The rules of dm_load_params/3. A violation is an error, not repaired.
    """
    names = [n for n, _, _ in model.PARAMS]
    if sorted(params) != sorted(names):
        raise ValueError(f"expected values for {names}, got {sorted(params)}")
    for n, _, constraint in model.PARAMS:
        with np.errstate(over="ignore"):
            v = np.asarray(params[n], dtype=dtype)
        if not np.isfinite(v):
            raise ValueError(f"parameter {n} = {params[n]} is not finite in {dtype}")
        if constraint == "nonneg" and params[n] < 0:
            raise ValueError(f"parameter {n} = {params[n]} must be nonneg")
    return params


def write_run(result, out_dir, run):
    """fitted/3 facts plus the run record beside them.

    Values are checked before either file is touched. The record holds the
    SHA-256 of fitted.pl, so load_run can tell whether it was changed.
    """
    check_run_name(run)
    model = result["model"]
    facts = model.fitted_facts(check_params(model, result["params"]), run)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "fitted.pl").write_text(facts)
    record = dict(result["record"], run=run, fitted="fitted.pl",
                  fitted_sha256=file_sha256(out / "fitted.pl"))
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

def read_fitted(path, run, model):
    """The values of one run, under the same rules as SWI's loader."""
    check_run_name(run)
    params = {}
    for line in Path(path).read_text().splitlines():
        m = FITTED.fullmatch(line.strip())
        if not m:
            raise ValueError(f"not a fitted/3 fact: {line!r}")
        name, text, fact_run = m.groups()
        if fact_run != run:
            continue
        if not NUMBER.fullmatch(text):
            raise ValueError(f"parameter {name}: {text} is not a number")
        if name in params:
            raise ValueError(f"two values for parameter {name} in run({run})")
        params[name] = float(text)
    return check_params(model, params)


def load_run(fitted, run, model):
    """Saved weights, checked against the run record written beside them."""
    fitted = Path(fitted)
    path = fitted.with_name("run_record.json")
    if not path.exists():
        raise ValueError(f"no run_record.json beside {fitted.name}")
    record = json.loads(path.read_text())
    if record["spec_hash"] != model.SPEC_HASH:
        raise ValueError("these weights were trained under a different spec")
    if record["run"] != run:
        raise ValueError(f"the record is for run({record['run']}), not run({run})")
    if record["fitted_sha256"] != file_sha256(fitted):
        raise ValueError(f"{fitted.name} changed since its run record was written")
    return read_fitted(fitted, run, model)


def infer(data_dir, device_name, params, dtype="float64"):
    """Student logits for every training and held-out query."""
    device = select_device(device_name)
    model = load_model(data_dir)
    _, _, train_h, held_h = load_tables(data_dir, model, np.dtype(dtype))
    check_params(model, params, dtype)
    fn = make_infer(model)
    p = jax.device_put({n: jnp.asarray(v, dtype=dtype) for n, v in params.items()},
                       device)
    out = {}
    with jax.default_device(device):
        for name, table in (("train", train_h), ("heldout", held_h)):
            if table is None:
                out[name] = []
                continue
            rows = jax.device_put(features(model, table), device)
            logits = np.asarray(jax.device_get(fn(p, rows)))
            if not np.isfinite(logits).all():
                raise FloatingPointError(f"non-finite {name} logits")
            out[name] = logits.tolist()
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
    t.add_argument("--distance-cache", choices=CACHE_MODES, default="none",
                   help="opt-in: compute teacher distances once (cpu: NumPy + one "
                        "upload; gpu: built in the training compile). Default: "
                        "recompute every step")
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
        out = infer(a.data, a.device, load_run(a.fitted, a.run, load_model(a.data)))
        Path(a.json).write_text(json.dumps(out))
        return 0

    run = check_run_name(a.run or f"s{a.seed}")      # before training, not after
    eval_at = [int(x) for x in a.eval_at.split(",") if x]
    r = train(a.data, a.device, a.steps, a.seed, a.report_every, eval_at,
              a.dtype, trace=bool(a.trace), distance_cache=a.distance_cache)
    if a.out:
        write_run(r, a.out, run)
    if a.trace:
        save_trace(r, a.trace)
    summary = {k: r[k] for k in ("params", "heldout_kl", "record", "throughput",
                                 "timings_ms", "table_bytes", "device_memory",
                                 "distance_cache")}
    summary["loss_first"] = float(r["losses"][0])
    summary["loss_last"] = float(r["losses"][-1])
    text = json.dumps(summary, indent=2)
    if a.json:
        Path(a.json).write_text(text)
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
