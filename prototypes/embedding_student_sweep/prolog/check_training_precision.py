#!/usr/bin/env python3
"""Training the student in reduced precision, with the lowered training loss.

Three variants from the same start and the same batches:
  float64     everything in 64-bit (the reference)
  float32     everything in 32-bit
  mixed fp16  32-bit master weights, optimizer and loss; the student's
              forward pass (matrix products, top-k, gather) in 16-bit,
              with dynamic loss scaling

After training, the weights are scored in 64-bit on test items, so only
the training differs between rows.

    python check_training_precision.py --data fixture.npz --steps 130
    python check_training_precision.py --data fixture.npz --epochs 100 \\
        --backends torch --torch-device cuda --out training_gpu.json
    python check_training_precision.py --data fixture.npz --largest-batch \\
        --backends torch --torch-device cuda --out training_batch_gpu.json
"""
import argparse
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
HIT_AT = (1, 5, 10, 20, 50, 120)
VARIANTS = ("float64", "float32", "mixed fp16")
SCALE0, GROW_AFTER = 1024.0, 200


def hop_distances(parent, depth, levels, targets):
    """[items, folders] tree distance from each item's true folder to every folder."""
    lca = np.full((len(targets), len(parent)), -1, np.int64)
    for r, t in enumerate(targets):                       # mark the ancestors of the true folder
        x = t
        while x >= 0:
            lca[r, x] = depth[x]
            x = parent[x]
    for lv in levels:                                     # shallow to deep: inherit the parent's value
        need = lca[:, lv] < 0
        lca[:, lv] = np.where(need, lca[:, parent[lv]], lca[:, lv])
    return (depth[None, :] + depth[targets][:, None] - 2 * lca).astype(np.float64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--steps", type=int, default=0, help="training steps (default: --epochs)")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--heads", type=int, default=64)
    ap.add_argument("--test-items", type=int, default=512)
    ap.add_argument("--backends", nargs="+", default=["jax", "torch"])
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS))
    ap.add_argument("--torch-device", default="cpu")
    ap.add_argument("--largest-batch", action="store_true",
                    help="instead of training: the largest batch that trains two steps, per variant")
    ap.add_argument("--batches", type=int, nargs="+", default=[256, 512, 1024, 2048, 4096, 8192, 16384])
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out")
    a = ap.parse_args()

    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    import optax
    import torch
    import array_runtime as ar
    from sweep import spherical_kmeans, split_indices

    zf = np.load(a.data)
    parent, depth = zf["parent"].astype(int), zf["depth"].astype(int)
    n = len(parent)
    levels = [np.flatnonzero(depth == d) for d in range(1, depth.max() + 1)]
    tr, ho, te = split_indices(len(zf["q_vec"]), 1)
    te = te[:a.test_items]
    qv, title, true = zf["q_vec"].astype(np.float64), zf["title_vec"].astype(np.float64), zf["true_folder"]
    cent = np.asarray(spherical_kmeans(zf["q_vec"][tr], a.heads, a.seed), np.float64)
    init = dict(key=cent, val=cent.copy(), mix=np.float64(0.0), w_embed=np.float64(1.0))
    dim = cent.shape[1]
    steps_per_epoch = len(tr) // a.batch
    steps = a.steps or a.epochs * steps_per_epoch
    rng = np.random.default_rng(a.seed)
    order = np.concatenate([rng.permutation(tr)[:steps_per_epoch * a.batch]
                            for _ in range(steps // steps_per_epoch + 1)])

    tmp = tempfile.mkdtemp()
    data_pl, js, gen_py = (os.path.join(tmp, x) for x in ("data.pl", "indices.json", "model_gen.py"))
    with open(data_pl, "w") as f:
        f.write("".join(f"folder({i}).\n" for i in range(n)))
        f.write("".join(f"parent({c}, {parent[c]}).\nedge({c}, {parent[c]}).\n" for c in range(1, n)))
        f.write("".join(f"head({i}).\n" for i in range(a.heads)) + "".join(f"dim({i}).\n" for i in range(dim)))
    run = lambda *args: subprocess.run(["swipl", "-q", "-g", "main", "-t", "halt", *args], check=True,
                                       capture_output=True, text=True).stdout
    spec = os.path.join(HERE, "model_spec.pl")
    run(os.path.join(HERE, "array_eval.pl"), "--", spec, data_pl, js)
    open(gen_py, "w").write(run(os.path.join(HERE, "array_gen.pl"), "--", spec))
    s_ = importlib.util.spec_from_file_location("model_gen", gen_py)
    gen = importlib.util.module_from_spec(s_)
    s_.loader.exec_module(gen)
    lrs = gen.LEARNING_RATE
    dev = a.torch_device

    def context(backend, dtype):
        return ar.Context(backend, js, module=gen, dtype=dtype, device=dev if backend == "torch" else None)

    def batch_arrays(items):
        return qv[items], hop_distances(parent, depth, levels, true[items]), true[items]

    name = lambda x: str(x.dtype).replace("torch.", "")

    # ---- one training run ----
    def train(backend, variant, items_per_step, n_steps, track_memory=False):
        wide = "float64" if variant == "float64" else "float32"
        narrow = "float16" if variant == "mixed fp16" else wide
        hi, lo = context(backend, wide), context(backend, narrow)
        title_lo = lo.array(title)
        log = dict(loss=[], skipped=0, scale=[], non_finite_loss=0, seconds_per_step=None, dtypes={})
        scale, good = (SCALE0 if variant == "mixed fp16" else 1.0), 0

        if backend == "torch":
            params = {k: torch.tensor(v, dtype=getattr(torch, wide), device=dev, requires_grad=True)
                      for k, v in init.items()}
            opt = torch.optim.Adam([dict(params=[params[k]], lr=lrs[k]) for k in params])
            narrow_t = getattr(torch, narrow)

            def loss_of(q_, h_, t_):
                lo.p = {k: v.to(narrow_t) for k, v in params.items()}
                hi.p = params
                z = gen.student_logits(lo, q_.to(narrow_t), title_lo)
                loss = gen.training_loss_from_logits(hi, z.to(getattr(torch, wide)), q_, h_, t_)
                return loss, z
            t0 = time.perf_counter()
            for s in range(n_steps):
                q_, h_, t_ = batch_arrays(items_per_step(s))
                q_, h_, t_ = hi.array(q_), hi.array(h_), hi.ints(t_)
                if track_memory and dev == "cuda":
                    torch.cuda.reset_peak_memory_stats()
                opt.zero_grad()
                loss, z = loss_of(q_, h_, t_)
                (loss * scale).backward()
                if s == 0:
                    log["dtypes"] = dict(master_weights=name(params["key"]), student_logits=name(z),
                                         loss=name(loss))
                value = float(loss.detach())
                finite = all(bool(torch.isfinite(p.grad).all()) for p in params.values())
                if not np.isfinite(value):
                    log["non_finite_loss"] += 1
                if finite and np.isfinite(value):
                    with torch.no_grad():
                        for p in params.values():
                            p.grad /= scale
                    opt.step()
                    with torch.no_grad():
                        for k, v in hi.project(gen, params).items():
                            params[k].copy_(v)
                    good += 1
                    if variant == "mixed fp16" and good >= GROW_AFTER:
                        scale, good = scale * 2.0, 0
                else:
                    log["skipped"] += 1
                    scale, good = scale / 2.0, 0
                if s % 10 == 0:
                    log["loss"].append(value)
                    log["scale"].append(scale)
                if track_memory and dev == "cuda":
                    log["peak_gpu_mb"] = max(log.get("peak_gpu_mb", 0.0), torch.cuda.max_memory_allocated() / 2 ** 20)
            if dev == "cuda":
                torch.cuda.synchronize()
            log["seconds_per_step"] = (time.perf_counter() - t0) / max(1, n_steps)
            return {k: v.detach().double().cpu().numpy() for k, v in params.items()}, log

        params = {k: jnp.asarray(v, dtype=wide) for k, v in init.items()}
        opt = optax.multi_transform({k: optax.adam(lrs[k]) for k in params}, {k: k for k in params})
        state = opt.init(params)
        narrow_j = jnp.dtype(narrow)

        def loss_of(p, q_, h_, t_, sc):
            lo.p = {k: v.astype(narrow_j) for k, v in p.items()}
            hi.p = p
            z = gen.student_logits(lo, q_.astype(narrow_j), title_lo)
            loss = gen.training_loss_from_logits(hi, z.astype(wide), q_, h_, t_)
            return loss * sc, (loss, z)
        grad = jax.jit(jax.value_and_grad(loss_of, has_aux=True))
        t0 = time.perf_counter()
        for s in range(n_steps):
            q_, h_, t_ = batch_arrays(items_per_step(s))
            (_, (loss, z)), g = grad(params, hi.array(q_), hi.array(h_), hi.ints(t_), scale)
            if s == 0:
                log["dtypes"] = dict(master_weights=name(params["key"]), student_logits=name(z), loss=name(loss))
            value = float(loss)
            finite = all(bool(jnp.isfinite(x).all()) for x in g.values())
            if not np.isfinite(value):
                log["non_finite_loss"] += 1
            if finite and np.isfinite(value):
                g = {k: v / scale for k, v in g.items()}
                updates, state = opt.update(g, state, params)
                params = hi.project(gen, optax.apply_updates(params, updates))
                good += 1
                if variant == "mixed fp16" and good >= GROW_AFTER:
                    scale, good = scale * 2.0, 0
            else:
                log["skipped"] += 1
                scale, good = scale / 2.0, 0
            if s % 10 == 0:
                log["loss"].append(value)
                log["scale"].append(scale)
        log["seconds_per_step"] = (time.perf_counter() - t0) / max(1, n_steps)
        return {k: np.asarray(v, np.float64) for k, v in params.items()}, log

    # ---- scoring in 64-bit, so only the training differs ----
    boot = np.random.default_rng(0).integers(0, len(te), (1000, len(te)))
    c64 = context("jax", "float64")

    def curve(weights):
        c64.set_params(gen, weights)
        z = np.asarray(gen.student_logits(c64, c64.array(qv[te]), c64.array(title)))
        own = z[np.arange(len(te)), true[te]][:, None]
        rank = 1 + ((z > own) | ((z == own) & (np.arange(n)[None, :] < true[te][:, None]))).sum(1)
        within = np.minimum(rank, 513)[:, None] <= np.arange(1, 513)
        low = np.percentile(np.stack([within[ix].mean(0) for ix in boot]), 2.5, axis=0)
        ok = np.flatnonzero(low >= 0.9)
        return {str(k): float((rank <= k).mean()) for k in HIT_AT}, (int(ok[0] + 1) if len(ok) else None)

    out = dict(folders=n, batch=a.batch, steps=steps, heads=a.heads, torch_device=dev, runs=[])
    if a.largest_batch:
        for backend in a.backends:
            for variant in a.variants:
                for b in a.batches:
                    row = dict(backend=backend, variant=variant, batch=b)
                    try:
                        _, log = train(backend, variant, lambda s: rng.choice(tr, b, replace=len(tr) < b), 2,
                                       track_memory=True)
                        row.update(ok=True, seconds_per_step=log["seconds_per_step"],
                                   peak_gpu_mb=log.get("peak_gpu_mb"), dtypes=log["dtypes"])
                    except Exception as e:
                        row.update(ok=False, error=f"{type(e).__name__}: {str(e)[:100]}")
                    out["runs"].append(row)
                    print(row, flush=True)
                    if not row["ok"]:
                        break
        if a.out:
            json.dump(out, open(a.out, "w"), indent=1)
        return

    start_curve, start_list = curve(init)
    print(f"{n} folders, {steps} steps of {a.batch} ({steps / steps_per_epoch:.1f} epochs), "
          f"{len(te)} test items; PyTorch on {dev}\n", flush=True)
    for backend in a.backends:
        for variant in a.variants:
            weights, log = train(backend, variant, lambda s: order[s * a.batch:(s + 1) * a.batch], steps,
                                 track_memory=True)
            hits, lst = curve(weights)
            out["runs"].append(dict(backend=backend, variant=variant, hit_at=hits, reliable_n90=lst,
                                    w_embed=float(weights["w_embed"]), mix=float(weights["mix"]), **log))
            print(f"done: {backend} {variant}: loss {log['loss'][0]:.4f} -> {log['loss'][-1]:.4f}, "
                  f"skipped {log['skipped']}, {1000 * log['seconds_per_step']:.0f} ms/step", flush=True)

    print("\n| Backend | Trained in | " + " | ".join(f"hit@{k}" for k in HIT_AT)
          + " | List for 90% reliable | Loss: first -> last | Steps skipped | Non-finite loss | "
          "Weights / student logits / loss |")
    print("| --- |" + " --- |" * (len(HIT_AT) + 6))
    print("| | (before training) | " + " | ".join(f"{100 * start_curve[str(k)]:.1f}" for k in HIT_AT)
          + f" | {start_list} | | | | |")
    for backend in a.backends:
        ref = next((r for r in out["runs"] if r["backend"] == backend and r["variant"] == "float64"), None)
        for r in (x for x in out["runs"] if x["backend"] == backend):
            cells = [f"{100 * r['hit_at'][str(k)]:.1f}"
                     + (f" ({100 * (r['hit_at'][str(k)] - ref['hit_at'][str(k)]):+.1f})"
                        if ref and r is not ref else "") for k in HIT_AT]
            d = r["dtypes"]
            print(f"| {backend} | {r['variant']} | " + " | ".join(cells) + f" | {r['reliable_n90']} | "
                  f"{r['loss'][0]:.4f} -> {r['loss'][-1]:.4f} | {r['skipped']} | {r['non_finite_loss']} | "
                  f"{d['master_weights']} / {d['student_logits']} / {d['loss']} |")
    print("\nIn brackets: the difference from the 64-bit run of the same backend, in points. "
          "Scored in 64-bit from the trained weights.")
    if a.out:
        out["before_training"] = dict(hit_at=start_curve, reliable_n90=start_list)
        json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
