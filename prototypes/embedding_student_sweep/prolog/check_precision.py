#!/usr/bin/env python3
"""Half precision for the lowered student and re-ranker.

Runs rules of the module lowered from model_spec.pl in float64 (the
reference), float32, float16, a mixed form (student in 16-bit, the
softmax, the sums and the solve in 32-bit) and, for PyTorch, bfloat16.
Reports logit errors, changes to the top-1 / top-10 / top-50 sets,
NaN and infinities, time, and on a GPU the peak memory.

    python check_precision.py                                   # random problem
    python check_precision.py --data fixture.npz --ckpt some_checkpoint.npz
    python check_precision.py ... --torch-device cuda --out precision_gpu.json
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
PRECISIONS = ("float32", "float16", "fp16 storage, fp32 compute", "mixed 16/32", "mixed 32/16", "bfloat16")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data")
    ap.add_argument("--ckpt")
    ap.add_argument("--nodes", type=int, default=2000)
    ap.add_argument("--items", type=int, default=64)
    ap.add_argument("--torch-device", default="cpu")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--scale", action="store_true",
                    help="memory at scale: grow folders and batch per variant until it no longer fits")
    ap.add_argument("--scale-nodes", type=int, nargs="+", default=[100_000, 1_000_000, 2_000_000, 4_000_000])
    ap.add_argument("--scale-batches", type=int, nargs="+", default=[1, 8, 32, 64, 128, 256, 512, 1024])
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.scale:
        return scale(a)

    import jax
    jax.config.update("jax_enable_x64", True)        # arrays are given their dtype explicitly
    import jax.numpy as jnp
    import torch
    import array_runtime as ar
    rng = np.random.default_rng(a.seed)

    # ---- the problem ----
    if a.data and a.ckpt:
        from sweep import split_indices
        zf, ck = np.load(a.data), np.load(a.ckpt)
        parent = zf["parent"].astype(int)
        te = split_indices(len(zf["q_vec"]), 1)[2][:a.items]
        q, title, target = zf["q_vec"][te].astype(np.float64), zf["title_vec"].astype(np.float64), \
            zf["true_folder"][te]
        params = {k: np.asarray(ck[k], np.float64) for k in ("key", "val", "mix", "w_embed")}
        counts = np.bincount(zf["true_folder"][split_indices(len(zf["q_vec"]), 1)[0]],
                             minlength=len(parent)).astype(float)
        settings = dict(k=int(ck["meta_k"]), attend_temperature=float(ck["meta_attend_t"]))
    else:
        n, dim, heads = a.nodes, 32, 20
        parent = np.full(n, -1)
        for i in range(1, n):
            parent[i] = rng.integers(0, i) if rng.random() < 0.6 else rng.integers(0, min(i, 8))
        unit = lambda x: x / np.linalg.norm(x, axis=-1, keepdims=True)
        title, q = unit(rng.standard_normal((n, dim))), unit(rng.standard_normal((a.items, dim)))
        params = dict(key=rng.standard_normal((heads, dim)), val=unit(rng.standard_normal((heads, dim))),
                      mix=np.float64(0.7), w_embed=np.float64(9.0))
        counts, target, settings = rng.poisson(2.0, n).astype(float), rng.integers(0, n, a.items), {}
    n = len(parent)
    heads, dim = params["key"].shape

    tmp = tempfile.mkdtemp()
    data_pl, js, gen_py = (os.path.join(tmp, x) for x in ("data.pl", "indices.json", "model_gen.py"))
    with open(data_pl, "w") as f:
        f.write("".join(f"folder({i}).\n" for i in range(n)))
        f.write("".join(f"parent({c}, {parent[c]}).\nedge({c}, {parent[c]}).\n" for c in range(1, n)))
        f.write("".join(f"head({i}).\n" for i in range(heads)) + "".join(f"dim({i}).\n" for i in range(dim)))
    run = lambda *args: subprocess.run(["swipl", "-q", "-g", "main", "-t", "halt", *args], check=True,
                                       capture_output=True, text=True).stdout
    spec = os.path.join(HERE, "model_spec.pl")
    run(os.path.join(HERE, "array_eval.pl"), "--", spec, data_pl, js)        # exports axes and indices
    open(gen_py, "w").write(run(os.path.join(HERE, "array_gen.pl"), "--", spec))
    s_ = importlib.util.spec_from_file_location("model_gen", gen_py)
    gen = importlib.util.module_from_spec(s_)
    s_.loader.exec_module(gen)

    r16 = lambda x: np.asarray(x, np.float16).astype(np.float64)       # what 16-bit storage keeps

    def context(backend, dtype, stored16=False):
        c = ar.Context(backend, js, module=gen, dtype=dtype, settings=settings,
                       device=a.torch_device if backend == "torch" else None)
        c.set_params(gen, {k: r16(v) for k, v in params.items()} if stored16 else params)
        c.d["item_count"] = c.array(counts)
        return c

    def host(x):
        if hasattr(x, "detach"):
            x = x.detach().to(torch.float64).cpu().numpy()
        return np.asarray(x, np.float64)

    def dtype_of(x):
        return str(x.dtype).replace("torch.", "")

    def wide(c32, x):
        """A 16-bit result handed to the 32-bit context."""
        return x.to(torch.float32) if c32.backend == "torch" else x.astype(jnp.float32)

    # scores for the re-ranker-only rules: the exact student's, from 64-bit
    c64 = context("jax", "float64")
    z64 = host(gen.student_logits(c64, c64.array(q), c64.array(title)))
    p64 = np.exp(z64 - z64.max(1, keepdims=True))
    p64 = p64 / p64.sum(1, keepdims=True)

    def evaluate(backend, precision, rule):
        """Returns (result, dtype string). Raises where the backend cannot do it."""
        if precision == "mixed 16/32":
            lo, hi = context(backend, "float16"), context(backend, "float32")
            if rule == "student_logits":                 # the student part of the mixed form is all 16-bit
                out = gen.student_logits(lo, lo.array(q), lo.array(title))
            elif rule == "filed":
                z = wide(hi, gen.student_logits(lo, lo.array(q), lo.array(title)))
                out = gen.rerank_default(hi, hi.softmax(z))
            else:                                        # re-ranker only: nothing is 16-bit
                out = getattr(gen, rule)(hi, hi.array(p64))
            return out, dtype_of(out)
        if precision == "fp16 storage, fp32 compute":    # arrays held in 16-bit, every sum in 32-bit
            c = context(backend, "float32", stored16=True)
            if rule in ("student_logits", "filed"):
                out = getattr(gen, rule)(c, c.array(r16(q)), c.array(r16(title)))
            else:
                out = getattr(gen, rule)(c, c.array(r16(p64)))
            return out, dtype_of(out)
        if precision == "mixed 32/16":                   # the other way round: student wide, re-ranker narrow
            hi, lo = context(backend, "float32"), context(backend, "float16")
            if rule == "student_logits":
                out = gen.student_logits(hi, hi.array(q), hi.array(title))
            elif rule == "filed":
                pr = hi.softmax(gen.student_logits(hi, hi.array(q), hi.array(title)))
                out = gen.rerank_default(lo, pr.to(torch.float16) if backend == "torch"
                                         else pr.astype(jnp.float16))
            else:
                out = getattr(gen, rule)(lo, lo.array(p64))
            return out, dtype_of(out)
        c = context(backend, precision)
        if rule in ("student_logits", "filed"):
            out = getattr(gen, rule)(c, c.array(q), c.array(title))
        else:
            out = getattr(gen, rule)(c, c.array(p64))
        return out, dtype_of(out)

    rules = ("student_logits", "filed", "rerank_default", "rerank_default_lowered", "hop_score",
             "rerank_combined")
    boot = np.random.default_rng(0).integers(0, a.items, (1000, a.items))

    def true_rank(z):
        """Rank of each item's true folder; ties go to the lower folder index."""
        own = z[np.arange(len(target)), target][:, None]
        ahead = (z > own) | ((z == own) & (np.arange(z.shape[1])[None, :] < target[:, None]))
        return 1 + ahead.sum(1)

    def curve(z):
        """hit@k for the headline, and the smallest list whose lower 95% bound on recall is 90%."""
        rank = true_rank(z)
        hits = {str(k): float((rank <= k).mean()) for k in HIT_AT}
        within = np.minimum(rank, 513)[:, None] <= np.arange(1, 513)
        low = np.percentile(np.stack([within[ix].mean(0) for ix in boot]), 2.5, axis=0)
        ok = np.flatnonzero(low >= 0.9)
        return hits, (int(ok[0] + 1) if len(ok) else None)

    top = lambda z, k: np.argsort(-z, 1, kind="stable")[:, :k]
    hit10 = lambda z: float((top(z, 10) == target[:, None]).any(1).mean())
    rows = []
    for backend in ("jax", "torch"):
        reference = {r: host(evaluate(backend, "float64", r)[0]) for r in rules}
        for rule in rules:
            ref = reference[rule]
            ref_top = top(ref, 50)
            ref_hits, ref_list = curve(ref)
            rows.append(dict(backend=backend, rule=rule, precision="float64", hit_at=ref_hits,
                             reliable_n90=ref_list, usable=True))
            for precision in PRECISIONS:
                if precision == "bfloat16" and backend == "jax":
                    continue
                row = dict(backend=backend, rule=rule, precision=precision)
                try:
                    if backend == "torch" and a.torch_device == "cuda":
                        torch.cuda.reset_peak_memory_stats()
                    t = time.perf_counter()
                    out, dt = evaluate(backend, precision, rule)
                    if backend == "jax":
                        out.block_until_ready()
                    elif a.torch_device == "cuda":
                        torch.cuda.synchronize()
                    row["seconds"] = time.perf_counter() - t
                    if backend == "torch" and a.torch_device == "cuda":
                        row["peak_gpu_mb"] = torch.cuda.max_memory_allocated() / 2 ** 20
                    z = host(out)
                    row["hit_at"], row["reliable_n90"] = curve(np.where(np.isnan(z), -np.inf, z))
                    row["hit_at_minus_64_bit"] = {k: row["hit_at"][k] - ref_hits[k] for k in ref_hits}
                    want = {"float32": "float32", "float16": "float16", "bfloat16": "bfloat16",
                            "fp16 storage, fp32 compute": "float32",
                            "mixed 16/32": "float16" if rule == "student_logits" else "float32",
                            "mixed 32/16": "float32" if rule == "student_logits" else "float16"}[precision]
                    finite = np.isfinite(z)
                    err = np.abs(np.where(finite & np.isfinite(ref), z - ref, 0.0))
                    got_top = top(np.where(np.isnan(z), -np.inf, z), 50)
                    row.update(
                        dtype=dt, dtype_as_asked=dt == want,
                        nan=int(np.isnan(z).sum()), plus_inf=int(np.isposinf(z).sum()),
                        minus_inf=int(np.isneginf(z).sum()),
                        minus_inf_in_reference=int(np.isneginf(ref).sum()),
                        max_abs_error=float(err.max()),
                        max_abs_error_in_true_top50=float(np.take_along_axis(err, ref_top, 1).max()),
                        top1_same=float((got_top[:, 0] == ref_top[:, 0]).mean()),
                        top10_set_same=float(np.mean([set(x) == set(y) for x, y in
                                                      zip(got_top[:, :10], ref_top[:, :10])])),
                        top50_set_same=float(np.mean([set(x) == set(y) for x, y in zip(got_top, ref_top)])),
                        hit10=hit10(np.where(np.isnan(z), -np.inf, z)), hit10_reference=hit10(ref))
                    for kk in (10, 50):                  # shortlist hits lost and gained against 64-bit
                        was = (ref_top[:, :kk] == target[:, None]).any(1)
                        now = (got_top[:, :kk] == target[:, None]).any(1)
                        row[f"lost_hit{kk}"], row[f"gained_hit{kk}"] = int((was & ~now).sum()), int((~was & now).sum())
                    # narrowed to 16-bit for storage afterwards: does the ranking survive?
                    z16 = np.asarray(np.where(np.isnan(z), -np.inf, z), np.float16).astype(np.float64)
                    row["lost_hit10_after_storing_result_in_16_bit"] = int(
                        ((ref_top[:, :10] == target[:, None]).any(1)
                         & ~(top(z16, 10) == target[:, None]).any(1)).sum())
                    row["usable"] = bool(row["nan"] == 0 and row["lost_hit10"] == 0 and row["lost_hit50"] == 0)
                except Exception as e:                    # an operation the build lacks in this precision
                    row.update(error=f"{type(e).__name__}: {str(e)[:160]}", usable=False)
                rows.append(row)

    print(f"{n} folders, {a.items} items, {'trained checkpoint, real data' if a.ckpt else 'random problem'}; "
          f"PyTorch on {a.torch_device}\n")
    # ---- headline: where the true folder lands, per precision ----
    print("| Backend | Rule | Precision | " + " | ".join(f"hit@{k}" for k in HIT_AT)
          + " | List for 90% reliable | Hits lost @10 / @50 (gained) | NaN |")
    print("| --- |" + " --- |" * (len(HIT_AT) + 5))
    for r in rows:
        if "error" in r:
            print(f"| {r['backend']} | {r['rule']} | {r['precision']} | not run: {r['error']} |"
                  + " |" * (len(HIT_AT) + 2))
            continue
        if r["precision"] == "float64":
            cells = [f"{100 * r['hit_at'][str(k)]:.1f}" for k in HIT_AT]
            extra = "| |"
        else:
            cells = [f"{100 * r['hit_at'][str(k)]:.1f} ({100 * r['hit_at_minus_64_bit'][str(k)]:+.1f})"
                     for k in HIT_AT]
            extra = (f"{r['lost_hit10']} / {r['lost_hit50']} ({r['gained_hit10']} / {r['gained_hit50']}) | "
                     f"{r['nan']} |")
        print(f"| {r['backend']} | {r['rule']} | {r['precision']} | " + " | ".join(cells)
              + f" | {r['reliable_n90']} | " + extra)
    print("\nIn brackets: the difference from the 64-bit row, in points. Agreement of the top-k sets with "
          "64-bit, logit errors,\nminus infinities and dtypes are in the JSON (--out), not in this table.")
    wrong = [r for r in rows if r.get("dtype_as_asked") is False]
    print("dtype as asked in every case" if not wrong else f"DTYPE NOT AS ASKED in {len(wrong)} cases")
    if a.out:
        json.dump(dict(folders=n, items=a.items, real=bool(a.ckpt), torch_device=a.torch_device, rows=rows),
                  open(a.out, "w"), indent=1)


def random_scores(torch, b, n, stored, dev):
    """[b, n] made-up scores, each row summing to 1, held in `stored`.

    The row total is about n / 2, which float16 cannot hold past 131,000 folders
    (its largest number is 65,504), so each row is normalized in 32-bit first. One
    row at a time, so the 32-bit copy does not count towards the measured peak."""
    q = torch.empty((b, n), dtype=stored, device=dev)
    for i in range(b):
        row = torch.rand(n, dtype=torch.float32, device=dev)
        q[i] = row / row.sum()
    return q


def scale(a):
    """Memory at scale, PyTorch: the default re-ranker per variant over folders x batch."""
    import torch
    import array_runtime as ar
    dev = a.torch_device
    rng = np.random.default_rng(a.seed)
    tmp = tempfile.mkdtemp()
    gen_py = os.path.join(tmp, "model_gen.py")
    open(gen_py, "w").write(subprocess.run(
        ["swipl", "-q", "-g", "main", "-t", "halt", os.path.join(HERE, "array_gen.pl"), "--",
         os.path.join(HERE, "model_spec.pl")], check=True, capture_output=True, text=True).stdout)
    s_ = importlib.util.spec_from_file_location("model_gen", gen_py)
    gen = importlib.util.module_from_spec(s_)
    s_.loader.exec_module(gen)
    variants = {"float32": ("float32", "float32"), "float16": ("float16", "float16"),
                "fp16 storage, fp32 compute": ("float16", "float32")}     # (stored, computed)
    rows = []
    print(f"PyTorch on {dev}" + ("" if dev == "cuda" else "  (no GPU: peak memory is not measured)"), flush=True)
    for n in a.scale_nodes:
        parent = np.full(n, -1)
        lo = np.maximum(0, np.arange(n) - 4000)
        draw, hub = rng.random(n) < 0.6, rng.integers(0, 8, n)
        for i in range(1, n):
            parent[i] = rng.integers(lo[i], i) if draw[i] else min(hub[i], i - 1)
        depth = np.zeros(n, int)
        for i in range(1, n):
            depth[i] = depth[parent[i]] + 1
        child = np.arange(1, n)
        levels = [np.flatnonzero(depth[child] == d).tolist() for d in range(depth.max(), 0, -1)]
        # axes and levels built here, not exported from Prolog: a million folders through SWI is slow
        meta = dict(axes=dict(folder=n, tree_edge=n - 1, edge=n - 1, head=1, dim=1),
                    members=dict(folder=list(range(n))),
                    index=dict(child=dict(positions=child.tolist(), to="folder"),
                               parent=dict(positions=parent[1:].tolist(), to="folder"),
                               edge_u=dict(positions=child.tolist(), to="folder"),
                               edge_v=dict(positions=parent[1:].tolist(), to="folder")),
                    trees=[dict(edge_axis="tree_edge", child="child", parent="parent", levels=levels)],
                    settings={})
        for index in meta["index"].values():
            index["from"] = "tree_edge"
        for vname, (stored, computed) in variants.items():
            ctx = ar.Context("torch", meta, module=gen, dtype=computed, device=dev)
            for rule in ("rerank_default", "rerank_default_lowered"):
                for b in a.scale_batches:
                    row = dict(folders=n, levels=len(levels), variant=vname, rule=rule, batch=b)
                    try:
                        if dev == "cuda":
                            torch.cuda.empty_cache()
                            torch.cuda.reset_peak_memory_stats()
                        q = random_scores(torch, b, n, getattr(torch, stored), dev)
                        # each item's scores must still sum to 1 after storing, or the output means nothing
                        off = max(abs(float(r.sum(dtype=torch.float32)) - 1.0) for r in q)
                        row["input_row_sum_off_by"] = off
                        if not off < 0.05:
                            raise ValueError(f"made-up scores do not sum to 1 (off by {off:.2g})")
                        t = time.perf_counter()
                        out = getattr(gen, rule)(ctx, q.to(getattr(torch, computed)))
                        kept = out.to(getattr(torch, stored))            # what would be stored
                        if dev == "cuda":
                            torch.cuda.synchronize()
                        row.update(ok=True, seconds=time.perf_counter() - t,
                                   finite_share=float(torch.isfinite(kept).float().mean()),
                                   dtype_computed=str(out.dtype).replace("torch.", ""),
                                   dtype_stored=str(kept.dtype).replace("torch.", ""))
                        if dev == "cuda":
                            peak = torch.cuda.max_memory_allocated()
                            one = b * n * torch.empty(0, dtype=getattr(torch, stored)).element_size()
                            row.update(peak_gpu_mb=peak / 2 ** 20, stored_arrays_at_peak=peak / one)
                        del q, out, kept
                    except Exception as e:                # out of memory is the expected one
                        row.update(ok=False, error=f"{type(e).__name__}: {str(e)[:100]}")
                    rows.append(row)
                    print(row, flush=True)
                    if not row["ok"]:
                        break
    print("\n| Folders | Variant | Rule | Largest batch that fit | Peak at that batch, MB | "
          "Stored-width arrays alive at the peak |")
    print("| --- | --- | --- | --- | --- | --- |")
    for n in a.scale_nodes:
        for vname in variants:
            for rule in ("rerank_default", "rerank_default_lowered"):
                ok = [r for r in rows if r["folders"] == n and r["variant"] == vname and r["rule"] == rule
                      and r["ok"]]
                best = max(ok, key=lambda r: r["batch"]) if ok else None
                print(f"| {n:,} | {vname} | {rule} | {best['batch'] if best else 'none'} | "
                      + (f"{best['peak_gpu_mb']:.0f} | {best['stored_arrays_at_peak']:.1f}"
                         if best and "peak_gpu_mb" in best else "not measured | not measured") + " |")
    if a.out:
        json.dump(dict(torch_device=dev, rows=rows), open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
