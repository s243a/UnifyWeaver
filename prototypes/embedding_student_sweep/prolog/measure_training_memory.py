#!/usr/bin/env python3
"""Where the memory of one training step goes, per precision.

Accounting (any device): every array a lowered rule produces in one
step is recorded with its rule, shape and dtype, and grouped.
Measurement (--torch-device cuda): peak memory after loading, after a
forward pass without gradient, with gradient, and after the backward.

    python measure_training_memory.py --data fixture.npz
    python measure_training_memory.py --data fixture.npz --torch-device cuda --out training_memory_gpu.json
    python measure_training_memory.py --folders 1000000 --batch 32 --torch-device cuda   # a random tree
"""
import argparse
import importlib.util
import json
import os
import re
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
VARIANTS = {"float64": ("float64", "float64"), "float32": ("float32", "float32"),
            "mixed fp16": ("float32", "float16")}          # (weights and loss, student)
STUDENT_RULES = {"student_logits", "unit"}
RERANK_RULES = {"rerank_default", "laplace_default", "conductance", "degree", "leak", "leak_uniform", "prior",
                "logit_of", "filed"}


def instrument(source):
    """After every assignment in a generated rule, record the values assigned."""
    out, rule = [], None
    for line in source.splitlines():
        m = re.match(r"def (\w+)\(K", line)
        if m:
            rule = m.group(1)
        out.append(line)
        m = re.match(r"    ((?:v\d+,? ?)+)= (.*)", line)
        # A call to another rule records its own results; parameters and settings are counted apart.
        if m and rule and not re.match(r"\w+\(K\b|K\.[ps]\[", m.group(2)):
            names = [x for x in re.split(r"[ ,]+", m.group(1)) if x]
            out.append(f"    K.note({rule!r}, ({', '.join(names)},))")
    return "\n".join(out) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", help="fixture.npz; without it a random tree of --folders is used")
    ap.add_argument("--folders", type=int, default=6174)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--heads", type=int, default=64)
    ap.add_argument("--dim", type=int, default=384)
    ap.add_argument("--torch-device", default="cpu")
    ap.add_argument("--out")
    a = ap.parse_args()
    import torch
    import array_runtime as ar

    rng = np.random.default_rng(0)
    if a.data:
        zf = np.load(a.data)
        parent = zf["parent"].astype(int)
    else:
        parent = np.full(a.folders, -1)
        for i in range(1, a.folders):
            parent[i] = rng.integers(max(0, i - 4000), i)
    n, b, dim, heads, dev = len(parent), a.batch, a.dim, a.heads, a.torch_device
    depth = np.zeros(n, int)
    for i in range(1, n):
        depth[i] = depth[parent[i]] + 1
    child = np.arange(1, n)
    levels = [np.flatnonzero(depth[child] == d).tolist() for d in range(depth.max(), 0, -1)]
    meta = dict(axes=dict(folder=n, tree_edge=n - 1, edge=n - 1, head=heads, dim=dim),
                members=dict(folder=list(range(n))), settings={},
                index={k: dict(positions=v, to="folder", **{"from": "tree_edge"}) for k, v in
                       dict(child=child.tolist(), parent=parent[1:].tolist(), edge_u=child.tolist(),
                            edge_v=parent[1:].tolist()).items()},
                trees=[dict(edge_axis="tree_edge", child="child", parent="parent", levels=levels)])

    tmp = tempfile.mkdtemp()
    src = subprocess.run(["swipl", "-q", "-g", "main", "-t", "halt", os.path.join(HERE, "array_gen.pl"), "--",
                          os.path.join(HERE, "model_spec.pl")], check=True, capture_output=True, text=True).stdout
    gen_py = os.path.join(tmp, "model_gen_noted.py")
    open(gen_py, "w").write(instrument(src))
    s_ = importlib.util.spec_from_file_location("model_gen_noted", gen_py)
    gen = importlib.util.module_from_spec(s_)
    s_.loader.exec_module(gen)

    unit = lambda x: x / np.linalg.norm(x, axis=-1, keepdims=True)
    init = dict(key=unit(rng.standard_normal((heads, dim))), val=unit(rng.standard_normal((heads, dim))),
                mix=np.float64(0.1), w_embed=np.float64(5.0))
    q = unit(rng.standard_normal((b, dim)))
    title = unit(rng.standard_normal((n, dim))) if not a.data else zf["title_vec"].astype(np.float64)
    target = rng.integers(0, n, b)
    hops = np.abs(rng.standard_normal((b, n))) * 5          # stands in for the hop distances: same shape and dtype
    one_array = lambda dtype: b * n * np.dtype(dtype).itemsize
    mb = lambda x: x / 2 ** 20

    def classify(shape):
        if shape == (b, n):
            return "items x folders"
        if len(shape) == 3:
            return "items x k x (dim or k)"
        if shape in ((n, dim), (heads, dim)):
            return "tables (folders x dim, heads x dim)"
        return "small"

    def run(variant, step):
        wide, narrow = VARIANTS[variant]
        wt, nt = getattr(torch, wide), getattr(torch, narrow)
        notes = []

        def note(rule, values):
            for v in values:
                if hasattr(v, "shape") and hasattr(v, "element_size"):
                    notes.append((rule, tuple(v.shape), str(v.dtype).replace("torch.", ""),
                                  v.numel() * v.element_size()))
        hi = ar.Context("torch", meta, module=gen, dtype=wide, device=dev)
        lo = ar.Context("torch", meta, module=gen, dtype=narrow, device=dev)
        hi.note = lo.note = note
        cuda = dev == "cuda"
        peak = lambda: torch.cuda.max_memory_allocated() if cuda else None
        if cuda:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        params = {k: torch.tensor(v, dtype=wt, device=dev, requires_grad=True) for k, v in init.items()}
        opt = torch.optim.Adam(list(params.values()), lr=1e-3)
        q_, t_, h_ = hi.array(q), hi.ints(target), hi.array(hops)
        title_lo = lo.array(title)
        hi.d["item_count"] = hi.array(np.ones(n))
        inputs = dict(batch_q=q_, title_table=title_lo)
        if step == "student only":
            inputs["hop_targets"] = h_
        measured = dict(loaded=peak())

        def forward():
            lo.p = {k: v.to(nt) for k, v in params.items()}
            hi.p = params
            z = gen.student_logits(lo, q_.to(nt), title_lo)
            if nt != wt:
                z = z.to(wt)
                note("cast", (z,))                           # the wide copy of the logits
            if step == "student only":
                return gen.training_loss_from_logits(hi, z, q_, h_, t_)
            p = hi.softmax(z)                                # as filed_loss: student, softmax, re-ranker, margin
            note("filed", (p,))
            zr = gen.rerank_default(hi, p)
            return gen.margin_loss(hi, zr, t_)
        if cuda:
            with torch.no_grad():
                forward()
            measured["forward_no_grad"] = peak()
            notes.clear()
            torch.cuda.reset_peak_memory_stats()
        loss = forward()
        measured["forward_with_grad"] = peak()
        loss.backward()
        opt.step()
        measured["after_backward_and_step"] = peak()

        groups = {}
        add = lambda g, c, dt, by: groups.setdefault((g, c, dt), [0, 0]).__setitem__(
            slice(None), [groups.get((g, c, dt), [0, 0])[0] + 1, groups.get((g, c, dt), [0, 0])[1] + by])
        for k, v in params.items():                           # weights, gradient, Adam's two moments
            add("parameters and optimizer state (x4: weight, gradient, two moments)", classify(tuple(v.shape)),
                wide, 4 * v.numel() * v.element_size())
        for k, v in inputs.items():
            add("inputs", classify(tuple(v.shape)), str(v.dtype).replace("torch.", ""), v.numel() * v.element_size())
        for rule, shape, dt, by in notes:
            g = ("student activations" if rule in STUDENT_RULES else
                 "re-ranker arrays" if rule in RERANK_RULES else
                 "wide copy of the logits" if rule == "cast" else "loss arrays")
            if step != "student only" and rule not in STUDENT_RULES | RERANK_RULES | {"margin_loss", "cast"}:
                raise SystemExit(f"rule {rule} is not assigned to a group")
            add(g, classify(shape), dt, by)
        rows = [dict(group=g, kind=c, dtype=dt, arrays=cnt, mb=mb(by),
                     items_x_folders_arrays=(by / one_array(dt) if c == "items x folders" else None))
                for (g, c, dt), (cnt, by) in groups.items()]
        return dict(variant=variant, step=step, rows=rows, accounted_mb=mb(sum(r["mb"] * 2 ** 20 for r in rows)),
                    measured_mb={k: (None if v is None else mb(v)) for k, v in measured.items()},
                    loss_dtype=str(loss.dtype).replace("torch.", ""))

    out = dict(folders=n, batch=b, heads=heads, dim=dim, torch_device=dev,
               one_items_x_folders_array_mb={dt: mb(one_array(dt)) for dt in ("float16", "float32", "float64")},
               runs=[])
    print(f"{n:,} folders, batch {b}, {heads} heads, dim {dim}; PyTorch on {dev}"
          + ("" if dev == "cuda" else "  (accounting only: peaks are measured on cuda)"))
    print("one items x folders array: " + ", ".join(f"{k} {v:.1f} MB" for k, v in
                                                    out["one_items_x_folders_array_mb"].items()) + "\n")
    for step in ("student only", "student + re-ranker"):
        for variant in VARIANTS:
            try:
                r = run(variant, step)
            except Exception as e:
                r = dict(variant=variant, step=step, error=f"{type(e).__name__}: {str(e)[:120]}")
            out["runs"].append(r)
    print("| Step | Precision | Component | Kind | dtype | Arrays | MB | In items x folders arrays |")
    print("| --- |" + " --- |" * 7)
    for r in out["runs"]:
        if "error" in r:
            print(f"| {r['step']} | {r['variant']} | not run: {r['error']} | | | | | |")
            continue
        for x in sorted(r["rows"], key=lambda x: -x["mb"]):
            if x["mb"] < 0.05 * r["accounted_mb"] / 5 and x["kind"] != "items x folders":
                continue
            print(f"| {r['step']} | {r['variant']} | {x['group']} | {x['kind']} | {x['dtype']} | {x['arrays']} | "
                  f"{x['mb']:.1f} | " + (f"{x['items_x_folders_arrays']:.0f}" if x["items_x_folders_arrays"]
                                         else "") + " |")
        m = r["measured_mb"]
        print(f"| {r['step']} | {r['variant']} | **accounted total** | | | | **{r['accounted_mb']:.1f}** | |")
        if m["loaded"] is not None:
            print(f"| {r['step']} | {r['variant']} | measured peak: loaded / forward, no gradient / forward, "
                  f"gradient / after backward | | | | {m['loaded']:.0f} / {m['forward_no_grad']:.0f} / "
                  f"{m['forward_with_grad']:.0f} / {m['after_backward_and_step']:.0f} | |")
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
