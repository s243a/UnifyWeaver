#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""GPU checks for the first PTX predicate, tree_distance/3 (GTX 1660 SUPER).

Run on a CUDA machine from the repo root (see README.md):

    pip install numpy torch cuda-python
    python3 examples/ptx_tree_distance/gpu_check.py

Optional, for the #4469 integer-arm baseline on the same GPU:
``pip install "jax[cuda12]"`` (the check is skipped without a JAX GPU).

Checks, each printed as PASS / FAIL / SKIP:

1. the declaration exports and builds the op (SWI-Prolog);
2. parity with SWI on a 255-node tree and on the declared example tree:
   every result, including unknown IDs, on the default CUDA stream;
3. the same rows on a **non-default** stream, with other work queued on it
   first, give identical results;
4. no host synchronisation inside the op: the call runs under
   ``torch.cuda.set_sync_debug_mode("error")``, and the status tensor stays
   on the GPU;
5. two depth-64 leaves that meet only at the root: distance 128;
6. gradient stop on the GPU: a layer after the op learns, a layer before it
   gets no gradient;
7. like-for-like with the integer arm of #4469 (``integer_batch``) on the
   same GPU, when JAX can see it;
8. the ``wam_circuit_ancestry.pl`` lowering (``lowering="ancestry"``) gives
   the builder's answers on the GPU, on the same rows and the depth-64
   pair. This is the check before the Python builder can be dropped.

Prints ``PTX_TREE_DISTANCE_GPU PASS n/n`` (exit 0) or ``... FAIL`` (exit 1).
Exit 2 means no CUDA device.
"""

from __future__ import annotations

import json
import runpy
import subprocess
import sys
import time
import traceback
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src" / "unifyweaver" / "targets"))

import torch  # noqa: E402

from wam_circuit_py.ptx_codegen import ROW_OK  # noqa: E402
from wam_circuit_py.ptx_tree_distance import TreeDistanceOp  # noqa: E402

ORACLE = REPO_ROOT / "examples" / "declarative_phase_distance_demo" / "resident_reference.pl"
RESIDENT_JAX = REPO_ROOT / "examples" / "declarative_phase_distance_demo" / "resident_jax.py"
EXPORT = REPO_ROOT / "scripts" / "ptx_predicate_export.pl"
DECL = REPO_ROOT / "examples" / "ptx_tree_distance" / "tree_distance_decl.pl"


def swi_reference(parents, pairs):
    out = subprocess.run(
        ["swipl", "-q", str(ORACLE), "reference"],
        input=json.dumps({"parents": parents, "pairs": [list(p) for p in pairs]}),
        capture_output=True, text=True, check=True,
    ).stdout
    return json.loads(out)["integer"]


def as_terms(pairs, dist, bad):
    return [str(d) if k == 0 else f"error(existence_error(tree_node,{(a, b)[k - 1]}))"
            for (a, b), d, k in zip(pairs, dist.tolist(), bad.tolist())]


def chain_tree(depth):
    parents, prev = [0], 1
    for _ in range(depth):
        parents.append(prev)
        prev = len(parents)
    left, prev = prev, 1
    for _ in range(depth):
        parents.append(prev)
        prev = len(parents)
    return parents, left, prev


def main() -> int:
    if not torch.cuda.is_available():
        print("No CUDA device visible to PyTorch.")
        return 2
    dev = torch.device("cuda", 0)
    print("device:", torch.cuda.get_device_name(dev), "| torch", torch.__version__)
    results = []

    def record(name, ok, detail=""):
        results.append(ok)
        print(f"{'PASS' if ok else 'FAIL'} {name}{(' — ' + detail) if detail else ''}", flush=True)

    def guarded(name, fn):
        try:
            fn()
        except Exception:  # noqa: BLE001 - report every failure as a FAIL line
            record(name, False, traceback.format_exc(limit=4))

    # 1. Declaration.
    spec = json.loads(subprocess.run(
        ["swipl", str(EXPORT), "--", str(DECL), "tree_distance/3"],
        capture_output=True, text=True, check=True).stdout)
    decl_op = TreeDistanceOp.from_export(spec)
    record("declaration exports and builds the op", True, f"max_depth={spec['max_depth']}")

    parents = [i // 2 for i in range(1, 256)]
    op = TreeDistanceOp(parents, max_depth=8)
    pairs = [(a, b) for a in range(0, 258, 3) for b in range(0, 258, 5)]
    pairs += [(-1, 2), (2, 2**40), (2**24 + 1, 1)]
    ids = torch.tensor(pairs, dtype=torch.int64, device=dev)

    # 2. SWI parity, default stream (first call also loads the module).
    def parity_default():
        t0 = time.perf_counter()
        dist, bad, status = op(ids)
        torch.cuda.synchronize(dev)
        first_ms = (time.perf_counter() - t0) * 1000
        ok_status = bool((status == ROW_OK).all().item())
        got = as_terms(pairs, dist.cpu(), bad.cpu())
        want = swi_reference(parents, pairs)
        mism = [i for i, (g, w) in enumerate(zip(got, want)) if g != w]
        record(f"255-node tree, {len(pairs)} rows == SWI (default stream, first call {first_ms:.1f} ms)",
               not mism and ok_status, f"first mismatch row {mism[0]}: {got[mism[0]]} vs {want[mism[0]]}" if mism else "")
        small = [(a, b) for a in range(0, 9) for b in range(0, 9)]
        d2, b2, s2 = decl_op(torch.tensor(small, device=dev))
        got2 = as_terms(small, d2.cpu(), b2.cpu())
        record("declared example tree, every ordered pair incl. unknown IDs == SWI",
               got2 == swi_reference(spec["parents"], small) and bool((s2 == ROW_OK).all().item()))
    guarded("parity on the default stream", parity_default)

    # 3. Non-default stream with work queued before the op.
    def side_stream():
        ref = [t.cpu() for t in op(ids)]
        s = torch.cuda.Stream(device=dev)
        with torch.cuda.stream(s):
            big = torch.randn(2048, 2048, device=dev)
            for _ in range(5):
                big = big @ big / 2048.0  # keep the stream busy first
            ids_s = ids.clone()
            out = op(ids_s)
        s.synchronize()
        same = all(torch.equal(a, b.cpu()) for a, b in zip(ref, out))
        record("non-default stream (busy first) gives identical results", same)
    guarded("non-default stream", side_stream)

    # 4. No host sync inside the op; status stays on the GPU.
    def no_sync():
        op(ids)  # warm: tables and module already resident
        torch.cuda.synchronize(dev)
        torch.cuda.set_sync_debug_mode("error")
        try:
            dist, bad, status = op(ids)
        finally:
            torch.cuda.set_sync_debug_mode("default")
        record("op runs under sync_debug_mode('error'); status on GPU",
               status.is_cuda and dist.is_cuda and status.dtype == torch.int32)
    guarded("no host sync", no_sync)

    # 5. Depth bound is per node: 64 + 64 = 128.
    def depth_bound():
        p64, left, right = chain_tree(64)
        deep = TreeDistanceOp(p64, max_depth=64)
        dist, bad, status = deep(torch.tensor([[left, right], [right, left]], device=dev))
        record("two depth-64 leaves meeting at the root: distance 128",
               dist.cpu().tolist() == [128, 128] and bad.cpu().tolist() == [0, 0]
               and bool((status == ROW_OK).all().item()))
    guarded("depth bound", depth_bound)

    # 6. Gradient stop on the GPU.
    def gradient_stop():
        before = torch.nn.Linear(2, 2).to(dev)
        after = torch.nn.Linear(1, 1).to(dev)
        with torch.no_grad():
            before.weight.copy_(torch.eye(2, device=dev))
            before.bias.zero_()
        x = before(torch.tensor([[4.0, 7.0], [2.0, 3.0]], device=dev))
        dist, _bad, _status = decl_op(x)
        loss = after(dist.to(torch.float32).unsqueeze(1)).sum()
        loss.backward()
        ok = (after.weight.grad is not None and float(after.weight.grad.abs().sum()) != 0.0
              and before.weight.grad is None and not dist.requires_grad
              and dist.cpu().tolist() == [5, 2])
        record("gradient stop: layer after learns, layer before gets nothing", ok)
    guarded("gradient stop", gradient_stop)

    # 7. #4469 integer arm on the same GPU.
    def integer_arm():
        try:
            import jax
            import jax.numpy as jnp
            import numpy as np
            gpu = jax.devices("gpu")[0]
        except Exception as exc:  # noqa: BLE001
            print(f"SKIP #4469 integer arm on the GPU: {exc}")
            return
        rj = runpy.run_path(str(RESIDENT_JAX))
        codec = rj["load_codec"]()
        paths, depths, _codes = rj["prepare"](parents, codec)
        jp = [(a, b) for a, b in pairs if -2**31 <= a < 2**31 and -2**31 <= b < 2**31]
        with jax.default_device(gpu):
            bad_j, dist_j = rj["integer_batch"](jnp.asarray(paths), jnp.asarray(depths),
                                                jnp.asarray(np.array(jp, dtype=np.int32)))
        dist, bad, _status = op(torch.tensor(jp, device=dev))
        record(f"{len(jp)} rows == #4469 integer arm on {gpu.device_kind}",
               dist.cpu().tolist() == np.asarray(dist_j).tolist()
               and bad.cpu().tolist() == np.asarray(bad_j).tolist())
    guarded("#4469 integer arm", integer_arm)

    # 8. The ancestry module's lowering, same rows, same answers.
    def ancestry_lowering():
        anc = TreeDistanceOp(parents, max_depth=8, lowering="ancestry")
        d0, b0, _s0 = op(ids)
        d1, b1, s1 = anc(ids)
        p64, left, right = chain_tree(64)
        deep = TreeDistanceOp(p64, max_depth=64, lowering="ancestry")
        d64, _b64, s64 = deep(torch.tensor([[left, right], [right, left]], device=dev))
        record(f"ancestry lowering == builder on {len(pairs)} rows, and 128 at depth 64",
               torch.equal(d0, d1) and torch.equal(b0, b1)
               and bool((s1 == ROW_OK).all().item()) and bool((s64 == ROW_OK).all().item())
               and d64.cpu().tolist() == [128, 128])
    guarded("ancestry lowering", ancestry_lowering)

    n_ok = sum(results)
    if n_ok == len(results):
        print(f"PTX_TREE_DISTANCE_GPU PASS {n_ok}/{len(results)}")
        return 0
    print(f"PTX_TREE_DISTANCE_GPU FAIL {len(results) - n_ok} of {len(results)} checks failed")
    return 1


if __name__ == "__main__":
    sys.exit(main())
