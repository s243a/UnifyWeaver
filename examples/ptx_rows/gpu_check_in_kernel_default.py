#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""GPU smoke for the in-kernel loop as the default under a size limit
(PTX_PREDICATE_BODIES.md §11.10).

The kernels are the ones ``gpu_check.py`` checks 20 and 21 cover; this
checks the new default route only ([dot]). Run on a CUDA machine from the
repo root:

    pip install numpy torch cuda-python
    python3 examples/ptx_rows/gpu_check_in_kernel_default.py

Checks, each printed as PASS / FAIL:

1. The walk (bound 64, a 255-node tree) under ``max_ops`` 2,000, which
   splits: the default export equals the explicit ``in_kernel`` export and
   its PTX; a warmed ``op(x)`` on a mixed batch (deep pairs, bad IDs) makes
   one row-kernel launch (counted) with no host sync, and matches the
   simulator row for row and SWI on a sample.
2. The opt-out, ``in_kernel: false``: the old host path. Its checked
   wrapper at its default cap gives the default op's outputs, bad and
   status on the same batch; two passes (``passes=2, max_passes=2``) leave
   resumable exactly the rows the simulator says, some of them; a pass cap
   given to the default op is refused.
3. The method chain under a limit just below the single pass (bound 2, the
   declaration tree), at the chain's boundary: on a non-default stream,
   with the IDs copied there from pinned memory after queued work, ``op.checked(x)``
   makes one row-kernel launch (counted) and matches ``MethodChain.run_cpu``
   row for row (outputs, bad, status, method). Pinned: a bad ID and an ok
   row answered on the device, and a row past the bound finished by SWI.
"""

from __future__ import annotations

import random
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src" / "unifyweaver" / "targets"))
sys.path.insert(0, str(REPO_ROOT / "tests"))

import torch  # noqa: E402

from wam_circuit_py import ptx_methods as PM  # noqa: E402
from wam_circuit_py import ptx_rows as R  # noqa: E402
import test_ptx_rows as T  # noqa: E402
import test_ptx_method_policy as MP  # noqa: E402

FACTS = T.tree_facts(T.random_tree(255, 7))
TEXT = T.walk_text(64)


def lower(**opts):
    return R.lower([], "walk_distance/3", FACTS, program_text=TEXT, options=opts)


def batch(n=4096, seed=5):
    rng = random.Random(seed)
    rows = [[rng.randint(1, 255), rng.randint(1, 255)] for _ in range(n)]
    rows[:4] = [[0, 1], [1, 256], [255, 254], [128, 1]]        # bad IDs first
    return rows


def count_launches(op):
    """Record the batch of each launch of ``op``'s own row kernel."""
    launches = []
    real = op._launch
    op._launch = lambda kin: (launches.append(int(kin.shape[0])), real(kin))[1]
    return launches


def as_rows(outs, bad, status):
    return [(R.STATUS_NAMES[int(s)], int(b), o.tolist())
            for o, b, s in zip(outs.cpu(), bad.cpu(), status.cpu())]


def want_rows(results, n_out):
    out = []
    for g in results:
        good = g["status"] == "ok" and int(g["bad"]) == 0
        out.append((g["status"], int(g["bad"]),
                    [int(v) for v in g["outputs"]] if good else [0] * n_out))
    return out


def check1() -> bool:
    default = lower(max_ops=2000)
    explicit = lower(max_ops=2000, in_kernel=True)
    print(f"  budget: {default['budget']['passes']} passes, {default['budget']['ops']} ops, "
          f"max_trips {default['loop']['in_kernel']['max_trips']}")
    same = default == explicit and R.RowPredicate(default).ptx == R.RowPredicate(explicit).ptx
    if not same:
        print("  default export differs from the explicit in_kernel export")
    op = R.RowPredicateOp(default)
    rows = batch()
    x = torch.tensor(rows, dtype=torch.int64, device="cuda")
    op(x)                                       # first call: JIT, tables
    torch.cuda.synchronize()
    launches = count_launches(op)
    torch.cuda.set_sync_debug_mode("error")
    try:
        outs, bad, status = op(x)
    finally:
        torch.cuda.set_sync_debug_mode("default")
    one = launches == [len(rows)]
    if not one:
        print(f"  row-kernel launches {launches}, expected one of {len(rows)} rows")
    got = as_rows(outs, bad, status)
    sim = want_rows(op.rp.run_cpu(rows), op.rp.n_out)
    diff = [i for i, (g, w) in enumerate(zip(got, sim)) if g != w]
    for i in diff[:5]:
        print(f"  row {rows[i]}: gpu {got[i]} != simulator {sim[i]}")
    sample = rows[:256]
    swi = R.oracle([], "walk_distance/3", FACTS, sample, program_text=TEXT)
    swi_ok = all(R.same_result(g, o) for g, o in zip(op.rp.run_cpu(sample), swi))
    if not swi_ok:
        print("  simulator differs from SWI on the sample")
    print(f"  {len(rows)} rows: {len(diff)} differ from the simulator; statuses "
          f"{sorted({g[0] for g in got})}")
    return same and one and not diff and swi_ok


def check2() -> bool:
    rows = batch()
    x = torch.tensor(rows, dtype=torch.int64, device="cuda")
    default = R.RowPredicateOp(lower(max_ops=2000))
    host = R.RowPredicateOp(lower(max_ops=2000, in_kernel=False))
    d = as_rows(*default(x))
    r = host.checked(x)
    h = as_rows(r["outputs"], r["bad"], r["status"])
    torch.cuda.synchronize()
    diff = [i for i, (a, b) in enumerate(zip(d, h)) if a != b]
    for i in diff[:5]:
        print(f"  row {rows[i]}: in-kernel {d[i]} != host passes {h[i]}")
    short = host.checked(x, passes=2, max_passes=2)
    torch.cuda.synchronize()
    res = [bool(v) for v in short["resumable"].cpu()]
    want_res = [bool(g.get("resumable")) for g in host.rp.run_cpu(rows, passes=2)]
    n_res = sum(res)
    if res != want_res:
        print(f"  two passes: {n_res} rows resumable, simulator {sum(want_res)}")
    print(f"  host passes, cap {host.rp.default_max_passes}: {len(diff)} rows differ; "
          f"2 passes: {n_res} rows resumable")
    try:
        default.checked(x, max_passes=2)
        refused = False
        print("  a pass cap on the default op was not refused")
    except ValueError:
        refused = True
    return not diff and res == want_res and n_res > 0 and refused


def check3() -> bool:
    facts = T.tree_facts(T.DECL_TREE)
    text = T.walk_text(2)
    single = len(R.lower([], "walk_distance/3", facts, program_text=text)["case"]["ops"])
    _p, ch = MP.chain_for("walk_distance/3", facts, program_text=text,
                          options={"max_ops": single - 1})
    op = PM.MethodChainOp(ch)
    if not op.op.rp.in_kernel:
        print("  the chain's device method is not the in-kernel loop")
        return False
    ids = list(range(0, 10))
    rows = [[a, b] for a in ids for b in ids]
    op.checked(torch.tensor(rows, dtype=torch.int64, device="cuda"))   # warm, default stream
    torch.cuda.synchronize()
    launches = count_launches(op.op)
    host_ids = torch.tensor(rows, dtype=torch.int64).pin_memory()
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        torch.cuda._sleep(1_000_000)
        # The IDs are made on this stream, after the queued work, by an
        # asynchronous copy from pinned host memory ([dot], as in #4566).
        x = torch.empty((len(rows), 2), dtype=torch.int64, device="cuda")
        x.copy_(host_ids, non_blocking=True)
        r = op.checked(x)
    torch.cuda.synchronize()
    got = [(R.STATUS_NAMES[int(s)], int(b), o.tolist(), op.method_names[int(m)])
           for o, b, s, m in zip(r["outputs"].cpu(), r["bad"].cpu(), r["status"].cpu(),
                                 r["method"].cpu())]
    want = [w + (g["method"],) for w, g in
            zip(want_rows(ch.run_cpu(rows), op.op.rp.n_out), ch.run_cpu(rows))]
    diff = [i for i, (g, w) in enumerate(zip(got, want)) if g != w]
    for i in diff[:5]:
        print(f"  row {rows[i]}: gpu {got[i]} != cpu {want[i]}")
    by = {tuple(row): g for row, g in zip(rows, got)}
    pinned = (by[(0, 1)][1] == 1 and by[(0, 1)][3] == "lowered(rows)"      # bad ID, device
              and by[(1, 1)][0::3] == ("ok", "lowered(rows)")              # ok, device
              and by[(7, 1)][0::3] == ("ok", "host(swi)"))                 # past the bound
    if not pinned:
        print(f"  pinned rows: (0, 1) {by[(0, 1)]}, (1, 1) {by[(1, 1)]}, (7, 1) {by[(7, 1)]}")
    one = launches == [len(rows)]
    if not one:
        print(f"  row-kernel launches {launches}, expected one of {len(rows)} rows")
    kinds = sorted({(g[0], g[1] > 0, g[3]) for g in got})
    print(f"  {len(rows)} rows, (status, bad, method) kinds: {kinds}")
    return not diff and pinned and one


def main() -> int:
    if not torch.cuda.is_available():
        print("needs CUDA")
        return 2
    print(f"device: {torch.cuda.get_device_name()}")
    failed = 0
    for i, check in enumerate((check1, check2, check3), 1):
        try:
            ok = check()
        except Exception as e:  # report and go on
            print(f"  {type(e).__name__}: {e}")
            ok = False
        print(f"{i}. {'PASS' if ok else 'FAIL'}")
        failed += not ok
    print(f"IN_KERNEL_DEFAULT_GPU {'FAIL' if failed else 'PASS'} {3 - failed}/3")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
