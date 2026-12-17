#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Per-step timing: generated PTX kernel vs JAX whole-circuit JIT, same GPU.

Needs a CUDA machine with ``cuda-python`` and a CUDA build of JAX
(``pip install cuda-python "jax[cuda12]" numpy``). Run from the repo root
after dumping the fixtures (see ``README.md`` in this directory).

For each fixture circuit it first checks that the PTX kernel reproduces
the Prolog ``expected`` state on the GPU, then times:

* ``ptx_step_ms``: one launch of the step kernel for one state (CUDA
  events, device time, mean over ``--iters``);
* ``ptx_batch_ms``: one launch for ``--batch`` copies of the state, and
  the per-state cost;
* ``ptx_load_ms``: driver JIT of the PTX (``cuModuleLoadData``) plus code
  generation;
* ``jax_step_ms``: one warm run of ``jax_circuit_jit`` (the whole op list
  as one ``lax.scan`` program, ``block_until_ready``), and its compile time.

JAX's scan JIT takes at most two affine terms; cases beyond that are
reported as ``jax: unsupported``. Results go to stdout as a Markdown table
and to ``--json`` if given.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src" / "unifyweaver" / "targets"))
sys.path.insert(0, str(REPO_ROOT / "tests"))

from wam_circuit_fixture_cache import load_fixtures  # noqa: E402
from wam_circuit_py.evaluator import states_equal  # noqa: E402
from wam_circuit_py.ptx_backend import PtxCircuit, cuda_available  # noqa: E402


def _jax_times(case, iters):
    try:
        import jax
        from wam_circuit_py.jax_circuit_jit import compile_whole_circuit, time_whole_circuit_warm
    except ImportError:
        return None, None, "jax not installed"
    try:
        eng = compile_whole_circuit(case)
    except ValueError as exc:
        return None, None, f"unsupported: {exc}"
    warm = time_whole_circuit_warm(eng, iters=iters)
    return eng.jit_compile_ms, warm, str(jax.devices()[0])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--kinds", default="m1,m2a,m2bc", help="fixture sets to use")
    ap.add_argument("--limit", type=int, default=10, help="circuits per set")
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--target", default="sm_75")
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()

    if not cuda_available():
        print("No CUDA device visible to cuda-python; nothing to time.", file=sys.stderr)
        return 2

    rows = []
    for kind in args.kinds.split(","):
        cases = load_fixtures(kind, label=kind)
        # One case per distinct circuit, largest first.
        seen = set()
        picked = []
        for case in sorted(cases, key=lambda c: -len(c["ops"])):
            key = json.dumps(case["ops"], sort_keys=True)
            if key not in seen:
                seen.add(key)
                picked.append(case)
            if len(picked) >= args.limit:
                break
        for case in picked:
            t0 = time.perf_counter()
            circ = PtxCircuit(case, engine="cuda", target=args.target)
            load_ms = (time.perf_counter() - t0) * 1000.0
            try:
                snap = circ.run()
                parity = states_equal(snap, case["expected"])
                step_ms = circ.time_step_ms(batch=1, iters=args.iters)
                batch_ms = circ.time_step_ms(batch=args.batch, iters=args.iters)
            finally:
                circ.close()
            jax_compile, jax_ms, jax_note = _jax_times(case, args.iters)
            row = {
                "set": kind,
                "case": case["name"],
                "ops": len(case["ops"]),
                "ptx_lines": circ.ptx.count("\n"),
                "parity": parity,
                "ptx_load_ms": round(load_ms, 2),
                "ptx_step_ms": round(step_ms, 4),
                "ptx_batch_ms": round(batch_ms, 4),
                "ptx_per_state_us": round(1000.0 * batch_ms / args.batch, 4),
                "jax_compile_ms": None if jax_compile is None else round(jax_compile, 1),
                "jax_step_ms": None if jax_ms is None else round(jax_ms, 4),
                "jax": jax_note,
            }
            rows.append(row)
            print(json.dumps(row), file=sys.stderr, flush=True)

    print(f"| set | case | ops | PTX lines | parity | PTX load ms | PTX step ms "
          f"| PTX batch {args.batch} ms | per state µs | JAX compile ms | JAX step ms |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['set']} | {r['case']} | {r['ops']} | {r['ptx_lines']} | {r['parity']} "
              f"| {r['ptx_load_ms']} | {r['ptx_step_ms']} | {r['ptx_batch_ms']} "
              f"| {r['ptx_per_state_us']} | {r['jax_compile_ms']} | {r['jax_step_ms']} |")
    if args.json:
        args.json.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return 0 if all(r["parity"] for r in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
