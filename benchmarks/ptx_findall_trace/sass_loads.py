#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Global loads in the machine code of the step 4 kernels.

    python3 benchmarks/ptx_findall_trace/sass_loads.py powerlaw:6000 4 [dump_dir]

For kids/2 on a synthetic workload at list width M: each list role of
``--reads both`` and the count control through ``ptxas`` and ``cuobjdump
-sass`` at -O3 and -O1, and how many ``LDG`` instructions there are, how
many carry a predicate, and how many branches. A guarded value read
(PTX_PREDICATE_BODIES.md section 10.7) should be a predicated LDG or sit
behind a branch. ``dump_dir`` keeps the listings to look at. Needs the CUDA
toolkit, no GPU."""

import argparse
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import findall_trace as F


def sass(ptx: str, opt: int) -> str:
    with tempfile.TemporaryDirectory() as d:
        src, cubin = Path(d) / "k.ptx", Path(d) / "k.cubin"
        src.write_text(ptx)
        subprocess.run(["ptxas", "-arch=sm_75", f"-O{opt}", str(src), "-o", str(cubin)], check=True)
        return subprocess.run(["cuobjdump", "-sass", str(cubin)], check=True,
                              capture_output=True, text=True).stdout


def count(listing: str) -> dict:
    """LDG, predicated LDG and BRA in a ``cuobjdump -sass`` listing."""
    ops = re.findall(r"^\s*/\*[0-9a-f]+\*/\s+(@!?U?P\w+\s+)?([A-Z][A-Z0-9_]*)", listing, re.M)
    return {"LDG": sum(o == "LDG" for _p, o in ops),
            "predicated LDG": sum(o == "LDG" and bool(p) for p, o in ops),
            "BRA": sum(o == "BRA" for _p, o in ops)}


def main() -> None:
    workload, m = sys.argv[1], sys.argv[2]
    dump = Path(sys.argv[3]) if len(sys.argv) > 3 else None
    args = argparse.Namespace(synthetic=[workload], histogram=None, private_edges=None,
                              trim=None, hub=None, preds="kids", K=None, M=m)
    (w,) = F.build_workloads(args)
    (c,) = F.configs(args, w)
    pair = F.lower_pair(w, c, compare=True, reads="both")
    print("| role | ptxas | LDG | predicated LDG | BRA |\n|---|---|---:|---:|---:|")
    for role in F.ROLES:
        for opt in (3, 1):
            listing = sass(pair[role]["rp"].ptx, opt)
            if dump:
                dump.mkdir(parents=True, exist_ok=True)
                (dump / f"{role}_O{opt}.sass").write_text(listing)
            n = count(listing)
            print(f"| {role} | -O{opt} | {n['LDG']} | {n['predicated LDG']} | {n['BRA']} |", flush=True)


if __name__ == "__main__":
    main()
