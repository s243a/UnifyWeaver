#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Kernel sizes (Circuit IR ops) and SWI parity for several ways to run one toy grammar.

    python3 prototypes/bounded_grammar_probe/kernel_sizes.py

All ways run the same frozen rows, and any mismatch stops the script. CPU
only, about 2 minutes: rows run on the PTX simulator. The staged way hands its
phrases over on the host. Needs swipl. No kernel
is compiled by a driver or timed on a GPU here.
"""
import concurrent.futures as cf

import shared_chart, token_loop, toy_grammar
from toy_grammar import T3, T5

LOOP = {"options": {"levels_per_pass": 1, "in_kernel": True}}
GRAMMARS = [("3 patterns", T3), ("5 patterns", T5)]
JOBS = ([(toy_grammar.run, n, T, m, c) for m in ("direct", "staged") for c in (True, False) for n, T in GRAMMARS]
        + [(shared_chart.go, n, T, m) for m in ("count", "event", "marginals") for n, T in GRAMMARS]
        + [(shared_chart.go, "5 patterns, noun attachment only", T5, "event", {5000})]
        + [(token_loop.go, n, T, o) for o in (LOOP, {}) for n, T in GRAMMARS])

if __name__ == "__main__":
    with cf.ProcessPoolExecutor(4) as pool:
        for f in [pool.submit(*j) for j in JOBS]:
            print(*f.result(), flush=True)
