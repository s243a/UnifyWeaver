#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Kernel sizes (Circuit IR ops) and SWI parity for five ways to run one toy grammar.

    python3 prototypes/bounded_grammar_probe/kernel_sizes.py

CPU only, about 90 s: rows run on the PTX simulator. Needs swipl. No kernel
is compiled by a driver or timed on a GPU here.
"""
import concurrent.futures as cf

import shared_chart, token_loop, toy_grammar
from toy_grammar import T3, T5

LOOP = {"options": {"levels_per_pass": 1, "in_kernel": True}}
JOBS = [(toy_grammar.run, "3 patterns", T3, "direct"), (toy_grammar.run, "5 patterns", T5, "direct"),
        (toy_grammar.run, "3 patterns", T3, "staged"), (toy_grammar.run, "5 patterns", T5, "staged"),
        (shared_chart.go, "3 patterns", T3, False), (shared_chart.go, "5 patterns", T5, False),
        (shared_chart.go, "3 patterns", T3, True), (shared_chart.go, "5 patterns", T5, True),
        (token_loop.go, "3 patterns", T3, LOOP), (token_loop.go, "5 patterns", T5, LOOP),
        (token_loop.go, "5 patterns", T5, {})]

if __name__ == "__main__":
    with cf.ProcessPoolExecutor(4) as pool:
        for f in [pool.submit(*j) for j in JOBS]:
            print(*f.result(), flush=True)
