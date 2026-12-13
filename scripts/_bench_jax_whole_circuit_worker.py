#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Subprocess worker: whole-circuit jax.jit one capacity case → JSON row.

Isolates XLA peak memory so the parent benchmark can release it between
budgets. Invoked by ``scripts/benchmark_wam_circuit_capacity.py``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
TARGETS = REPO_ROOT / "src" / "unifyweaver" / "targets"
sys.path.insert(0, str(TARGETS))
sys.path.insert(0, str(REPO_ROOT / "scripts"))


def main() -> None:
    if len(sys.argv) != 3:
        raise SystemExit(f"usage: {sys.argv[0]} CASE.json OUT_ROW.json")
    case_path = Path(sys.argv[1])
    out_path = Path(sys.argv[2])
    case = json.loads(case_path.read_text(encoding="utf-8"))

    # Import after path setup; reuse bench helpers for a consistent row shape.
    from benchmark_wam_circuit_capacity import _jax_whole_circuit_one

    row = _jax_whole_circuit_one(case)
    out_path.write_text(json.dumps(row), encoding="utf-8")


if __name__ == "__main__":
    main()
