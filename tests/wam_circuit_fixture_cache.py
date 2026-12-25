# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Shared WAM Circuit IR fixture loading with optional JSONL cache.

If ``WAM_CIRCUIT_FIXTURE_CACHE_DIR`` is set and the named JSONL file exists
there, read it directly. Otherwise spawn ``swipl`` on the dump script and
(optionally) write the result into the cache dir for later suites.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

CACHE_ENV = "WAM_CIRCUIT_FIXTURE_CACHE_DIR"

# Canonical cache filenames used by CI and local pre-dumps.
CACHE_FILES = {
    "m1": "m1.jsonl",
    "m2a": "m2a.jsonl",
    "m2bc": "m2bc.jsonl",
    "quant": "quant.jsonl",
    "count": "count.jsonl",
    "gates": "gates.jsonl",
    "contexts": "contexts.jsonl",
    "count_gate": "count_gate.jsonl",
    "real": "real.jsonl",
    "relaxed": "relaxed.jsonl",
}

DUMP_SCRIPTS = {
    "m1": REPO_ROOT / "tests" / "wam_circuit_numpy_parity_dump.pl",
    "m2a": REPO_ROOT / "tests" / "wam_circuit_numpy_step_parity_dump.pl",
    "m2bc": REPO_ROOT / "tests" / "wam_circuit_m2bc_parity_dump.pl",
    "quant": REPO_ROOT / "tests" / "wam_circuit_quantifier_parity_dump.pl",
    "count": REPO_ROOT / "tests" / "wam_circuit_quantifier_parity_dump.pl",
    "gates": REPO_ROOT / "tests" / "wam_circuit_gates_parity_dump.pl",
    "contexts": REPO_ROOT / "tests" / "wam_circuit_contexts_parity_dump.pl",
    "count_gate": REPO_ROOT / "tests" / "wam_circuit_count_gate_parity_dump.pl",
    "real": REPO_ROOT / "tests" / "wam_circuit_real_parity_dump.pl",
    "relaxed": REPO_ROOT / "tests" / "wam_circuit_relaxed_parity_dump.pl",
}

# Entry goal of each dump script (default main).
DUMP_GOALS = {
    "count": "main_counting",
}


def parse_jsonl(text: str, *, label: str) -> list:
    cases = []
    for line_no, line in enumerate(text.splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        try:
            cases.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise RuntimeError(
                f"bad JSON on {label} line {line_no}: {exc}\n{line[:200]}"
            ) from exc
    return cases


def cache_dir() -> Path | None:
    raw = os.environ.get(CACHE_ENV, "").strip()
    if not raw:
        return None
    return Path(raw)


def cache_path(kind: str) -> Path | None:
    root = cache_dir()
    if root is None:
        return None
    name = CACHE_FILES.get(kind)
    if name is None:
        raise KeyError(f"unknown fixture kind: {kind}")
    return root / name


def load_fixtures(kind: str, *, label: str | None = None) -> list:
    """Load fixtures for ``m1`` / ``m2a`` / ``m2bc`` / ``quant`` / ``count``.

    Prefers ``$WAM_CIRCUIT_FIXTURE_CACHE_DIR/<kind>.jsonl`` when present.
    Otherwise runs the Prolog dump and, if the cache dir exists (or can be
    created), writes the JSONL for subsequent suites in the same CI step.
    """
    if kind not in DUMP_SCRIPTS:
        raise KeyError(f"unknown fixture kind: {kind}")
    dump_label = label or kind
    path = cache_path(kind)
    if path is not None and path.is_file():
        text = path.read_text(encoding="utf-8")
        cases = parse_jsonl(text, label=f"cache:{path}")
        if not cases:
            raise RuntimeError(f"cached fixture file empty: {path}")
        return cases

    dump_pl = DUMP_SCRIPTS[kind]
    proc = subprocess.run(
        ["swipl", "-q", "-g", DUMP_GOALS.get(kind, "main"), "-t", "halt", str(dump_pl)],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"{dump_label} fixture dump failed\n"
            f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
        )
    cases = parse_jsonl(proc.stdout, label=f"{dump_label} fixture dump")
    if not cases:
        raise RuntimeError(f"{dump_label} fixture dump produced no cases")

    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(proc.stdout, encoding="utf-8")
    return cases
