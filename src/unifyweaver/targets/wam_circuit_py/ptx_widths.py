# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Stepped tables and kernels of several widths (PTX_STEPPED_PADDING_DESIGN.md).

``ptx_row_lower.pl`` adds two things to an export when a program asks for them:

* ``stepped``, for a table with ``padding(Steps)``: its layout, which
  ``check_stepped`` tests against the cells before a kernel is built on it;
* ``width_scans``, for ``widths([PI-W, ..])``: each scan with its width, and
  for one keyed by a head input the IDs that have more facts than that.

``first_methods`` and ``share_tables`` serve a method list with several lowered
methods (``ptx_methods.py``).
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Sequence

from .backend import FP32_EXACT_INT_MAX

VERSION = 1


def check_stepped(export: Mapping[str, Any]) -> None:
    """Raise ``ValueError`` unless every stepped table is what its kernel reads.

    The keys are in order of their facts, most first. ``<base>_place`` holds each
    ID's place in that order, 1 for the first: a permutation of 1..N, so an ID
    without facts has a place too (an unknown ID never gets here: its row is bad).
    Slot ``j`` of a key is stored for the first ``length`` places of its step,
    which are the keys with at least ``first`` facts. ``<base>_s<j>_present`` says
    which of them have a ``j``-th fact, and ``<base>_s<j>_c<c>`` is its column."""
    tables = export["case"]["state0"]["tables"]
    for t in export.get("stepped", []):
        def need(ok: bool, what: str) -> None:
            if not ok:
                raise ValueError(f"stepped table of {t['table']}: {what}")

        base, n, steps = t["base"], t["ids"], t["steps"]
        need(t["version"] == VERSION, f"layout version {t['version']}, not {VERSION}")
        need(1 <= n <= FP32_EXACT_INT_MAX, f"{n} IDs")
        place = tables.get(f"{base}_place", [])
        need(len(place) == n and sorted(place) == list(range(1, n + 1)),
             f"the places are not 1..{n}, each once")
        slot, longest, had = 1, n, n
        for s in steps:
            need(s["first"] == slot <= s["last"], "the steps' slots do not follow each other")
            need(1 <= s["length"] <= longest, "a step is longer than the one before, or empty")
            longest = s["length"]
            for j in range(s["first"], s["last"] + 1):
                names = [k for k in tables if k.startswith(f"{base}_s{j}_")]
                present = tables.get(f"{base}_s{j}_present", [])
                count = sum(present)
                need(all(len(tables[k]) == s["length"] for k in names) and len(present) == s["length"],
                     f"slot {j} is not {s['length']} cells long")
                need(list(present) == [1] * count + [0] * (len(present) - count) and count <= had,
                     f"the keys are not in order of their facts at slot {j}")
                need(j != s["first"] or count == s["length"], f"slot {j} leaves a key out, or has one too many")
                had = count
            slot = s["last"] + 1


def first_methods(exports: Sequence[Mapping[str, Any]], over: int) -> Dict[int, List[int]]:
    """For each head input that keys a scan with a width: by ID, the first of the
    lowered methods that is wide enough, or ``over`` where none is. Entry 0 is
    for unknown IDs, which any method turns down. A row goes to the latest of its
    inputs' methods; that one's kernel tests the width again."""
    wider: List[Dict[int, set]] = []
    for e in exports:
        mine: Dict[int, set] = {}
        for s in e.get("width_scans", []):
            if s["input"] is not None:
                mine.setdefault(int(s["input"]), set()).update(s["wider"])
        wider.append(mine)
    out = {}
    for p in sorted({p for mine in wider for p in mine}):
        first = [0] * (int(exports[0]["ids"]) + 1)
        for k, mine in enumerate(wider):
            still = mine.get(p, set())
            if k and not still <= wider[k - 1].get(p, set()):
                raise ValueError(f"method {k} turns down IDs of input {p} that the one before takes")
            for i in still:
                first[i] = k + 1 if k + 1 < len(exports) else over
        out[p] = first
    return out


def share_tables(exports: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    """The same exports, each with the tables of all, in one order: their kernels
    then read one copy. A narrow kernel's tables are mostly the widest one's."""
    cells: Dict[str, Any] = {}
    decls: Dict[str, Any] = {}
    for e in reversed(exports):
        for d in e["case"]["decls"]["tables"]:
            name, here = d["name"], e["case"]["state0"]["tables"][d["name"]]
            if name not in cells:
                cells[name], decls[name] = here, d
            elif here != cells[name] or d != decls[name]:
                raise ValueError(f"two methods have different tables called {name}")
    out = []
    for e in exports:
        case = e["case"]
        out.append(dict(e, case=dict(
            case, decls=dict(case["decls"], tables=list(decls.values())),
            state0=dict(case["state0"], tables=cells))))
    return out
