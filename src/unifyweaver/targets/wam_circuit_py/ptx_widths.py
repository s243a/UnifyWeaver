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

import re
from typing import Any, Dict, List, Mapping, Sequence

from .backend import FP32_EXACT_INT_MAX

VERSION = 1


def check_stepped(export: Mapping[str, Any]) -> None:
    """Raise ``ValueError`` unless every stepped table has the layout that its
    kernel reads. That is the structure only: whether the cells are the facts'
    is the compiler's word, and nothing here vouches for it.

    The keys are in order of their facts, most first. ``<base>_place`` holds each
    ID's place in that order, 1 for the first: a permutation of 1..N, so an ID
    without facts has a place too (an unknown ID never gets here: its row is bad).
    Slot ``j`` of a key is stored for the first ``length`` places of its step,
    which are the keys with at least ``first`` facts. ``<base>_s<j>_present`` says
    which of them have a ``j``-th fact, and ``<base>_s<j>_c<c>`` is its column.
    There are ``slots`` of them: the widest key's, or the kernel's width. Tables
    that methods share (``share_tables``) have the widest method's."""
    tables = export["case"]["state0"]["tables"]
    widths = {s["table"]: s["width"] for s in export.get("width_scans", [])}
    shared = export.get("shared_tables", False)
    described = [t["base"] for t in export.get("stepped", [])]
    for name in tables:
        base = name[:-len("_place")]
        if name.endswith("_place") and f"{base}_s1_present" in tables and described.count(base) != 1:
            raise ValueError(f"stepped table {base} is not described once")
    for t in export.get("stepped", []):
        def need(ok: bool, what: str) -> None:
            if not ok:
                raise ValueError(f"stepped table of {t['table']}: {what}")

        base, n, steps, padding, slots = t["base"], t["ids"], t["steps"], t["padding"], t["slots"]
        need(t["version"] == VERSION, f"layout version {t['version']}, not {VERSION}")
        need(1 <= n <= FP32_EXACT_INT_MAX and n == export["ids"], f"{n} IDs")
        need(padding[0] >= 1 and all(a < b for a, b in zip(padding, padding[1:])) and padding[-1] == t["widest"],
             f"padding {padding} does not rise to the widest key's {t['widest']}")
        wants = min(widths.get(t["table"], t["widest"]), t["widest"])
        need(wants <= slots <= t["widest"] if shared else slots == wants, f"{slots} slots, not {wants}")
        firsts = [1] + [p + 1 for p in padding[:-1]]
        need([(s["first"], s["last"]) for s in steps]
             == [(a, min(b, slots)) for a, b in zip(firsts, padding) if a <= slots],
             "the steps are not those of its padding and slots")
        arity = int(t["table"].rsplit("/", 1)[1])
        columns = ["present"] + [f"c{c}" for c in range(1, arity + 1) if c not in t["key"]]
        need({k for k in tables if re.fullmatch(re.escape(base) + r"_(place|s\d+_(present|c\d+))", k)}
             == {f"{base}_place"} | {f"{base}_s{j}_{c}" for j in range(1, slots + 1) for c in columns},
             f"its tables are not {slots} slots of {', '.join(columns)}")
        need(sorted(tables[f"{base}_place"]) == list(range(1, n + 1)), f"the places are not 1..{n}, each once")
        had = n
        for s in steps:
            need(1 <= s["length"] <= n, "a step is empty")
            for j in range(s["first"], s["last"] + 1):
                need(all(len(tables[f"{base}_s{j}_{c}"]) == s["length"] for c in columns),
                     f"slot {j} is not {s['length']} cells long")
                present = list(tables[f"{base}_s{j}_present"])
                count = sum(present)
                need(present == [1] * count + [0] * (len(present) - count) and count <= had,
                     f"the keys are not in order of their facts at slot {j}")
                need(j != s["first"] or count == s["length"], f"slot {j} leaves a key out, or has one too many")
                need(count >= 1, f"no key has a fact at slot {j}")
                had = count


def first_methods(exports: Sequence[Mapping[str, Any]]) -> Dict[int, List[int]]:
    """For each head input that keys a scan with a width: by ID, the first of the
    lowered methods that is wide enough, or the last where none is: the scan may
    not run at all, which only the kernel finds out. Entry 0 is for unknown IDs,
    which any method turns down. A row goes to the latest of its inputs' methods;
    that one's kernel tests the width again."""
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
                first[i] = min(k + 1, len(exports) - 1)
        out[p] = first
    return out


def share_tables(exports: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    """The same exports, each with the tables of all, in one order: their kernels
    then read one copy. A narrow kernel's tables are mostly the widest one's."""
    cells: Dict[str, Any] = {}
    decls: Dict[str, Any] = {}
    stepped: Dict[str, Any] = {}
    for e in reversed(exports):
        check_stepped(e)
        for t in e.get("stepped", []):
            stepped.setdefault(t["base"], t)
        for d in e["case"]["decls"]["tables"]:
            name, here = d["name"], e["case"]["state0"]["tables"][d["name"]]
            if name not in cells:
                cells[name], decls[name] = here, d
            elif here != cells[name] or d != decls[name]:
                raise ValueError(f"two methods have different tables called {name}")
    out = []
    for e in exports:
        case = e["case"]
        out.append(dict(e, **({"stepped": list(stepped.values()), "shared_tables": True} if stepped else {}), case=dict(
            case, decls=dict(case["decls"], tables=list(decls.values())),
            state0=dict(case["state0"], tables=cells))))
    return out
