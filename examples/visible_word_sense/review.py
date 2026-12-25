# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Strict reading of the blind review files: what survives every pass."""

from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
READINGS = {"as_intended", "other", "both", "neither"}
NATURAL = {"yes", "awkward", "no"}
REGISTERS = {"casual", "neutral", "formal"}


def load(path, expected):
    """One pass. expected: {row id: row}. Refuses missing, extra, repeated or
    altered rows and unknown labels."""
    out = {}
    for line in (HERE / path).read_text().splitlines():
        r = json.loads(line)
        i = r["id"]
        if i in out:
            raise ValueError(f"{path}: repeated row {i}")
        if i not in expected or (r["text"], r["word"]) != (expected[i]["text"], expected[i]["word"]):
            raise ValueError(f"{path}: unexpected or altered row {i}")
        ok = r["reading"] in READINGS and r["natural"] in NATURAL
        if "family" in expected[i]:
            ok = ok and r.get("context_register") in REGISTERS
        if not ok:
            raise ValueError(f"{path}: bad label in row {i}")
        out[i] = r
    if set(out) != set(expected):
        raise ValueError(f"{path}: missing rows {sorted(set(expected) - set(out))}")
    return out


def support(pairs, references, passes):
    """passes: {name: file}, exactly the designated ones. A family needs both
    sentences read as intended and natural in every pass. Matched families also
    need one context register (casual or not, judged with the word masked) that
    is the same in both sentences and in every pass. A reference frame counts
    only if its main and its check sentences all pass."""
    if not passes:
        raise ValueError("no review passes designated")
    expected = {r["id"]: r for r in pairs + references}
    if len(expected) != len(pairs) + len(references):
        raise ValueError("row ids repeat")
    seen = [load(p, expected) for p in passes.values()]

    def passed(r):
        return all(v[r["id"]]["reading"] == "as_intended" and v[r["id"]]["natural"] == "yes" for v in seen)

    fams, frames, out = {}, {}, {}
    for r in pairs:
        fams.setdefault((r["word"], r["family"]), []).append(r)
    for r in references:
        frames.setdefault((r["target"], r["frame"]), []).append(r)
    for word in dict.fromkeys(w for w, _ in fams):
        mine = {f: rs for (w, f), rs in fams.items() if w == word}
        good = [f for f, rs in mine.items() if all(map(passed, rs))]
        matched = [f for f in good
                   if len({v[r["id"]]["context_register"] == "casual" for v in seen for r in mine[f]}) == 1]
        out[word] = {"families": len(mine), "pass": len(good), "register_matched": len(matched),
                     "dropped": sorted(set(mine) - set(good)), "unmatched": sorted(set(good) - set(matched)),
                     "reference_frames": [k for (w, k), rs in frames.items() if w == word and all(map(passed, rs))]}
    return out
