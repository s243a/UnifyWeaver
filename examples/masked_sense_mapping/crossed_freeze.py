# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Freeze of the crossed-context sets (crossed_v4), proposal §6.

Gate (dot, Dec 24), per 2x2 family, from two blind passes of different model
families (Claude subagents; Gemini 4 Neon):
  reading_fail  any of the four sentences not read as intended, or not
                "natural: yes", by either pass
  matched       both passes see one binary context register (casual vs
                not_casual, labelled with the target masked) across all four
                cells, and agree on which
  disputed      each pass sees one register across the family, but they
                disagree which (descriptive sensitivity set only)
  unmatched     at least one pass sees mixed registers
Register-controlled claims use matched families only, and need at least 16
per target; below that the claim is untestable. Every reading-gate family is
reported descriptively. No model scores were used.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import crossed_v4 as X  # noqa: E402

MIN_FAMILIES = 16
REGISTERS = ("formal", "casual", "neutral")
REVIEWS = {"claude": ("crossed_review_v4_claude.jsonl", "crossed_context_v4_claude.jsonl"),
           "gemini": ("crossed_review_v4_gemini.jsonl", "crossed_context_v4_gemini.jsonl")}


def _load(name):
    out = {}
    for line in (HERE / name).read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            if r["text"] in out:
                raise ValueError(f"{name}: duplicate {r['text']!r}")
            out[r["text"]] = r
    return out


def _binary(reg):
    return "casual" if reg == "casual" else "not_casual"


def gate(sents=None, reviews=None):
    sents = X.sentences() if sents is None else sents
    if reviews is None:
        reviews = {k: (_load(a), _load(b)) for k, (a, b) in REVIEWS.items()}
    texts = {s.text for s in sents}
    if set(reviews) != set(REVIEWS):
        raise ValueError(f"reviews must be exactly {sorted(REVIEWS)}")
    senses = {sense for pair in X.TARGETS.values() for sense in pair} | {"both", "neither"}
    for k, (full, ctx) in reviews.items():
        if set(full) != texts or set(ctx) != texts:
            raise ValueError(f"review {k} does not cover the set exactly")
        for t in texts:
            f, c = full[t], ctx[t]
            if f.get("reading") not in senses or f.get("natural") not in ("yes", "awkward", "no") \
                    or f.get("register") not in REGISTERS or c.get("register") not in REGISTERS:
                raise ValueError(f"review {k}: malformed label for {t!r}")
    fams = {}
    for s in sents:
        fams.setdefault(s.family, []).append(s)
    status, register = {}, {}
    for f, ss in sorted(fams.items()):
        read = all(full[s.text]["reading"] == s.sense and full[s.text]["natural"] == "yes"
                   for full, _ in reviews.values() for s in ss)
        regs = {k: {_binary(ctx[s.text]["register"]) for s in ss} for k, (_, ctx) in reviews.items()}
        if not read:
            st = "reading_fail"
        elif all(len(r) == 1 for r in regs.values()):
            st = "matched" if len(set.union(*regs.values())) == 1 else "disputed"
        else:
            st = "unmatched"
        status[f] = st
        register[f] = {k: sorted(r) for k, r in regs.items()}
    return status, register


def freeze():
    status, register = gate()
    out = {"format": "crossed_freeze_v1", "set": "crossed_v4", "digest": X.digest(),
           "status": status, "register": register, "min_families": MIN_FAMILIES, "targets": {}}
    for w in X.TARGETS:
        fs = [f for f in status if f.startswith(w + "/")]
        c = {st: sum(status[f] == st for f in fs) for st in ("matched", "disputed", "unmatched", "reading_fail")}
        c["reading_pass"] = len(fs) - c["reading_fail"]
        c["register_controlled"] = "testable" if c["matched"] >= MIN_FAMILIES else "untestable"
        out["targets"][w] = c
    for name in [n for pair in REVIEWS.values() for n in pair]:
        out.setdefault("review_sha256", {})[name] = hashlib.sha256((HERE / name).read_bytes()).hexdigest()
    out["locked_sha256"] = hashlib.sha256(json.dumps(out, sort_keys=True).encode()).hexdigest()
    return out


if __name__ == "__main__":
    o = freeze()
    (HERE / "results" / "crossed_freeze_v4.json").write_text(json.dumps(o, indent=1, sort_keys=True) + "\n")
    print(json.dumps(o["targets"], indent=1), o["locked_sha256"][:12])
