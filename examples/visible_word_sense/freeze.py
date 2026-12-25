# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Freeze the controlled table and its rules, before any vector exists.

    python3 examples/visible_word_sense/freeze.py          verify the frozen file
    python3 examples/visible_word_sense/freeze.py --write  write it once

verify() rebuilds everything from the table and the two reviews and compares.
A runner must call it first and use only the families and frames it returns.
"""

from __future__ import annotations

import hashlib
import json
import sys

import pairs_v3 as T
import review

DESIGNATED = {"claude", "gemini"}  # exactly these two passes, from different model families
OUT = review.HERE / "results" / "freeze_v1.json"

RULES = {
    "model": "bert-base-uncased",
    "revision": "86b5e0934494bd15c9632b12f734a8a67f723594",
    "primary_layer": 12,
    "state": "target token, unit length",
    "reference": "unit mean of the main pair's states over the kept frames, per model and layer",
    "score": "x.R_literal - x.R_praise; shift = score(literal) - score(praise); predicted > 0",
    "aggregation": "equal weight per family, each word on its own, never pooled",
    "primary": "visible shift: 95% interval above 0, and visible shift minus the mean of the "
               "random-weight copies: 95% interval above 0",
    "added_by_word": "visible minus masked shift, paired by family; always reported, "
                     "confirmatory only if the primary holds",
    "random_weight_seeds": [0, 1, 2],
    "bootstrap": {"unit": "scene group", "draws": 10000, "seed": 20261228, "interval": "percentile 95%"},
    "min_groups": T.MIN_FAMILIES,
    "export_must_assert": [
        "eval mode, all segment ids 0",
        "the target is one WordPiece",
        "token ids up to and including the target are identical in the two sentences of a family, "
        "visible and masked, so the target position is too",
        "visible and masked shifts are exactly 0 at layer 0",
    ],
}


def _sha(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def build():
    if set(T.PASSES) != DESIGNATED:
        raise ValueError(f"the freeze needs exactly {sorted(DESIGNATED)}")
    T.check()
    rows = {}
    for r in T.pairs():
        rows.setdefault(r["family"], {})[r["side"]] = r
    stems = {f"{w}/v3/{t[0]}": t[1] for w, tops in T.TOPICS.items() for t in tops}
    support = review.support(T.pairs(), T.references(), T.PASSES)
    words = {}
    for word, s in support.items():
        keep = [f for f in rows if f.startswith(word + "/") and f not in s["dropped"] + s["unmatched"]]
        for f in keep:
            lit, praise = rows[f]["literal"]["text"], rows[f]["praise"]["text"]
            if not (lit.startswith(stems[f]) and praise.startswith(stems[f]) and lit != praise):
                raise ValueError(f"{f}: the shared opening differs")
        # One place or event per topic and no scene used twice, so each family is its own group.
        words[word] = {"families": keep, "scene_groups": {f: f for f in keep},
                       "testable": len(keep) >= T.MIN_FAMILIES,
                       "dropped": s["dropped"], "unmatched": s["unmatched"],
                       "reference_frames": s["reference_frames"]}
    body = {"format": "visible_word_freeze_v1", "table_sha256": T.digest(),
            "review_sha256": {k: hashlib.sha256((review.HERE / p).read_bytes()).hexdigest()
                              for k, p in sorted(T.PASSES.items())},
            "rules": RULES, "words": words}
    return {**body, "locked_sha256": _sha(body)}


def verify():
    stored = json.loads(OUT.read_text())
    if stored != build():
        raise ValueError("the frozen file doesn't match the table, the reviews or the rules")
    return stored


if __name__ == "__main__":
    if "--write" in sys.argv[1:]:
        if OUT.exists():
            raise SystemExit("already frozen")
        OUT.parent.mkdir(exist_ok=True)
        OUT.write_text(json.dumps(build(), indent=1, sort_keys=True) + "\n")
    z = verify()
    print(json.dumps({w: {"families": len(v["families"]), "testable": v["testable"],
                          "frames": len(v["reference_frames"])} for w, v in z["words"].items()}
                     | {"locked_sha256": z["locked_sha256"]}, indent=1))
