# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""The families the pilot uses, fixed after both blind readings and before any BERT run.

pair_set_v1.json names every family that stays, with its split, and holds the hashes
of the pool, of both readers' answers, of the pinned reading files and of the code that
fills in the sentences. Whatever reads the pilot's sentences goes through families().

    python3 examples/word_pair_depth/pair_set.py            # check the set, count
    python3 examples/word_pair_depth/pair_set.py freeze     # once, refused if it exists
"""

from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import pair_packets as K  # noqa: E402
import pair_pool as Q  # noqa: E402
import pair_review as V  # noqa: E402

SET = HERE / "pair_set_v1.json"
WORDS = HERE.parent / "layerwise_word_sense"
PINNED = (Q.POOL, K.LOCK, *(HERE / f"pair_review_v1_{r}.jsonl" for r in V.REVIEWERS),
          HERE / "pair_pool.py", HERE / "pair_review.py", HERE / "pair_packets.py",
          WORDS / "dev_pool.py", WORDS / "dev_review.py", WORDS / "bert_base_uncased_vocab.txt")


def build():
    K.check_lock()
    left = V.kept()
    if V.settle(left):
        raise ValueError(f"the set can't be fixed: {V.settle(left)}")
    ids = sorted(s.id for f in left for s in Q.sentences(f))
    if len(ids) != len(set(ids)):
        raise ValueError("a sentence repeats")
    return {"families": {f.fid: f.split for f in left},
            "left out": sorted({f.fid for f in Q.load()} - {f.fid for f in left}),
            "sentences": len(ids), "sentence ids": hashlib.sha256("\n".join(ids).encode()).hexdigest(),
            "sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in PINNED}}


def families():
    """The pilot's families, or a refusal when anything they rest on has changed."""
    want = json.loads(SET.read_text(encoding="utf-8"))
    if build() != want:
        raise ValueError("the pilot's set is not the one that was fixed")
    return [f for f in Q.load() if f.fid in want["families"]]


def main(args):
    if args == ["freeze"]:
        if SET.exists():
            raise SystemExit("the set is fixed already")
        SET.write_text(json.dumps(build(), indent=1) + "\n", encoding="utf-8")
    fams = families()
    print(dict(Counter(f.split for f in fams)), "| sentences", json.loads(SET.read_text())["sentences"],
          "| left out", json.loads(SET.read_text())["left out"])


if __name__ == "__main__":
    main(sys.argv[1:])
