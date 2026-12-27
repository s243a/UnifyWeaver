# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""The set for the locked test: 48 families, three per word (design doc, D7).

locked_pool.py fixed five families per word beforehand. Three words fell short, so by
its own rule it gives no set. John then chose three per word (Dec 27) rather than a
second round of writing. That is an amendment, made after both reviews and before any
BERT model under test had seen a sentence. The order is the one fixed before the
reviews, and nobody picks a family by hand.

    main       the first three eligible families of each word, in locked_pool's order
    held       the other eligible families. No BERT model reads them, in any part of this
               test: no states, no training, no epoch picking, no report. manifest() refuses
               them. They can serve a later test with its own approval
    awkward    families that failed for reading awkwardly and for nothing else. A side
               look at odd sentences, on John's idea. Never in H1, and too few and too
               uneven over the words for a claim

    python3 locked_set.py          # check the committed file
    python3 locked_set.py write    # write results/locked_set_v1.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import dev_pool as P  # noqa: E402
import locked_pool as T  # noqa: E402
import locked_review as L  # noqa: E402

PER_WORD = 3
SIZE = PER_WORD * len(P.SENSES)
OUT = HERE / "results" / "locked_set_v1.json"
AWKWARD = "natural awkward"


def split(fids, dropped, no_clue):
    """{"main", "held", "awkward"} from the two reviews. Refuses a short word."""
    lost = set(dropped) | set(no_clue)
    if not lost <= set(fids):
        raise ValueError("a dropped family that is not in the pool")
    main, held = [], []
    for w in P.SENSES:
        ok = T.order(f for f in fids if f.split("/")[0] == w and f not in lost)
        if len(ok) < PER_WORD:
            raise ValueError(f"{w}: only {len(ok)} eligible families")
        main += ok[:PER_WORD]
        held += ok[PER_WORD:]
    odd = [f for f in fids if f in dropped and f not in no_clue
           and all(r.endswith(AWKWARD) for v in dropped[f].values() for r in v)]
    return {"main": main, "held": held, "awkward": odd}


def flagged(fids, dropped):
    """{family: the senses whose sentence a reader called awkward}"""
    return {f: sorted({r.split(":")[0] for v in dropped[f].values() for r in v}) for f in fids}


def manifest(main, awkward=()):
    """The family names a run may read, in the locked order, or an error. The committed
    file is first rebuilt from the pool and both reviews, so an edited one is refused.
    A list in another order gives the same answer, and so the same masks and states."""
    fams, held, odd = load_set()
    want = {"main": [f.fid for f in fams], "awkward": [f.fid for f in odd]}
    main, awkward = list(main), list(awkward)
    if bad := sorted(set(held) & set(main + awkward)):
        raise ValueError(f"held families must stay unread: {bad}")
    if sorted(main) != sorted(want["main"]):
        raise ValueError(f"H1 needs exactly the {SIZE} main families, once each")
    if awkward and sorted(awkward) != sorted(want["awkward"]):
        raise ValueError("the side look needs exactly the awkward families, once each")
    return {"main": want["main"], "awkward": want["awkward"] if awkward else []}


def build():
    fams = T.load()
    T.check(fams)
    gate = L.freeze(L.R.REVIEWERS, fams)
    out = split([f.fid for f in fams], gate["dropped"], gate["no_clue_under_the_masks"])
    main = [f for f in fams if f.fid in set(out["main"])]
    odd = [f for f in fams if f.fid in set(out["awkward"])]
    return {"status": "the set is fixed; the rules of the locked run are not, and no BERT model under test has seen it",
            "amendment": "three families per word instead of five: John, 2026-12-27, after both reviews, before any BERT run",
            "pool_sha256": gate["pool_sha256"], "files_sha256": gate["files_sha256"],
            "main_sha256": P.digest(main), "awkward_sha256": P.digest(odd),
            "counts": {k: len(v) for k, v in out.items()}, **out,
            "awkward_sentences": flagged(out["awkward"], gate["dropped"]),
            "masks_main": P.mask_count(main)}


def load_set():
    """(main families, held names, awkward families), checked against the reviews."""
    want = json.loads(OUT.read_text())
    if json.loads(json.dumps(build())) != want:
        raise ValueError("locked_set_v1.json is not what the pool and the two reviews give")
    by = {f.fid: f for f in T.load()}
    return [by[f] for f in want["main"]], list(want["held"]), [by[f] for f in want["awkward"]]


if __name__ == "__main__":
    if sys.argv[1:] == ["write"]:
        OUT.write_text(json.dumps(build(), indent=1) + "\n")
    elif sys.argv[1:]:
        raise SystemExit(__doc__)
    print({k: len(v) for k, v in zip(("main", "held", "awkward"), load_set())})
