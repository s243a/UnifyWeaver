# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Candidate families for the locked test, H1 (design doc, B4 and D6).

locked_pool_v1.txt holds 112 made-up families, seven per word, under the rules of
the development pool (dev_pool.py) plus one more: nothing in it repeats a sentence
or a scene of the development pool or of the visible-word test, nor a sentence of
Part A.

What is fixed here, before any review and before any BERT run:

    target      80 families, five per word
    eligible    passes both blind reviews and keeps a clue under the H1 masks
    order       per word, the SHA-256 of "locked_pool_v1|" + the family's name
    chosen      the first five eligible families of each word in that order
    reserves    the other eligible families, used for nothing unless the plan of
                the locked run says so before it starts
    stop        if any word has fewer than five eligible families, there is no set

This is a candidate set. Nothing is locked, and nothing here loads a model.

    python3 examples/layerwise_word_sense/locked_pool.py   # check every rule, count the masks
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import dev_pool as P  # noqa: E402

POOL = HERE / "locked_pool_v1.txt"
CANDIDATES, PER_WORD = 7, 5
TARGET = PER_WORD * len(P.SENSES)


def load(path=POOL):
    return P.load(path)


def words_of(text):
    import dictionary_check as DC
    return tuple(DC.split_words(text))


def visible_test():
    """(sentences, scenes) of the visible-word sense test, both versions."""
    folder = str(HERE.parent / "visible_word_sense")
    sys.path.insert(0, folder)
    try:
        import pairs_v1 as V1
        import pairs_v3 as V3
    finally:
        sys.path.remove(folder)
    texts, scenes = set(), set()
    for v in (V1, V3):
        for topics in v.TOPICS.values():
            for scene, stem, *ends in topics:
                scenes.add(scene)
                texts |= {words_of(f"{stem} {e}".lower()) for e in ends} | {words_of(e.lower()) for e in ends}
    return texts, scenes


def check(families=None):
    """dev_pool's rules, and nothing taken from an earlier set. -> a summary"""
    fams = load() if families is None else families
    out = P.check(fams)
    dev = P.load()
    old = {r.words for f in dev for r in (*f.rows, f.neighbour)}
    texts, scenes = visible_test()
    old |= texts
    scenes = scenes | {f.fid.split("/")[1] for f in dev}
    bad = [f"{r.rid}: repeats an earlier sentence" for f in fams for r in (*f.rows, f.neighbour) if r.words in old]
    bad += [f"{f.fid}: repeats an earlier scene" for f in fams if f.fid.split("/")[1] in scenes]
    if set(out["by_word"].values()) != {CANDIDATES} or set(out["by_word"]) != set(P.SENSES):
        bad.append(f"every word needs {CANDIDATES} candidate families: {out['by_word']}")
    if bad:
        raise ValueError("\n".join(bad))
    return out


def order(fids):
    return sorted(fids, key=lambda f: hashlib.sha256(f"locked_pool_v1|{f}".encode()).hexdigest())


def choose(eligible):
    """{"chosen", "reserves", "short"}: five families per word in the fixed order.
    `short` names the words that have too few; with any, nothing is chosen."""
    eligible = set(eligible)
    by = {w: order(f for f in eligible if f.split("/")[0] == w) for w in P.SENSES}
    if sum(map(len, by.values())) != len(eligible):
        raise ValueError("a family of an unknown word")
    short = {w: len(v) for w, v in by.items() if len(v) < PER_WORD}
    return {"chosen": [] if short else [f for v in by.values() for f in v[:PER_WORD]],
            "reserves": [] if short else [f for v in by.values() for f in v[PER_WORD:]], "short": short}


if __name__ == "__main__":
    F = load()
    print(json.dumps(check(F), indent=1))
    print(json.dumps(P.mask_count(F), indent=1))
