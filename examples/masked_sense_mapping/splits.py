# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Train / validation / test split by template family, never by sentence.

Paraphrases and cue-swapped minimal pairs share a family id, so they stay
on one side. The split refuses any plain or masked text that appears on
two sides.
"""

from __future__ import annotations

import re

import numpy as np

PARTS = ("train", "val", "test")


def norm_text(t):
    return re.sub(r"\s+", " ", t.strip().lower())


def masked_text(text, word):
    """The sentence with its one target word replaced by [MASK]."""
    pat = re.compile(rf"(?<![a-z0-9]){re.escape(word)}(?![a-z0-9])")
    hits = pat.findall(text.lower())
    if len(hits) != 1:
        raise ValueError(f"{word!r} occurs {len(hits)} times in {text!r}")
    return pat.sub("[MASK]", text.lower(), count=1)


def family_split(families, seed, *, val=0.2, test=0.2, strata=None):
    """-> list of part names, one per item. Families are shuffled per stratum
    (e.g. word/sense), so every stratum with >= 3 families has all parts."""
    families = list(families)
    strata = list(strata) if strata is not None else [None] * len(families)
    fam_stratum = {}
    for f, s in zip(families, strata):
        if fam_stratum.setdefault(f, s) != s:
            raise ValueError(f"family {f!r} spans two strata")
    rng = np.random.default_rng(seed)
    part_of = {}
    for s in sorted({str(x) for x in fam_stratum.values()}):
        fams = sorted(f for f, x in fam_stratum.items() if str(x) == s)
        fams = [fams[i] for i in rng.permutation(len(fams))]
        n = len(fams)
        nt = max(1, round(test * n)) if n >= 3 else 0
        nv = max(1, round(val * n)) if n >= 3 else 0
        for i, f in enumerate(fams):
            part_of[f] = "test" if i < nt else "val" if i < nt + nv else "train"
    return [part_of[f] for f in families]


def check_disjoint(parts, texts, words):
    """Refuse a plain or masked sentence on two sides."""
    seen = {}
    for p, t, w in zip(parts, texts, words):
        for key in (("plain", norm_text(t)), ("masked", masked_text(t, w))):
            q = seen.setdefault(key, p)
            if q != p:
                raise ValueError(f"{key[0]} text on {q} and {p}: {key[1]!r}")
    return True
