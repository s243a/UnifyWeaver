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
    """-> list of part names, one per item. Whole families are allocated; a
    family may span several strata (a cue-swapped minimal pair across senses)
    and counts toward each. Per stratum with n families, test and val each get
    about round(share * n), at least 1 when n >= 3; families are taken in a
    seeded order while every stratum they touch still needs that part. The
    allocation is greedy: if a stratum with >= 3 families then lacks a part it
    fails to allocate (another assignment might exist). Freeze the accepted
    assignment before subsampling rare positives for k = 0/2/6."""
    families = list(families)
    strata = list(strata) if strata is not None else [None] * len(families)
    fam_strata = {}
    for f, s in zip(families, strata):
        fam_strata.setdefault(f, set()).add(str(s))
    fams = sorted(fam_strata)
    fams = [fams[i] for i in np.random.default_rng(seed).permutation(len(fams))]
    n_in = {}
    for f in fams:
        for s in fam_strata[f]:
            n_in[s] = n_in.get(s, 0) + 1
    need = {}
    for part, share in (("test", test), ("val", val)):
        need[part] = {s: (max(1, round(share * n)) if n >= 3 else 0) for s, n in n_in.items()}
    part_of, have = {}, {p: {s: 0 for s in n_in} for p in PARTS}
    for part in ("test", "val"):
        for f in fams:
            if f in part_of:
                continue
            if all(have[part][s] < need[part][s] for s in fam_strata[f]):
                part_of[f] = part
                for s in fam_strata[f]:
                    have[part][s] += 1
    for f in fams:
        if f not in part_of:
            part_of[f] = "train"
            for s in fam_strata[f]:
                have["train"][s] += 1
    short = [(s, p) for s, n in n_in.items() if n >= 3 for p in PARTS if have[p][s] == 0]
    if short:
        raise ValueError(f"could not allocate families: no family for {short}")
    return [part_of[f] for f in families]


def check_disjoint(parts, texts, words, seq_keys=None):
    """Refuse a plain or masked sentence on two sides. seq_keys (optional, one
    per item) are hashes of the tokenizer's masked id sequences, checked too."""
    seen = {}
    seq_keys = [None] * len(texts) if seq_keys is None else list(seq_keys)
    for p, t, w, k in zip(parts, texts, words, seq_keys):
        keys = [("plain", norm_text(t)), ("masked", masked_text(t, w))]
        if k is not None:
            keys.append(("masked token ids", k))
        for key in keys:
            q = seen.setdefault(key, p)
            if q != p:
                raise ValueError(f"{key[0]} text on {q} and {p}: {key[1]!r}")
    return True
