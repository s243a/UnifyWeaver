#!/usr/bin/env python3
"""The rules, fixed in advance. Each takes one roster entry and returns the indexes it picks.

A roster entry doesn't say which candidate is the main parent, so no rule can use it. Several indexes mean a tie, and
none means that the rule has no answer.
"""
from __future__ import annotations

import hashlib
import html
import math
import os
import re
import unicodedata
from pathlib import Path

from category_pool import lowest

MODEL = "intfloat/e5-small-v2"
REVISION = "ffb93f3bd4047442299a41ebb6fa998a38507c52"
DECIMALS = 6


def clean_title(t):
    """The plain title: HTML escapes undone once, Unicode NFC, runs of white space made one space."""
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", html.unescape(t))).strip()


def _by(field, sign=1):
    return lambda entry: lowest([sign * c[field] for c in entry["candidates"]])


def closest(entry):
    """Of the parents with 2 to 32 children, the one with the fewest categories below it. The first link wins a tie.

    Correction after the score: this is closest_span/3. The name "closest/3" below is wrong, since that rule takes the
    parent with the fewest children. The label stays as it was scored, see RESULT.md."""
    fit = [(c["below"], c["order"], i) for i, c in enumerate(entry["candidates"]) if 2 <= c["links"] <= 32]
    return frozenset([min(fit)[2]]) if fit else frozenset()


DESCENDANTS = _by("below")
CHILDREN = _by("children")
COUNTS = {                          # need no encoder
    "descendants": DESCENDANTS,
    "children": CHILDREN,
    "closest/3": closest,
    "first link": _by("order"),
    "most descendants": _by("below", -1),
}


class VectorError(ValueError):
    """The encoder returned something a cosine can't be taken of. The message never holds the text."""


def checked(vector):
    v = [float(x) for x in vector]
    if not v or not all(map(math.isfinite, v)) or not any(v):
        raise VectorError("the encoder returned an empty, zero or non-finite vector")
    return v


def cosine(a, b):
    if len(a) != len(b):
        raise VectorError("the encoder returned vectors of different lengths")
    return math.fsum(x * y for x, y in zip(a, b)) / math.sqrt(math.fsum(x * x for x in a) * math.fsum(y * y for y in b))


def meaning(encode):
    """Closest title by cosine, rounded to DECIMALS. Each text is encoded once and on its own, so what else is
    in a batch can't move a value."""
    seen = {}

    def vector(text):
        if text not in seen:
            seen[text] = checked(encode(text))
        return seen[text]

    def rule(entry):
        q = vector("query: " + clean_title(entry["title"]))
        return lowest([-round(cosine(q, vector("passage: " + clean_title(c["title"]))), DECIMALS)
                       for c in entry["candidates"]])
    return rule


def combined(count_pick, meaning_pick):
    """The shared pick when both rules name the same single candidate, and None otherwise."""
    return count_pick if len(count_pick) == 1 and count_pick == meaning_pick else None


# ---- encoder -----------------------------------------------------------------------------------------------

def snapshot(model=MODEL, revision=REVISION):
    """Folder of the pinned encoder on this computer. Nothing is downloaded."""
    from huggingface_hub import snapshot_download
    path = Path(snapshot_download(model, revision=revision, local_files_only=True))
    if path.name != revision:
        raise SystemExit("the encoder on this computer isn't the pinned revision")
    return path


def file_hashes(folder):
    """SHA-256 of every file the encoder folder holds: weights, settings and tokenizer."""
    return {str(p.relative_to(folder)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(Path(folder).rglob("*")) if p.is_file()}


def e5(folder):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["HF_HUB_OFFLINE"] = "1"
    import torch
    from sentence_transformers import SentenceTransformer
    torch.set_num_threads(1)
    model = SentenceTransformer(str(folder), device="cpu")
    return lambda text: model.encode([text], batch_size=1, convert_to_numpy=True, show_progress_bar=False)[0]


def fake(text, dim=64):
    """Counts of hashed words, for the tests and rehearsals. It has no idea of meaning."""
    v = [0.0] * dim
    for w in re.findall(r"\w+", text.split(": ", 1)[1].lower()):
        v[int.from_bytes(hashlib.sha256(w.encode()).digest()[:4], "little") % dim] += 1.0
    return v if any(v) else [1.0] * dim
