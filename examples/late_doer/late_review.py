# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""A reading of every wording of the late-doer sentences, one file per list.

A reader sees one passage, answers who someone's partner is, and says whether the wording is
natural. Cell, family, shape and intended answer are not shown. Each twin is asked once about
its outer pair's places (1 or 4) and once about the inner ones (2 or 3); cell G only about the first.

    python3 examples/late_doer/late_review.py make OUTDIR
    python3 examples/late_doer/late_review.py check ANSWERS.csv one|two
"""

from __future__ import annotations

import csv
import hashlib
import io
import random
import sys
from pathlib import Path

import late_pool as L

import shape_review as V  # noqa: E402  (late_pool has put its folder on the path)


def items(part):
    """[(row for the reader, right answer, wording, shape)], in a fixed shuffled order."""
    own, out = [p for p in L.load() if p.split == part], []
    for i, w in enumerate(L.LISTS[part]):
        for j, shape in enumerate(L.S.SHAPES):
            s = L.sentence(own[(i + j) % len(own)], w, shape, (i // 4 + j) % 4)
            for x in (0,) if w.asked == (0,) else ((0, 3)[(i + j) % 2], (1, 2)[i // 2 % 2]):
                cand = [s.people[y] for y in range(4) if (y in s.doers) != (x in s.doers)]
                if int(hashlib.sha256(f"{s.id}|{x}".encode()).hexdigest()[0], 16) % 2:
                    cand.reverse()
                out.append(((L.S.show(s), V.question(s, x), *cand), s.people[s.partner[x]], w.name, shape))
    random.Random(f"late {part}").shuffle(out)
    return out


def packet(part):
    b = io.StringIO()
    w = csv.writer(b, lineterminator="\n")
    w.writerow(["n", "passage", "question", "A", "B"])
    rows = items(part)
    for n, (r, *_) in enumerate(rows, 1):
        w.writerow([n, *r])
    return V.PROMPT.format(n=len(rows)) + b.getvalue()


def check(text, part):
    """(wrong, odd): the rows whose partner is wrong or unclear, and those not called natural."""
    rows, want = list(csv.DictReader(io.StringIO(text))), items(part)
    if [r["n"] for r in rows] != [str(n) for n in range(1, len(want) + 1)]:
        raise ValueError("every row once, in order")
    if any(r["who"] not in ("A", "B", "T") or r["natural"] not in ("yes", "awkward", "no") for r in rows):
        raise ValueError("an answer that isn't on offer")
    wrong, odd = [], []
    for r, (q, right, name, shape) in zip(rows, want):
        if r["who"] == "T" or q[2 + "AB".index(r["who"])] != right:
            wrong.append((name, shape, r["who"], q[0], q[1]))
        if r["natural"] != "yes":
            odd.append((name, shape, r["natural"], r["note"], q[0]))
    return wrong, odd


def main(args):
    if args[0] == "make":
        Path(args[1]).mkdir(parents=True, exist_ok=True)
        for part in L.LISTS:
            (Path(args[1]) / f"{part}.txt").write_text(packet(part), encoding="utf-8")
        return 0
    wrong, odd = check(Path(args[1]).read_text(encoding="utf-8"), args[2])
    print("partner wrong or unclear:", len(wrong), *wrong, sep="\n  ")
    print("not called natural:", len(odd), *odd, sep="\n  ")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
