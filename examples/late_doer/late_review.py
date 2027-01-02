# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""A reading of every wording of the late-doer sentences, one packet per list, and its gate.

A reader sees one passage, answers who someone's partner is, and says whether the wording is
natural. Cell, family, shape and intended answer are not shown. Every passage is asked about
once for each of its two pairs, so both events are checked; cell G only about its first person.

    python3 examples/late_doer/late_review.py make OUTDIR      # the two packets
    python3 examples/late_doer/late_review.py pin              # once a version, never over a file that is there
    python3 examples/late_doer/late_review.py import WORK      # both readers, as late_read.py finish left them
    python3 examples/late_doer/late_review.py gate             # the verdict of each list, by the rule in verdict()
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import random
import re
import sys
import tempfile
from pathlib import Path

import late_pool as L
import late_read as R

import shape_review as V  # noqa: E402  (late_pool has put its folder on the path)

HERE = Path(__file__).resolve().parent
PACKETS = {"late1": "one", "late2": "two"}          # part 2's packet and verdict stay apart from part 1's
PINNED, BACK = HERE / "late_packets_v3.json", HERE / "late_readings_v3.json"


def askers(w, s, turn):
    """One person of each actual pair, or the one person who may be asked about."""
    if w.asked == (0,):
        return (0,)
    pairs = sorted({tuple(sorted((x, s.partner[x]))) for x in range(4)})
    return tuple(p[(turn >> i) % 2] for i, p in enumerate(pairs))


def items(part):
    """[(row for the reader, right answer, wording, shape, asked place)], in a fixed shuffled order."""
    own, out = [p for p in L.load() if p.split == part], []
    for i, w in enumerate(L.LISTS[part]):
        for j, shape in enumerate(L.S.SHAPES):
            s = L.sentence(own[(i + j) % len(own)], w, shape, (i // 4 + j) % 4)
            for x in askers(w, s, i + j):
                cand = [s.people[y] for y in range(4) if (y in s.doers) != (x in s.doers)]
                if int(hashlib.sha256(f"{s.id}|{x}".encode()).hexdigest()[0], 16) % 2:
                    cand.reverse()
                out.append(((L.S.show(s), V.question(s, x), *cand), s.people[s.partner[x]], w.name, shape, x))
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


def pins():
    """The exact packets, their intended answers, the frozen lists, and how the two readers are set up."""
    return {"lists": V.sha(L.FROZEN.read_bytes()), "files": {k: V.sha(packet(p)) for k, p in PACKETS.items()},
            "keys": {k: V.sha(json.dumps(items(p))) for k, p in PACKETS.items()},
            "setup": V.sha(json.dumps(R.readers(), sort_keys=True))}


def pinned():
    if json.loads(PINNED.read_text(encoding="utf-8")) != pins() or json.loads(L.FROZEN.read_text(encoding="utf-8")) != L.digests():
        raise SystemExit("the sentences or the packets are not the pinned ones")


def check(reply, part):
    """(wrong, odd): the rows whose partner is wrong or unclear, and those not called natural. Refuses anything but the whole table."""
    want = items(part)
    got = R.R.answers(reply, len(want))
    if got is None:
        raise ValueError("not the whole table, in order, in the form asked for")
    wrong, odd = [], []
    for (who, natural, note), (q, right, name, shape, _) in zip(got, want, strict=True):
        if who == "T" or q[2 + "AB".index(who)] != right:
            wrong.append(f"{name} {shape}: {who} | {q[1]} | {q[0]}")
        if natural != "yes":
            odd.append(f"{name} {shape}: {natural}, {note} | {q[0]}")
    return wrong, odd


def bring(work):
    """What came back, only if the whole folder passes the audit. Never over anything that is there."""
    pinned()
    R.R.audit(str(work), False)
    back = {f"{d}/{p.name}": p.read_bytes().decode() for d in ("setup", "receipts", "replies") for p in sorted((Path(work) / d).iterdir())}
    back["manifest.json"] = (Path(work) / "manifest.json").read_bytes().decode()
    R.R.new(str(BACK), (json.dumps(back, indent=1) + "\n").encode())


def replies():
    """{reader: {packet: reply}} from what came back, after the whole audit once more against the packets' bytes."""
    pinned()
    with tempfile.TemporaryDirectory() as t:
        make(f"{t}/packets")
        for path, text in json.loads(BACK.read_text(encoding="utf-8")).items():
            if not re.fullmatch(r"(setup|receipts|replies)/\w[\w.]*|manifest\.json", path):          # never outside this folder
                raise SystemExit(f"not a file of a reading: {path}")
            R.R.new(f"{t}/{path}", text.encode())
        R.R.audit(t, False)
        return {r: {k: Path(t, "replies", f"{k}_{r}.txt").read_text(encoding="utf-8") for k in PACKETS} for r in R.R.READERS}


def verdict(said, part):
    """(what stops this list, families left out of the second count). The rule was fixed before version 3 was read.

    A wrong or unclear partner, or "no" (ungrammatical), stops the list when either reader gives it.
    "awkward" stops it only when both readers give it to the same passage. Any mark at all, by one reader,
    puts the passage's whole family in the second count: every cell with that number, because the cells of
    a family are compared with each other.
    """
    name = next(k for k, p in PACKETS.items() if p == part)
    stops, marks = [], {}
    for reader in R.R.READERS:
        wrong, odd = check(said[reader][name], part)
        stops += [f"{reader}: {x}" for x in wrong]
        stops += [f"{reader}: {x}" for x in odd if x.split(": ", 1)[1].startswith("no,")]
        marks[reader] = {x.split(": ", 1)[0] for x in odd}
    stops += [f"both: {x}" for x in sorted(set.intersection(*marks.values()))]
    return stops, sorted({int(re.match(r"[A-G](\d+) ", x)[1]) for x in set.union(*marks.values())})


def gate(said):
    """Prints every mark and each list's own verdict. True only if neither list is stopped."""
    fine = True
    for k, part in PACKETS.items():
        for reader in R.R.READERS:
            wrong, odd = check(said[reader][k], part)
            print(f"{k} (list {part}), {reader}: {len(items(part))} rows, {len(wrong)} wrong or unclear, {len(odd)} not natural", *wrong, *odd, sep="\n  ")
        stops, out = verdict(said, part)
        print(f"list {part}:", "FAILS, no BERT model reads it" if stops else "PASSES", *stops, sep="\n  ")
        print(f"list {part}: families left out of the second count: {out or 'none'}")
        fine &= not stops
    return fine


def make(out):
    Path(out).mkdir(parents=True, exist_ok=True)
    for k, part in PACKETS.items():
        (Path(out) / f"{k}.txt").write_bytes(packet(part).encode())


def main(args):
    if args[:1] == ["make"] and len(args) == 2:
        pinned()
        make(args[1])
    elif args == ["pin"]:
        R.R.new(str(PINNED), pins())
    elif args[:1] == ["import"] and len(args) == 2:
        bring(args[1])
    elif args == ["gate"]:
        return 0 if gate(replies()) else 1
    else:
        raise SystemExit(__doc__)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
