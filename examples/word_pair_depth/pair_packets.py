# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Gemini's six blinded reading files, pinned before any answer is read.

Answers come back by row number, so a changed file could keep its numbering and
mean something else. pair_packets_v1.json holds the hashes of the pool, of the six
files as posted and of the row-to-item key. Everything is made again and compared
before an answer is imported.

    python3 examples/word_pair_depth/pair_packets.py make OUTDIR
    python3 examples/word_pair_depth/pair_packets.py import ANSWERS_DIR   # pairs1_out.csv ...
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import pair_pool as Q  # noqa: E402
import pair_review as V  # noqa: E402

LOCK = HERE / "pair_packets_v1.json"
PROMPT="""You are reviewing made-up English sentences for a language study. The CSV at the end of this file has {n} rows:
n, sentence, question, who_A, who_B, meaning_A, meaning_B

Each sentence joins a short opening clause to two events with four people. For each row give:
1. who: the answer to the question, A or B (who_A or who_B). Answer T (cannot tell) if the sentence doesn't settle it, or if you can fairly read it two ways.
2. meaning: what the word in CAPITALS means in this sentence, A or B (meaning_A or meaning_B). Answer T (cannot tell) if both fit about equally well.
3. natural: yes, awkward (a phrase a fluent speaker wouldn't write, or a part that makes no sense by itself) or no (ungrammatical).
4. note: a few words, only when natural is not yes. No commas in the note.

The opening clause and the two events have nothing to do with each other. That is on purpose, and so are the lower-case names of days and places, the repeated verb, the plain style and a bare "it" for the weather, food or a place. None of these is a reason for "awkward".

Judge every row yourself by reading it, on its own. Don't write a script or a rule that assigns answers, don't try to balance the counts, and don't guess what the study expects. Use only this file. Don't look up the project or its repository.

Answer as CSV only, one line per row, every row from 1 to {n} in order, with this header:
n,who,meaning,natural,note
If the rows don't fit in one answer, stop at the end of a full line and say "continue from row N".

"""

def packets():
    """({name: file text}, {name: [{id, who, meaning}]})"""
    text, key = {}, {}
    for s in range(V.SHEETS):
        rows, name = [i for q, i, *_ in V.items() if q == s], f"pairs{s + 1}"
        random.Random(name).shuffle(rows)
        b = io.StringIO()
        w = csv.writer(b, lineterminator="\n")
        w.writerow("n sentence question who_A who_B meaning_A meaning_B".split())
        for n, i in enumerate(rows, 1):
            w.writerow([n, i["text"], i["question"], *i["who"][:2], *i["meaning"][:2]])
        key[name] = [{"id": i["id"], "who": i["who"], "meaning": i["meaning"]} for i in rows]
        text[name] = PROMPT.format(n=len(rows)) + b.getvalue()
    return text, key


def sha(x):
    return hashlib.sha256(x if isinstance(x, bytes) else x.encode()).hexdigest()


def digests():
    text, key = packets()
    return {"pool": sha(Q.POOL.read_bytes()), "files": {k: sha(v) for k, v in text.items()},
            "key": sha(json.dumps(key, sort_keys=True))}


def check_lock():
    if digests() != json.loads(LOCK.read_text()):
        raise ValueError("the pool, a posted file or the answer key is not the one that was pinned")


def make(outdir):
    Path(outdir).mkdir(parents=True, exist_ok=True)
    for name, t in packets()[0].items():
        (Path(outdir) / f"{name}.txt").write_text(t, encoding="utf-8")


def read_answers(folder):
    check_lock()
    out, pick = {}, {"A": 0, "B": 1, "T": 2}
    for name, rows in packets()[1].items():
        with open(Path(folder) / f"{name}_out.csv", newline="", encoding="utf-8") as fh:
            got = list(csv.DictReader(fh, restkey="more"))
        if [int(g["n"]) for g in got] != list(range(1, len(rows) + 1)):
            raise ValueError(f"{name}: rows are missing, repeated or out of order")
        for r, g in zip(rows, got):
            note = " ".join([(g["note"] or "").strip(), *(g.get("more") or [])]).strip()
            out[r["id"]] = {"id": r["id"], "who": r["who"][pick[g["who"].strip().upper()]].lower(),
                            "meaning": r["meaning"][pick[g["meaning"].strip().upper()]].lower(),
                            "natural": g["natural"].strip().lower(), "note": note}
    return [out[i["id"]] for _, i, *_ in V.items()]


def main(args):
    if args[:1] == ["make"]:
        make(args[1])
    elif args[:1] == ["import"]:
        rows = read_answers(args[1])
        (HERE / "pair_review_v1_gemini.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        print("gemini", len(rows))
    else:
        print(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
