# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Readings of the shape-transfer sentences: six files for a reader, and the gate.

A reader sees one passage, answers who someone's partner is, and says whether the
wording is natural. Shape, kind and intended answer are not shown. Claude's and
Gemini's readers get the same six files.

Read are 512 of the 2,688 sentences: every held-out and development set once in each
of its shapes, and every training set in four of its eight. The order of the people
and the person asked about take turns.

    python3 examples/sentence_shape_transfer/shape_review.py make OUTDIR
    python3 examples/sentence_shape_transfer/shape_review.py import WORK gemini      # WORK as shape_read.py left it; or claude
    python3 examples/sentence_shape_transfer/shape_review.py gate [reviewer]
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import shape_pool as S  # noqa: E402
import shape_read as R  # noqa: E402

FILES = 6
REVIEWERS = ("claude", "gemini")        # "development" holds the earlier readings, which count for nothing here
# The rules, fixed before any reading.
SHAPE_WRONG, SHAPE_ODD = 0.05, 0.15     # a shape fails above these shares of wrong partners, and of wordings not called natural
FEWEST = {"train": 26, "select": 6, "develop": 12, "held": 18}

PROMPT = """You are reviewing made-up English passages for a language study. The CSV at the end of this file has {n} rows:
n, passage, question, A, B

Each passage is one sentence, or a few short ones, and describes two events of the same sort with four people. For each row give:
1. who: the answer to the question, A or B. Answer T (cannot tell) if the passage doesn't settle it, or if you can fairly read it two ways.
2. natural: yes, awkward (a phrase a fluent speaker wouldn't write) or no (ungrammatical).
3. note: a few words, only when natural is not yes. No commas in the note.

Some passages talk about something that may not have happened, or that someone only heard about. Answer for the event as the passage describes it, whether or not it happened. The repeated verb, the plain style and the lack of any reason for the events are on purpose, and none of them is a reason for "awkward". A long sentence isn't awkward because it is long.

Judge every row yourself by reading it, on its own. Don't write a script or a rule that assigns answers, don't try to balance the counts, and don't guess what the study expects. Use only this file. Don't look up the project or its repository.

Use no tool and open no file. Answer with the whole CSV in one reply and nothing else, one line per row, every row from 1 to {n} in order, with this header:
n,who,natural,note

"""


def chosen(sets=None):
    """[(sentence, asker's place)], with nothing drawn."""
    out, count = [], Counter()
    for p in S.load() if sets is None else sets:
        shapes = [(k, s) for k, v in S.KINDS.items() if v.use == S.GROUP[p.split] for s in S.SHAPES]
        i = count[S.GROUP[p.split]]
        count[S.GROUP[p.split]] += 1
        if S.GROUP[p.split] == "fit":                                      # four of eight, the other four next time
            shapes = [x for j, x in enumerate(shapes) if (j // 2 + j + i) % 2 == 0]
        for j, (k, s) in enumerate(shapes):
            n = count[k, s]
            count[k, s] += 1
            out.append((S.sentence(p, k, s, (n // 4 + n + j) % 4), n % 4))
    return out


def question(s, x):
    who = s.people[x]
    return f"Whom did the {who} {S.ALL[s.verb][0]}?" if x in s.doers else f"Who {s.verb} the {who}?"


def items():
    """[(file, {id, passage, question, who}, the right answer, sentence)]"""
    out = []
    for n, (s, x) in enumerate(chosen()):
        cand = [s.people[y] for y in range(4) if (y in s.doers) != (x in s.doers)]
        key = hashlib.sha256(f"{s.id}|{x}".encode()).hexdigest()
        if int(key[0], 16) % 2:
            cand.reverse()
        out.append(((n + n // 12 + n // 72) % FILES, {"id": key[:10], "passage": S.show(s), "question": question(s, x), "who": cand}, s.people[s.partner[x]], s))
    return out


def packets():
    """({name: file text}, {name: [item]})"""
    text, key = {}, {}
    for f in range(FILES):
        name, rows = f"shapes{f + 1}", [i for q, i, *_ in items() if q == f]
        random.Random(name).shuffle(rows)
        b = io.StringIO()
        w = csv.writer(b, lineterminator="\n")
        w.writerow(["n", "passage", "question", "A", "B"])
        for n, i in enumerate(rows, 1):
            w.writerow([n, i["passage"], i["question"], *i["who"]])
        text[name], key[name] = PROMPT.format(n=len(rows)) + b.getvalue(), rows
    return text, key


def sha(x):
    return hashlib.sha256(x if isinstance(x, bytes) else x.encode()).hexdigest()


def digests():
    text, key = packets()
    return {"sets": sha(S.POOL.read_bytes()), "sentences": sha("\n".join(s.text for p in S.load() for s in S.sentences(p))),
            "files": {k: sha(v) for k, v in text.items()}, "key": sha(json.dumps(key, sort_keys=True))}


def read_answers(work, reviewer):
    """A reader's answers in the order of items(), only if every packet, setup, try, reply and receipt fits the pinned files."""
    lock, out, sessions = json.loads((HERE / "shape_packets_v1.json").read_text(encoding="utf-8")), {}, set()
    if lock != digests():
        raise ValueError("the sentences or the packets are not the pinned ones")
    setup = (Path(work) / "setup" / f"{reviewer}.json").read_bytes()
    bound = json.loads(setup)
    for name, rows in packets()[1].items():
        here = f"{name}_{reviewer}"
        reply, got = ((Path(work) / d / f"{here}.{e}").read_bytes() for d, e in (("replies", "txt"), ("receipts", "json")))
        got = json.loads(got)
        first = Path(work) / "receipts" / f"{here}.bad.json"
        want = {"packet": name, "reader": reviewer, "sent": lock["files"][name], "reply": R.sha(reply), "setup": R.sha(setup), "tool_calls": 0,
                "first_try": R.sha(first.read_bytes()) if first.exists() else None, "try": 1 + first.exists(),
                **{k: bound[k] for k in ("version", "model", "tools_offered")}}
        wrong = [k for k, v in want.items() if got.get(k) != v]
        said = R.answers(reply.decode(), len(rows))
        if set(got) != R.RECEIPT or wrong or said is None:
            raise ValueError(f"{here}: the receipt or the reply doesn't fit {wrong}")
        sessions.add(got["session"])
        for r, (who, natural, note) in zip(rows, said):
            out[r["id"]] = {"id": r["id"], "who": "cannot tell" if who == "T" else r["who"]["AB".index(who)], "natural": natural, "note": note}
    if len(sessions | {bound["session"]}) != FILES + 1:
        raise ValueError("two packets, or a packet and the setup, share a session")
    return [out[i["id"]] for _, i, *_ in items()]


def readings(reviewer):
    rows = [json.loads(x) for x in (HERE / f"shape_review_v1_{reviewer}.jsonl").read_text(encoding="utf-8").splitlines()]
    if [r["id"] for r in rows] != [i["id"] for _, i, *_ in items()]:
        raise ValueError(f"{reviewer}: these answers belong to other sentences")
    return [(i, right, s, r) for (_, i, right, s), r in zip(items(), rows)]


def gate(reviewer):
    """-> ({shape: [read, wrong, not natural]}, shapes that fail, {set: wrong partners}, every remark)"""
    table, sets, notes = defaultdict(lambda: [0, 0, 0]), defaultdict(list), []
    for i, right, s, r in readings(reviewer):
        t, wrong, odd = table[s.kind, s.shape], r["who"] != right, r["natural"] != "yes"
        t[0], t[1], t[2] = t[0] + 1, t[1] + wrong, t[2] + odd
        if wrong:
            sets[s.family].append(f"{r['who']}, not {right} | {i['question']} | {i['passage']}")
        if wrong or odd:
            notes.append(f"{s.kind}, {s.shape}: {'wrong, ' * wrong}{r['natural']}, {r['note']} | {i['passage']}")
    failed = [k for k, (n, w, o) in table.items() if w > SHAPE_WRONG * n or o > SHAPE_ODD * n]
    return dict(table), failed, dict(sets), notes


def kept(reviewers=REVIEWERS):
    """-> (kinds, sets) that stay: a kind leaves with either of its shapes, a set with any wrong partner."""
    got = [gate(r) for r in reviewers]
    out = {k for _, failed, *_ in got for k, _ in failed}
    bad = {s for *_, sets, _ in got for s in sets}
    return [k for k in S.KINDS if k not in out], [p for p in S.load() if p.sid not in bad]


def settle(kinds, sets):
    """What goes to John before anything goes on."""
    n = Counter(p.split for p in sets)
    return [f"{s}: {n[s]} sets, fewer than {m}" for s, m in FEWEST.items() if n[s] < m] + \
        [f"the kind {k} left" for k in S.KINDS if k not in kinds]


def main(args):
    if args[:1] == ["make"]:
        Path(args[1]).mkdir(parents=True, exist_ok=True)
        for name, t in packets()[0].items():
            with open(Path(args[1]) / f"{name}.txt", "xb") as fh:            # bytes, so that no system changes the line ends
                fh.write(t.encode())
            print(name, t.count("\n") - PROMPT.count("\n") - 1)
    elif args[:1] == ["import"]:
        if args[2] not in REVIEWERS:
            raise SystemExit(f"a reader is one of {REVIEWERS}")
        rows = read_answers(args[1], args[2])
        with open(HERE / f"shape_review_v1_{args[2]}.jsonl", "xb") as fh:    # never over answers that are there
            fh.write("".join(json.dumps(r) + "\n" for r in rows).encode())
        print(args[2], len(rows))
    elif args[:1] == ["gate"]:
        names = args[1:] or REVIEWERS
        for r in names:
            table, failed, sets, notes = gate(r)
            for (k, s), (n, w, o) in table.items():
                print(f"{r:7s} {k:18s} {s:7s} read {n:3d}, wrong {w}, not natural {o}{'  FAILS' if (k, s) in failed else ''}")
            print(*(f"  {x}" for x in notes), sep="\n")
        kinds, left = kept(names)
        print("kinds", len(kinds), "| sets", dict(Counter(p.split for p in left)))
        print(*settle(kinds, left), sep="\n")
    else:
        print(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
