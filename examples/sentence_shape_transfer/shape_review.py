# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Readings of the shape-transfer sentences: six files for a reader, and the gate.

A reader sees one passage, answers who someone's partner is, and says whether the
wording is natural. Shape, kind and intended answer are not shown. Claude's and
Gemini's readers get the same six files.

Read are 512 of the 2,688 sentences: every held-out and development set once in each
of its shapes, and every training set in four of its eight. The order of the people
and the person asked about take turns.

The first reading (v1) made two kinds leave. The second (v2) holds their replacements,
all 96 readings of them, among 80 rows of the ten kinds that passed, asked again as
anchors. Those count for the readers' steadiness only and never reopen a kind.

    python3 examples/sentence_shape_transfer/shape_review.py make OUTDIR [v1|v2]
    python3 examples/sentence_shape_transfer/shape_review.py import WORK      # both readers, as shape_read.py finish left them
    python3 examples/sentence_shape_transfer/shape_review.py gate [reviewer]          # one reviewer alone decides nothing
    python3 examples/sentence_shape_transfer/shape_review.py amended                  # the decision on the two replacements, by both readers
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
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import shape_pool as S  # noqa: E402
import shape_read as R  # noqa: E402

FILES = 6
ADDED_FILES, ANCHORS = 2, 4            # of the second reading: its files, and its anchors per passed shape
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


def chosen(sets=None, kinds=None):
    """[(sentence, asker's place)], with nothing drawn."""
    out, count = [], Counter()
    for p in S.load() if sets is None else sets:
        shapes = [(k, s) for k, v in (kinds or S.KINDS).items() if v.use == S.GROUP[p.split] for s in S.SHAPES]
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


@lru_cache(None)
def items(reading="v1"):
    """[(file, {id, passage, question, who}, the right answer, sentence)]"""
    if reading == "v2":                                                    # the replacements, then the anchors, which are rows of v1 as they were
        new, old = made(chosen(kinds=S.ADDED)), defaultdict(list)
        for x in sorted(items(), key=lambda x: x[1]["id"]):
            if x[3].kind in S.PANEL:
                old[x[3].kind, x[3].shape].append(x)
        every = sorted(new, key=lambda x: (x[3].kind, x[3].shape)) + [x for k in sorted(old) for x in old[k][:ANCHORS]]
        return [(n % ADDED_FILES, *x[1:]) for n, x in enumerate(every)]
    return made(chosen())


def made(rows):
    out = []
    for n, (s, x) in enumerate(rows):
        cand = [s.people[y] for y in range(4) if (y in s.doers) != (x in s.doers)]
        key = hashlib.sha256(f"{s.id}|{x}".encode()).hexdigest()
        if int(key[0], 16) % 2:
            cand.reverse()
        out.append(((n + n // 12 + n // 72) % FILES, {"id": key[:10], "passage": S.show(s), "question": question(s, x), "who": cand}, s.people[s.partner[x]], s))
    return out


@lru_cache(None)
def packets(reading="v1"):
    """({name: file text}, {name: [item]})"""
    text, key = {}, {}
    for f in range(FILES if reading == "v1" else ADDED_FILES):
        name, rows = f"{'shapes' if reading == 'v1' else 'added'}{f + 1}", [i for q, i, *_ in items(reading) if q == f]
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


def digests(reading="v1"):
    text, key = packets(reading)
    kinds = S.KINDS if reading == "v1" else S.PANEL
    return {"sets": sha(S.POOL.read_bytes()), "sentences": sha("\n".join(s.text for p in S.load() for s in S.sentences(p, kinds))),
            "files": {k: sha(v) for k, v in text.items()}, "key": sha(json.dumps(key, sort_keys=True)),
            **({"readers": {r: {k: json.loads(stored("v1")[f"setup/{r}.json"])[k] for k in ("version", "model", "tools_offered", "command")} for r in REVIEWERS}} if reading == "v2" else {})}


def stored(reading):
    """{path: text} of what came back from a reading, without the packets."""
    return json.loads((HERE / "results" / f"readings_{reading}.json").read_text(encoding="utf-8"))


def read_answers(work):
    """{reader: answers in the order of items()}, only if the sentences are the pinned ones and the whole folder passes the audit."""
    reading = "v2" if (Path(work) / "packets" / "added1.txt").exists() else "v1"
    if json.loads((HERE / f"shape_packets_{reading}.json").read_text(encoding="utf-8")) != digests(reading):
        raise SystemExit("the sentences or the packets are not the pinned ones")
    said, out = R.audit(str(work), False)[0], {}
    for reader in REVIEWERS:
        got = {r["id"]: {"id": r["id"], "who": "cannot tell" if who == "T" else r["who"]["AB".index(who)], "natural": natural, "note": note}
               for name, rows in packets(reading)[1].items() for r, (who, natural, note) in zip(rows, said[reader][name], strict=True)}
        out[reader] = [got[i["id"]] for _, i, *_ in items(reading)]
    return reading, out


def lines(rows):
    return "".join(json.dumps(r) + "\n" for r in rows).encode()


def bring(work):
    """Both readers' answers and what came back with them, or nothing. Never over anything that is there."""
    reading, said = read_answers(work)
    back = {f"{d}/{p.name}": p.read_bytes().decode() for d in ("setup", "receipts", "replies") for p in sorted((Path(work) / d).iterdir())}
    back["manifest.json"] = (Path(work) / "manifest.json").read_bytes().decode()
    out = {HERE / f"shape_review_{reading}_{r}.jsonl": lines(rows) for r, rows in said.items()}
    out[HERE / "results" / f"readings_{reading}.json"] = (json.dumps(back, indent=1) + "\n").encode()
    if any(p.exists() for p in out):
        raise SystemExit(f"something of the reading {reading} is here already: nothing was written")
    for p, x in out.items():
        with open(p, "xb") as fh:
            fh.write(x)
    return reading, said


def bound(reading):
    """The answers here are the very ones in what came back, which passes the whole audit once more, against the packets' bytes."""
    with tempfile.TemporaryDirectory() as t:
        main(["make", f"{t}/packets", reading], quiet=True)
        for path, text in stored(reading).items():
            if not re.fullmatch(r"(setup|receipts|replies)/\w[\w.]*|manifest\.json", path):          # never outside this folder
                raise SystemExit(f"not a file of a reading: {path}")
            R.new(f"{t}/{path}", text.encode())
        got, said = read_answers(t)
    if got != reading or any((HERE / f"shape_review_{reading}_{r}.jsonl").read_bytes() != lines(said[r]) for r in REVIEWERS):
        raise SystemExit(f"the answers of the reading {reading} are not the ones that came back")


def readings(reviewer, reading="v1"):
    rows = [json.loads(x) for x in (HERE / f"shape_review_{reading}_{reviewer}.jsonl").read_text(encoding="utf-8").splitlines()]
    if [r["id"] for r in rows] != [i["id"] for _, i, *_ in items(reading)]:
        raise ValueError(f"{reviewer}: these answers belong to other sentences")
    return [(i, right, s, r) for (_, i, right, s), r in zip(items(reading), rows)]


def gate(reviewer, reading="v1"):
    """-> ({shape: [read, wrong, not natural]}, shapes that fail, {set: wrong partners}, every remark)"""
    table, sets, notes = defaultdict(lambda: [0, 0, 0]), defaultdict(list), []
    for i, right, s, r in readings(reviewer, reading):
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


def second():
    """amended(), but with the sets even when something speaks for stopping. Only amended() and five() ask for it."""
    bound("v1")
    bound("v2")
    anchors, why, bad = {}, [], set()
    for r in REVIEWERS:
        table, failed, sets, _ = gate(r, "v2")
        anchors[r] = n, w, o = [sum(t[j] for (k, _), t in table.items() if k not in S.ADDED) for j in range(3)]
        if w > SHAPE_WRONG * n or o > SHAPE_ODD * n:
            why.append(f"{r}: the anchors fail, so this reading decides nothing")
        why += [f"{r}: {k}, {s} fails" for k, s in failed if k in S.ADDED]
        bad |= {s.family for _, right, s, x in readings(r, "v2") if s.kind in S.ADDED and x["who"] != right}
    kinds, left = kept()
    left = [p for p in left if p.sid not in bad]
    if {S.REPLACED.get(k, k) for k in S.KINDS if k not in kinds} != set(S.ADDED):
        why.append("the kinds that left are not the ones replaced")
    why += settle(S.KINDS, left)
    return anchors, why, left


def amended():
    """-> ({reader: [anchors, wrong, not natural]}, why to stop, the sets that stay or None). Fixed before the second reading.
    Both readers or no decision, and no sets to go on with if anything speaks for stopping.
    The same limits hold for each replacement and, over all 80, for the anchors. Anything that fails stops everything:
    no other wording, and no going on with fewer kinds, before John decides."""
    anchors, why, left = second()
    return anchors, why, None if why else left


def five():
    """-> (kinds, sets). John's choice after that stop: go on with the five held-out kinds that passed. It holds for the one
    outcome he was shown, the nested shape of one kind failing for both readers. Any other reason to stop still stops."""
    _, why, left = second()
    if sorted(why) != sorted(f"{r}: {S.LEFT_OUT}, nested fails" for r in REVIEWERS):
        raise SystemExit("no run: this isn't the outcome John decided on: " + "; ".join(why))
    return S.FIVE, left


def gate_of(stage):
    """What shape_gate.json says of a stage, or None while it is shut. It is data and not code, so that opening the held
    stage later doesn't change the code that the development run used. `develop` opens after dot's review. `held` opens
    only when John has approved the finished development report, and names that report's digest and commit."""
    entry = json.loads((HERE / "shape_gate.json").read_bytes())[stage]
    need = {"develop": {"reviewed"}, "held": {"approved", "development_sha256", "commit"}}[stage]
    if entry is not None and not (need <= set(entry) <= need | {"resume"} and all(isinstance(v, str) and v for v in entry.values())):
        raise SystemExit(f"no run: shape_gate.json is wrong about {stage}")
    return entry


def panel(stage, rehearsal=False):
    """(kinds, sets) for a run, and the only way to them. Each stage has its own gate, and a rehearsal needs none."""
    if not rehearsal and gate_of(stage) is None:
        raise SystemExit(f"no run: the {stage} stage is shut")
    return five()


def main(args, quiet=False):
    if args[:1] == ["make"]:
        Path(args[1]).mkdir(parents=True, exist_ok=True)
        for name, t in packets(*args[2:3])[0].items():
            with open(Path(args[1]) / f"{name}.txt", "xb") as fh:            # bytes, so that no system changes the line ends
                fh.write(t.encode())
            if not quiet:
                print(name, t.count("\n") - PROMPT.count("\n") - 1)
    elif args[:1] == ["import"]:
        reading, said = bring(args[1])
        print(reading, {r: len(rows) for r, rows in said.items()})
    elif args[:1] in (["gate"], ["amended"]):
        names, reading = args[1:] or REVIEWERS, "v1" if args[0] == "gate" else "v2"
        if reading == "v2":
            if args[1:]:
                raise SystemExit("amended takes no reviewer: both readers decide, or nobody")
            anchors, why, left = amended()
        for r in names:
            table, failed, sets, notes = gate(r, reading)
            for (k, s), (n, w, o) in table.items():
                print(f"{r:7s} {k:20s} {s:7s} read {n:3d}, wrong {w}, not natural {o}{'  FAILS' if (k, s) in failed and (reading == 'v1' or k in S.ADDED) else ''}")
            print(*(f"  {x}" for x in notes), sep="\n")
        if reading == "v2":
            print("anchors [read, wrong, not natural]", anchors)
            print(*(why and ["STOP, John decides:", *why] or ["both replacements stay", dict(Counter(p.split for p in left))]), sep="\n")
            return
        if tuple(names) != REVIEWERS:
            print("only these readings, which decide nothing:", *names)
        kinds, left = kept(names)
        print("kinds", len(kinds), "| sets", dict(Counter(p.split for p in left)))
        print(*settle(kinds, left), sep="\n")
    else:
        print(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
