# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Blind reviews of the word-pair pilot: the reading sheets and the gate.

docs/proposals/WORD_PAIR_DEPTH_TEST.md, writing rule 5. A reader sees one whole
sentence and answers three things: who the partner of one person is, what the word
in capitals means, and whether the wording is natural. The intended answers, the
setting and the frame's name are not shown.

Each family has a fixed part of its versions read: 6 for a family that trains or
selects, 10 for one that is scored. All six opening clauses of a family are read,
every frame is read equally often within its kind, and so is every place as asker.
A family stays only if every answer is right and nothing is called awkward.

    python3 examples/word_pair_depth/pair_review.py sheets OUTDIR
    python3 examples/word_pair_depth/pair_review.py gate [reviewer]
"""

from __future__ import annotations

import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import pair_pool as Q  # noqa: E402
import dev_review as R  # noqa: E402  (the plain-word gloss of each sense)

GLOSS = {**R.GLOSS, "hard": {"difficult": "difficult", "firm": "firm to the touch, not soft"}}
SHEETS = 6
CANNOT = "cannot tell"
NATURAL = ("yes", "awkward", "no")
REVIEWERS = ("claude", "gemini")
FEWEST = {"train": 34, "select": 6, "score": 13}      # fixed before any answer of Gemini's was read
FIELDS = ("n", "who", "meaning", "natural", "note")


def chosen(fams=None):
    """[(family, sentence, asker's place)] in the pool's order, with nothing drawn."""
    out, turn = [], Counter()
    clauses = [(0, "near"), (1, "weak"), (0, "far"), (1, "near"), (0, "weak"), (1, "far")]
    for f in Q.load() if fams is None else fams:
        kinds = [Q.KNOWN] * 6 if f.split != "score" else [Q.KNOWN] * 4 + [Q.NEW[:4]] * 4 + [Q.NEW[4:]] * 2
        shift = turn[f.split]
        turn[f.split] += 1
        for i, frames in enumerate(kinds):
            k = turn[frames]
            turn[frames] += 1
            sense, setting = clauses[(i + shift) % 6]
            frame = frames[k % len(frames)]
            asks = turn[frame]
            turn[frame] += 1
            s = Q.sentence(f, f.clues[sense][0], setting, frame, (asks // 4 + k) % 4)
            out.append((f, s, asks % 4))
    return out


def options(word):
    """The two meanings in an order that does not follow the table."""
    return sorted(GLOSS[word].values(), key=lambda g: hashlib.sha256(f"{word}|{g}".encode()).hexdigest())


def question(s, x):
    base = Q.VERBS[verb_of(s)][0]
    who = s.people[x]
    return f"Whom did the {who} {base}?" if x in s.doers else f"Who {verb_of(s)} the {who}?"


def verb_of(s):
    return next(w for w in s.words[s.target + 1:] if w in Q.VERBS)


def show(s):
    t = " ".join(w.upper() if i == s.target else w for i, w in enumerate(s.words))
    return (t[0].upper() + t[1:]).replace(" ,", ",").replace(" .", ".")


def items(fams=None):
    """[(sheet, item, right answers, family)]. Neighbouring items come from different
    families, and a family's sentences are spread over the sheets."""
    out = []
    for n, (f, s, x) in enumerate(chosen(fams)):
        cand = [s.people[y] for y in range(4) if (y in s.doers) != (x in s.doers)]
        key = hashlib.sha256(f"{s.id}|{x}".encode()).hexdigest()
        if int(key[0], 16) % 2:
            cand.reverse()
        gloss = GLOSS[f.word]
        item = {"id": key[:10], "text": show(s), "question": question(s, x), "who": [*cand, CANNOT],
                "word": f.word, "meaning": [*options(f.word), CANNOT]}
        out.append((n % SHEETS, item, {"who": s.people[s.partner[x]], "meaning": gloss[s.sense]}, f, s))
    return sorted(out, key=lambda t: (t[0], t[1]["id"]))


def write_sheets(outdir):
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    for k in range(SHEETS):
        rows = [i for s, i, *_ in items() if s == k]
        with open(outdir / f"pairs_{k + 1}.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh, lineterminator="\n")
            w.writerow(["n", "sentence", "question", "who_choices", "meaning_choices"])
            for n, i in enumerate(rows, 1):
                w.writerow([n, i["text"], i["question"], " / ".join(i["who"]), " / ".join(i["meaning"])])
        print(f"pairs_{k + 1}.csv", len(rows))


def collect(answers_dir, reviewer):
    """Turn the readers' CSV files (n, who, meaning, natural, note) into one JSONL."""
    out = []
    for k in range(SHEETS):
        rows = [i for s, i, *_ in items() if s == k]
        with open(Path(answers_dir) / f"pairs_{k + 1}_out.csv", newline="", encoding="utf-8") as fh:
            got = list(csv.DictReader(fh))
        if [int(g["n"]) for g in got] != list(range(1, len(rows) + 1)):
            raise ValueError(f"sheet {k + 1}: the item numbers don't match")
        for i, g in zip(rows, got):
            out.append({"id": i["id"], "who": g["who"].strip().lower(), "meaning": g["meaning"].strip().lower(),
                        "natural": g["natural"].strip().lower(), "note": (g["note"] or "").strip()})
    (HERE / f"pair_review_v1_{reviewer}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in out))
    print(reviewer, len(out))


def gate(reviewer):
    """{family: [what failed]}, and the answers checked for completeness."""
    lines = (HERE / f"pair_review_v1_{reviewer}.jsonl").read_text(encoding="utf-8").splitlines()
    rows = [json.loads(x) for x in lines]
    got, want = {r["id"]: r for r in rows}, items()
    if len(got) != len(rows) or set(got) != {i["id"] for _, i, *_ in want}:
        raise ValueError(f"{reviewer}: missing, repeated or extra items")
    failed = defaultdict(list)
    for _, i, right, f, s in want:
        g = got[i["id"]]
        if g["who"] not in i["who"] or g["meaning"] not in [m.lower() for m in i["meaning"]] or g["natural"] not in NATURAL:
            raise ValueError(f"{reviewer}: unknown answer {g}")
        for k in ("who", "meaning"):
            if g[k] != right[k].lower():
                failed[f.fid].append(f"{k}: {g[k]}, not {right[k]} | {s.setting}, {s.frame} | {i['text']}")
        if g["natural"] != "yes":
            failed[f.fid].append(f"{g['natural']}: {g['note']} | {s.setting}, {s.frame} | {i['text']}")
    return dict(failed)


def kept(reviewers=REVIEWERS):
    bad = set().union(*(gate(r) for r in reviewers))
    return [f for f in Q.load() if f.fid not in bad]


def settle(fams):
    """What is wrong with the families that stay. Any answer goes to John before the
    pilot goes on: no family is added, repaired or put back by itself."""
    n, out = Counter(f.split for f in fams), []
    out += [f"{s}: {n[s]} families, fewer than {m}" for s, m in FEWEST.items() if n[s] < m]
    words = {s: {f.word for f in fams if f.split == s} for s in Q.SPLITS}
    out += [f"{w} is scored but never trained" for w in sorted(words["score"] - words["train"])]
    if any(v != {"partner from names and places": 0.5, "sense from names and places": 0.5,
                 "partner from frame and places": 1.0} for v in Q.report(fams)["balance"].values()):
        out.append("the families that stay don't balance")
    return out


def main(args):
    if args[:1] == ["sheets"]:
        write_sheets(args[1])
    elif args[:1] == ["collect"]:
        collect(args[1], args[2])
    elif args[:1] == ["gate"]:
        names = args[1:] or REVIEWERS
        for r in names:
            for f, why in gate(r).items():
                print(f"[{r}] {f}", *why, sep="\n    ")
        left = kept(names)
        print("kept", dict(Counter(f.split for f in left)), "| scored words", len({f.word for f in left if f.split == "score"}))
        print(*settle(left), sep="\n")
    else:
        print(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
