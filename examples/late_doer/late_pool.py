# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Sentences for the late-doer practice test (docs/proposals/LATE_DOER_TEST.md), and their rules.

Two lists that share no set of people and no wording. "one" is part 1: seven cells, each in
four families of wording. "two" is the fixed test of part 2: new wordings of cells E and F.
Both are made-up sentences, built by script from the tables below. This is version 3. After the
fresh reading of version 1, cell E got another frame and two F passages a small change; after that of
version 2, five passages (A4, B4, E6 twice, E8) got another phrase. Nothing else moved.

Every sentence has two events and four people. Its twin has the same four people at the same
places, the same length and the same doers, and pairs them the other way: side by side (1-2,
3-4) or one pair inside the other (1-4, 2-3). So names and places give exactly one half.

    python3 examples/late_doer/late_pool.py          # check every rule
    python3 examples/late_doer/late_pool.py show
    python3 examples/late_doer/late_pool.py freeze   # once a version: the digests of both lists, never over a file that is there
"""

from __future__ import annotations

import hashlib
import itertools
import json
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "sentence_shape_transfer"))

import shape_pool as S  # noqa: E402

SETS, FROZEN = HERE / "late_sets_v1.txt", HERE / "late_lists_v3.json"
PER_LIST = 8                                    # sets of people
EARLY, LATE = S.FIRST, S.SECOND                 # the places of the two doers


@dataclass(frozen=True)
class Family:
    """One wording of the inner event, the same in every cell. The fills only pad the side-by-side twin."""
    link: str
    inner: str          # between the inner event's first person and its verb
    early: tuple        # fills for A and B
    late: tuple         # fills for C
    end: str            # between the last two people of D and G
    first: str          # fill for the first pair of D, E and G
    then: str           # fill for the first pair of F
    other: str          # G's other verb


FAMILIES = {
    1: Family("soon after", "had at long last", ("quite {a}", "then later that same day"), ("", "later that day", "{a}"),
              "was clearly", "clearly", "then", "joined"),
    2: Family("just a few hours after", "from the next town", ("came by and quite {a}", "a few short hours later"),
              ("once again {a}", "that same evening", "also"), "was in fact", "clearly none other than", "then i think that", "met"),
    3: Family("shortly before", "in the gray coat", ("once again", "at the very same time"), ("", "a little later", "{a}"),
              "turned out to be", "surely", "surely", "followed"),
    4: Family("long after", "had for some reason", ("very {a}", "just a few minutes later"), ("", "soon after that", "also"),
              "was surely", "probably", "obviously", "called"),
}


# Cell E, new in version 2: fill, bridge and fill of the side-by-side twin, then what pads and ends the nested one.
BY = {
    1: ("clearly", "and similarly , if", "", "at some point ", "then it was surely"),
    2: ("surely", "and if in fact", "", "", "then it was clearly"),
    3: ("surely", "and likewise , if", "surely ", "at some point ", "then it was in fact"),
    4: ("certainly", "if , however ,", "", "at some point ", "it was of course"),
}


@dataclass(frozen=True)
class Wording:
    cell: str
    family: int
    doers: tuple
    side: str
    nested: str
    asked: tuple = (0, 1, 2, 3)                 # places that are asked about

    @property
    def name(self):
        return f"{self.cell}{self.family}"


def been(inner):
    """The passive of the inner event: had ... been, or was where there's no had."""
    return f"{inner} been" if inner.startswith("had") else f"{inner} was"


def part_one():
    out = []
    for n, f in FAMILIES.items():
        a, b = f.early
        c, d, e = f.late
        passive = f"{f.link} the {{1}} {been(f.inner)} {{v}} by the {{2}} , went ahead and {{v}} the {{3}} ."
        active = f"{f.link} the {{1}} {f.inner} {{v}} the {{2}}"
        sure, bridge, fill, when, then = BY[n]
        other = f"{f.link} the {{1}} {f.inner} {f.other} the {{2}}"
        out += [
            Wording("A", n, EARLY, f"yesterday the {{0}} {a} {{v}} the {{1}} , and {b} the {{2}} also went ahead and {{v}} the {{3}} .",
                    f"yesterday the {{0}} , {passive}"),
            Wording("B", n, EARLY, f"the {{0}} was the one who {a} {{v}} the {{1}} , and {b} the {{2}} was the one who {{v}} the {{3}} .",
                    f"the {{0}} was the one who , {passive}"),
            Wording("C", n, LATE, f"yesterday the {{0}} was {c} {{v}} by the {{1}} , and {d} the {{2}} was {e} {{v}} by the {{3}} .",
                    f"yesterday the {{0}} , {active} , was {{v}} by the {{3}} ."),
            Wording("D", n, LATE, f"the one who {{v}} the {{0}} was {f.first} the {{1}} ; the one who {{v}} the {{2}} {f.end} the {{3}} .",
                    f"the one who {{v}} the {{0}} {active} {f.end} the {{3}} ."),
            Wording("E", n, LATE, f"if the {{0}} was {{v}} , it was {sure} by the {{1}} ; {bridge} the {{2}} was {{v}} , it was {fill}by the {{3}} .",
                    f"if the {{0}} was {{v}} {when}{active} , {then} by the {{3}} ."),
            Wording("F", n, LATE, f"if anyone {{v}} the {{0}} , {f.then} the {{1}} did ; if anyone {{v}} the {{2}} , the {{3}} did .",
                    f"if anyone {{v}} the {{0}} {active} , the {{3}} did ."),
            # Only the first person is asked about: in both twins that is the {v} event, and the question keeps its place.
            Wording("G", n, LATE, f"the one who {{v}} the {{0}} was {f.first} the {{1}} ; the one who {f.other} the {{2}} {f.end} the {{3}} .",
                    f"the one who {{v}} the {{0}} {other} {f.end} the {{3}} .", (0,)),
        ]
    return out


PART_TWO = (
    Wording("E", 5, LATE, "if the {0} was {v} , it was by the {1} ; and if by chance the {2} was {v} , it was by the {3} .",
            "if the {0} was indeed {v} not long before the {1} from the small village {v} the {2} , then it was surely by the {3} ."),
    Wording("E", 6, LATE, "if the {0} was {v} , it was by the {1} ; if , however , the {2} was {v} , it was surely by the {3} .",
            "if the {0} was {v} quite some time after the {1} from the big city {v} the {2} , then it was no doubt by the {3} ."),
    Wording("E", 7, LATE, "if the {0} was {v} , it was by the {1} ; if , instead , the {2} was {v} , it was by the {3} .",
            "if the {0} was {v} at the moment when the {1} with the red hat {v} the {2} , it was of course by the {3} ."),
    Wording("E", 8, LATE, "if the {0} was {v} , it was by the {1} ; and similarly , if the {2} was {v} , it was by the {3} .",
            "if the {0} was {v} at any time before the {1} on the second floor {v} the {2} , it must have been by the {3} ."),
    Wording("F", 5, LATE, "if anybody {v} the {0} , then surely the {1} did ; if anybody {v} the {2} , the {3} did .",
            "if anybody {v} the {0} not long before the {1} from the small village {v} the {2} , the {3} did ."),
    Wording("F", 6, LATE, "if anyone really {v} the {0} , the {1} did ; if anyone {v} the {2} , the {3} did .",
            "if anyone really {v} the {0} after the {1} from the big city {v} the {2} , the {3} did ."),
    Wording("F", 7, LATE, "if anyone {v} the {0} , then of course the {1} did ; if anyone {v} the {2} , it was the {3} who did .",
            "if anyone {v} the {0} at the moment when the {1} with the red hat {v} the {2} , it was the {3} who did ."),
    Wording("F", 8, LATE, "if anybody at all {v} the {0} , the {1} did ; if anybody {v} the {2} , then the {3} did .",
            "if anybody at all {v} the {0} before the {1} on the second floor {v} the {2} , then the {3} did ."),
)
LISTS = {"one": tuple(part_one()), "two": PART_TWO}


def load(path=SETS):
    return S.load(path)


def sentence(p, w, shape, order):
    who, adverb = [p.people[i] for i in S.Q.ORDERS[order]], S.ALL[p.verb][1]
    words, at = [], [0] * 4
    for i, x in enumerate(getattr(w, shape).split()):
        if x[1:-1].isdigit():
            at[int(x[1:-1])], x = i, who[int(x[1:-1])]
        words.append({"{v}": p.verb, "{a}": adverb}.get(x, x))
    return S.Sentence(p.sid, p.split, w.name, shape, order, p.verb, tuple(words), tuple(at), w.doers, S.SHAPES[shape])


def sentences(part, sets=None):
    """[(wording, sentence)] of one list."""
    return [(w, sentence(p, w, s, o)) for p in (load() if sets is None else sets) if p.split == part
            for w in LISTS[part] for s in S.SHAPES for o in range(4)]


def queries(w, s):
    return [q for q in S.queries(s) if q[0] in w.asked]


def balance(rows):
    """The best any rule can do from names and places, and with the shape added."""
    bare, shape = [], []
    for w, s in rows:
        ps, first = S.pieces(s)
        here = [(ps[first[i]], first[i]) for i in s.at]
        for x, cand, right in queries(w, s):
            key = here[x], here[cand[0]], here[cand[1]]
            bare.append((key, right))
            shape.append(((s.shape, *(k[1] for k in key)), right))
    return S.Q.ceiling(bare), S.Q.ceiling(shape)


def problems(sets=None, lists=LISTS):
    """Every broken writing rule, as text."""
    sets, out = load() if sets is None else sets, []
    one = lambda x: len(S.Q.D.wordpiece(x, S.vocabulary())) == 1  # noqa: E731
    if Counter(p.split for p in sets) != {k: PER_LIST for k in lists}:
        out.append("each list needs its eight sets of people")
    for part in lists:
        if sorted(p.verb for p in sets if p.split == part) != sorted(S.VERBS["held"]):
            out.append(f"{part}: each of the eight verbs is used by one set")
    duo = lambda p: [frozenset(x) for x in itertools.combinations(p.people, 2)]  # noqa: E731
    met = Counter(x for p in (*sets, *S.load()) for x in duo(p))
    out += [f"{p.sid}: {sorted(x)} met before" for p in sets for x in duo(p) if met[x] > 1]
    names = {x for p in S.load() if p.split == "held" for x in p.people}
    out += [f"{p.sid}: four different held-out names are needed" for p in sets if len(set(p.people)) != 4 or set(p.people) - names]
    pilot = {frozenset(f.people) for f in S.Q.load()}
    out += [f"{p.sid}: the pilot had these four people" for p in sets if frozenset(p.people) in pilot]
    alone = Counter(t for v in lists.values() for w in v for t in (w.side, w.nested))
    out += [f"this wording is there {n} times: {t}" for t, n in alone.items() if n > 1]
    for part, wordings in lists.items():
        for p in (p for p in sets if p.split == part):
            for w in wordings:
                both = [sentence(p, w, s, o) for s in S.SHAPES for o in range(4)]
                if len({(len(S.pieces(s)[0]), *(S.pieces(s)[1][i] for i in s.at)) for s in both}) > 1:
                    out.append(f"{p.sid} {w.name}: places or length differ between the twins")
                out += [f"{p.sid} {w.name}: {x} isn't one piece" for x in sorted({x for s in both for x in s.words}) if not one(x)]
    for n in FAMILIES if lists is LISTS else ():                             # a family keeps its inner event in all cells
        by = {w.cell: w.nested for w in lists["one"] if w.family == n}
        cut = lambda t: t[t.index(FAMILIES[n].link):t.index("{2}")]  # noqa: E731
        if len({cut(by[c]) for c in "AB"}) != 1 or len({cut(by[c]) for c in "CDEF"}) != 1:
            out.append(f"family {n}: the inner event differs between its cells")
    return out


def digests():
    sha = lambda t: hashlib.sha256(t.encode()).hexdigest()  # noqa: E731
    return {"sets": hashlib.sha256(SETS.read_bytes()).hexdigest(),
            **{k: {"sentences": len(sentences(k)), "sha256": sha("\n".join(f"{w.name}|{w.asked}|{s.shape}|{s.text}" for w, s in sentences(k)))}
               for k in LISTS}}


def main(args):
    sets = load()
    if args == ["show"]:
        for part, wordings in LISTS.items():
            own = [p for p in sets if p.split == part]
            for i, w in enumerate(wordings):
                for s in ("nested", "side"):
                    print(f"{part} {w.name} {s:6s}", S.show(sentence(own[i % len(own)], w, s, i % 4)))
        return 0
    bad = problems(sets)
    print(*bad, sep="\n")
    fine = not bad
    texts = [s.text for k in LISTS for _, s in sentences(k)]
    old = {s.text for p in S.load() for s in S.sentences(p, S.EVERY)}
    print(len(texts), "sentences,", len(set(texts)), "different,", len(old & set(texts)), "of them in the shapes test")
    fine &= len(set(texts)) == len(texts) and not old & set(texts)
    for k in LISTS:
        by = defaultdict(list)
        for w, s in sentences(k):
            by[w.name].append((w, s))
        got = {n: balance(v) for n, v in by.items()}
        fine &= all(v == (0.5, 1.0) for v in got.values())
        print(k, len(got), "wordings, names and places alone:", sorted({v[0] for v in got.values()}), "| with the shape:", sorted({v[1] for v in got.values()}),
              "| pieces:", {n: len(S.pieces(v[0][1])[0]) for n, v in by.items()})
    if args == ["freeze"] and fine:
        with open(FROZEN, "x", encoding="utf-8") as f:                       # a changed wording gets a new version of the file
            f.write(json.dumps(digests(), indent=1) + "\n")
    print("all rules hold" if fine else "RULES BROKEN")
    return 0 if fine else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
