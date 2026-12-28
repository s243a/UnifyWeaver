# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Made-up sentences for the word-pair depth pilot, and the check that they balance.

docs/proposals/WORD_PAIR_DEPTH_TEST.md, step 3. For the pilot only: no sentence here
may enter the real test, and none was written, edited or dropped on any model score.

pair_pool_v1.txt holds one family per line: an opening clause with one ambiguous
word, and two events with the same verb and four people. The rest is filled in here.

    in the old lighthouse on sunday we kept shivering because it was so COOL , and
    the nurse , after the baker was thanked by the coach , thanked the pilot .

The opening clause has two senses times three settings. Only the clue changes:

    near    place, clue, "because ... WORD"     the clue stands next to the reason
    far     clue, place, "because ... WORD"     same words, the place in between
    weak    as far, with a clue that says less

    python3 examples/word_pair_depth/pair_pool.py    # check every rule and count
"""

from __future__ import annotations

import hashlib
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import product
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "layerwise_word_sense"))

import dev_pool as D  # noqa: E402  (BERT's word list, wordpiece(), the senses)

POOL = HERE / "pair_pool_v1.txt"
# The word-sense words of the earlier runs, and one with two plain senses.
SENSES = {**D.SENSES, "hard": {"difficult": None, "firm": None}}
SPLITS = {"train": 40, "select": 8, "score": 16}
SETTINGS = ("near", "far", "weak")
# past tense -> (base form, adverb). The two lists keep the scored verbs unseen.
TRAIN_VERBS = {"thanked": ("thank", "openly"), "called": ("call", "briefly"), "followed": ("follow", "quietly"),
               "warned": ("warn", "quietly"), "helped": ("help", "gladly"), "praised": ("praise", "openly"),
               "blamed": ("blame", "openly"), "questioned": ("question", "briefly"),
               "ignored": ("ignore", "openly"), "visited": ("visit", "briefly"),
               "interrupted": ("interrupt", "briefly"), "corrected": ("correct", "gently")}
SCORE_VERBS = {"paid": ("pay", "quietly"), "admired": ("admire", "openly"), "chased": ("chase", "briefly"),
               "mocked": ("mock", "openly"), "rescued": ("rescue", "quickly"), "tricked": ("trick", "quickly"),
               "hired": ("hire", "quietly"), "criticized": ("criticize", "openly")}
VERBS = {**TRAIN_VERBS, **SCORE_VERBS}

SIDE, NESTED = (1, 0, 3, 2), (3, 2, 1, 0)      # the partner of each of the four places


@dataclass(frozen=True)
class Frame:
    name: str
    text: str           # {0}..{3} the people in order, {v} the verb, {a} the adverb
    doers: tuple        # the places of the people who do it
    partner: tuple
    group: str          # frames of one group have the same places and the same doers
    new: bool = False


FRAMES = {f.name: f for f in (
    Frame("active side", "the {0} {a} {v} the {1} not long before the {2} {a} {v} the {3} .", (0, 2), SIDE, "active"),
    Frame("active nested", "the {0} , after the {1} was {v} by the {2} , {v} the {3} .", (0, 2), NESTED, "active"),
    Frame("passive side", "the {0} was {v} by the {1} before the {2} was {a} {v} by the {3} .", (1, 3), SIDE, "passive"),
    Frame("passive nested", "the {0} , just after the {1} {v} the {2} , was {v} by the {3} .", (1, 3), NESTED, "passive"),
    Frame("active side new", "the {0} {a} {v} the {1} and soon afterwards the {2} {a} {v} the {3} .", (0, 2), SIDE,
          "active", True),
    Frame("active nested new", "the {0} , once the {1} was {v} by the {2} , {v} the {3} .", (0, 2), NESTED, "active", True),
    Frame("passive side new", "the {0} was {v} by the {1} while the {2} was {a} {v} by the {3} .", (1, 3), SIDE,
          "passive", True),
    Frame("passive nested new", "the {0} , shortly before the {1} {v} the {2} , was {v} by the {3} .", (1, 3), NESTED,
          "passive", True),
    Frame("shape side", "the {0} who {a} {v} the {1} watched the {2} who later {v} the {3} .", (0, 2), SIDE, "shape", True),
    Frame("shape nested", "the {0} , standing near the {1} whom the {2} {v} , {v} the {3} .", (0, 2), NESTED, "shape", True),
)}
KNOWN = tuple(n for n, f in FRAMES.items() if not f.new)
NEW = tuple(n for n, f in FRAMES.items() if f.new)
# Who stands where: places 0 and 2 trade people, and places 1 and 3 do, independently.
ORDERS = ((0, 1, 2, 3), (2, 1, 0, 3), (0, 3, 2, 1), (2, 3, 0, 1))


@dataclass(frozen=True)
class Family:
    fid: str
    split: str
    word: str
    verb: str
    people: tuple
    place: str
    reason: str
    clues: tuple        # ((sense, strong, weak), (sense, strong, weak))


@dataclass(frozen=True)
class Sentence:
    family: str
    split: str
    sense: str
    setting: str
    frame: str
    order: int
    words: tuple
    target: int         # index of the ambiguous word
    at: tuple           # index of the person at each of the four places
    doers: tuple
    partner: tuple

    @property
    def people(self):
        return tuple(self.words[i] for i in self.at)

    @property
    def text(self):
        return " ".join(self.words)

    @property
    def id(self):
        return hashlib.sha256(self.text.encode()).hexdigest()[:12]


def load(path=POOL):
    out = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        fid, split, verb, people, place, reason, *clues = (x.strip() for x in line.split("|"))
        word = fid.split("/")[0]
        a, b = SENSES[word]
        out.append(Family(fid, split, word, verb, tuple(people.split()), place, reason,
                          ((a, *clues[:2]), (b, *clues[2:]))))
        if len(clues) != 4:
            raise ValueError(f"{fid}: four clues are needed")
    return out


def opening(f, sense, setting):
    strong, weak = next(c[1:] for c in f.clues if c[0] == sense)
    parts = {"near": (f.place, strong), "far": (strong, f.place), "weak": (weak, f.place)}[setting]
    return f"{parts[0]} {parts[1]} {f.reason} , and".split()


def sentence(f, sense, setting, frame, order):
    fr, head = FRAMES[frame], opening(f, sense, setting)
    who = [f.people[i] for i in ORDERS[order]]
    slots = {str(i): i for i in range(4)}
    tail, at = [], [0] * 4
    for w in fr.text.split():
        if w[0] == "{" and w[1:-1] in slots:
            at[slots[w[1:-1]]] = len(head) + len(tail)
            w = who[slots[w[1:-1]]]
        tail.append(w.format(v=f.verb, a=VERBS[f.verb][1]))
    return Sentence(f.fid, f.split, sense, setting, frame, order, tuple(head + tail), head.index(f.word),
                    tuple(at), fr.doers, fr.partner)


def frames_for(split):
    return tuple(FRAMES) if split == "score" else KNOWN


def sentences(f):
    return [sentence(f, c[0], s, fr, o) for c in f.clues for s in SETTINGS for fr in frames_for(f.split)
            for o in range(len(ORDERS))]


def pieces(s, vocab=None):
    """BERT's WordPieces, and the piece index of each word."""
    vocab, out, first = vocab or D.vocabulary(), [], []
    for w in s.words:
        first.append(len(out))
        out += D.wordpiece(w, vocab)
    return out, first


def queries(s):
    """[(asker's place, the two candidates' places, index of the right one)], every
    asker with the candidates in both orders. A readout has to use exactly these."""
    out = []
    for x in range(4):
        cand = tuple(y for y in range(4) if (y in s.doers) != (x in s.doers))
        out += [(x, c, c.index(s.partner[x])) for c in (cand, cand[::-1])]
    return out


def ceiling(rows):
    """The best score of any rule that sees only the input: rows are (input, answer)."""
    by = defaultdict(Counter)
    for x, y in rows:
        by[x][y] += 1
    return sum(max(c.values()) for c in by.values()) / sum(sum(c.values()) for c in by.values())


def balance(sents):
    """What a readout of names and places alone could reach, from the actual ordered
    inputs of layer 0: 0.5 is needed for the partner and for the sense."""
    vocab, pair, sense = D.vocabulary(), [], []
    oracle = []
    for s in sents:
        ps, first = pieces(s, vocab)
        here = [(ps[first[i]], first[i]) for i in s.at]
        for x, cand, right in queries(s):
            names = (here[x], here[cand[0]], here[cand[1]])
            pair.append((names, right))
            oracle.append(((s.frame, *(h[1] for h in names)), right))
        sense.append(((ps[first[s.target]], first[s.target], tuple(here)), s.sense))
    return {"partner from names and places": ceiling(pair), "sense from names and places": ceiling(sense),
            "partner from frame and places": ceiling(oracle)}


def problems(fams):
    """Every broken writing rule, as text."""
    out, vocab = [], D.vocabulary()
    one = lambda w: len(D.wordpiece(w, vocab)) == 1  # noqa: E731
    if Counter(f.split for f in fams) != SPLITS:
        out.append(f"splits {dict(Counter(f.split for f in fams))}")
    if len({f.fid for f in fams}) != len(fams):
        out.append("a family name repeats")
    people = {p for f in fams for p in f.people}
    taken = people | set(VERBS) | {a for _, a in VERBS.values()} | {"watched"}
    seen = {k: {x for f in fams if (f.split == "score") == k for x in (*f.people, f.verb)} for k in (True, False)}
    if seen[True] & seen[False]:
        out.append(f"scored families share {sorted(seen[True] & seen[False])} with the others")
    pairs = Counter(frozenset((a, b)) for f in fams for i, a in enumerate(f.people) for b in f.people[i + 1:])
    out += [f"the pair {sorted(p)} is in {n} families" for p, n in pairs.items() if n > 1]
    for f in fams:
        if len(set(f.people)) != 4 or not all(map(one, (*f.people, f.verb, VERBS[f.verb][1], f.word))):
            out.append(f"{f.fid}: four different one-piece people, verb, adverb and word are needed")
        if f.verb not in (SCORE_VERBS if f.split == "score" else TRAIN_VERBS):
            out.append(f"{f.fid}: {f.verb} belongs to the other split")
        texts = [" ".join(opening(f, c[0], s)) for c in f.clues for s in SETTINGS]
        if len(set(texts)) != 6:
            out.append(f"{f.fid}: an opening clause repeats")
        for t in texts:
            if set(t.split()) & taken:
                out.append(f"{f.fid}: the opening uses {sorted(set(t.split()) & taken)}")
            if t.split().count(f.word) != 1:
                out.append(f"{f.fid}: the word must stand once")
        spots = defaultdict(set)
        for s in sentences(f):
            ps, first = pieces(s, vocab)
            spots[FRAMES[s.frame].group].add((len(ps), first[s.target], *(first[i] for i in s.at)))
        out += [f"{f.fid}: places move within {g}: {sorted(v)}" for g, v in spots.items() if len(v) > 1]
    return out


def report(fams):
    sents = [s for f in fams for s in sentences(f)]
    out = {"families": dict(Counter(f.split for f in fams)), "sentences": dict(Counter(s.split for s in sents)),
           "unique": len({s.text for s in sents}), "balance": {}}
    vocab = D.vocabulary()
    lengths = [len(pieces(s, vocab)[0]) for s in sents]
    out["pieces"] = (min(lengths), max(lengths))
    for split, setting in product(SPLITS, SETTINGS):
        for part, names in (("known", KNOWN), ("new wording", NEW[:4]), ("new shape", NEW[4:])):
            xs = [s for s in sents if (s.split, s.setting) == (split, setting) and s.frame in names]
            if xs:
                out["balance"][f"{split} {setting} {part}"] = balance(xs)
    return out


def main():
    fams = load()
    bad = problems(fams)
    r = report(fams)
    print(*bad, sep="\n")
    print({k: v for k, v in r.items() if k != "balance"})
    for k, v in r["balance"].items():
        print(f"{k:28s}", v)
    exact = all(v["partner from names and places"] == v["sense from names and places"] == 0.5
                for v in r["balance"].values())
    print("rules broken:", len(bad), "| exactly one half everywhere:", exact)
    return 0 if exact and not bad and r["unique"] == sum(r["sentences"].values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
