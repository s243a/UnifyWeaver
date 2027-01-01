# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""The sentences of the shape-transfer test, filled in from sets of four people and a verb.

docs/proposals/SENTENCE_SHAPE_TRANSFER_TEST.md. A kind of sentence is a twin: two
shapes with the four people at the same places, the same people doing it and the same
length. In one the partners stand side by side, in the other one pair is inside the
other. So names, places and roles are right exactly half the time over a twin.

    python3 examples/sentence_shape_transfer/shape_pool.py          # check every rule and count
    python3 examples/sentence_shape_transfer/shape_pool.py show     # one set in every shape, the two kinds that left included
"""

from __future__ import annotations

import hashlib
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "word_pair_depth"))

import pair_pool as Q  # noqa: E402  (BERT's word list, the orders, the best-rule check)

POOL = HERE / "shape_sets_v1.txt"
SPLITS = {"train": 32, "select": 8, "develop": 16, "held": 24}
GROUP = {"train": "fit", "select": "fit", "develop": "develop", "held": "held"}      # nothing is shared across groups
# past tense -> (base form, adverb), per group
VERBS = {
    "fit": {"thanked": ("thank", "openly"), "encouraged": ("encourage", "gently"), "warned": ("warn", "quietly"),
            "helped": ("help", "kindly"), "praised": ("praise", "openly"), "blamed": ("blame", "openly"),
            "questioned": ("question", "briefly"), "ignored": ("ignore", "openly"), "visited": ("visit", "briefly"),
            "interrupted": ("interrupt", "briefly")},
    "develop": {"corrected": ("correct", "gently"), "invited": ("invite", "warmly"), "fooled": ("fool", "briefly"),
                "challenged": ("challenge", "openly")},
    "held": {"paid": ("pay", "quietly"), "mocked": ("mock", "openly"), "rescued": ("rescue", "quickly"),
             "served": ("serve", "quickly"), "hired": ("hire", "quietly"), "insulted": ("insult", "openly"),
             "greeted": ("greet", "warmly"), "defended": ("defend", "calmly")}}
GERUND = {"paid": "paying", "mocked": "mocking", "rescued": "rescuing", "served": "serving", "hired": "hiring",
          "insulted": "insulting", "greeted": "greeting", "defended": "defending"}
ALL = {v: x for g in VERBS.values() for v, x in g.items()}
FIRST, SECOND = (0, 2), (1, 3)                 # the places of the people who do it
SHAPES = {"side": Q.SIDE, "nested": Q.NESTED}  # the partner of each of the four places


@dataclass(frozen=True)
class Kind:
    name: str
    use: str            # fit, develop or held
    doers: tuple
    side: str           # {0}..{3} the people in order, {v} the verb, {b} its base form, {g} its -ing form, {a} the adverb
    nested: str


KINDS = {k.name: k for k in (
    Kind("adverbial active", "fit", FIRST, Q.FRAMES["active side"].text, Q.FRAMES["active nested"].text),
    Kind("adverbial passive", "fit", SECOND, Q.FRAMES["passive side"].text, Q.FRAMES["passive nested"].text),
    Kind("relative active", "fit", FIRST, Q.FRAMES["shape side"].text, Q.FRAMES["shape nested"].text),
    Kind("relative passive", "fit", SECOND,
         "the {0} who was {v} by the {1} once watched the {2} who was later {v} by the {3} .",
         "the {0} , who stood near the {1} who {v} the {2} , was later {v} by the {3} ."),
    Kind("noun", "develop", FIRST,
         "the news that the {0} had earlier that day {v} the {1} soon reached the ears of the {2} , who {v} the {3} .",
         "later that day the {0} , hearing the news that the {1} had just been {v} by the {2} , also {v} the {3} ."),
    Kind("conditional", "develop", FIRST,
         "had the {0} not {v} the {1} , i think that the {2} would probably never have {v} the {3} .",
         "surely the {0} , had the {1} not been {v} by the {2} , would never have {v} the {3} ."),
    Kind("equative", "held", SECOND,
         "the one who {v} the {0} was clearly the {1} ; the one who {v} the {2} was clearly the {3} .",
         "the one who {v} the {0} , though the {1} had by then already {v} the {2} , was the {3} ."),
    Kind("absolute", "held", SECOND,
         "today the {0} was {v} by the {1} , with the {2} having already been {v} by the {3} .",
         "today the {0} , even with the {1} busy {g} the {2} , was {a} {v} by the {3} ."),
    Kind("question", "held", SECOND,
         "who {v} the {0} ? the {1} did . who {v} the {2} ? the {3} did .",
         "who {v} the {0} when the {1} had only just {v} the {2} ? the {3} did ."),
    Kind("cleft", "held", FIRST,
         "it was the {0} who {v} the {1} , and the {2} who later that same day {v} the {3} .",
         "it was the {0} , not the {1} ( whom the {2} had {v} ) , who {v} the {3} ."),
    Kind("perception", "held", FIRST,
         "we saw the {0} {a} {b} the {1} and then saw the {2} {a} {b} the {3} .",
         "that day the {0} , seeing the {1} being {v} by the {2} , {v} the {3} ."),
    Kind("complement", "held", FIRST,
         "the {0} had {a} {v} the {1} and told us that the {2} had also {v} the {3} .",
         "the {0} , knowing that the {1} had been {v} by the {2} , then {v} the {3} ."),
)}
NEW = tuple(k for k, v in KINDS.items() if v.use != "fit")

# The amendment of Jan 1, 2027, made after both readings and before any BERT model read a sentence.
# Two held-out kinds left because Gemini found their wording awkward. Each gets one replacement.
ADDED = {k.name: k for k in (
    Kind("equative restrictive", "held", SECOND,
         "the one who {v} the {0} was in fact the {1} ; the one who {v} the {2} was in fact the {3} .",
         "the one who {v} the {0} on the day the {1} from the next town {v} the {2} was in fact the {3} ."),
    Kind("exceptive", "held", SECOND,
         "nobody {v} the {0} ; the only exception was the {1} . nobody {v} the {2} ; the only exception was the {3} .",
         "nobody {v} the {0} , even though by then the {1} had already {v} the {2} ; the only exception was the {3} ."),
)}
REPLACED = dict(zip(("equative", "absolute"), ADDED))
EVERY = {**KINDS, **ADDED}
PANEL = {n: EVERY[n] for n in (REPLACED.get(k, k) for k in KINDS)}         # the twelve kinds of the amended test
# The second amendment of Jan 1, 2027, John's choice: both readers found "exceptive" awkward, and the test goes on without it.
LEFT_OUT = "exceptive"
FIVE = {n: k for n, k in PANEL.items() if n != LEFT_OUT}                   # five held-out kinds, and no more are added


def draw():
    """The eight new kinds in the order of their hashes: the first two are for development."""
    return sorted(NEW, key=lambda n: hashlib.sha256(f"SENTENCE_SHAPE_TRANSFER_TEST v1|{n}".encode()).hexdigest())


@dataclass(frozen=True)
class People:
    sid: str
    split: str
    verb: str
    people: tuple


@dataclass(frozen=True)
class Sentence:
    family: str         # the set of people
    split: str
    kind: str
    shape: str
    order: int
    verb: str
    words: tuple
    at: tuple           # index of the person at each of the four places
    doers: tuple
    partner: tuple
    hidden: int = -1    # the place whose name is [MASK], in the side check only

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
    rows = [x for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip() and not x.startswith("#")]
    return [People(a, b, c, tuple(d.split())) for a, b, c, d in ([p.strip() for p in x.split("|")] for x in rows)]


@lru_cache(None)
def vocabulary():
    return Q.D.vocabulary()


def sentence(p, kind, shape, order, hidden=-1):
    k, (base, adverb) = EVERY[kind], ALL[p.verb]
    who = [p.people[i] for i in Q.ORDERS[order]]
    words, at = [], [0] * 4
    for i, w in enumerate(getattr(k, shape).split()):
        if w[1:-1].isdigit():
            at[int(w[1:-1])] = i
            w = "[MASK]" if int(w[1:-1]) == hidden else who[int(w[1:-1])]
        words.append(w.format(v=p.verb, b=base, a=adverb, g=GERUND.get(p.verb)) if w[0] == "{" else w)
    return Sentence(p.sid, p.split, kind, shape, order, p.verb, tuple(words), tuple(at), k.doers, SHAPES[shape], hidden)


def sentences(p, kinds=KINDS):
    return [sentence(p, k, s, o) for k, v in kinds.items() if v.use == GROUP[p.split] for s in SHAPES for o in range(4)]


def hidden_copies(sets, kinds=KINDS):
    """Every held-out sentence once more with one name hidden. Over the four orders of a set and
    a kind each place is hidden once, and alike in both shapes of the twin."""
    held = [p for p in sets if p.split == "held"]
    kinds = [k for k, v in kinds.items() if v.use == "held"]
    return [sentence(p, k, s, o, (i + j + o) % 4) for i, p in enumerate(held) for j, k in enumerate(kinds)
            for s in SHAPES for o in range(4)]


def pieces(s):
    """BERT's WordPieces, and the piece index of each word."""
    out, first = [], []
    for w in s.words:
        first.append(len(out))
        out += [w] if w == "[MASK]" else Q.D.wordpiece(w, vocabulary())
    return out, first


def queries(s):
    """[(asker's place, the two candidates' places, index of the right one)], both orders of the candidates."""
    out = []
    for x in range(4):
        cand = tuple(y for y in range(4) if (y in s.doers) != (x in s.doers))
        out += [(x, c, c.index(s.partner[x])) for c in (cand, cand[::-1])]
    return out


def balance(sents):
    """The best any rule can do from names and places (what layer 0 gives), and with the shape added."""
    bare, shape = [], []
    for s in sents:
        ps, first = pieces(s)
        here = [(ps[first[i]], first[i]) for i in s.at]
        for x, cand, right in queries(s):
            key = here[x], here[cand[0]], here[cand[1]]
            bare.append((key, right))
            shape.append(((s.shape, *(h[1] for h in key)), right))
    return Q.ceiling(bare), Q.ceiling(shape)


def problems(sets, kinds=KINDS):
    """Every broken writing rule, as text."""
    out = []
    one = lambda w: len(Q.D.wordpiece(w, vocabulary())) == 1  # noqa: E731
    if Counter(p.split for p in sets) != SPLITS:
        out.append(f"splits {dict(Counter(p.split for p in sets))}")
    if len({p.sid for p in sets}) != len(sets):
        out.append("a set's name repeats")
    if tuple(k for k in draw()[:2]) != tuple(k for k in draw() if KINDS[k].use == "develop"):
        out.append("the uses aren't the ones drawn")
    seen = {g: {w for p in sets if GROUP[p.split] == g for w in (p.verb, *p.people)} for g in VERBS}
    for a, b in (("fit", "develop"), ("fit", "held"), ("develop", "held")):
        if seen[a] & seen[b]:
            out.append(f"{a} and {b} share {sorted(seen[a] & seen[b])}")
    pairs = Counter(frozenset((a, b)) for p in sets for i, a in enumerate(p.people) for b in p.people[i + 1:])
    out += [f"the pair {sorted(k)} is in {n} sets" for k, n in pairs.items() if n > 1]
    used = {frozenset(f.people) for f in Q.load()}
    out += [f"{p.sid}: the pilot had these four people" for p in sets if frozenset(p.people) in used]
    for p in sets:
        g = GROUP[p.split]
        if len(set(p.people)) != 4 or p.verb not in VERBS[g] or not all(
                map(one, (*p.people, p.verb, *ALL[p.verb], *([GERUND[p.verb]] if g == "held" else [])))):
            out.append(f"{p.sid}: four different one-piece people and a one-piece verb of its group are needed")
            continue
        for k, v in kinds.items():
            if v.use == g:
                spots = {(len(pieces(s)[0]), *(pieces(s)[1][i] for i in s.at)) for sh in SHAPES for o in range(4)
                         for s in [sentence(p, k, sh, o)]}
                if len(spots) > 1:
                    out.append(f"{p.sid}: places or length differ within {k}")
    return out


def report(sets, kinds=KINDS):
    sents = [s for p in sets for s in sentences(p, kinds)]
    by = defaultdict(list)
    for s in sents:
        by[GROUP[s.split], s.kind].append(s)
    for s in hidden_copies(sets, kinds):
        by["one name hidden", s.kind].append(s)
    return {"sets": dict(Counter(p.split for p in sets)), "sentences": dict(Counter(s.split for s in sents)),
            "unique": len({s.text for s in sents}), "pieces": {k: len(pieces(v[0])[0]) for (_, k), v in by.items()},
            "balance": {k: balance(v) for k, v in by.items()}}


def show(s):
    t = s.text[0].upper() + s.text[1:]
    for mark in ",.;?":
        t = t.replace(f" {mark}", mark)
    t = t.replace("( ", "(").replace(" )", ")").replace(" i ", " I ")
    for mark in ".?":                                                                      # a new sentence inside a passage
        t = f"{mark} ".join(x[:1].upper() + x[1:] for x in t.split(f"{mark} "))
    return t


def main(args):
    sets = load()
    if args[:1] == ["show"]:
        for k, v in EVERY.items():
            p = next(p for p in sets if GROUP[p.split] == v.use)
            print(f"{v.use:8s} {k:20s}", show(sentence(p, k, "side", 0)))
            print(" " * 29, show(sentence(p, k, "nested", 0)))
        return 0
    fine = True
    for name, kinds in (("as first written", KINDS), ("as amended", PANEL), ("with five held-out kinds", FIVE)):
        bad, r = problems(sets, kinds), report(sets, kinds)
        print(name, {k: v for k, v in r.items() if k != "balance"}, *bad, sep="\n")
        for k, v in r["balance"].items():
            print(f"{' / '.join(k):38s} names and places {v[0]:.3f} | with the shape {v[1]:.3f}")
        exact = all(v == (0.5, 1.0) for v in r["balance"].values())
        print("rules broken:", len(bad), "| exactly one half everywhere:", exact)
        fine &= exact and not bad and r["unique"] == sum(r["sentences"].values())
    return 0 if fine else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
