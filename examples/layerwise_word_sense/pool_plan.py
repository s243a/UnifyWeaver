# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Everything about the development run (step 5b) that is fixed before any state.

docs/proposals/LAYERWISE_WORD_SENSE_PROJECTIONS.md D5. From the frozen pool, the two
reviews and the tokenizer's word list alone, this builds

  folds       four, over whole families. Each scores one group, takes the first
              family of the next group (per word) to pick the epoch, trains on the rest
  rows        the two sense sentences and the neighbour sentence of every family, and
              up to CAP rows per fold for every other one-WordPiece word in them
  C2 words    which words may fill a hidden target (admissible())
  masks       three separate sets: training banks, epoch-picking, scoring
  pairs       inputs that are identical for both senses, checked on the encoded input
  words       which other words each fit trains, and which it only sees or never sees
  fits        FITS: every arm, fold, seed and word count
  inputs      the encoded sentence and target position of every variant

Two digests are written here by hand once the plan is settled. Any change to a
sentence, label, mask, fold or rule changes them, and the run refuses to start.

    python3 examples/layerwise_word_sense/pool_plan.py            # check against the pins
    python3 examples/layerwise_word_sense/pool_plan.py --write    # after a deliberate change
"""

from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter
from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import dev_pool as P  # noqa: E402
import dev_review as R  # noqa: E402
import export_layers as X  # noqa: E402
import masking as M  # noqa: E402
import words as W  # noqa: E402

FREEZE = HERE / "results" / "dev_pool_freeze_v1.json"
PLAN = HERE / "results" / "dev_run_plan_v1.json"
FREEZE_SHA = "11eda11e065f8e7965b2255f22100ab64506354accced8b3df1ee5bd122942aa"
PLAN_SHA = "9dab93e0bbcc0a5372811ae0731884603a06b301a308dcece1d691b5d3f38d7b"

FOLDS, SEEDS, MASK_SEED = 4, (0, 1, 2), 0
BANK, OTHER_BANK, DRAWS, CAP = 8, 2, 4, 2
TAU, LR = 0.025, 0.05
# "Up to 1,000 epochs, stop after 100 without improvement, and if the best epoch falls
# in the last 100, raise the limit once, to 2,000, for both arms." A fit that is still
# running at 1,000 had its best epoch in the last 100, or it would have stopped. So the
# rule is the same as a limit of 2,000 with the same patience, and it treats all arms alike.
FIRST_LIMIT, LIMIT, PATIENCE = 1000, 2000, 100
AGREE, MOST = 0.5, 8         # admissible(): smallest overlap of the two lists, largest set
CURVE, RANK = (50, 100, 200, None), 64
ARMS = {"intact": (M.INTACT, False), "mixed": (M.MIXTURE, False), "uniform": (M.MIXTURE, True)}
RATE = M.RATE


def order(*key):
    return hashlib.sha256("|".join(key).encode()).hexdigest()


def sha(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True).encode()).hexdigest()


@dataclass(frozen=True)
class Fit:
    arm: str
    fold: int
    seed: int
    words: int | None = None      # how many other words are trained; None: all
    rank: int | None = None

    @property
    def name(self):
        return f"{self.arm}-f{self.fold}-s{self.seed}" + (f"-w{self.words}" if self.words else "") + \
            (f"-r{self.rank}" if self.rank else "")


def fits():
    main = [Fit(a, f, s) for s in SEEDS for f in range(FOLDS) for a in ("intact", "mixed")]
    doubt = [Fit("uniform", f, SEEDS[0]) for f in range(FOLDS)]
    # The full projection with every word is already in the main fits.
    curve = [Fit("mixed", 0, SEEDS[0], n, r) for r in (None, RANK) for n in CURVE if n or r]
    return main + doubt + curve


def receipt():
    """The frozen pool, rebuilt from the sentences and both reviews."""
    z = json.loads(json.dumps(R.freeze(list(R.REVIEWERS))))
    if z != json.loads(FREEZE.read_text()):
        raise ValueError("the reviews no longer give the committed freeze")
    if not z["go_on"]:
        raise ValueError("the pool did not meet its limits")
    return z


def groups(families):
    """{fid: group}: a word's families in the order of a hash of their ids, dealt in turn."""
    out = {}
    for w in sorted({f.word for f in families}):
        for i, fid in enumerate(sorted((f.fid for f in families if f.word == w), key=lambda x: order("fold", x))):
            out[fid] = i % FOLDS
    return out


def roles(families, fold):
    """{fid: "score", "pick" or "train"}"""
    g, out = groups(families), {}
    for w in sorted({f.word for f in families}):
        mine = sorted((f.fid for f in families if f.word == w), key=lambda x: order("fold", x))
        nxt = [x for x in mine if g[x] == (fold + 1) % FOLDS]
        if len(mine) < FOLDS:
            raise ValueError(f"{w}: fewer families than folds")
        for x in mine:
            out[x] = "score" if g[x] == fold else "pick" if x == nxt[0] else "train"
    return out


def admissible(row, blanks):
    """The words that may fill the hidden target, for C2's word loss, or None (off).
    On only if both reviewers list the original word, their lists overlap enough, and
    what they share is not "almost anything"."""
    i = R.item_id("blank", R.show(row, target=False))
    a, b = (set(x[i]["fits"]) for x in blanks)
    both = a & b
    if row.word not in both or len(both) / len(a | b) < AGREE or len(both) > MOST:
        return None
    return tuple(sorted(both))


def one_piece(w):
    return w.isalpha() and len(P.wordpiece(w, P.vocabulary())) == 1


def held_out(w):
    """One other word in five is never trained as a target, in any fold."""
    return int(order("held out", w)[:8], 16) % 5 == 0


@dataclass
class Plan:
    families: list
    sense: list
    near: list
    plain: list
    pieces: dict
    banks: dict
    pick: dict                 # fold -> [(weight, [Test])]
    score: dict                # {"sense" | "near" | "plain": {(condition, rate): [Test]}}
    pairs: dict                # kind -> [(key, key)]
    others: tuple              # every plain dictionary word
    role: list = field(default_factory=list)

    @property
    def row(self):
        return {r.rid: r for r in (*self.sense, *self.near, *self.plain)}


class Designed(M.Masked):
    """Every differing WordPiece hidden: made on purpose, never drawn by the mixture."""


def plain_rows(families):
    """Every other word with one WordPiece, once in its sentence: one row per family,
    in the sense sentence that comes first by hash. -> {word: [Row]} by hash"""
    out = {}
    for f in families:
        found = {}
        for r in f.rows:
            for i, w in enumerate(r.words):
                if i != r.target and w not in P.SENSES and r.words.count(w) == 1 and one_piece(w):
                    found.setdefault(w, []).append((order(r.rid, w), r, i))
        for w, at in found.items():
            _, r, i = min(at, key=lambda x: x[0])
            out.setdefault(w, []).append(M.check_row(M.Row(f"{r.rid}@{i}", r.words, i, w, None, f.fid, (), r.phrases)))
    return {w: sorted(rs, key=lambda r: order("plain", r.rid)) for w, rs in sorted(out.items())}


def plain_use(by_word, role, limit=None):
    """-> (training rows, scoring rows, trained words, words in training sentences)"""
    train, score, able = [], [], []
    for w, rs in by_word.items():
        tr = [r for r in rs if role[r.family] == "train"][:CAP]
        score += [r for r in rs if role[r.family] == "score"][:CAP]
        if tr and not held_out(w):
            able.append((order("curve", w), w, tr))
    able.sort(key=lambda x: x[0])
    for _, w, tr in able[:limit]:
        train += tr
    return train, score, {w for _, w, _ in able[:limit]}


CLASSES = ("trained", "neighbour target", "only in a C2 set", "seen, never a target", "never seen")


def exposure(plan, fit):
    """Every way in which a word gets a positive word loss in this fit: as another
    word that is trained, as a neighbour sentence's target, or inside the admissible
    set of a hidden target. Being held out covers the first way only."""
    rows, able = training(plan, fit)
    c2 = ARMS[fit.arm][0].get("C2", 0) > 0
    return {"trained": able, "neighbour target": {r.word for r in rows if r.sense is None and "@" not in r.rid},
            "only in a C2 set": {w for r in rows if c2 and r.admissible for w in r.admissible} - set(P.SENSES),
            "seen, never a target": seen(plan.families, plan.role[fit.fold])}


def word_class(w, exp):
    """The first of CLASSES that applies."""
    return next((c for c in CLASSES[:-1] if w in exp[c]), CLASSES[-1])


def seen(families, role):
    return {w for f in families if role[f.fid] == "train" for r in (*f.rows, f.neighbour) for w in r.words}


@lru_cache(maxsize=1)
def build():
    z = receipt()
    keep = set(z["families"])
    fams = [f for f in P.load() if f.fid in keep]
    blanks = [R.load_reviews(n)["blank"] for n in R.REVIEWERS]
    sense = [replace(r, admissible=admissible(r, blanks)) for f in fams for r in f.rows]
    near = []
    for f in fams:
        n = f.neighbour
        near.append(replace(n, admissible=admissible(n, blanks)))
    role = [roles(fams, k) for k in range(FOLDS)]
    by_word = plain_rows(fams)
    used, taught = {}, set()
    for k in range(FOLDS):
        tr, sc, _ = plain_use(by_word, role[k])
        used.update({r.rid: r for r in (*tr, *sc)})
        taught |= {r.rid for r in tr}
    plain = [used[i] for i in sorted(used)]
    pieces = {r.rid: P.pieces(r) for r in (*sense, *near, *plain)}
    pc = lambda rows: [pieces[r.rid] for r in rows]  # noqa: E731
    banks = {r.rid: M.bank(r, pieces[r.rid], MASK_SEED, BANK, by_family=True) for r in (*sense, *near)}
    # Other words: a smaller bank, only where they are trained, and never hidden,
    # because no reviewer listed what else could stand there.
    banks.update({r.rid: {c: v for c, v in M.bank(r, pieces[r.rid], MASK_SEED, OTHER_BANK).items() if c != "C2"}
                  for r in plain if r.rid in taught})
    pick = {}
    for k in range(FOLDS):
        rows = [r for r in (*sense, *near) if role[k][r.family] == "pick"]
        pick[k] = M.selection_blocks(rows, pc(rows), MASK_SEED, n_draws=DRAWS, by_family=True)
    tests = M.fixed_tests(sense, pc(sense), MASK_SEED, DRAWS, by_family=True)
    if P.mask_digest(tests) != z["masks"]["test_masks_sha256"]:
        raise ValueError("the scoring masks are not the frozen ones")
    by = {f.fid: f for f in fams}
    tests[("differing", None)] = [M.Test(r, Designed(r.rid, "differing", P.differing(by[r.family]), True, False, False),
                                         None, 0) for r in sense]
    nt = M.fixed_tests(near, pc(near), MASK_SEED, DRAWS, (RATE,), by_family=True)
    score = {"sense": tests,
             "near": {k: v for k, v in nt.items() if k[0] in ("C1", "C3", "C4", "C5")},
             "plain": {("C1", None): M.fixed_tests(plain, pc(plain), MASK_SEED, 1, (RATE,))[("C1", None)]}}
    pairs = {}
    for c in ("C6", "differing"):
        two = {}
        for x in tests[(c, None)]:
            two.setdefault(x.row.family, []).append(x.mask.key)
        pairs[c] = [tuple(v) for _, v in sorted(two.items())]
    P.designed_pairs(fams)
    others = [w for w in W.OTHER_WORDS if one_piece(w)]
    others += [w for w in (*R.WORD_LIST, *(r.word for r in near), *by_word) if w not in others]
    return Plan(fams, sense, near, plain, pieces, banks, pick, score, pairs,
                tuple(dict.fromkeys(w for w in others if w not in P.SENSES)), role)


def training(plan, fit):
    """-> (rows of this fit's training sentences, its trained other words)"""
    role = plan.role[fit.fold]
    tr, _, able = plain_use(plain_rows(plan.families), role, fit.words)
    return [r for r in (*plan.sense, *plan.near) if role[r.family] == "train"] + tr, able


def scoring(plan, fold):
    """{(kind, condition, rate): [Test]} of the families that this fold scores."""
    role = plan.role[fold]
    return {(kind, *c): [x for x in ts if role[x.row.family] == "score"]
            for kind, cells in plan.score.items() for c, ts in cells.items()}


def every_key(plan):
    ms = [m for b in plan.banks.values() for v in b.values() for m in v]
    ms += [x.mask for bl in plan.pick.values() for _, ts in bl for x in ts]
    ms += [x.mask for cells in plan.score.values() for ts in cells.values() for x in ts]
    return M.variants(ms)


class ListedTokenizer:
    """The committed word list with the greedy WordPiece rule, under the names that
    export_layers uses. The real tokenizer must give the same manifest on the PC."""

    def __init__(self):
        self.v = P.vocabulary()
        for n in ("cls", "sep", "mask", "unk", "pad"):
            setattr(self, f"{n}_token_id", self.v[f"[{n.upper()}]"])

    def tokenize(self, w):
        return P.wordpiece(w, self.v)

    def convert_tokens_to_ids(self, t):
        return self.v[t] if isinstance(t, str) else [self.v[x] for x in t]

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [i for w in text.split() for i in self.convert_tokens_to_ids(self.tokenize(w))]}


def manifest(plan, tok):
    """The encoded inputs. A part is a family, so no encoded sentence can be in two
    families, and with them in two roles of a fold."""
    rows = [*plan.sense, *plan.near, *plan.plain]
    for r in rows:
        if tuple(X.tokenize(tok, r)[1]) != tuple(plan.pieces[r.rid]):
            raise ValueError(f"{r.rid}: the tokenizer splits it differently")
    return X.manifest(tok, rows, {r.rid: r.family for r in rows}, every_key(plan),
                      identical=[p for v in plan.pairs.values() for p in v])


def h1_cells(plan):
    """The locked H1 rule's manifest without delta, on the pool. Development only."""
    m = M.h1_manifest(plan.score["sense"], delta=0.5, layers=range(1, 13), n_layers=13)
    return {k: m[k] for k in ("families", "ineligible", "cells", "weights", "layers", "rate")}


def masks_sha(tests):
    return sha([[list(x.key), list(x.mask.hidden)] for x in tests])


def describe(plan, man):
    """The plan as written down: rules, lists and digests."""
    short = {c: Counter(len(b[c]) for b in plan.banks.values()) for c in ("C3", "C4")}
    sp = [r.rid for r in (*plan.sense, *plan.near)]
    bank_keys = {rid: {m.hidden for v in plan.banks[rid].values() for m in v if m.condition in ("C3", "C4")} for rid in sp}
    same = lambda tests: sum(x.mask.hidden in bank_keys[x.row.rid] for x in tests if x.mask.condition in ("C3", "C4"))  # noqa: E731
    pick = [x for bl in plan.pick.values() for _, ts in bl for x in ts]
    at_rate = [x for k in ("sense", "near") for c in ("C3", "C4") for x in plan.score[k][(c, RATE)]]
    h1 = h1_cells(plan)
    if h1["ineligible"]:
        raise ValueError("a kept family is not eligible")
    fold = []
    for k in range(FOLDS):
        role = plan.role[k]
        tr, sc, able = plain_use(plain_rows(plan.families), role)
        exp = {a: exposure(plan, Fit(a, k, SEEDS[0])) for a in ("intact", "mixed")}
        words = sorted({r.word for r in sc})
        kinds = {a: Counter(word_class(w, e) for w in words) for a, e in exp.items()}
        fold.append({"families": {n: sorted(f for f, x in role.items() if x == n) for n in ("score", "pick", "train")},
                     "other_words": {"trained": len(able), "training_rows": len(tr), "scoring_rows": len(sc),
                                     "scored_by_exposure": {a: {c: n[c] for c in CLASSES} for a, n in kinds.items()},
                                     "held_out_but_in_a_c2_set": sum(held_out(w) for w in exp["mixed"]["only in a C2 set"])},
                     "trained_sha256": sha(sorted(able))})
    curve = {str(n or "all"): len(training(plan, Fit("mixed", 0, SEEDS[0], n))[1]) for n in CURVE}
    return {
        "format": "layerwise_dev_plan/1", "development_only": True,
        "freeze_sha256": hashlib.sha256(FREEZE.read_bytes()).hexdigest(),
        "settings": {"tau": TAU, "lr": LR, "limit": LIMIT, "first_limit": FIRST_LIMIT, "patience": PATIENCE,
                     "seeds": list(SEEDS), "mask_seed": MASK_SEED, "bank": BANK, "bank_other_words": OTHER_BANK, "draws": DRAWS, "cap": CAP,
                     "rate": RATE, "test_rates": list(M.TEST_RATES), "mixture": M.MIXTURE,
                     "selection": "half C1, half C3 to C5 with a clue left, sense and neighbour rows",
                     "admissible": {"smallest_overlap": AGREE, "largest_set": MOST}, "rank": RANK,
                     "held_out_other_words": "one in five, by hash"},
        "fits": [f.name for f in fits()],
        "folds": fold, "curve_words": curve,
        "rows": {"sense": len(plan.sense), "neighbour": len(plan.near), "other": len(plan.plain)},
        "rows_sha256": sha([[r.rid, r.words, r.target, r.sense, r.clue_sets, r.phrases, r.admissible]
                            for r in (*plan.sense, *plan.near, *plan.plain)]),
        "c2_word_loss_on": {"sense": sum(r.admissible is not None for r in plan.sense),
                            "neighbour": sum(r.admissible is not None for r in plan.near)},
        "dictionary": {"other_words": len(plan.others), "sha256": sha(list(plan.others))},
        "banks": {"sha256": sha({rid: {c: [list(m.hidden) for m in v] for c, v in b.items()}
                                 for rid, b in plan.banks.items()}),
                  "masks_per_row": {c: {str(k): n for k, n in sorted(v.items())} for c, v in short.items()},
                  "picking_masks_also_in_the_rows_bank": [same(pick), sum(x.mask.condition in ("C3", "C4") for x in pick)],
                  "scoring_masks_also_in_the_rows_bank": [same(at_rate), len(at_rate)]},
        "picking_sha256": {str(k): sha([[w, masks_sha(ts)] for w, ts in bl]) for k, bl in plan.pick.items()},
        "scoring_sha256": {f"{k}/{c}@{q}": masks_sha(ts) for k, cells in plan.score.items() for (c, q), ts in cells.items()},
        "h1": {"families": len(h1["families"]), "weights": h1["weights"], "layers": h1["layers"], "sha256": sha(h1)},
        "identical_pairs": {k: len(v) for k, v in plan.pairs.items()},
        "inputs": {"variants": len(man["keys"]), "distinct": man["distinct_inputs"], "sha256": man["sha256"]},
    }


def locked(tok=None):
    """-> (plan, manifest), refused unless both digests are the pinned ones."""
    if hashlib.sha256(FREEZE.read_bytes()).hexdigest() != FREEZE_SHA:
        raise ValueError("this is not the pinned freeze")
    plan = build()
    man = manifest(plan, tok or ListedTokenizer())
    got = describe(plan, man)
    if json.loads(json.dumps(got)) != json.loads(PLAN.read_text()) or sha(json.loads(PLAN.read_text())) != PLAN_SHA:
        raise ValueError("this is not the pinned plan")
    return plan, man


if __name__ == "__main__":
    if sys.argv[1:] == ["--write"]:
        p = build()
        PLAN.write_text(json.dumps(describe(p, manifest(p, ListedTokenizer())), indent=1, sort_keys=True) + "\n")
        print("FREEZE_SHA", hashlib.sha256(FREEZE.read_bytes()).hexdigest())
        print("PLAN_SHA", sha(json.loads(PLAN.read_text())))
    else:
        locked()
        print("the plan is the pinned one")
