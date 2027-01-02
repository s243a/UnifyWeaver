# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""The locked test's plan: who trains, who picks the epoch, who is scored, and every rule.

Design doc, B7 and D8. Everything here is fixed from sentences, marks and reviews. No
state and no score enters, and no BERT model under test has read a test sentence.

    train, pick   the 108 development families. Per word, the first by hash picks the
                  epoch and the others train. The locked test has no folds
    main          the 48 test families. H1 is decided on these alone
    side          the 14 awkward families: counts in a file of their own, no claim
    excluded      the other 50 candidates: 47 held for a later test, and 3 that failed for
                  another reason. guard() and unread() refuse them wherever a family is
                  read, trained on, exported or reported

    python3 locked_plan.py            # check the committed plan
    python3 locked_plan.py --write    # write it, and print the digests to pin
"""

from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import dev_pool as P  # noqa: E402
import dev_review as R  # noqa: E402
import locked_pool as T  # noqa: E402
import locked_review as L  # noqa: E402
import locked_set as S  # noqa: E402
import masking as M  # noqa: E402
import pool_plan as Pl  # noqa: E402
import words as W  # noqa: E402

PLAN = HERE / "results" / "locked_run_plan_v1.json"
H1 = HERE / "results" / "locked_h1_manifest_v1.json"
SET_SHA = "f226b394a916c73782637d5b15c4cf7e2a491ebc372d99bd354d5987feecbe37"
PLAN_SHA = "21d9c233d53e71f384f1a5e0fc7ac55f5f82403b0f915f5838431902d38e8d98"
H1_FILE_SHA = "5e708787ae9425d1c3f57c5795496fc1fb130c65d5b3fe1f4f07aaf9c0e95feb"

DELTA = 0.05                 # John, 2026-12-25, before any development score existed
LAYERS, N_LAYERS = tuple(range(1, 13)), 13
SEEDS, MASK_SEED = (0, 1, 2), 0
BANK, OTHER_BANK, DRAWS = Pl.BANK, Pl.OTHER_BANK, Pl.DRAWS
TAU, LR, LIMIT, PATIENCE, RATE = Pl.TAU, Pl.LR, Pl.LIMIT, Pl.PATIENCE, M.RATE
SIDE_CELLS = (("C1", None), ("C2", None), ("C3", RATE), ("C4", RATE), ("C5", None))


@dataclass(frozen=True)
class Arm:
    kind: str = "halfway"           # the dictionary
    mixture: tuple = tuple(M.MIXTURE.items())
    doubt: bool = False             # even odds where a pair is one input
    word_loss: bool = True


ARMS = {"intact": Arm(mixture=tuple(M.INTACT.items())), "mixed": Arm(),
        "uniform": Arm(doubt=True),
        "free_shared": Arm(kind="free_shared"), "free_per_layer": Arm(kind="free_per_layer"),
        "rotation": Arm(kind="rotation_free"), "rotation_no_word_loss": Arm(kind="rotation_free", word_loss=False)}
MAIN_ARMS = ("intact", "mixed")

# Written down before any state. locked_run.py computes exactly these.
WORD_FLOOR, WORD_DROP = 0.90, 0.05
RULES = {
    "H1": "The only confirmatory test, on the 48 main families. Joint accuracy, mean over layers 1 to 12, three seeds averaged "
          "within a sentence, then masks, sentences, C3 to C5 with equal weight, families with equal weight. Mixed minus intact, "
          "paired by family, 10,000 bootstrap draws. Supported only if the lower 95% bound is above -delta on whole sentences AND "
          "above 0 on partly masked ones with a marked clue left. A bound that differs from its limit only by rounding doesn't exceed it. A miss is no evidence that there is no smaller effect",
    "H1 not decided": "All fits are trained before any test sentence is scored. If any of H1's six is still improving at the epoch limit, "
                      "the run ends there: H1 is not decided, and no test score of any fit is computed, saved or looked at. That does not allow "
                      "another attempt with other settings",
    "H2": "Mixed arm, sense given the word, whole sentences, three seeds. Layer 0 is one half by construction, so only this can fail: "
          "the mean of layers 7 to 12 minus the mean of layers 1 to 6 has a lower 95% bound above 0, and the last layer's mean is "
          "below that of some earlier layer",
    "H3": f"Mixed arm, word identity of the sense words, whole sentences, three seeds. The mean is at least {WORD_FLOOR} at every layer, "
          f"0 included, and never falls by more than {WORD_DROP} from one layer to the next",
    "H4": "Seed 0. It fails if, for either free-key dictionary and either half of H1, joint accuracy is above the halfway dictionary's at "
          "7 or more of layers 1 to 12, by the lower edge of a 95% band over those layers. If it holds, the free dictionaries did not meet "
          "that criterion. It does not say that the dictionaries are equivalent",
    "H5": "Seed 0. With the word loss, fewer than half of the anchored entries are at or past their anchor. Without it, more than half are. "
          "And word identity on whole sentences, mean over layers 1 to 12, is higher with it: lower 95% bound above 0. "
          "The arm without the word loss picks its epoch on the sense loss alone",
    "H6": "Not tested here. It needs words chosen for a wide spread of angles, and these were not",
    "H7": "Seed 0, main families with every differing WordPiece hidden, which no arm was taught. The mean log loss of the pair minus log 2, "
          "mean over layers 1 to 12, is lower for the even-odds arm than for the mixed arm: upper 95% bound below 0. "
          "C6 is what that arm was taught, so it is shown beside it and decides nothing",
    "projection": "Mixed arm, sense given the word, three seeds, against each layer's raw states and one training centroid per sense, made from "
                  "the same training masks with the same expected weights. The projection reads more only if the lower 95% bound of the "
                  "difference, mean over layers 1 to 12, is above 0 in both halves of H1",
    "secondary": "H2 to H7 and the projection are secondary. Each has its own interval and no correction for their number, and none can rescue H1. "
                 "They are exploratory: one-seed comparisons and unadjusted intervals can't establish that one method is better in general. "
                 "One whose fits did not settle is not decided, and those fits are not scored. The hypotheses are older than the development run; the exact rules and "
                 "numbers for H2 to H5, H7 and the projection were written after it, and before any test sentence was read by BERT",
    "stops": "Before the receipt: another model, tokenizer, set, plan or H1 manifest than the pinned ones, or a dictionary entry below 0.9 "
             "under the temperature rule. After it: any changed fact, a missing or repeated score, or two answers to one input. A stop is reported "
             "and comes back to John. Nothing is changed to get past it",
    "side": "The awkward families: the main arms' fitted models and mask rules, counts only, beside the main families of the same seven words. "
            "Flagged sentences apart from their partners. No interval, test, tuning or cause, and nothing of it in H1 or the main file",
}


@dataclass(frozen=True)
class Fit:
    arm: str
    seed: int
    fold = 0          # one split of roles; pool_plan's functions ask for it
    words = None

    @property
    def name(self):
        return f"{self.arm}-s{self.seed}"


def fits():
    return [Fit(a, s) for s in SEEDS for a in MAIN_ARMS] + [Fit(a, SEEDS[0]) for a in ARMS if a not in MAIN_ARMS]


def file_sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# --- what may be read ---------------------------------------------------------------


@lru_cache(maxsize=1)
def the_set():
    """(main families, awkward families, excluded names), only through the pinned file,
    its rebuild from both reviews, and locked_set.manifest()."""
    if file_sha(S.OUT) != SET_SHA:
        raise ValueError("this is not the pinned set of families")
    main, held, odd = S.load_set()
    ok = S.manifest([f.fid for f in main], [f.fid for f in odd])
    by = {f.fid: f for f in T.load()}
    out = frozenset(by) - set(ok["main"]) - set(ok["awkward"])
    if not set(held) <= out:
        raise ValueError("a held family is not excluded")
    return tuple(by[f] for f in ok["main"]), tuple(by[f] for f in ok["awkward"]), out


def guard(fids, *only):
    """fids, refused if one is excluded, or has a role outside `only` when given."""
    main, odd, out = the_set()
    fids = list(fids)
    if bad := sorted(out & set(fids)):
        raise ValueError(f"excluded families must stay unread: {bad[:3]}")
    if only and (bad := sorted({f for f in fids if build().role[0].get(f) not in only})):
        raise ValueError(f"families with another role than {only}: {bad[:3]}")
    return fids


def unread(man, vocab=None):
    """No excluded sentence among the encoded inputs, by name or by its WordPieces. An
    input matches a sentence if everything it shows is that sentence's. The one exception
    is an input that shows no context at all, C6: the target alone, at its place, is the
    same input for every sentence of that length. One visible piece of context is enough
    to match."""
    guard(man["parts"])
    if len(man["positions"]) != len(man["sequences"]):
        raise ValueError("every input needs its target's position")
    out = the_set()[2]
    v = P.vocabulary() if vocab is None else vocab
    by_len = {}
    for s, p in zip(man["sequences"], man["positions"]):
        context = any(t != v["[MASK]"] for i, t in enumerate(s) if i not in (0, p, len(s) - 1))
        if context:
            by_len.setdefault(len(s), []).append(s)
    by_len = {n: np.array(x) for n, x in by_len.items()}
    for f in T.load():
        if f.fid not in out:
            continue
        for r in (*f.rows, f.neighbour):
            ids = np.array([v["[CLS]"], *P.ids(r, v), v["[SEP]"]])
            A = by_len.get(len(ids))
            if A is None:
                continue
            if np.any(np.all((A == ids) | (A == v["[MASK]"]), axis=1)):
                raise ValueError(f"{r.rid}: an excluded sentence is among the inputs")
    return man


# --- the plan -----------------------------------------------------------------------


def roles(families):
    """{fid: "pick" or "train"} for the development families."""
    out = {}
    for w in sorted({f.word for f in families}):
        mine = sorted((f.fid for f in families if f.word == w), key=lambda x: Pl.order("locked pick", x))
        if len(mine) < 4:
            raise ValueError(f"{w}: too few families to train on")
        out.update({x: "train" if i else "pick" for i, x in enumerate(mine)})
    return out


@lru_cache(maxsize=1)
def build():
    keep = set(Pl.receipt()["families"])
    dev = [f for f in P.load() if f.fid in keep]
    main, odd, out = the_set()
    fams = [*dev, *main, *odd]
    if len({f.fid for f in fams}) != len(fams) or out & {f.fid for f in fams}:
        raise ValueError("a family twice, or an excluded one")
    role = roles(dev) | {f.fid: "score" for f in main} | {f.fid: "side" for f in odd}
    old = [R.load_reviews(n)["blank"] for n in R.REVIEWERS]
    pool = T.load()
    new = [L.load_reviews(n, pool)["blank"] for n in R.REVIEWERS]
    c2 = lambda r: replace(r, admissible=Pl.admissible(r, old if role[r.family] in ("train", "pick") else new))  # noqa: E731
    sense = [c2(r) for f in fams for r in f.rows]
    near = [c2(f.neighbour) for f in (*dev, *main)]
    of = lambda rows, *who: [r for r in rows if role[r.family] in who]  # noqa: E731
    by_word = Pl.plain_rows([*dev, *main])
    tr, sc, _ = Pl.plain_use(by_word, role)
    plain = sorted({r.rid: r for r in (*tr, *sc)}.values(), key=lambda r: r.rid)
    pieces = {r.rid: P.pieces(r) for r in (*sense, *near, *plain)}
    pc = lambda rows: [pieces[r.rid] for r in rows]  # noqa: E731
    banks = {r.rid: M.bank(r, pieces[r.rid], MASK_SEED, BANK, by_family=True) for r in of([*sense, *near], "train")}
    banks.update({r.rid: {c: v for c, v in M.bank(r, pieces[r.rid], MASK_SEED, OTHER_BANK).items() if c != "C2"} for r in tr})
    pr = of([*sense, *near], "pick")
    pick = {0: M.selection_blocks(pr, pc(pr), MASK_SEED, n_draws=DRAWS, by_family=True)}

    fixed = lambda rows, rates: M.fixed_tests(rows, pc(rows), MASK_SEED, DRAWS, rates, by_family=True)  # noqa: E731
    ms, side = of(sense, "score"), of(sense, "side")
    tests = fixed(ms, M.TEST_RATES)
    place = {f.fid: i for i, f in enumerate(pool)}            # the set's file counted its masks in the pool's order
    want = json.loads(S.OUT.read_text())["masks_main"]["test_masks_sha256"]
    if P.mask_digest({c: sorted(ts, key=lambda x: place[x.row.family]) for c, ts in tests.items()}) != want:
        raise ValueError("the scoring masks are not the ones that made these families eligible")
    by = {f.fid: f for f in fams}
    tests[("differing", None)] = [M.Test(r, Pl.Designed(r.rid, "differing", P.differing(by[r.family]), True, False, False), None, 0)
                                  for r in ms]
    nt, st = fixed(of(near, "score"), (RATE,)), fixed(side, (RATE,))
    score = {"sense": tests, "near": {k: v for k, v in nt.items() if k[0] in ("C1", "C3", "C4", "C5")},
             "plain": {("C1", None): M.fixed_tests(sc, pc(sc), MASK_SEED, 1, (RATE,))[("C1", None)]},
             "side": {k: st[k] for k in SIDE_CELLS}}
    P.designed_pairs([f for f in fams if role[f.fid] in ("train", "score")])
    two = {"C6": {}, "differing": {}}
    for r in of(sense, "train"):
        two["C6"].setdefault(r.family, []).append(banks[r.rid]["C6"][0].key)
    for c in two:
        for x in tests[(c, None)]:
            two[c].setdefault(x.row.family, []).append(x.mask.key)
    pairs = {c: [tuple(v) for _, v in sorted(d.items())] for c, d in two.items()}
    others = [w for w in W.OTHER_WORDS if Pl.one_piece(w)] + [*R.WORD_LIST, *(r.word for r in near), *by_word]
    return Pl.Plan(fams, sense, near, plain, pieces, banks, pick, score, pairs,
                   tuple(dict.fromkeys(w for w in others if w not in P.SENSES)), [role])


def training(plan):
    rows, able = Pl.training(plan, Fit("mixed", 0))
    guard({r.family for r in rows}, "train")
    return rows, able


def h1_manifest(plan):
    m = M.h1_manifest(plan.score["sense"], delta=DELTA, layers=LAYERS, n_layers=N_LAYERS)
    main = [f.fid for f in the_set()[0]]
    if m["ineligible"] or m["families"] != sorted(main):
        raise ValueError("H1 is not on exactly the 48 main families")
    return m


def h1_file(plan):
    """Every sentence, mask, family, layer and weight of H1, and delta, in one file."""
    return {"format": "layerwise_locked_h1/1", "h1": h1_manifest(plan),
            "sentences": {r.rid: r.text for r in plan.sense if plan.role[0][r.family] == "score"}}


def h1_sha():
    """H1's digest from the pinned file, not from the manifest that a run holds."""
    if file_sha(H1) != H1_FILE_SHA:
        raise ValueError("H1's manifest is not the pinned one")
    return json.loads(H1.read_text())["h1"]["sha256"]


def describe(plan, man):
    role, out = plan.role[0], the_set()[2]
    rows, able = training(plan)
    named = lambda x: sorted(f for f, r in role.items() if r == x)  # noqa: E731
    sp = lambda who: [r for r in plan.sense if role[r.family] == who]  # noqa: E731
    exp = {a: Pl.exposure(plan, Fit(a, 0)) for a in MAIN_ARMS}
    words = sorted({x.row.word for x in plan.score["plain"]["C1", None]})
    kinds = {a: Counter(Pl.word_class(w, e) for w in words) for a, e in exp.items()}
    return {
        "format": "layerwise_locked_plan/1", "delta": DELTA, "rules": RULES,
        "pins": {"set_sha256": file_sha(S.OUT), "development_freeze_sha256": file_sha(Pl.FREEZE), "h1_file_sha256": file_sha(H1)},
        "settings": {"tau": TAU, "lr": LR, "limit": LIMIT, "patience": PATIENCE, "seeds": list(SEEDS), "mask_seed": MASK_SEED,
                     "bank": BANK, "bank_other_words": OTHER_BANK, "draws": DRAWS, "cap": Pl.CAP, "rate": RATE,
                     "test_rates": list(M.TEST_RATES), "mixture": M.MIXTURE, "layers": list(LAYERS), "n_layers": N_LAYERS,
                     "admissible": {"smallest_overlap": Pl.AGREE, "largest_set": Pl.MOST}},
        "fits": {f.name: {"dictionary": ARMS[f.arm].kind, "mixture": dict(ARMS[f.arm].mixture), "even_odds": ARMS[f.arm].doubt,
                          "word_loss": ARMS[f.arm].word_loss, "seed": f.seed} for f in fits()},
        "families": {"train": named("train"), "pick": named("pick"), "main": [f.fid for f in the_set()[0]],
                     "side": [f.fid for f in the_set()[1]], "excluded": sorted(out)},
        "rows": {"sense": {w: len(sp(w)) for w in ("train", "pick", "score", "side")}, "training": len(rows),
                 "neighbour_scored": len(plan.score["near"]["C1", None]), "other_scored": len(plan.score["plain"]["C1", None])},
        "other_words": {"trained": len(able), "scored_by_exposure": {a: {c: n[c] for c in Pl.CLASSES} for a, n in kinds.items()}},
        "c2_set": {w: sum(r.admissible is not None for r in sp(w)) for w in ("train", "score", "side")},
        "dictionary": {"other_words": len(plan.others), "sha256": Pl.sha(list(plan.others))},
        "rows_sha256": Pl.sha([[r.rid, r.words, r.target, r.sense, r.clue_sets, r.phrases, r.admissible]
                               for r in (*plan.sense, *plan.near, *plan.plain)]),
        "banks_sha256": Pl.sha({rid: {c: [list(m.hidden) for m in v] for c, v in b.items()} for rid, b in plan.banks.items()}),
        "picking_sha256": Pl.sha([[w, Pl.masks_sha(ts)] for w, ts in plan.pick[0]]),
        "scoring_sha256": {f"{k}/{c}@{q}": Pl.masks_sha(ts) for k, cells in plan.score.items() for (c, q), ts in cells.items()},
        "identical_pairs": {k: len(v) for k, v in plan.pairs.items()},
        "inputs": {"variants": len(man["keys"]), "distinct": man["distinct_inputs"],
                   "context_free_in_several_families": man["context_free_in_several_parts"], "sha256": man["sha256"]},
    }


def manifest(plan, tok=None):
    return unread(Pl.manifest(plan, tok or Pl.ListedTokenizer()))


def locked(tok=None):
    """-> (plan, input manifest, H1 manifest), refused unless every digest is the pinned one."""
    if file_sha(H1) != H1_FILE_SHA or file_sha(PLAN) != PLAN_SHA:
        raise ValueError("this is not the pinned plan")
    plan = build()
    h1 = h1_file(plan)
    if json.loads(json.dumps(h1)) != json.loads(H1.read_text()):
        raise ValueError("H1's manifest is not the pinned one")
    man = manifest(plan, tok)
    if json.loads(json.dumps(describe(plan, man))) != json.loads(PLAN.read_text()):
        raise ValueError("this is not the pinned plan")
    return plan, man, h1["h1"]


if __name__ == "__main__":
    if sys.argv[1:] == ["--write"]:
        p = build()
        H1.write_text(json.dumps(h1_file(p), sort_keys=True) + "\n")
        PLAN.write_text(json.dumps(describe(p, manifest(p)), indent=1, sort_keys=True) + "\n")
        print("SET_SHA", file_sha(S.OUT), "\nPLAN_SHA", file_sha(PLAN), "\nH1_FILE_SHA", file_sha(H1))
    elif sys.argv[1:]:
        raise SystemExit(__doc__)
    else:
        locked()
        print("the plan is the pinned one")
