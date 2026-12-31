# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""The word-pair pilot's rules and inputs, fixed before any BERT run.

docs/proposals/WORD_PAIR_DEPTH_TEST.md, step 4. results/pair_plan_v1.json holds every
rule below, the digest of the 62 families (pair_set_v1.json) and the digest of every
encoded sentence with the places that are read. PLAN_SHA pins that file in the code.

    python3 examples/word_pair_depth/pair_plan.py            # check the plan
    python3 examples/word_pair_depth/pair_plan.py freeze     # once, refused if it exists
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import pair_pool as Q  # noqa: E402
import pair_set as S  # noqa: E402

PLAN = HERE / "results" / "pair_plan_v1.json"
PLAN_SHA = "8bdc76fb9bb533738881eaf449ca105a71d3ae48b24ff3da9f5eaad7fc2debbe"
LAYERS = 13                                     # 0 is the embedding layer
EARLY, LATE = tuple(range(1, 7)), tuple(range(7, 13))
SEEDS = (0, 1, 2)
LR, LIMIT, PATIENCE, BETTER = 0.001, 600, 40, 1e-4
NEAR = 0.10                                     # early partner and early sense may differ by this much
WINDOW = (0.65, 0.90)                           # and both must lie in here
GAIN, MIN_SD, ASK_JOHN = 0.05, 0.10, 120        # assumed true gain, smallest SD used, most families without asking
PARTS = {"known": Q.KNOWN, "new wording": Q.NEW[:4], "new shape": Q.NEW[4:]}
PRIMARY = "new wording"


@dataclass(frozen=True)
class Arm:
    task: str           # partner, role or sense
    rank: int           # numbers per projection
    ask: bool = True    # partner only: is the asker read in context (its layer) or at layer 0?
    cand: bool = True   # and the candidates?


ARMS = {"partner": Arm("partner", 32), "sense": Arm("sense", 64), "role": Arm("role", 64),
        "partner rank 64": Arm("partner", 64), "only the asker in context": Arm("partner", 32, cand=False),
        "only the candidates in context": Arm("partner", 32, ask=False)}

RULES = {
    "what": "a pilot. It fixes the size of the real test and whether its second part stays. It decides nothing about P1",
    "splits": "whole families. The scored ones are read only after every readout is trained",
    "settings": "one readout per clue setting, trained, stopped and scored within it, as the real test would be",
    "states": "every coordinate less its mean and over its SD, from the training sentences of that setting and layer",
    "partner": "asker times one projection, candidate times another, the larger dot product wins. All four people ask",
    "role": "one projection, then one two-way choice. Role isn't balanced against place, so places alone stand beside it",
    "sense": "one projection, then a two-way choice for each word",
    "training": "all sentences at once, Adam, log loss, each layer by itself and weighted alike",
    "epoch": "each layer keeps the epoch with the lowest log loss on the 8 selecting families, and stops after 40 without a "
             "new one. A new one must be lower by 0.0001",
    "one epoch for all": "a sensitivity check: the epoch with the lowest mean over the layers",
    "score": "per family: seeds averaged, then sentences within a frame, then frames alike. A tie counts one half",
    "gain": "late (layers 7 to 12) minus early (1 to 6), on new wordings of the known shapes, partner and sense on the same sentences",
    "uncertainty": "paired bootstrap over families, never over sentences",
    "layer 0": "partner and sense must be exactly one half in every scored family, setting and part, or the run stops",
    "setting": "early partner and early sense within 0.10 of each other and both from 0.65 to 0.90. The smallest gap wins, a tie "
               "goes to the nearer clue. If no setting qualifies, part 2 is exploratory and the near clue is used",
    "size": "gain 0.05, power 0.90 for each part, two-sided 95% bounds, SD = upper 80% bound of the families' SD, at least 0.10. "
            "The larger need counts. Without part 2 only part 1 counts. Above 120 goes to John",
    "surface only": "a linear readout of places, small words, marks and their order, trained on the known frames without BERT. "
                    "It gets all ten frames right, the new shapes too. So a high partner score covers these sentence "
                    "structures and nothing beyond syntax",
    "log loss": "a sensitivity check: the same gains in log loss, with one temperature per layer fitted on the selecting families",
}


def sha(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True).encode()).hexdigest()


def sentences():
    """Every sentence of the fixed set, in the pool's order."""
    return [s for f in S.families() for s in Q.sentences(f)]


def inputs(sents, encode=None):
    """-> (WordPiece ids with [CLS] and [SEP], the target's place and the four people's).
    encode: the real tokenizer's text -> ids, which must agree on every sentence."""
    vocab, seqs, at = Q.D.vocabulary(), [], []
    for s in sents:
        ps, first = Q.pieces(s, vocab)
        ids = [vocab[p] for p in ps]
        if encode is not None and list(encode(s.text)) != ids:
            raise ValueError(f"{s.id}: the tokenizer reads this sentence differently")
        seqs.append([vocab["[CLS]"], *ids, vocab["[SEP]"]])
        at.append([1 + first[i] for i in (s.target, *s.at)])
    if len(set(map(tuple, seqs))) != len(seqs):
        raise ValueError("two sentences are one input")
    return seqs, at


def fits():
    """[(name, arm, setting, seed)], in the order they are trained."""
    return [(f"{a}, {t}, seed {s}", a, t, s) for s in SEEDS for t in Q.SETTINGS for a in ARMS]


def build():
    sents = sentences()
    seqs, at = inputs(sents)
    split = {k: [s for s in sents if s.split == k] for k in Q.SPLITS}
    return {"format": "word_pair_pilot_plan/1", "rules": RULES,
            "numbers": {"layers": LAYERS, "early": EARLY, "late": LATE, "seeds": SEEDS, "lr": LR, "limit": LIMIT,
                        "patience": PATIENCE, "better": BETTER, "near": NEAR, "window": WINDOW, "gain": GAIN, "smallest_sd": MIN_SD,
                        "ask_john_above": ASK_JOHN},
            "arms": {n: vars(a) for n, a in ARMS.items()}, "parts": PARTS, "primary": PRIMARY,
            "fits": [f[0] for f in fits()],
            "set_sha256": hashlib.sha256(S.SET.read_bytes()).hexdigest(),
            "sentences": {k: len(v) for k, v in split.items()},
            "sentence_ids_sha256": sha([s.id for s in sents]),
            "inputs_sha256": sha([seqs, at]), "longest_input": max(map(len, seqs))}


def check():
    """The plan in the file, refused unless it is the pinned one and the code still builds it."""
    text = PLAN.read_text(encoding="utf-8")
    if hashlib.sha256(text.encode()).hexdigest() != PLAN_SHA:
        raise ValueError("this is not the pinned plan")
    plan = json.loads(text)
    now = json.loads(json.dumps(build()))
    wrong = sorted(k for k in {*plan, *now} if plan.get(k) != now.get(k))
    if wrong:
        raise ValueError(f"the code no longer builds the pinned plan: {', '.join(wrong)}")
    return plan


# --- the size of the real test ------------------------------------------------------


def chi2_cdf(x, k):
    """The lower regularised gamma function of (k/2, x/2), by its series."""
    a, x = k / 2, x / 2
    term = total = 1 / a
    n = a
    while term > 1e-15 * total:
        n += 1
        term *= x / n
        total += term
    return total * math.exp(a * math.log(x) - x - math.lgamma(a))


def sd_multiplier(n):
    """Upper 80% bound of an SD measured on n families, over the measured one."""
    lo, hi = 1e-9, float(n)
    for _ in range(200):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if chi2_cdf(mid, n - 1) < 0.2 else (lo, mid)
    return math.sqrt((n - 1) / lo)


def families_needed(sd, n):
    """-> the SD used and the families, for one part of P1."""
    used = max(MIN_SD, sd * sd_multiplier(n))
    return {"sd": round(sd, 5), "sd_used": round(used, 5),
            "families": math.ceil(((1.959964 + 1.281552) * used / GAIN) ** 2 - 1e-9)}


def pick_setting(early):
    """early: {setting: (partner, sense)} -> the setting and whether part 2 stays."""
    lo, hi = WINDOW
    gap = {t: abs(p - s) for t, (p, s) in early.items()}
    ok = [t for t in Q.SETTINGS if gap[t] <= NEAR + 1e-9 and all(lo - 1e-9 <= v <= hi + 1e-9 for v in early[t])]
    if not ok:
        return {"setting": Q.SETTINGS[0], "part 2": "exploratory", "qualify": []}
    best = min(ok, key=lambda t: (round(gap[t], 9), Q.SETTINGS.index(t)))
    return {"setting": best, "part 2": "confirmatory", "qualify": ok}


def main(args):
    if args == ["freeze"]:
        if PLAN.exists():
            raise SystemExit("the plan is fixed already")
        PLAN.parent.mkdir(exist_ok=True)
        PLAN.write_text(json.dumps(build(), indent=1) + "\n", encoding="utf-8")
        print("PLAN_SHA =", hashlib.sha256(PLAN.read_bytes()).hexdigest())
        return
    p = check()
    print(p["sentences"], "| readouts", len(p["fits"]), "| longest input", p["longest_input"], "| plan", PLAN_SHA[:12])


if __name__ == "__main__":
    main(sys.argv[1:])
