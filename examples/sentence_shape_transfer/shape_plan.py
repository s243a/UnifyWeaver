# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""The shape-transfer test's rules and inputs, fixed before any BERT model reads a sentence.

docs/proposals/SENTENCE_SHAPE_TRANSFER_TEST.md, step 3. results/shape_plan_v1.json holds every rule
below and the digest of every sentence and input of both stages. PLAN_SHA pins that file here.

    python3 examples/sentence_shape_transfer/shape_plan.py            # check the plan
    python3 examples/sentence_shape_transfer/shape_plan.py freeze     # once, refused if it exists
"""

from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import interval as I  # noqa: E402
import shape_pool as S  # noqa: E402
import shape_review as V  # noqa: E402

PLAN = HERE / "results" / "shape_plan_v1.json"
PLAN_SHA = "7c8310cdd3c18e7dab5ffdb0137c1dac841f2a144b721731a5bfa358c8a35795"
LAYERS = 13                                     # 0 is the embedding layer
LOW, HIGH = (4, 5, 6), (8, 9, 10)
SEEDS = (0, 1, 2)
LR, LIMIT, PATIENCE, BETTER = 0.001, 600, 40, 1e-4
CHUNK = 512                                     # sentences in memory at a time. It changes no result
STAGES = {"develop": ("train", "select", "develop"), "held": ("held", "hidden")}


@dataclass(frozen=True)
class Arm:
    task: str           # partner or role
    rank: int           # numbers per projection
    ask: bool = True    # partner only: is the asker read in context (its layer) or at layer 0?
    cand: bool = True   # and the candidates?


ARMS = {"partner": Arm("partner", 32), "role": Arm("role", 64), "only the asker in context": Arm("partner", 32, cand=False),
        "only the candidates in context": Arm("partner", 32, ask=False)}

RULES = {
    "the test": "five held-out kinds of sentence, two shapes each. It holds if both parts do. Part 1: high minus low is at least 0.10 "
                "on average and its interval is above 0. Part 2: the interval of high is above one half",
    "low and high": "the mean share right over layers 4, 5 and 6, and over layers 8, 9 and 10",
    "interval": "a nominal 95% t interval with 4 degrees of freedom: the variance of the kinds' means over 5 plus the variance of the "
                "sets' means over 24. A rule for these five selected kinds, not a 95% test for all kinds of sentence",
    "weights": "seeds averaged, then the four questions of a sentence, its four orders and its two shapes. Every kind weighs the same, "
               "and every set of people",
    "five kinds and no more": "no kind is added, whatever the development run shows. No score changes a kind, a wording, a layer or the rule",
    "development run": "trains every readout and scores the two development kinds. It decides nothing about the idea. No held-out "
                       "sentence is made into an input",
    "held-out run": "once. It trains nothing: it takes the readouts, scales, temperatures and surface-only controls of the development "
                    "run by digest",
    "gates": "one for each stage. The held stage opens only for one finished development report, by digest, after John's approval. "
             "A real run has fixed places and marks the stage as used right before BERT reads anything. Going on after that needs John's word",
    "partner": "asker times one projection, candidate times another, the larger dot product wins. All four people ask",
    "role": "one projection, then one two-way choice: did this person do it? Not balanced against place, so places alone stand beside it",
    "states": "every coordinate less its mean and over its SD, from the training sentences of that layer",
    "training": "all sentences in every step, Adam, log loss, each layer by itself and weighted alike. Nothing is masked",
    "epoch": "each layer keeps the epoch with the lowest log loss on the 8 selecting sets, which have the training shapes, and stops "
             "after 40 without a new one. A new one must be lower by 0.0001",
    "layer 0": "for every partner arm, seed, readout, set, kind, order and question the two margins of a twin must be opposite numbers, also with "
               "a name hidden, or the run stops. So each twin gives exactly one half",
    "tie": "counts one half",
    "surface only, simple": "a linear readout of places, small words, marks and their order, trained on the eight training shapes without BERT, in the development "
                            "run only",
    "surface only, strong": "a two-layer transformer trained from zero on the same shapes, people, verbs and adverbs as kinds of word. "
                            "One small word in ten is swapped for an unknown one in training, since new shapes hold new words. Eight seeds, 400 steps, in the "
                            "development run only",
    "one name hidden": "a second copy of every held-out sentence. The readouts aren't trained again. Exploratory: split by whether the hidden "
                       "person asks, is the partner, is the other candidate or is none of these, beside the same questions with nothing hidden. A twin swaps partner "
                       "and other candidate, so these two are only balanced together",
    "reported beside the rule": "every shape and layer, one kind left out, one verb left out, people only, the crossed bootstrap, each seed, one "
                                "epoch for all layers, log loss with one temperature per layer, shares below one half counted as one half, the "
                                "three kinds where the first and third person do it and the two where the second and fourth do, and partner "
                                "gain minus role gain. None of these decides",
}


def sha(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True).encode()).hexdigest()


def sentences(stage, rehearsal=False):
    """Every sentence of one stage, and of no other: the kinds and sets come from the readers' gate."""
    kinds, sets = V.panel(stage, rehearsal)
    out = [s for split in STAGES[stage] for p in sets if p.split == split for s in S.sentences(p, kinds)]
    return out + (S.hidden_copies(sets, kinds) if "hidden" in STAGES[stage] else [])


def part(s):
    return "hidden" if s.hidden >= 0 else s.split


def inputs(sents, encode=None):
    """-> (WordPiece ids with [CLS] and [SEP], the four people's places).
    encode: the real tokenizer's text -> ids, which must agree on every sentence."""
    vocab, seqs, at = S.vocabulary(), [], []
    for s in sents:
        ps, first = S.pieces(s)
        ids = [vocab[p] for p in ps]
        if encode is not None and list(encode(s.text)) != ids:
            raise ValueError(f"{s.id}: the tokenizer reads this sentence differently")
        seqs.append([vocab["[CLS]"], *ids, vocab["[SEP]"]])
        at.append([1 + first[i] for i in s.at])
    if len(set(map(tuple, seqs))) != len(seqs):
        raise ValueError("two sentences are one input")
    return seqs, at


def fits():
    """[(name, arm, seed)], in the order they are trained."""
    return [(f"{a}, seed {s}", a, s) for s in SEEDS for a in ARMS]


def build():
    stages = {}
    for stage in STAGES:
        sents = sentences(stage, rehearsal=True)
        seqs, at = inputs(sents)
        stages[stage] = {"sentences": dict(Counter(map(part, sents))), "kinds": list(dict.fromkeys(s.kind for s in sents)),
                         "sentence_ids_sha256": sha([s.id for s in sents]), "inputs_sha256": sha([seqs, at]), "longest_input": max(map(len, seqs))}
    return {"format": "sentence_shape_plan/1", "rules": RULES,
            "numbers": {"layers": LAYERS, "low": LOW, "high": HIGH, "gain": I.GAIN, "t": I.T975[4], "seeds": SEEDS, "lr": LR, "limit": LIMIT,
                        "patience": PATIENCE, "better": BETTER, "chunk": CHUNK},
            "arms": {n: vars(a) for n, a in ARMS.items()}, "fits": [f[0] for f in fits()], "stages": stages,
            "readings_sha256": {r: hashlib.sha256((HERE / "results" / f"readings_{r}.json").read_bytes()).hexdigest() for r in ("v1", "v2")}}


def check():
    """The plan in the file, refused unless it is the pinned one and the code still builds it."""
    text = PLAN.read_bytes()
    if hashlib.sha256(text).hexdigest() != PLAN_SHA:
        raise ValueError("this is not the pinned plan")
    plan, now = json.loads(text), json.loads(json.dumps(build()))
    wrong = sorted(k for k in {*plan, *now} if plan.get(k) != now.get(k))
    if wrong:
        raise ValueError(f"the code no longer builds the pinned plan: {', '.join(wrong)}")
    return plan


def main(args):
    if args == ["freeze"]:
        with open(PLAN, "xb") as fh:
            fh.write((json.dumps(build(), indent=1) + "\n").encode())
        print("PLAN_SHA =", hashlib.sha256(PLAN.read_bytes()).hexdigest())
        return
    p = check()
    print({k: v["sentences"] for k, v in p["stages"].items()}, "| readouts", len(p["fits"]), "| plan", PLAN_SHA[:12])


if __name__ == "__main__":
    main(sys.argv[1:])
