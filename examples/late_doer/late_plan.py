# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Part 1 of the late-doer test: its rules and inputs, fixed before any BERT model reads a sentence.

docs/proposals/LATE_DOER_TEST.md, section 2. results/late_plan_v1.json holds every rule below, the digest of
list one's sentences and inputs, and the digests of what the run rests on. PLAN_SHA pins that file here.
List two belongs to part 2. Nothing here or in late_run.py makes a sentence of it.

    python3 examples/late_doer/late_plan.py            # check the plan
    python3 examples/late_doer/late_plan.py freeze     # once, refused if it exists
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import late_pool as L  # noqa: E402
import late_review as V  # noqa: E402
import shape_plan as P  # noqa: E402  (late_pool has put its folder on the path)

PLAN = HERE / "results" / "late_plan_v1.json"
PLAN_SHA = "04ade23472a4fed3d19abaf60acfa87abe09f8f7453a0de993c5001c9b15670e"
DEVELOPED = P.HERE / "results" / "shape_development_v1.json"
DEVELOPED_SHA = "0e0a17966b29a2eaaa8e1c6edfecdee98d2b12d813b673b375c91453df414e0c"
READINGS_SHA = "6212b08e11ba27f6ed982bd0cd4e07f31e69d776a8fd0516a38b64e752ca2914"
PART, CELLS = "one", "ABCDEFG"
LOW, HIGH = P.LOW, P.HIGH                       # layers 4 to 6 and 8 to 10, as in the held-out run
FAILS, HOLDS = 0.65, 0.80
WHO = {"all": (0, 1, 2, 3), "outer pair": (0, 3), "inner pair": (1, 2), "first person": (0,)}       # places in the nested shape

RULES = {
    "what it is": "a practice test that looks for clues. It confirms nothing, and speaks of a fixed readout, not of what BERT holds",
    "nothing is trained": "the 12 readouts, their scales and the two controls without BERT are those of the development run, by digest",
    "sentences": "list one only. BERT's only way in takes the planned inputs of list one by digest, whole and in order, and nothing else",
    "readout that counts": "partner, each layer at its own epoch, the three seeds averaged. The other arms, the one epoch for all layers and each "
                           "seed stand beside it. No seed, layer or arm is chosen by its score",
    "share of a cell": "in one family and one shape: the mean over 8 sets of people, 4 orders and the people asked. Families weigh the same",
    "main number": "(D - C) - (B - A) in the nested shape, mean over layers 8, 9 and 10, in each family by itself, then the mean of the four",
    "a cell fails": "its nested share at layers 8 to 10 is 0.65 or less",
    "a cell holds": "that share is 0.80 or more. Between the two it is unclear",
    "stop": "if D doesn't fail, no cell is given a clue, and no other failure is looked for. Part 2 would need another hard case",
    "clues": "a line of the table is read only if D fails. G is read only if D also fails for the first person asked alone",
    "G": "only the first person is asked about, and G is compared only with D's first person",
    "two counts": "with all families, and without the whole family of any passage that even one reader marked. If they differ, the result hangs on "
                  "the wording",
    "layer 0": "for every partner arm, seed, readout, wording, order and question the two margins of a twin must be opposite numbers, or the run "
               "stops. So each twin gives exactly one half",
    "without BERT": "the simple and the strong control of the development run, as they are. G's other verb is a word they never saw. Before BERT "
                    "reads anything they must give the development report's own numbers again",
    "order of layers": "before the sentences are read, BERT's layers are watched one by one on eight of them, and must be the 13 states in their order",
    "once": "the run has fixed places. A mark is made, and only once, right before BERT reads. After it the run can't start again, also after a stop",
}
CLUES = {                                       # (cells that fail, cells that hold, what it points to)
    "D fails, and A, B and C hold": (("D",), ("A", "B", "C"), "late and apart together go with the failure"),
    "C fails too": (("D", "C"), (), "a late doer may be enough"),
    "B fails too": (("D", "B"), (), "a doer named apart may be enough"),
    "E holds": (("D",), ("E",), "the person right after the active verb matters"),
    "F holds": (("D",), ("F",), "it hangs on 'the one who', not on every doer named apart"),
    "G holds": (("D", "D, first person"), ("G",), "the rival's same verb matters"),
}


def rows():
    """[(wording, sentence)] of list one, refused unless it is the frozen one and its reading let it pass."""
    frozen = json.loads(L.FROZEN.read_text(encoding="utf-8"))
    if hashlib.sha256(L.SETS.read_bytes()).hexdigest() != frozen["sets"]:
        raise ValueError("the sets of people are not the frozen ones")
    got = L.sentences(PART)
    sha = hashlib.sha256("\n".join(f"{w.name}|{w.asked}|{s.shape}|{s.text}" for w, s in got).encode()).hexdigest()
    if {"sentences": len(got), "sha256": sha} != frozen[PART]:
        raise ValueError("list one is not the frozen one")
    return got


def marked():
    """The families of every passage of list one that a reader marked. A list that was stopped gives no sentence. The audit of
    both readings makes the sentences of list two, so it stays in late_review.py. Here their file is known by its digest."""
    text = V.BACK.read_bytes()
    if hashlib.sha256(text).hexdigest() != READINGS_SHA:
        raise ValueError("these are not the audited readings")
    back, packet = json.loads(text), next(k for k, p in V.PACKETS.items() if p == PART)
    stops, out = V.verdict({r: {packet: back[f"replies/{packet}_{r}.txt"]} for r in V.R.R.READERS}, PART)
    if stops:
        raise SystemExit("no run: the reading stopped list one")
    return out


def inputs(got, encode=None):
    return P.inputs([s for _, s in got], encode)


def cell(w):
    return w.name[0], int(w.name[1:])


def verdict(share):
    return "fails" if share <= FAILS else "holds" if share >= HOLDS else "unclear"


def build():
    got = rows()
    seqs, at = inputs(got)
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()  # noqa: E731
    return {"format": "late_doer_plan/1", "rules": RULES, "clues": CLUES,
            "numbers": {"low": LOW, "high": HIGH, "fails": FAILS, "holds": HOLDS, "layers": P.LAYERS, "seeds": P.SEEDS}, "who": WHO,
            "list one": {"sentences": len(got), "wordings": [w.name for w in L.LISTS[PART]], "questions": sum(len(w.asked) for w, _ in got),
                         "sentence_ids_sha256": P.sha([s.id for _, s in got]), "inputs_sha256": P.sha([seqs, at]), "longest_input": max(map(len, seqs))},
            "families marked by a reader": marked(),
            "rests on": {"lists": sha(L.FROZEN), "readings": sha(V.BACK), "development report": sha(DEVELOPED), "shape plan": P.PLAN_SHA}}


def check():
    """The plan in the file, refused unless it is the pinned one and the code still builds it."""
    text = PLAN.read_bytes()
    if hashlib.sha256(text).hexdigest() != PLAN_SHA:
        raise ValueError("this is not the pinned plan")
    plan, now = json.loads(text), json.loads(json.dumps(build()))
    wrong = sorted(k for k in {*plan, *now} if plan.get(k) != now.get(k))
    if wrong:
        raise ValueError(f"the code no longer builds the pinned plan: {', '.join(wrong)}")
    if plan["rests on"]["development report"] != DEVELOPED_SHA:
        raise ValueError("this is not the development report")
    return plan


def main(args):
    if args == ["freeze"]:
        PLAN.parent.mkdir(exist_ok=True)
        with open(PLAN, "xb") as fh:
            fh.write((json.dumps(build(), indent=1) + "\n").encode())
        print("PLAN_SHA =", hashlib.sha256(PLAN.read_bytes()).hexdigest())
        return
    p = check()
    print(p["list one"]["sentences"], "sentences,", p["list one"]["questions"], "questions | families marked:", p["families marked by a reader"] or "none",
          "| plan", PLAN_SHA[:12])


if __name__ == "__main__":
    main(sys.argv[1:])
