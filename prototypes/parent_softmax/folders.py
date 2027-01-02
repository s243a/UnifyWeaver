#!/usr/bin/env python3
"""Which of John's folders the softmax learns from, which it's tested on, and what is worked out from them.

See "John's folders" and "The test on John's folders" in docs/proposals/PARENT_SOFTMAX_DESIGN.md. The folders are found by the
readers of the Pearltrees test, unchanged. Nothing here reads or writes a file.

PRIVACY: names and numbers stay in the returned objects. `sizes`, `learned` and `report` hold totals only.
"""
from __future__ import annotations

import sys
from collections import Counter
from dataclasses import asdict
from math import log
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "pearltrees_parent_rules")]
import category_pool as pool  # noqa: E402
import parent_rules as rules  # noqa: E402
import softmax as sm  # noqa: E402
import trial  # noqa: E402
from public_examples import housekeeping  # noqa: E402

LEARN, TEST, LATER, OLD = "learn", "test", "later", "old account"
NEW = (TEST, LATER, OLD)                # none of them is seen by the fit
TEST_BEFORE, ANY_DATE = "2026-10-01", "9999"        # an AI assistant also filed from October 2026 on
FEATURES, ALL = trial.FEATURES, "all three"
ARMS = {ALL: (0, 1, 2), **{f"without {f}": tuple(j for j in range(3) if j != i) for i, f in enumerate(FEATURES)},
        **{f"{f} alone": (i,) for i, f in enumerate(FEATURES)}}
RULES = {"closest name": trial.RULES["closest name"],               # the first one is the main comparison
         "closest_span/3": lambda cs: np.array(sorted(rules.closest({"candidates": cs})), int),
         "fewest descendants": trial.RULES["fewest descendants"],
         "fewest children": trial.RULES["fewest children"]}
PUBLIC_MODEL = "softmax from the public examples"
WORDING = {"picks better on these examples": "picks better on these folders", trial.NO_DIFFERENCE: "no clear difference",
           "too few groups for one": "too few branches for one"}


# ---- which folders -----------------------------------------------------------------------------------------

def earlier(groups, old, graph, inside):
    """{set: (roster, answers, counts)} of the two sets that the Pearltrees test froze, before housekeeping parents are
    taken out. The first is the 100."""
    learn = pool.build(groups, graph, inside)
    return {LEARN: learn, OLD: pool.build(old, graph, skip={r["title"] for r in learn[0]})}


def newer(groups, graph, inside, spent):
    """The same for folders filed from 2026 on. Training never calls this, since it reads their main parents.

    A category of the 100, in `spent`, is never in one of these sets, whatever folder stands for it there."""
    test = pool.build(groups, graph, inside, before=TEST_BEFORE, skip=spent)
    if any(a["year"] != TEST_BEFORE[:4] for a in test[1].values()):
        raise pool.PoolError("a folder of the test was filed in another year")
    later = pool.build(groups, graph, inside, before=ANY_DATE, skip=spent | {r["title"] for r in test[0]})
    return {TEST: test, LATER: later}


def without_housekeeping(roster, answers):
    """(roster, answers, why folders were left out). Labels for editors are never a candidate, and a folder whose main
    parent is one is left out: no other answer is put in its place."""
    kept, left = [], Counter()
    for r in roster:
        main = next(c for c in r["candidates"] if c["id"] == answers[r["id"]]["main"])
        rest = [c for c in r["candidates"] if not housekeeping(c["title"])]
        if housekeeping(r["title"]):
            left["the category is housekeeping"] += 1
        elif housekeeping(main["title"]):
            left["the main parent is housekeeping"] += 1
        elif len(rest) < 2:
            left["only one parent is left"] += 1
        else:
            kept.append({**r, "candidates": rest})
    return kept, {r["id"]: answers[r["id"]] for r in kept}, dict(left)


def shape(branches):
    return {"folders": len(branches), "branches": len(set(branches)),
            "effective branches": round(sm.effective(branches), 1) if branches else 0}


def sizes(chosen, cleaned):
    """What is counted before any score."""
    return {k: {**shape([a["branch"] for a in answers.values()]), "left out as housekeeping": left,
                "counts": dict(chosen[k][2])} for k, (_r, answers, left) in cleaned.items()}


# ---- features ----------------------------------------------------------------------------------------------

def measured(roster, encode):
    """Each folder's candidates with their distance, as `feature_table.py` works it out for the public examples."""
    seen = {}

    def vector(text):
        if text not in seen:
            seen[text] = rules.checked(encode(text))
        return seen[text]
    out = []
    for r in roster:
        q = vector("query: " + rules.clean_title(r["title"]))
        out.append([{**{k: c[k] for k in ("id", "below", "children", "links", "order")},
                     "distance": round(1 - rules.cosine(q, vector("passage: " + rules.clean_title(c["title"]))), rules.DECIMALS)}
                    for c in r["candidates"]])
    return out


def examples(roster, cells, answers):
    """The folders as the model takes them. Only here does a main parent meet the features."""
    return [sm.Example(r["id"], [trial.features(c) for c in cs], [float(c["id"] == answers[r["id"]]["main"]) for c in cs],
                       answers[r["id"]]["branch"]) for r, cs in zip(roster, cells)]


def unanswered(roster, cells):
    """The same without an answer: equal shares, and no branch. It's all that the picks are made from."""
    return [sm.Example(r["id"], [trial.features(c) for c in cs], np.full(len(cs), 1 / len(cs)))
            for r, cs in zip(roster, cells)]


# ---- the model ---------------------------------------------------------------------------------------------

def plain(model):
    return {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in asdict(model).items()}


def public_model(result):
    """The model of the public trial, from its result file."""
    m = result["models"][ALL]
    return sm.Model(*(np.array(m[k], float) for k in ("weights", "mean", "sd")), tuple(FEATURES.index(f) for f in m["features"]),
                    m["examples"], m["largest gradient left"])


def learn(fitted_on):
    """(models, limit for a suggestion, how each arm does on the learning folders with their branch left out)."""
    branches = [e.group for e in fitted_on]
    models = {k: sm.fit(fitted_on, c) for k, c in ARMS.items()}
    outside = {k: sm.out_of_group(fitted_on, c) for k, c in ARMS.items()}
    ps = outside[ALL]
    limit = sm.threshold([sm.sure(p) for p in ps], [sm.credit(sm.pick(p), e) for p, e in zip(ps, fitted_on)], branches)
    return models, limit, outside


# ---- totals ------------------------------------------------------------------------------------------------

def credits(cells, known, probs):
    """{way to pick: credit for each folder}"""
    got = {k: [sm.credit(sm.pick(p), e) for p, e in zip(ps, known)] for k, ps in probs.items()}
    for k, rule in RULES.items():
        got[k] = [sm.credit(i, e) if len(i) else 0.0 for i, e in zip(map(rule, cells), known)]
    got["blind pick"] = [1 / len(cs) for cs in cells]
    return got


def figures(known, probs, got):
    return {**shape([e.group for e in known]), "right, percent": {k: trial.percent(v) for k, v in got.items()},
            "log loss": {"blind pick": round(float(np.mean([log(len(e.q)) for e in known])), 4),
                         **{k: round(float(np.mean([sm.log_loss(p, e) for p, e in zip(ps, known)])), 4) for k, ps in probs.items()}}}


def suggestions(known, ps, limit):
    """How often it suggests and is right, or None if no limit held on the learning folders."""
    if limit is None:
        return None
    said = [sm.credit(sm.pick(p), e) for p, e in zip(ps, known) if sm.sure(p) >= limit]
    return {"right": int(sum(said)), "wrong": int(len(said) - sum(said)), "asks": len(known) - len(said)}


def against(lead, branches):
    got = trial.against(lead, branches)
    return {("without the largest branch" if k == "without the largest group" else k): v for k, v in
            {**got, "wording": WORDING[got["wording"]]}.items()}


def learned(models, limit, outside, cells, fitted_on):
    """What the fit gives by itself. The 100 were scored before, so this is a sign for development and no estimate."""
    return {"weights": {k: dict(zip([FEATURES[i] for i in m.columns], m.w.tolist())) for k, m in models.items()},
            "limit for a suggestion": limit,
            "learning folders, each with its branch left out": {
                **figures(fitted_on, outside, credits(cells, fitted_on, outside)),
                "suggest or ask": suggestions(fitted_on, outside[ALL], limit)}}


def report(cells, known, probs, limit):
    """{set: totals}. Only the test gets leads and a wording. The others are looks beside it."""
    out = {}
    for s in NEW:
        if not known[s]:
            out[s] = {"folders": 0}
            continue
        got, branches = credits(cells[s], known[s], probs[s]), [e.group for e in known[s]]
        out[s] = {**figures(known[s], probs[s], got), "suggest or ask": suggestions(known[s], probs[s][ALL], limit)}
        if s == TEST:
            out[s]["lead of all three"] = {k: against([a - b for a, b in zip(got[ALL], got[k])], branches)
                                           for k in (*RULES, PUBLIC_MODEL, "blind pick")}
    return out
