#!/usr/bin/env python3
"""The public trial: fit on one side of the public examples, score the other side once.

    python3 trial.py TABLE.jsonl OUT.json

It asks which English parents Simple English Wikipedia keeps. That isn't John's question, and nothing here says what he
would choose. A top pick is right if it is any kept parent. The log loss uses equal shares for all kept ones.
"""
from __future__ import annotations

import json
import sys
from math import log
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import softmax as sm  # noqa: E402

FEATURES = ("descendants", "children", "distance")


def features(c):
    return [log(1 + c["below"]), log(1 + c["children"]), c["distance"]]


def example(r):
    kept = np.array([c["kept"] for c in r["candidates"]], float)
    return sm.Example(r["category"], [features(c) for c in r["candidates"]], kept / kept.sum(), r["group"])


def least(values):
    v = np.array(values, float)
    return np.flatnonzero(v == v.min())


def span(cs):
    """closest_span/3 without its tie rule: of the parents with 2 to 32 children, the fewest categories below."""
    return least([c["below"] if 2 <= c["children"] <= 32 else float("inf") for c in cs]) \
        if any(2 <= c["children"] <= 32 for c in cs) else np.array([], int)


RULES = {"closest name": lambda cs: least([c["distance"] for c in cs]),
         "closest_span/3": span,
         "fewest descendants": lambda cs: least([c["below"] for c in cs]),
         "fewest children": lambda cs: least([c["children"] for c in cs])}


def percent(v):
    return round(100 * float(np.mean(v)), 1)


def score(rows):
    """Totals. The model never sees a test example before its weights are final."""
    sides = {s: [example(r) for r in rows if r["side"] == s] for s in ("fit", "test")}
    test, cells = sides["test"], [r["candidates"] for r in rows if r["side"] == "test"]
    groups = [e.group for e in test]
    if {e.group for e in sides["fit"]} & set(groups):
        raise SystemExit("a group stands on both sides")
    arms = {"all three": None, **{f"without {f}": [j for j in range(3) if j != i] for i, f in enumerate(FEATURES)},
            **{f"{f} alone": [i] for i, f in enumerate(FEATURES)}}
    models = {k: sm.fit(sides["fit"], c) for k, c in arms.items()}
    probs = {k: [sm.probabilities(m, e) for e in test] for k, m in models.items()}
    got = {k: [sm.credit(sm.pick(p), e) for p, e in zip(ps, test)] for k, ps in probs.items()}
    for k, rule in RULES.items():
        got[k] = [sm.credit(i, e) if len(i) else 0.0 for i, e in zip(map(rule, cells), test)]
    got["blind pick"] = [float((e.q > 0).mean()) for e in test]
    blind = [log(len(e.q)) for e in test]
    lead = {k: [a - b for a, b in zip(got["all three"], got[k])] for k in (*RULES, "blind pick")}
    return {
        "question": "which English parents Simple English Wikipedia keeps",
        "fit": {"examples": len(sides["fit"]), "groups": len({e.group for e in sides["fit"]})},
        "test": {"examples": len(test), "groups": len(set(groups)), "effective groups": round(sm.effective(groups), 1)},
        "right, percent": {k: percent(v) for k, v in got.items()},
        "log loss": {"blind pick": round(float(np.mean(blind)), 4),
                     **{k: round(float(np.mean([sm.log_loss(p, e) for p, e in zip(ps, test)])), 4)
                        for k, ps in probs.items()}},
        "lead of all three, points": {k: {
            "lead": percent(v), "95% interval": [round(100 * x, 1) for x in sm.interval(v, groups)],
            "without the largest group": round(100 * sm.without_largest(v, groups), 1)} for k, v in lead.items()},
        "weights on scaled features": {k: dict(zip([FEATURES[i] for i in m.columns], map(lambda x: round(float(x), 3), m.w)))
                                       for k, m in models.items()},
        "largest gradient left": max(m.gradient for m in models.values()),
    }


if __name__ == "__main__":
    table, out = sys.argv[1:]
    with open(table, encoding="utf-8") as f:
        result = score([json.loads(line) for line in f])
    with open(out, "x", encoding="utf-8") as f:
        json.dump(result, f, indent=1)
    print(json.dumps(result, indent=1))
