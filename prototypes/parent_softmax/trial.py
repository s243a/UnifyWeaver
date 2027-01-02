#!/usr/bin/env python3
"""The public trial: fit on one side of the public examples, score the other side once.

    python3 trial.py --table-sha256 HEX

It asks which English parents Simple English Wikipedia keeps. That isn't John's question, and nothing here says what he
would choose. A top pick is right if it is any kept parent. The log loss uses equal shares for all kept ones.

The table, its receipt and the result have fixed places (`pins.py`). The table has to have the hash that was approved and
to match the examples that the two slices give. A mark is written before the fit, and from then on a second try is refused,
even after a crash.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from math import isfinite, log
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pins  # noqa: E402
import public_examples as pub  # noqa: E402
import softmax as sm  # noqa: E402

FEATURES = ("descendants", "children", "distance")
ABSENT = "a name isn't in the full graph, or two categories there read the same"       # as feature_table.py writes it
LEAD, FLOOR = 10, 10            # points for the wording, and the least effective number of groups for an interval
NO_DIFFERENCE = "no clear difference on these examples"


# ---- the table ---------------------------------------------------------------------------------------------

def dump(lines):
    return "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in lines).encode()


def count(v):
    return isinstance(v, int) and not isinstance(v, bool) and v >= 0


def checked(data, receipt, expected):
    """The rows of the table, if they are exactly the expected examples less those that the receipt leaves out."""
    def need(ok, what):
        if not ok:
            raise SystemExit("the table isn't the expected one: " + what)
    need(hashlib.sha256(data).hexdigest() == receipt["table"], "its hash differs from the receipt's")
    need(hashlib.sha256(dump(expected)).hexdigest() == receipt["roster"], "the examples")
    need(receipt["expected"] == len(expected), "how many examples there are")
    missing = receipt["left out"]
    need(set(missing) <= {r["category"] for r in expected} and set(missing.values()) <= {ABSENT}, "what was left out")
    rows, want = [json.loads(v) for v in data.decode().splitlines()], [r for r in expected if r["category"] not in missing]
    need(len(rows) == len(want) == receipt["examples"], "how many rows there are")
    for got, r in zip(rows, want):
        need(set(got) == {"category", "group", "side", "candidates"}, "the fields")
        need([got[k] for k in ("category", "group", "side")] == [r[k] for k in ("category", "group", "side")], "a category")
        need([c["name"] for c in got["candidates"]] == r["candidates"], "the candidates")
        for c in got["candidates"]:
            need(set(c) == {"name", "below", "children", "distance", "kept"}, "the fields of a candidate")
            need(c["kept"] is (c["name"] in r["kept"]), "a kept parent")
            need(count(c["below"]) and count(c["children"]), "a count")
            need(isinstance(c["distance"], float) and isfinite(c["distance"]) and 0 <= c["distance"] <= 2, "a distance")
    return rows


# ---- the score ---------------------------------------------------------------------------------------------

def features(c):
    return [log(1 + c["below"]), log(1 + c["children"]), c["distance"]]


def example(r):
    kept = np.array([c["kept"] for c in r["candidates"]], float)
    return sm.Example(r["category"], [features(c) for c in r["candidates"]], kept / kept.sum(), r["group"])


def least(values):
    v = np.array(values, float)
    return np.flatnonzero(v == v.min())


def span(cs):
    """In the style of closest_span/3, and not that rule exactly: of the parents with 2 to 32 distinct children, a link to
    itself not counted, the fewest categories below. A tie shares the credit. The real rule counts links as they stand and
    gives a tie to the first one."""
    fit = [c["below"] if 2 <= c["children"] <= 32 else float("inf") for c in cs]
    return least(fit) if min(fit) < float("inf") else np.array([], int)


RULES = {"closest name": lambda cs: least([c["distance"] for c in cs]),
         "fewest descendants, 2 to 32 children": span,
         "fewest descendants": lambda cs: least([c["below"] for c in cs]),
         "fewest children": lambda cs: least([c["children"] for c in cs])}


def percent(v):
    return round(100 * float(np.mean(v)), 1)


def against(lead, groups):
    """A lead, and an interval and a wording only where the groups are even enough for one."""
    rest = sm.without_largest(lead, groups)
    out = {"lead, points": percent(lead), "without the largest group": None if rest is None else round(100 * rest, 1)}
    if sm.effective(groups) < FLOOR:
        return {**out, "95% interval": None, "wording": "too few groups for one"}
    low, high = sm.interval(lead, groups)
    better = 100 * float(np.mean(lead)) >= LEAD and low > 0
    return {**out, "95% interval": [round(100 * low, 1), round(100 * high, 1)],
            "wording": "picks better on these examples" if better else NO_DIFFERENCE}


def score(rows):
    """Totals. The model never sees a test example before its weights are final."""
    if {r["side"] for r in rows} != {"fit", "test"}:
        raise SystemExit("the sides have to be fit and test")
    fit, test = ([example(r) for r in rows if r["side"] == s] for s in ("fit", "test"))
    cells, groups = [r["candidates"] for r in rows if r["side"] == "test"], [e.group for e in test]
    if {e.group for e in fit} & set(groups):
        raise SystemExit("a group stands on both sides")
    arms = {"all three": None, **{f"without {f}": [j for j in range(3) if j != i] for i, f in enumerate(FEATURES)},
            **{f"{f} alone": [i] for i, f in enumerate(FEATURES)}}
    models = {k: sm.fit(fit, c) for k, c in arms.items()}
    probs = {k: [sm.probabilities(m, e) for e in test] for k, m in models.items()}
    got = {k: [sm.credit(sm.pick(p), e) for p, e in zip(ps, test)] for k, ps in probs.items()}
    for k, rule in RULES.items():
        got[k] = [sm.credit(i, e) if len(i) else 0.0 for i, e in zip(map(rule, cells), test)]
    got["blind pick"] = [float((e.q > 0).mean()) for e in test]
    return {
        "question": "which English parents Simple English Wikipedia keeps",
        "fit": {"examples": len(fit), "groups": len({e.group for e in fit})},
        "test": {"examples": len(test), "groups": len(set(groups)), "effective groups": round(sm.effective(groups), 1)},
        "right, percent": {k: percent(v) for k, v in got.items()},
        "log loss": {"blind pick": round(float(np.mean([log(len(e.q)) for e in test])), 4),
                     **{k: round(float(np.mean([sm.log_loss(p, e) for p, e in zip(ps, test)])), 4)
                        for k, ps in probs.items()}},
        "lead of all three": {k: against([a - b for a, b in zip(got["all three"], got[k])], groups)
                              for k in (*RULES, "blind pick")},
        "models": {k: {"features": [FEATURES[i] for i in m.columns], "weights": m.w.tolist(), "mean": m.mean.tolist(),
                       "sd": m.sd.tolist(), "largest gradient left": m.gradient, "examples": m.examples}
                   for k, m in models.items()},
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--table-sha256", required=True, help="hash of the table that was approved")
    a = ap.parse_args(argv)
    if pins.STARTED.exists() or pins.RESULT.exists():
        raise SystemExit("the trial was run before, and there is no second try")
    data, receipt = pins.TABLE.read_bytes(), json.loads(pins.RECEIPT.read_text(encoding="utf-8"))
    if hashlib.sha256(data).hexdigest() != a.table_sha256:
        raise SystemExit("this isn't the table that was approved")
    if pins.wrong_slices() or receipt["code"] != pins.code(pins.TABLE_CODE):
        raise SystemExit("a slice, or the code that made the table, has changed since")
    if receipt["inputs"] != {**pins.SLICES, "graph": pins.GRAPH, "counts": pins.COUNTS, "encoder": pins.ENCODER}:
        raise SystemExit("the table was made from other inputs")
    rows = checked(data, receipt, pub.build())
    bound = {"table": a.table_sha256, "code": pins.code(pins.TRIAL_CODE), "numpy": np.__version__, "lambda": sm.LAM,
             "draws": 10000, "seed": 0, "lead for the wording, points": LEAD, "least effective groups": FLOOR}
    with open(pins.STARTED, "x", encoding="utf-8") as f:
        json.dump(bound, f, indent=1)
    result = {**score(rows), "bound to": bound}
    with open(pins.RESULT, "x", encoding="utf-8") as f:
        json.dump(result, f, indent=1)
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
