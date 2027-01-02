#!/usr/bin/env python3
"""Does direction, or the articles' first lines, add anything to the distance between names? A screen for development, and no test.

    python3 meaning_gate.py --table-sha256 HEX --receipt-sha256 HEX

On the 302 public examples to learn from, each group is left out in turn: scaling and weights come from the others alone. Each of
the two features is set beside distance alone, and goes on only if all four hold, fixed before any name was encoded:

  1. the mean log loss is lower than that of distance alone,
  2. the 97.5% interval of the difference lies below zero, from 10,000 draws of whole groups, where one drawn twice counts twice,
  3. it has no fewer right picks, with a tie sharing its credit,
  4. the groups' effective number is ten or more.

97.5% because two questions are asked. The other models are shown and decide nothing. A mark is written before the first fit, and
from then on a second try is refused, even after a crash.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from math import isfinite
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "pearltrees_parent_rules")]
import intros  # noqa: E402
import meaning_table as table  # noqa: E402
import pins  # noqa: E402
import softmax as sm  # noqa: E402
import trial  # noqa: E402

STARTED, RESULT = HERE / "public_meaning_gate_started.json", HERE / "public_meaning_result.json"
FEATURES = (*trial.FEATURES, "direction", "intro distance")
BASE, ASKED = "distance alone", ("with direction", "with intros")
ARMS = {BASE: (2,), ASKED[0]: (2, 3), ASKED[1]: (2, 4), "distance, direction and intros": (2, 3, 4), "intros alone": (4,),
        "the first three": (0, 1, 2), "all five": (0, 1, 2, 3, 4)}
FEWEST_GROUPS, TAIL = 10, 0.0125


def checked(rows, lines, receipt, started):
    """The new cells for each example, if the table is the one that its receipt and its mark describe."""
    def need(ok, what):
        if not ok:
            raise SystemExit("the table isn't the expected one: " + what)
    need(receipt["table"] == hashlib.sha256(table.ft.dump(lines)).hexdigest(), "its hash differs from the receipt's")
    bound = receipt["bound to"]
    need(bound == started, "the mark written before it")
    need(all(isinstance(bound[k], str) and re.fullmatch("[0-9a-f]{64}", bound[k]) for k in ("intros", "pairs")), "a hash")
    need(bound["public table"] == intros.PUBLIC_TABLE and bound["encoder"] == pins.ENCODER and bound["slices"] == pins.SLICES, "the inputs")
    need(bound["pairs"] == hashlib.sha256(table.ft.dump(table.dp.build())).hexdigest(), "the pairs")
    need(bound["penalties"] == list(table.dr.LAMBDAS) and bound["steps up"] == table.dp.HOPS, "the settings")
    need(bound["packages"] == table.packages(), "the packages")
    need(bound["code"] == pins.code(table.CODE), "the code that made it")
    need(len(rows) == len(lines), "how many examples there are")
    number = lambda v: isinstance(v, float) and isfinite(v)
    for r, got in zip(rows, lines):
        need(set(got) == {"category", "intro", "candidates"} and got["category"] == r["category"], "a category")
        need([c["name"] for c in got["candidates"]] == [c["name"] for c in r["candidates"]], "the parents")
        need(isinstance(got["intro"], bool), "a flag")
        for c, old in zip(got["candidates"], r["candidates"]):
            need(set(c) == {"name", "direction", "intro distance", "intro"} and isinstance(c["intro"], bool), "the fields of a parent")
            need(number(c["direction"]) and number(c["intro distance"]) and 0 <= c["intro distance"] <= 2, "a value")
            need(got["intro"] or c["intro"] or abs(c["intro distance"] - old["distance"]) < 2e-4, "a distance without any intro")
    need({k: receipt[k] for k in table.totals(lines)} == table.totals(lines), "the totals of its receipt")
    return lines


def examples(rows, lines):
    out = []
    for r, got in zip(rows, lines):
        kept = np.array([c["kept"] for c in r["candidates"]], float)
        x = [[*trial.features(c), d["direction"], d["intro distance"]] for c, d in zip(r["candidates"], got["candidates"])]
        out.append(sm.Example(r["category"], x, kept / kept.sum(), r["group"]))
    return out


def measure(ex):
    """{model: (log loss, credit) of each example, from a fit that saw nothing of its group}"""
    out = {}
    for k, columns in ARMS.items():
        ps = sm.out_of_group(ex, columns)
        out[k] = [sm.log_loss(p, e) for p, e in zip(ps, ex)], [sm.credit(sm.pick(p), e) for p, e in zip(ps, ex)]
    return out


def interval(change, groups, draws=10000, seed=0):
    """As in `softmax.py`, with the tails for two questions."""
    names = sorted(set(groups))
    total = np.array([sum(d for d, g in zip(change, groups) if g == n) for n in names], float)
    size = np.array([groups.count(n) for n in names], float)
    i = np.random.default_rng(seed).integers(0, len(names), (draws, len(names)))
    return tuple(float(v) for v in np.quantile(total[i].sum(1) / size[i].sum(1), (TAIL, 1 - TAIL)))


def decide(got, new, groups):
    """The four conditions, and whether all hold."""
    change = [a - b for a, b in zip(got[new][0], got[BASE][0])]
    low, high = interval(change, groups)
    right = float(np.sum(got[new][1])) - float(np.sum(got[BASE][1]))
    holds = {"lower mean log loss": float(np.mean(change)) < 0, "interval below zero": high < 0,
             "no fewer right picks": right >= -1e-9, "enough groups": sm.effective(groups) >= FEWEST_GROUPS}
    return {"change in log loss": round(float(np.mean(change)), 4), "97.5% interval": [round(low, 4), round(high, 4)],
            "more right picks": round(right, 2), "holds": holds, "goes on": all(holds.values())}


def report(rows, lines):
    ex = examples(rows, lines)
    got, groups = measure(ex), [e.group for e in ex]
    full = [r["intro"] and all(c["intro"] for c in r["candidates"]) for r in lines]
    change = [a - b for a, b in zip(got[ASKED[1]][0], got[BASE][0])]
    return {"scope": "a screen for development on public examples, not an independent test",
            **{k: decide(got, k, groups) for k in ASKED}, "examples": len(ex), "groups": len(set(groups)),
            "effective groups": round(sm.effective(groups), 1),
            "models": {k: {"log loss": round(float(np.mean(a)), 4), "right, percent": trial.percent(b)} for k, (a, b) in got.items()},
            "change with intros": {k: {"examples": sum(f == want for f in full), **({"log loss": round(float(np.mean(
                [c for c, f in zip(change, full) if f == want])), 4)} if want in full else {})}
                for k, want in (("everyone has one", True), ("someone has none", False))},
            "weights, all examples": {k: dict(zip([FEATURES[i] for i in c], sm.fit(ex, c).w.tolist())) for k, c in ARMS.items()}}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--table-sha256", required=True, help="hash of the table that was approved")
    ap.add_argument("--receipt-sha256", required=True, help="hash of its receipt that was approved")
    a = ap.parse_args(argv)
    if STARTED.exists() or RESULT.exists():
        raise SystemExit("the screen was run before, and there is no second try")
    data, receipt = table.TABLE.read_bytes(), table.RECEIPT.read_bytes()
    if [hashlib.sha256(v).hexdigest() for v in (data, receipt)] != [a.table_sha256, a.receipt_sha256]:
        raise SystemExit("this isn't the table, or the receipt, that was approved")
    rows = intros.fit_side(pins.TABLE.read_bytes())
    lines = checked(rows, [json.loads(v) for v in data.decode().splitlines()], json.loads(receipt), json.loads(table.STARTED.read_text()))
    bound = {"table": a.table_sha256, "receipt": a.receipt_sha256, "numpy": np.__version__, "lambda": sm.LAM, "draws": 10000, "seed": 0,
             "tail": TAIL, "models": ARMS, "fewest effective groups": FEWEST_GROUPS,
             "code": pins.code((*table.CODE, "trial.py", "meaning_gate.py"))}
    with open(STARTED, "x", encoding="utf-8") as f:
        json.dump(bound, f, indent=1)
    result = {**report(rows, lines), "bound to": bound}
    with open(RESULT, "x", encoding="utf-8") as f:
        json.dump(result, f, indent=1)
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
