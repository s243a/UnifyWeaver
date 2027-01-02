#!/usr/bin/env python3
"""Does the content feature add anything to the distance between names? A screen for development, and no independent test.

    python3 content_gate.py --content-sha256 HEX --receipt-sha256 HEX

On the 302 public examples to learn from, each group is left out in turn: scaling and weights come from the others alone. Name and
content goes on only if all four hold, fixed before any name was encoded:

  1. its mean log loss is lower than that of distance alone,
  2. the 95% interval of the difference lies below zero, from 10,000 draws of whole groups, where one drawn twice counts twice,
  3. it has no fewer right picks, with a tie sharing its credit,
  4. the groups' effective number is ten or more.

The other models are shown beside it and decide nothing. A mark is written before the first fit, and from then on a second try is
refused, even after a crash.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from math import isfinite
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "pearltrees_parent_rules")]
import content as ct  # noqa: E402
import content_table as table  # noqa: E402
import pins  # noqa: E402
import softmax as sm  # noqa: E402
import trial  # noqa: E402

STARTED, RESULT = HERE / "public_content_gate_started.json", HERE / "public_content_result.json"
FEATURES = (*trial.FEATURES, "content")
BASE, NEW = "distance alone", "name and content"
ARMS = {BASE: (2,), NEW: (2, 3), "content alone": (3,), "the first three": (0, 1, 2), "all four": (0, 1, 2, 3)}
FEWEST_GROUPS = 10


def checked(rows, lines, receipt):
    """The content cells for each example, if the table is the one that its receipt describes, made from the pinned inputs."""
    def need(ok, what):
        if not ok:
            raise SystemExit("the content table isn't the expected one: " + what)
    need(receipt["table"] == hashlib.sha256(table.ft.dump(lines)).hexdigest(), "its hash differs from the receipt's")
    bound = receipt["bound to"]
    need(bound["inputs"] == table.INPUTS and bound["settings"] == table.SETTINGS, "the inputs or the settings")
    need(bound["packages"] == table.packages(), "the packages")
    need(bound["code"] == pins.code(table.CODE), "the code that made it")
    need(len(rows) == len(lines), "how many examples there are")
    for r, got in zip(rows, lines):
        need(set(got) == {"category", "candidates"} and got["category"] == r["category"], "a category")
        need([c["name"] for c in got["candidates"]] == [c["name"] for c in r["candidates"]], "the parents")
        for c, old in zip(got["candidates"], r["candidates"]):
            need(set(c) == {"name", "content", "names used", "names there", "stood in", "names"}, "the fields of a parent")
            need(isinstance(c["content"], float) and isfinite(c["content"]) and 0 <= c["content"] <= 2, "a value")
            need(trial.count(c["names there"]) and trial.count(c["names used"]), "a count of names")
            need(c["names used"] == min(c["names there"], ct.MOST), "how many names were used")
            need(c["stood in"] is (c["names used"] < ct.LEAST), "where the distance stands in")
            need(not c["stood in"] or c["content"] == old["distance"], "what stands in")
            need(c["names used"] > 0 or c["names"] == table.digest([]), "the names of a parent without any")
    need({k: receipt[k] for k in table.totals(lines)} == table.totals(lines), "the totals of its receipt")
    need(receipt["names"] == bound["names"], "the names that were chosen before it was made")
    return [got["candidates"] for got in lines]


def examples(rows, cells):
    out = []
    for r, cs in zip(rows, cells):
        kept = np.array([c["kept"] for c in r["candidates"]], float)
        x = [[*trial.features(c), d["content"]] for c, d in zip(r["candidates"], cs)]
        out.append(sm.Example(r["category"], x, kept / kept.sum(), r["group"]))
    return out


def measure(ex):
    """{model: (log loss, credit) of each example, from a fit that saw nothing of its group}"""
    out = {}
    for k, columns in ARMS.items():
        ps = sm.out_of_group(ex, columns)
        out[k] = [sm.log_loss(p, e) for p, e in zip(ps, ex)], [sm.credit(sm.pick(p), e) for p, e in zip(ps, ex)]
    return out


def decide(got, groups):
    """The four conditions, and whether all hold."""
    change = [a - b for a, b in zip(got[NEW][0], got[BASE][0])]
    low, high = sm.interval(change, groups)
    right = float(np.sum(got[NEW][1])) - float(np.sum(got[BASE][1]))
    holds = {"lower mean log loss": float(np.mean(change)) < 0, "interval below zero": high < 0,
             "no fewer right picks": right >= -1e-9, "enough groups": sm.effective(groups) >= FEWEST_GROUPS}
    return {"change in log loss": round(float(np.mean(change)), 4), "95% interval": [round(low, 4), round(high, 4)],
            "more right picks": round(right, 2), "effective groups": round(sm.effective(groups), 1), "holds": holds,
            "goes on": all(holds.values())}


def report(rows, cells):
    ex = examples(rows, cells)
    got, groups = measure(ex), [e.group for e in ex]
    fewest = [min(c["names used"] for c in cs) for cs in cells]
    split = {"a parent without content": [n < ct.LEAST for n in fewest], "2 to 9 names for some parent": [2 <= n < 10 for n in fewest],
             "10 or more for every parent": [n >= 10 for n in fewest]}
    return {"scope": "a screen for development on public examples, not an independent test", **decide(got, groups),
            "examples": len(ex), "groups": len(set(groups)),
            "parents where the distance stands in": sum(c["stood in"] for cs in cells for c in cs),
            "parents": sum(map(len, cells)),
            "models": {k: {"log loss": round(float(np.mean(a)), 4), "right, percent": trial.percent(b)} for k, (a, b) in got.items()},
            "by names there": {k: {"examples": sum(pick), **({"change in log loss": round(float(np.mean(
                [a - b for a, b, y in zip(got[NEW][0], got[BASE][0], pick) if y])), 4)} if any(pick) else {})}
                for k, pick in split.items()},
            "weights, all examples": {k: dict(zip([FEATURES[i] for i in c], sm.fit(ex, c).w.tolist())) for k, c in ARMS.items()}}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--content-sha256", required=True, help="hash of the content table that was approved")
    ap.add_argument("--receipt-sha256", required=True, help="hash of its receipt that was approved")
    a = ap.parse_args(argv)
    if STARTED.exists() or RESULT.exists():
        raise SystemExit("the screen was run before, and there is no second try")
    data, receipt = table.TABLE.read_bytes(), table.RECEIPT.read_bytes()
    if [hashlib.sha256(v).hexdigest() for v in (data, receipt)] != [a.content_sha256, a.receipt_sha256]:
        raise SystemExit("this isn't the content table, or the receipt, that was approved")
    rows = table.fit_side(pins.TABLE.read_bytes())
    cells = checked(rows, [json.loads(v) for v in data.decode().splitlines()], json.loads(receipt))
    bound = {"content": a.content_sha256, "receipt": a.receipt_sha256, "numpy": np.__version__, "lambda": sm.LAM, "draws": 10000,
             "seed": 0, "models": ARMS, "fewest effective groups": FEWEST_GROUPS,
             "code": pins.code((*table.CODE, "softmax.py", "trial.py", "content_gate.py"))}
    with open(STARTED, "x", encoding="utf-8") as f:
        json.dump(bound, f, indent=1)
    result = {**report(rows, cells), "bound to": bound}
    with open(RESULT, "x", encoding="utf-8") as f:
        json.dump(result, f, indent=1)
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
