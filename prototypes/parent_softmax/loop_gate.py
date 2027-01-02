#!/usr/bin/env python3
"""Does direction find the added link more often than counts of descendants, and than closeness? Scored once.

    python3 loop_gate.py --roster-sha256 HEX --list-receipt-sha256 HEX --table-sha256 HEX --receipt-sha256 HEX

Each rule gives every link a number, and of the links that would each break the loop, the lowest is cut. On a tie each counts
equally. Direction goes on only if all three hold, fixed before any name was encoded:

  1. it's right more often than counts, and the 95% interval of the difference lies above zero, from 10,000 draws of whole groups,
  2. the same against closeness,
  3. the groups' effective number is 150 or more.

If not, that's no demonstrated improvement over that rival, and it doesn't prove the rival better. Everything else is shown and decides
nothing. A mark is written before anything is scored, and from then on a second try is refused.
"""
from __future__ import annotations

import argparse
import json
import sys
from math import isfinite
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "pearltrees_parent_rules")]
import direction as dr  # noqa: E402
import loop_table as lt  # noqa: E402
import loops  # noqa: E402
import meaning_table as mt  # noqa: E402
import pins  # noqa: E402
import softmax as sm  # noqa: E402

STARTED, RESULT = HERE / "loop_gate_started.json", HERE / "loop_result.json"
ASKED, RIVALS, FEWEST_GROUPS = "direction", ("counts", "closeness"), 150
RULES, NUMBERS = (ASKED, *RIVALS), ("direction", "closeness")
CODE = (*lt.CODE, "loop_gate.py")


def checked(roster, got, receipt, started, code):
    """The list and the table side by side, if the table is the one that its receipt and its mark describe."""
    def need(ok, what):
        if not ok:
            raise SystemExit("the table isn't the expected one: " + what)
    bound = receipt["bound to"]
    need(bound == started, "the mark written before it")
    need(bound["layer"] == lt.LAYER_SHA and bound["published scores"] == lt.SCORES_SHA and bound["encoder"] == pins.ENCODER, "the inputs")
    need(bound["packages"] == mt.packages(), "the packages")
    need(bound["code"] == code, "the code that made it")
    need(0 <= receipt["largest gap to the published scores"] <= lt.NEAR, "the published scores")
    need(len(got) == len(roster) == receipt["loops"] and sum(len(r["links"]) for r in roster) == receipt["links"], "how many there are")
    for r, g in zip(roster, got):
        need(set(g) == {"links", *NUMBERS} and all(len(g[k]) == len(r["links"]) for k in NUMBERS), "the fields of a loop")
        need(g["links"] == loops.mark(r["links"]), "which loop a row is for")
        need(all(isinstance(v, float) and isfinite(v) for k in NUMBERS for v in g[k]) and all(-1 <= v <= 1 for v in g["closeness"]), "a value")
    return list(zip(roster, got))


def scores(loop, got):
    return {"direction": got["direction"], "counts": loops.counts(loop), "closeness": got["closeness"]}


def lowest(loop, score):
    """The links that the rule would cut: of those that would each do, the lowest. More than one on a tie."""
    low = min(score[i] for i in loop["cuts"])
    return [i for i in loop["cuts"] if score[i] == low]


def credit(loop, score):
    cut = lowest(loop, score)
    return (loop["added"] in cut) / len(cut)


def strongest_first(loop, score):
    """The other way to cut: (whether the added link goes, how many good links go). A tie goes by name."""
    links = [tuple(v) for v in loop["links"]]
    _, cut = dr.acyclic(links, dict(zip(links, score)))
    added = links[loop["added"]]
    return added in cut, sum(v != added for v in cut)


def lead(a, b, groups):
    d = [x - y for x, y in zip(a, b)]
    low, high = sm.interval(d, groups)
    return {"points": round(100 * float(np.mean(d)), 1), "95% interval": [round(100 * low, 1), round(100 * high, 1)],
            "holds": float(np.mean(d)) > 0 and low > 0}


def percent(v):
    return round(100 * float(np.mean(v)), 1)


def report(pairs):
    """Every number of the result."""
    main, two = [[(r, g) for r, g in pairs if r["set"] == s] for s in ("main", "two")]
    groups, all_scores = [r["group"] for r, _ in main], [scores(r, g) for r, g in main]
    right = {k: [credit(r, s[k]) for (r, _), s in zip(main, all_scores)] for k in RULES}
    right["chance"] = [1 / len(r["cuts"]) for r, _ in main]
    ahead = {k: lead(right[ASKED], right[k], groups) for k in RIVALS}
    enough = sm.effective(groups) >= FEWEST_GROUPS

    def by(of, values):
        out = {}
        for v in values:
            at = [i for i, (r, _) in enumerate(main) if of(r) == v]
            if at:
                out[str(v)] = {"loops": len(at), **{k: percent([right[k][i] for i in at]) for k in right}}
        return out

    def damage(k):
        """Expected over ties. A few loops lose very much, so the median is beside the mean, also of the loops alone where a good link goes."""
        out = {"loops cut wrong": sum(v < 1 for v in right[k])}
        for what in ("pairs lost", "false pairs", "wrong counts"):
            each = [float(np.mean([r["harm"][r["cuts"].index(i)][what] for i in lowest(r, s[k])])) for (r, _), s in zip(main, all_scores)]
            wrong = [v for v, ok in zip(each, right[k]) if ok < 1]
            out[what] = {"mean": round(float(np.mean(each)), 2), "median": round(float(np.median(each)), 2),
                         "median where cut wrong": round(float(np.median(wrong)), 2) if wrong else 0.0,
                         "most": round(max(each), 2)}
        return out

    def other(k):
        got = [strongest_first(r, s[k]) for (r, _), s in zip(main, all_scores)]
        return {"added link cut": percent([a for a, _ in got]), "good links cut": sum(n for _, n in got)}
    return {
        "scope": "development evidence on public links with an added wrong one, not a fresh confirmation and not real loops",
        "goes on": enough and all(v["holds"] for v in ahead.values()),
        "direction ahead of": ahead, "enough groups": enough, "loops": len(main), "groups": len(set(groups)),
        "effective groups": round(sm.effective(groups), 1),
        "right, percent": {k: percent(v) for k, v in right.items()},
        "ties": {k: sum(len(lowest(r, s[k])) > 1 for (r, _), s in zip(main, all_scores)) for k in RULES},
        "by pool": by(lambda r: r["pool"], loops.POOLS), "by steps": by(lambda r: r["steps"], range(2, 6)),
        "by links to choose from": by(lambda r: len(r["cuts"]), sorted({len(r["cuts"]) for r, _ in main})),
        "more than one way up": by(lambda r: len(r["links"]) > len(r["members"]), (False, True)),
        "harm": {k: damage(k) for k in RULES}, "strongest links first": {k: other(k) for k in RULES},
        "loops of two": {"loops": len(two), **{k: percent([credit(r, scores(r, g)[k]) for r, g in two]) for k in RULES}} if two else {"loops": 0}}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    for what, name in (("roster", "list of loops"), ("list-receipt", "list's receipt"), ("table", "table"),
                       ("receipt", "table's receipt")):
        ap.add_argument(f"--{what}-sha256", required=True, help=f"hash of the {name} that was approved")
    a = ap.parse_args(argv)
    if STARTED.exists() or RESULT.exists():
        raise SystemExit("this was scored before, and there is no second try")
    roster, got = loops.approved(a.roster_sha256, a.list_receipt_sha256), lt.lines(lt.read(lt.TABLE, a.table_sha256))
    receipt = json.loads(lt.read(lt.RECEIPT, a.receipt_sha256))
    was = [receipt["table"], *(receipt["bound to"][k] for k in ("roster", "list receipt"))]
    if was != [a.table_sha256, a.roster_sha256, a.list_receipt_sha256]:
        raise SystemExit("the receipt is for another table or list")
    pairs = checked(roster, got, receipt, json.loads(lt.STARTED.read_text(encoding="utf-8")), pins.code(lt.CODE))
    bound = {"roster": a.roster_sha256, "list receipt": a.list_receipt_sha256, "table": a.table_sha256, "receipt": a.receipt_sha256, "numpy": np.__version__,
             "draws": 10000, "seed": 0, "fewest effective groups": FEWEST_GROUPS, "code": pins.code(CODE)}
    with open(STARTED, "x", encoding="utf-8") as f:
        json.dump(bound, f, indent=1)
    result = {**report(pairs), "bound to": bound}
    with open(RESULT, "x", encoding="utf-8") as f:
        json.dump(result, f, indent=1)
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
