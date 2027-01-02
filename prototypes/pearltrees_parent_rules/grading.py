#!/usr/bin/env python3
"""Totals from the picks. See "What gets reported" in the plan.

They describe John's filing. There are no p-values and no claim about other folders.

`public` holds totals for a whole set, and a yes or no on whether each lead holds without the largest branches.
`details` breaks the same picks down by branch, year and so on. It is for John and stays private, because counts of a
few folders could be worked out from several tables together.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from fractions import Fraction

LEAD = Fraction(10, 100)


def num(v):
    """A count as an integer, and shared credit from ties as a rounded number."""
    return int(v) if Fraction(v).denominator == 1 else round(float(v), 3)


def percent(a, n):
    return round(100 * float(a) / n, 1) if n else None


def credit(pick, entry, main):
    """A tie shares the credit, and a rule without an answer gets none."""
    ids = [entry["candidates"][i]["id"] for i in pick]
    if not ids:
        return Fraction(0)
    return Fraction(ids.count(main), len(ids))


# ---- wording rule ------------------------------------------------------------------------------------------

def largest_branches(branches, k=3):
    return [b for b, _ in sorted(Counter(branches).items(), key=lambda v: (-v[1], v[0]))[:k]]


def without(lead, branches):
    """Sum of the leads with each of the three largest branches left out in turn."""
    return {big: sum(d for d, b in zip(lead, branches) if b != big) for big in largest_branches(branches)}


def judge(lead, branches):
    """(wording, whether the side holds). `lead` has one difference per folder. The wording needs 10 points on all
    of them and the same side without each of the three largest branches."""
    n, total, rest = len(lead), sum(lead), without(lead, branches).values()
    holds = all(r > 0 for r in rest) if total > 0 else all(r < 0 for r in rest) if total < 0 else False
    if not holds or abs(total) < LEAD * n:
        return "no clear difference on this set", holds
    return "fits this set better" if total > 0 else "fits this set worse", holds


# ---- report ------------------------------------------------------------------------------------------------

def summary(rows):
    n = len(rows)
    return {"folders": n, "blind pick, percent": percent(sum(r["blind"] for r in rows), n),
            **{k: {"right": num(sum(r[k] for r in rows)), "percent": percent(sum(r[k] for r in rows), n)}
               for k in rows[0] if k not in ("id", "blind", "both")},
            "both or no answer": {k: sum(r["both"] == k for r in rows) for k in ("right", "wrong", "no answer")}}


def table(picks, got, a, b):
    """Two rules folder by folder. A tie in either has a row of its own, so no shared credit enters."""
    pairs = Counter((int(x), int(y)) if len(p) == len(q) == 1 else "tie"
                    for p, q, x, y in zip(picks[a], picks[b], got[a], got[b]))
    return {"both right": pairs[1, 1], f"only {a} right": pairs[1, 0], f"only {b} right": pairs[0, 1],
            "neither right": pairs[0, 0], "a tie in either": pairs["tie"]}


AGAINST = (("descendants", "children"), ("meaning", "descendants"), ("meaning", "children"))


def grade(roster, answers, picks, both):
    """(public, details). `picks` maps each rule to its pick for every folder, in roster order."""
    n = len(roster)
    keys = [answers[r["id"]] for r in roster]
    got = {k: [credit(p, r, a["main"]) for p, r, a in zip(ps, roster, keys)] for k, ps in picks.items()}
    blind = [Fraction(1, len(r["candidates"])) for r in roster]
    outcome = ["no answer" if p is None else "right" if credit(p, r, a["main"]) else "wrong"
               for p, r, a in zip(both, roster, keys)]
    branches = [a["branch"] for a in keys]
    leads = {f"{k} against a blind pick": [v - b for v, b in zip(got[k], blind)]
             for k in ("descendants", "children", "meaning")}
    leads.update({f"{a} against {b}": [x - y for x, y in zip(got[a], got[b])] for a, b in AGAINST})
    compared = {}
    for k, lead in leads.items():
        wording, holds = judge(lead, branches)
        compared[k] = {"lead, points": percent(sum(lead), n), "wording": wording,
                       "same side without each of the three largest branches": "yes" if holds else "no"}
    answered = n - outcome.count("no answer")
    public = {
        "folders": n,
        "blind pick, percent": percent(sum(blind), n),
        "rules": {k: {"right": num(sum(v)), "percent": percent(sum(v), n), "ties": sum(len(p) > 1 for p in picks[k]),
                      "no answer": sum(not p for p in picks[k])} for k, v in got.items()},
        "comparisons": compared,
        "folder by folder": {f"{a} and {b}": table(picks, got, a, b) for a, b in AGAINST},
        "descendants and meaning agree, or no answer": {
            "right": outcome.count("right"), "wrong": outcome.count("wrong"), "no answer": n - answered,
            "answered, percent": percent(answered, n),
            "right where it answers, percent": percent(outcome.count("right"), answered)},
    }
    rows = [{"id": r["id"], **{k: got[k][i] for k in got}, "both": outcome[i], "blind": blind[i]}
            for i, r in enumerate(roster)]

    def split(labels):
        groups = defaultdict(list)
        for g, row in zip(labels, rows):
            groups[g].append(row)
        return {g: summary(v) for g, v in sorted(groups.items(), key=lambda v: (-len(v[1]), v[0]))}
    alike = ["a tie in either" if len(p) != 1 or len(q) != 1 else "they agree" if p == q else "they differ"
             for p, q in zip(picks["descendants"], picks["children"])]
    details = {
        "branch": split(branches), "year filed": split([a["year"] for a in keys]),
        "number of candidates": split([str(len(r["candidates"])) for r in roster]),
        "descendants and children": split(alike),
        "lead without each large branch, points": {
            k: {b: percent(v, n - branches.count(b)) for b, v in without(lead, branches).items()}
            for k, lead in leads.items()},
        "folders": [{k: v if isinstance(v, str) else str(v) for k, v in row.items()} for row in rows],
    }
    return public, details
