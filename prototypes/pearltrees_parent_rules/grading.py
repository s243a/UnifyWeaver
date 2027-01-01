#!/usr/bin/env python3
"""Totals from the picks. Steps 1 to 6 of "What gets reported" in the plan.

This set describes John's filing in one export. There are no p-values and no claim about other folders.

`public` holds totals for the whole set, and a yes or no on whether each lead holds without the largest branches.
`details` breaks the same picks down by branch, year, kind of link and so on. It is for John and stays private,
because counts of a few folders could be worked out from several tables together.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from fractions import Fraction
from math import lcm

LEAD = Fraction(10, 100)


def num(v):
    """A count as an integer, and shared credit from ties as a rounded number."""
    return int(v) if Fraction(v).denominator == 1 else round(float(v), 3)


def percent(a, n):
    return round(100 * float(a) / n, 1) if n else None


def credit(pick, entry, main):
    ids = [entry["candidates"][i]["id"] for i in pick]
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


def blind_spread(picks, roster):
    """Spread of a rule's score if each main parent were drawn evenly and independently from its candidates.
    Worked out folder by folder, with no random draws."""
    unit = lcm(*(len(p) for p in picks))
    hits = [Fraction(len(p), len(r["candidates"])) for p, r in zip(picks, roster)]
    dist = {0: 1.0}
    for p, h in zip(picks, hits):
        hit, step, new = float(h), unit // len(p), defaultdict(float)
        for v, q in dist.items():
            new[v] += q * (1 - hit)
            new[v + step] += q * hit
        dist = new

    def at(level):
        run = 0.0
        for v in sorted(dist):
            run += dist[v]
            if run >= level - 1e-9:
                return num(Fraction(v, unit))
    return {"average": round(float(sum(h / len(p) for p, h in zip(picks, hits))), 1), "middle 90%": [at(0.05), at(0.95)]}


# ---- report ------------------------------------------------------------------------------------------------

def summary(rows):
    n = len(rows)
    return {"folders": n, "blind pick, percent": percent(sum(r["blind"] for r in rows), n),
            **{name: {"right": num(sum(r[name] for r in rows)), "percent": percent(sum(r[name] for r in rows), n)}
               for name in ("size", "meaning")},
            "both or no answer": {k: sum(r["both"] == k for r in rows) for k in ("right", "wrong", "no answer")}}


def grade(roster, answers, picks, both):
    """(public, details). `picks` maps each rule to its pick for every folder, in roster order."""
    n = len(roster)
    keys = [answers[r["id"]] for r in roster]
    got = {name: [credit(p, r, k["main"]) for p, r, k in zip(ps, roster, keys)] for name, ps in picks.items()}
    size, mean, blind = got["size"], got["meaning"], [Fraction(1, len(r["candidates"])) for r in roster]
    outcome = ["no answer" if p is None else "right" if credit(p, r, k["main"]) else "wrong"
               for p, r, k in zip(both, roster, keys)]
    rows = [{"id": r["id"], "size": s, "meaning": m, "both": o, "blind": b}
            for r, s, m, o, b in zip(roster, size, mean, outcome, blind)]
    branches = [k["branch"] for k in keys]
    leads = {"size against a blind pick": [s - b for s, b in zip(size, blind)],
             "meaning against a blind pick": [m - b for m, b in zip(mean, blind)],
             "meaning against size": [m - s for m, s in zip(mean, size)]}
    compared = {}
    for name, lead in leads.items():
        wording, holds = judge(lead, branches)
        compared[name] = {"lead, points": percent(sum(lead), n), "wording": wording,
                          "same side without each of the three largest branches": "yes" if holds else "no"}

    single = [len(p) == 1 and len(q) == 1 for p, q in zip(picks["size"], picks["meaning"])]
    pairs = Counter((int(s), int(m)) if one else "tie" for s, m, one in zip(size, mean, single))
    k = n - outcome.count("no answer")
    public = {
        "scope": "describes these folders only; no significance test",
        "folders": n,
        "blind pick, percent": percent(sum(blind), n),
        "rules": {name: {"right": num(sum(v)), "percent": percent(sum(v), n), "ties": sum(len(p) > 1 for p in picks[name])}
                  for name, v in got.items()},
        "comparisons": compared,
        "meaning against size, folder by folder": {
            "both right": pairs[1, 1], "only meaning right": pairs[0, 1], "only size right": pairs[1, 0],
            "neither right": pairs[0, 0], "a tie in either": pairs["tie"]},
        "both or no answer": {
            "right": outcome.count("right"), "wrong": outcome.count("wrong"), "no answer": n - k,
            "answered, percent": percent(k, n), "right where it answers, percent": percent(outcome.count("right"), k)},
        "hypothetical: main parents drawn evenly and independently": {
            name: blind_spread(picks[name], roster) for name in ("size", "meaning")},
    }

    def split(labels):
        groups = defaultdict(list)
        for g, row in zip(labels, rows):
            groups[g].append(row)
        return {g: summary(v) for g, v in sorted(groups.items(), key=lambda v: (-len(v[1]), v[0]))}
    empty = ["yes" if any(c["size"] == 0 < c["size_with_shortcuts"] for c in r["candidates"]) else "no" for r in roster]
    differ = ["they differ" if one and o == "no answer" else "a tie in either" if not one else "they agree"
              for one, o in zip(single, outcome)]
    details = {
        "branch": split(branches), "year filed": split([v["year"] for v in keys]),
        "kind of link": split([v["link"] for v in keys]), "a candidate is empty but for shortcuts": split(empty),
        "size and meaning": split(differ),
        "lead without each large branch, points": {
            name: {b: percent(v, n - branches.count(b)) for b, v in without(lead, branches).items()}
            for name, lead in leads.items()},
        "folders": [{"id": r["id"], "size": str(r["size"]), "meaning": str(r["meaning"]), "both": r["both"]} for r in rows],
    }
    return public, details
