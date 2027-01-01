#!/usr/bin/env python3
"""Totals from the picks. Steps 1 to 6 of "What gets reported" in the plan.

This set describes John's filing in one export. There are no p-values and no claim about other folders.

Whole-set totals are published in full. In a breakdown (branch, year, kind of link, empty candidates) a group of
fewer than SMALL folders is merged into "all others", and a count below SMALL is withheld together with enough
other groups that subtraction from the whole-set totals gives only a sum.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from fractions import Fraction
from math import lcm

SMALL = 5
LEAD = Fraction(10, 100)
OTHERS = "all others"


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


def verdict(lead, branches):
    """`lead` holds one difference per folder. 10 points on all of them, and the same side without each of the
    three largest branches in turn."""
    n = len(lead)
    total = sum(lead)
    rest = [sum(d for d, b in zip(lead, branches) if b != big) for big in largest_branches(branches)]
    if n and total >= LEAD * n and all(r > 0 for r in rest):
        return "fits this set better"
    if n and total <= -LEAD * n and all(r < 0 for r in rest):
        return "fits this set worse"
    return "no clear difference on this set"


# ---- small groups ------------------------------------------------------------------------------------------

def merge_small(labels):
    """Labels with groups of fewer than SMALL folders put into "all others", which must reach SMALL too."""
    n = Counter(labels)
    small = {g for g in n if n[g] < SMALL}
    while small and sum(n[g] for g in small) < SMALL and len(small) < len(n):
        small.add(min((g for g in n if g not in small), key=lambda g: (n[g], str(g))))
    return [OTHERS if g in small else g for g in labels]


def withheld(cells):
    """Groups whose counts can't be shown. `cells` maps a group to counts that add up to its size.

    What is withheld can be worked out as a sum, because the whole-set totals are public. So the sum itself has to
    be made of two groups or more with no small count, and groups are added until it is.
    """
    hide = {g for g, c in cells.items() if min(c) < SMALL}
    while hide and len(hide) < len(cells):
        pooled = [sum(v) for v in zip(*(cells[g] for g in hide))]
        if min(pooled) >= SMALL:                # never true of one group alone, which has a small count
            break
        hide.add(min((g for g in cells if g not in hide), key=lambda g: (sum(cells[g]), str(g))))
    return hide


def breakdown(labels, rows):
    """One breakdown: for each group its size, its blind-pick rate and each rule's counts where they can be shown."""
    labels = merge_small(labels)
    groups = defaultdict(list)
    for g, r in zip(labels, rows):
        groups[g].append(r)
    if len(groups) < 2:
        return {"note": "fewer than two groups of five or more folders"}, {}
    cells = {name: {g: count(rs) for g, rs in groups.items()} for name, count in COLUMNS.items()}
    hidden = {name: withheld(c) for name, c in cells.items()}
    out = {}
    for g in sorted(groups, key=lambda g: (g == OTHERS, -len(groups[g]), str(g))):
        out[g] = {"folders": len(groups[g]),
                  "blind pick, percent": percent(sum(r["blind"] for r in groups[g]), len(groups[g]))}
        for name, parts in PARTS.items():
            out[g][name] = ("withheld" if g in hidden[name]
                            else dict(zip(parts, map(num, cells[name][g]))))
    return out, {name: set(groups) - hidden[name] for name in COLUMNS}


def _right(name):
    return lambda rs: (sum(r[name] for r in rs), sum(1 - r[name] for r in rs))


COLUMNS = {"size": _right("size"), "meaning": _right("meaning"),
           "both": lambda rs: tuple(sum(r["both"] == v for r in rs) for v in ("right", "wrong", "no answer"))}
PARTS = {"size": ("right", "wrong"), "meaning": ("right", "wrong"), "both": ("right", "wrong", "no answer")}


# ---- the made-up baseline ----------------------------------------------------------------------------------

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

def grade(roster, answers, picks, both):
    """(public totals, private rows). `picks` maps each rule to its pick for every folder, in roster order."""
    n = len(roster)
    keys = [answers[r["id"]] for r in roster]
    got = {name: [credit(p, r, k["main"]) for p, r, k in zip(ps, roster, keys)] for name, ps in picks.items()}
    blind = [Fraction(1, len(r["candidates"])) for r in roster]
    outcome = ["no answer" if p is None else "right" if credit(p, r, k["main"]) else "wrong"
               for p, r, k in zip(both, roster, keys)]
    rows = [{"id": r["id"], "size": s, "meaning": m, "both": o, "blind": b}
            for r, s, m, o, b in zip(roster, got["size"], got["meaning"], outcome, blind)]
    branches = [k["branch"] for k in keys]
    big = largest_branches(branches)
    named = {b: f"branch {i + 1}" for i, b in
             enumerate(sorted(Counter(branches), key=lambda b: (-branches.count(b), b)))}

    tables, shown = {}, {}
    for title, labels in (("branch", [named[b] for b in branches]),
                          ("year filed", [k["year"] for k in keys]),
                          ("kind of link", [k["link"] for k in keys]),
                          ("a candidate is empty but for shortcuts",
                           ["yes" if any(c["size"] == 0 < c["size_with_shortcuts"] for c in r["candidates"]) else "no"
                            for r in roster])):
        tables[title], shown[title] = breakdown(labels, rows)

    def compare(a, b, needs):
        """A comparison on all folders, then without each large branch. Leaving a branch out gives its own counts
        by subtraction, so the exact lead is shown only where the branch table shows them."""
        lead = [x - y for x, y in zip(a, b)]
        out = {"lead, points": percent(sum(lead), n), "wording": verdict(lead, branches), "without": {}}
        for g in big:
            rest = [d for d, v in zip(lead, branches) if v != g]
            open_ = all(named[g] in shown["branch"].get(c, ()) for c in needs)
            out["without"][named[g]] = {
                "folders": len(rest), "side": "ahead" if sum(rest) > 0 else "behind" if sum(rest) < 0 else "level",
                "lead, points": percent(sum(rest), len(rest)) if open_ else "withheld"}
        return out

    size, mean = got["size"], got["meaning"]
    single = [len(p) == 1 and len(q) == 1 for p, q in zip(picks["size"], picks["meaning"])]
    pairs = Counter((int(s), int(m)) if one else "tie" for s, m, one in zip(size, mean, single))
    answered = [o != "no answer" for o in outcome]
    k = sum(answered)
    apart = [not a and one for a, one in zip(answered, single)]
    public = {
        "scope": "describes these folders only; no significance test",
        "folders": n,
        "blind pick, percent": percent(sum(blind), n),
        "rules": {name: {"right": num(sum(v)), "percent": percent(sum(v), n), "ties": sum(len(p) > 1 for p in picks[name])}
                  for name, v in got.items()},
        "comparisons": {"size against a blind pick": compare(size, blind, ["size"]),
                        "meaning against a blind pick": compare(mean, blind, ["meaning"]),
                        "meaning against size": compare(mean, size, ["size", "meaning"])},
        "meaning against size, folder by folder": {
            "both right": pairs[1, 1], "only meaning right": pairs[0, 1], "only size right": pairs[1, 0],
            "neither right": pairs[0, 0], "a tie in either": pairs["tie"]},
        "both or no answer": {
            "right": outcome.count("right"), "wrong": outcome.count("wrong"), "no answer": n - k,
            "answered, percent": percent(k, n), "right where it answers, percent": percent(outcome.count("right"), k),
            "blind pick there, percent": percent(sum(b for b, a in zip(blind, answered) if a), k),
            "where the two rules differ": {
                "folders": sum(apart),
                "size right": num(sum(s for s, a in zip(size, apart) if a)),
                "meaning right": num(sum(m for m, a in zip(mean, apart) if a)),
                "blind pick, percent": percent(sum(b for b, a in zip(blind, apart) if a), sum(apart))}},
        "breakdowns": tables,
        "hypothetical: main parents drawn evenly and independently": {
            name: blind_spread(picks[name], roster) for name in ("size", "meaning")},
    }
    private = [{**{k: v if isinstance(v, str) else str(v) for k, v in row.items()}} for row in rows]
    return public, private
