#!/usr/bin/env python3
"""From the readers' answers to the links that should go. Once, offline.

    python3 cuts.py QUESTIONS ANSWERS EDITORS --frozen-sha256 HEX --answers-sha256 HEX --editors-sha256 HEX --out FOLDER

See docs/proposals/REAL_LOOPS_READING_PLAN.md. A link is wrong only if both readers say so. A knot is settled if leaving out wrong links
breaks all its loops, and then the fewest go. If a reader misses a bar, or the cuts are clearly not those of Wikipedia's editors, there's no list.
result.json holds totals only. cuts.json has every knot, link and answer.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from fractions import Fraction
from math import prod
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE)]
import editors as e  # noqa: E402
import questions as q  # noqa: E402

sys.path[:0] = [str(q.LOOPS)]
import cycle_cuts as K  # noqa: E402

PLAIN_BAR, AGAIN_BAR, EDITORS_LEAST, EDITORS_BAR = 27, 32, 20, 0.6
STEPS = 20_000
TURN = {"1 under 2": "2 under 1", "2 under 1": "1 under 2"}
LINK = {"1 under 2": "right", "2 under 1": "wrong way round", "either": "either", "neither": "neither", "unsure": "unsure"}
WRONG = {"wrong way round", "neither"}
CLEAR = set(TURN)


def checks(rows, got):
    """Of one reader: the plain cases, and the questions that were asked twice."""
    first = {frozenset((r["first"], r["second"])): i for i, r in rows.items() if r["kind"] == "question"}
    plain = [got[i] == r["answer"] for i, r in rows.items() if r["kind"] == "plain"]
    pairs = [(got[first[frozenset((r["first"], r["second"]))]], TURN.get(got[i], got[i])) for i, r in rows.items() if r["kind"] == "again"]
    clear = [a == b for a, b in pairs if a in CLEAR and b in CLEAR]
    out = {"plain cases right": sum(plain), "of": len(plain), "same again": sum(a == b for a, b in pairs), "of twice": len(pairs),
           "clear both times": len(clear), "and the same way": sum(clear)}
    return {**out, "passes": out["plain cases right"] >= PLAIN_BAR and out["same again"] >= AGAIN_BAR}


def said(rows, answers):
    """{(child, parent): {reader: what it says of that link}}, for both directions of every question."""
    out = {}
    for i, r in rows.items():
        if r["kind"] == "question":
            a, b = r["first"], r["second"]
            out[a, b] = {reader: LINK[got[i]] for reader, got in answers.items()}
            out[b, a] = {reader: LINK[TURN.get(got[i], got[i])] for reader, got in answers.items()}
    return out


class TooTangled(Exception):
    pass


def smallest(links, wrong):
    """Every smallest set of wrong links without which no loop is left, as sorted places; [] if the wrong ones aren't enough."""
    arcs, steps = {i: (p, c) for i, (c, p) in enumerate(links)}, 0
    if K.shortest_cycle(arcs, set(wrong)) is not None:
        return []

    def search(gone, kept, left):
        nonlocal steps
        steps += 1
        if steps > STEPS:
            raise TooTangled
        loop = K.shortest_cycle(arcs, gone)
        if loop is None:
            yield sorted(gone)
            return
        if left:
            for i in loop:
                if i in wrong and i not in kept:
                    yield from search(gone | {i}, kept, left - 1)
                    kept = kept | {i}
    size = 0
    while True:
        found = sorted(search(frozenset(), frozenset(), size))
        if found:
            return found
        size += 1


def weight(knot, cut):
    """How much broader the parents of these links are than their children, by counts of descendants. Exact, so that ties are ties."""
    below = dict(zip(knot["members"], knot["below"]))
    return prod((Fraction(1 + below[p], 1 + below[c]) for c, p in (knot["links"][i] for i in cut)), start=Fraction(1))


def choose(knot, says):
    """{state, cut, as good, picked by} for one knot."""
    links = [tuple(v) for v in knot["links"]]
    wrong = {i for i, v in enumerate(links) if all(s in WRONG for s in says[v].values())}
    try:
        found = smallest(links, wrong)
    except TooTangled:
        return {"state": "too tangled", "cut": None, "as good": [], "picked by": None}
    if not found:
        return {"state": "open", "cut": None, "as good": [], "picked by": None}
    for cut in found:                                   # checked by something that shares nothing with the search
        rest = [v for i, v in enumerate(links) if i not in cut]
        if not e.free_of_loops(knot["members"], rest) or any(e.free_of_loops(knot["members"], [*rest, links[i]]) for i in cut):
            raise RuntimeError("a cut leaves a loop, or has a link too many")
    left, by = found, "the only one"
    for name, value in (("both say the wrong way round", lambda cut: -sum(set(says[links[i]].values()) == {"wrong way round"} for i in cut)),
                        ("counts of descendants", lambda cut: weight(knot, cut)), ("file order", lambda cut: cut)):
        if len(left) > 1:
            best = min(map(value, left))
            left, by = [cut for cut in left if value(cut) == best], name
    return {"state": "settled", "cut": left[0], "as good": found, "picked by": by}


def rules(knot, chosen):
    """Whether the smallest cut that counts, or file order, make is among those just as good: for counts a share, as they can tie."""
    arcs = {i: (p, c) for i, (c, p) in enumerate(knot["links"])}
    sets, _, done, _ = K.smallest_sets(arcs, STEPS, K.back_arcs(arcs))
    if not done:
        return None
    least = min(weight(knot, v) for v in sets)
    mine = [v for v in sets if weight(knot, v) == least]
    return {"counts": sum(v in chosen["as good"] for v in mine) / len(mine), "file order": float(sets[0] in chosen["as good"]), "choices": len(sets),
            "chance": sum(v in chosen["as good"] for v in sets) / len(sets)}


def outside(rows):
    """The check against Wikipedia's editors, on pairs of (knot's choice, what became of the knot)."""
    def count(some):
        by_editors = [(c, s) for c, s in some if s["whole"] and s["settled"]]
        both = [(k, c, s) for k, c, s in ((c["links"], c, s) for c, s in by_editors) if c["state"] == "settled"]
        match = lambda links, cut, s: all(links[i] in s["taken out"] for i in cut)
        return {"knots": len(some), "every category is still there": sum(s["whole"] for _, s in some), "settled by editors": len(by_editors),
                "settled by both": len(both), "the chosen cut was made by editors": sum(match(k, c["cut"], s) for k, c, s in both),
                "one just as good was": sum(any(match(k, cut, s) for cut in c["as good"]) for k, c, s in both),
                "at least one link of it went": sum(any(k[i] in s["taken out"] for i in c["cut"]) for k, c, s in both)}
    sure, unsure = count([v for v in rows if v[1]["sure"]]), count([v for v in rows if not v[1]["sure"]])
    n, hit = sure["settled by both"], sure["the chosen cut was made by editors"]
    return {"by page number and name": sure, "renamed or without a number, decides nothing": unsure,
            "verdict": "no outside check, too few" if n < EDITORS_LEAST else "passes" if hit >= EDITORS_BAR * n else "fails"}


def work_out(items, key, answers, today):
    """(result with totals only, every knot)"""
    rows = key["rows"]
    if any(set(got) != set(rows) for got in answers.values()) or set(answers) != set(q.READERS):
        raise SystemExit("the answers aren't whole")
    trust, says = {r: checks(rows, got) for r, got in answers.items()}, said(rows, answers)
    knots = []
    for k in key["knots"]:
        now = e.since(k, today)
        knots.append({**k, "says": [says[tuple(v)] for v in k["links"]], **choose(k, says), "editors": now})
    against = outside([(k, k["editors"]) for k in knots])
    why = [f"{r} missed a bar" for r, v in trust.items() if not v["passes"]] + ["the cuts aren't those of Wikipedia's editors"] * (against["verdict"] == "fails")
    asked = [i for i, r in rows.items() if r["kind"] == "question"]
    both = [tuple(got[i] for got in answers.values()) for i in asked]
    settled = [k for k in knots if k["state"] == "settled"]
    compared = [v for v in (rules(k, k) for k in settled) if v]
    mean = lambda name: round(100 * sum(v[name] for v in compared) / len(compared), 1) if compared else None
    return {
        "list": not why, "why not": why, "readers": trust, "editors": against, "questions": len(asked),
        "both readers say the same": sum(a == b for a, b in both), "answers": {r: dict(Counter(got[i] for i in asked).most_common()) for r, got in answers.items()},
        "links": dict(Counter(" / ".join(s.values()) for k in knots for s in k["says"]).most_common()),
        "knots": {s: sum(k["state"] == s for k in knots) for s in ("settled", "open", "too tangled")},
        "settled by size": {str(n): [sum(k["state"] == "settled" for k in knots if len(k["members"]) == n), sum(len(k["members"]) == n for k in knots)]
                            for n in sorted({len(k["members"]) for k in knots})},
        "settled with a title about running Wikipedia, or by year or kind": [sum(map(admin, settled)), sum(map(admin, knots))],
        "picked by": dict(Counter(k["picked by"] for k in settled).most_common()), "links that go": sum(len(k["cut"]) for k in settled),
        "only described, in settled knots": {"knots": len(compared), "counts make one of the cuts, percent": mean("counts"), "file order does": mean("file order"),
                                             "chance does": mean("chance")}}, knots


def admin(knot):
    return any(q.F.ADMIN.search(m) for m in knot["members"])


def table(key, knots, result):
    """The list itself: child, parent and why, one link to a line. Only if nothing stands against it."""
    if not result["list"]:
        return None
    out = [(x, x, "filed under itself") for x in key["filed under itself"]]
    for k in knots:
        for i in k["cut"] or ():
            out.append((*k["links"][i], f"claude: {k['says'][i]['claude']}; terra: {k['says'][i]['terra']}; picked by: {k['picked by']}"))
    return "child\tparent\twhy\n" + "".join("\t".join(v) + "\n" for v in out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    for name in ("questions", "answers", "editors"):
        ap.add_argument(name, type=Path)
    for name in ("--frozen-sha256", "--answers-sha256", "--editors-sha256"):
        ap.add_argument(name, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    items, key, _ = q.load(a.questions, a.frozen_sha256)
    data, seen = a.answers.read_bytes(), a.editors.read_bytes()
    if q.sha(data) != a.answers_sha256 or q.sha(seen) != a.editors_sha256:
        raise SystemExit("these aren't the answers, or what came from Wikipedia, that were approved")
    seen = json.loads(seen)
    if seen["frozen"] != a.frozen_sha256 or seen["code"] != q.code("editors.py"):
        raise SystemExit("what came from Wikipedia is for other questions, or from other code")
    a.out.mkdir(mode=0o700)                             # refuses a second try
    result, knots = work_out(items, key, json.loads(data), seen["today"])
    bound = {"frozen": a.frozen_sha256, "answers": a.answers_sha256, "editors": a.editors_sha256, "code": q.code("cuts.py", "editors.py")}
    (a.out / "cuts.json").write_bytes(q.dump([{"bound to": bound, "knots": knots}]))
    listed = table(key, knots, result)
    if listed:
        (a.out / "links_to_leave_out.tsv").write_text(listed, encoding="utf-8")
    (a.out / "result.json").write_text(json.dumps({"bound to": bound, **result}, indent=1) + "\n")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
