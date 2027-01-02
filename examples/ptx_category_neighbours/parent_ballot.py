#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Does the parent with the fewest descendants tell more about a category than the one with the fewest
children? The blind ballot of docs/proposals/CATEGORY_PARENT_TEST_PLAN.md, and its score. CPU:

    python3 parent_ballot.py draw                                   # how many categories there are to draw from
    python3 parent_ballot.py make DIR
    python3 parent_ballot.py check DIR --frozen SHA                 # makes it all again and compares
    python3 parent_ballot.py pin DIR --frozen SHA
    python3 parent_ballot.py score DIR --frozen SHA --answers SHA --out result.json

``make`` writes a few packets for each judge, key.json, which no judge may see, and frozen.json with the
hashes of everything. Each judge gets every category once, in an order of its own and with A and B in
random places, and 20 of them a second time in another packet, with A and B the other way round. Answers,
failed tries, judges.json and the two SHA work as in loop_ballot.py. Every rule of the score is in the plan.
"""

import argparse
import collections
import json
import math
from pathlib import Path

import categories as C
import compare as Q
import descendants as D
import full_graph_loops as F
import loop_ballot as B
import numpy as np

DATA, OTHER, CAP = "wide_enwiki", "wide_simplewiki", 32
DRAWN, REPEATS, SIZE, SEED = 300, 20, 40, 0
FLOOR, AGREE, SAME_AGAIN = 100, 0.70, 14
CLEAR = 2 / 3                                           # the share of the decided that makes a clear result
ARMS = ("descendants", "children")                      # the one the test is about, and its control
SAYS = ("a", "b", "same", "unsure")
# shown in DESCENDANTS.md, so whoever wrote this has seen their two parents
SHOWN = ("Computer_vision", "Determinacy", "Hypertext_Transfer_Protocol", "Abstract_data_types", "Awards_by_subject",
         "Process_safety", "Mechanics_journals", "Companies_by_continent")
EXAMPLES = {"Lighthouses_in_Ireland", "Lighthouses", "Buildings", "Violins", "1550s_introductions", "Stringed_instruments"}
HERE = Path(__file__).resolve().parent
PROMPT, PLAN = HERE / "parent_ballot_prompt.txt", C.REPO / "docs" / "proposals" / "CATEGORY_PARENT_TEST_PLAN.md"
PINNED = [PLAN, PROMPT, HERE / "results" / "parent_ballot_calibration.json", *(HERE / f"{x}.py" for x in (
    "parent_ballot", "parent_ballot_calibration", "loop_ballot", "categories", "compare", "descendants", "cycle_cuts",
    "full_graph_loops", "full_graph_entropy", "encode_titles", "meaning"))]


def pool(g, other, shown=SHOWN, cap=CAP):
    """[(category, its parent with the fewest descendants, its parent with the fewest children)] where the two
    differ, in order of title, and how many were left out and why. The pick with the fewest descendants has to be
    the same when the categories of a cycle are tied, with the fewest links cut that the baseline cuts, and with each other
    set as small, one cycle's group at a time, so the test isn't about that. The first link wins a tie."""
    orders, cuts, _ = Q.orders_of(g)
    pick = {k: Q.chosen(g, cap, orders[k]) for k in ("children", "spans", "cut")}
    arcs = [(p, c) for c, p in g.links]
    cut, moves = {k for one in cuts for k in one.links}, set()
    for one in cuts:
        for ks in (one.optimal or [])[1:]:
            other_pick = Q.chosen(g, cap, Q.K.spans_without(g.n, arcs, sorted(cut - set(one.links) | set(ks))))
            moves.update(x for x, p in other_pick.items() if p != pick["cut"][x])
    on_cycle, name = {v for one in cuts for v in one.nodes}, lambda v: g.names[v - 1]
    out, why = [], collections.Counter()
    for x in sorted(pick["children"], key=name):
        few, control = pick["cut"][x], pick["children"][x]
        reason = ("same parent" if few == control else "in the other graph" if name(x) in other else
                  "shown before" if name(x) in shown else "on a cycle" if x in on_cycle else
                  "the pick depends on how cycles are handled" if few != pick["spans"][x] or x in moves else None)
        why[reason or "in the pool"] += 1
        if reason is None:
            out.append((x, few, control))
    return out, dict(why)


def draw(rows, most=DRAWN, seed=SEED):
    """``most`` of them, in random order, no category standing in two: neither as one filed nor as a parent."""
    used, out = set(), []
    for i in np.random.default_rng([seed, 0]).permutation(len(rows)).tolist():
        if not used & set(rows[i]) and len(out) < most:
            used |= set(rows[i])
            out.append(rows[i])
    return out


def near(g, rows, most=CAP):
    """A square of truths: which two items are near, because a link joins a category of one to a category of the
    other, or because two such categories share a parent with at most ``most`` children. Each is near itself.
    Nothing is passed on: what is near a near item isn't near for that."""
    out, under = np.eye(len(rows), dtype=bool), collections.defaultdict(set)
    at = {v: i for i, row in enumerate(rows) for v in row}
    for v, i in at.items():
        for p in g.up.get(v, ()):
            if p in at:
                out[i, at[p]] = out[at[p], i] = True
            if g.size[p] <= most:
                under[p].add(i)
    for some in under.values():
        some = sorted(some)
        out[np.ix_(some, some)] = True
    return out


def deal(count, repeats, rng, size=SIZE):
    """Packets of (place, whether it is the second copy). The two copies are never in one packet."""
    packets = [[] for _ in range(max(2, math.ceil((count + len(repeats)) / size)))]
    for k, i in enumerate(rng.permutation(count).tolist()):
        packets[k % len(packets)].append((i, False))
    for i in repeats:
        min((x for x in packets if (i, False) not in x), key=len).append((i, True))
    return [[x[j] for j in rng.permutation(len(x))] for x in packets]


def make(items, prompt, judges=B.JUDGES):
    """(the packets as {file name: text}, the key). ``items`` are {"category", "descendants", "children"}."""
    repeats = sorted(np.random.default_rng([SEED, 1]).choice(len(items), min(REPEATS, len(items)), replace=False).tolist())
    files, key = {}, {"items": items, "repeats": repeats, "numbers": {}}
    show = lambda t: t.replace("_", " ")  # noqa: E731
    for n, judge in enumerate(judges, 2):
        rng = np.random.default_rng([SEED, n])
        first = rng.permutation(np.arange(len(items)) % 2).tolist()       # which arm is A: each one half the time
        number, mine = 0, {}
        for k, packet in enumerate(deal(len(items), repeats, rng)):
            lines = []
            for i, second in packet:
                number += 1
                a = ARMS[first[i] ^ second]
                b = ARMS[1 - ARMS.index(a)]
                mine[f"{number:03}"] = [i, second, a]
                lines.append(f"{number:03}  {show(items[i]['category'])} | A: {show(items[i][a])} | B: {show(items[i][b])}\n")
            files[f"{judge}_{k:02}.txt"] = prompt.rstrip("\n") + "\n\n" + "".join(lines)
        key["numbers"][judge] = mine
    return files, key


def lead_needed(won, close):
    """How many more wins than losses, or the reverse, are needed at 5% when items that are near may go the same
    way. ``close`` is ``near`` of the decided items. The spread is taken around a half, as if neither arm were
    better, and never as less than for items that have nothing to do with each other."""
    u = np.array(won, dtype=float) - 0.5
    return 2 * 1.96 * math.sqrt(max(float(u @ close @ u), len(u) / 4))


def verdict(t, judges):
    if judges["agreement"] < AGREE or min(judges["same_again"].values()) < SAME_AGAIN:
        return "can't be judged this way"
    if t["decided"] < FLOOR:
        return "inconclusive: too few categories decided"
    for won, name in ((t["won"], ARMS[0]), (t["lost"], ARMS[1])):
        if won >= CLEAR * t["decided"] - 1e-9:
            return f"both judges clearly prefer the parent with the fewest {name}"
    return "no clear difference"


def tally(key, said):
    """``said`` is {judge: {number: answer}}. A category is decided if both judges name the same parent."""
    items, first, again = key["items"], {}, {}
    where = {j: collections.Counter() for j in key["numbers"]}
    for judge, numbers in key["numbers"].items():
        first[judge], again[judge] = {}, {}
        for number, (i, second, a) in numbers.items():
            s = said[judge][number]
            names = s if s in ("same", "unsure") else a if s == "a" else ARMS[1 - ARMS.index(a)]
            (again if second else first)[judge][i] = names
            if not second:
                where[judge][s] += 1
    one, two = (first[j] for j in key["numbers"])
    every, n = range(len(items)), len(items)
    all_say = ARMS + ("same", "unsure")
    by = {j: {s: sum(first[j][i] == s for i in every) for s in all_say} for j in first}
    same = sum(one[i] == two[i] for i in every) / n
    chance = sum(math.prod(x[s] / n for x in by.values()) for s in all_say)
    judges = {"categories": n, "agreement": same, "kappa": (same - chance) / (1 - chance) if chance < 1 else None,
              "answers": by, "places": {j: {s: c[s] for s in SAYS} for j, c in where.items()},
              "same_again": {j: sum(again[j][i] == first[j][i] for i in again[j]) for j in again},
              "repeated": len(key["repeats"])}

    def result(name):
        """won, lost or why not, of each category."""
        out = []
        for i in every:
            x, y = one[i], two[i]
            out.append("won" if x == y == name else "lost" if x == y and x in ARMS else "both say same" if x == y == "same"
                       else "unsure" if "unsure" in (x, y) else "opposite" if x in ARMS and y in ARMS else "one says same")
        return out

    def count(some):
        c = collections.Counter(some)
        return {k: c[k] for k in ("won", "lost", "opposite", "one says same", "both say same", "unsure")}
    each = result(ARMS[0])
    t = count(each)
    at = [i for i in every if each[i] in ("won", "lost")]
    won = [int(each[i] == "won") for i in at]
    t.update(decided=len(at), share_won=sum(won) / len(at) if at else None)
    t["share_of_all_if_every_undecided_one_were"] = {"lost": t["won"] / n, "won": (n - t["lost"]) / n}
    close = np.zeros((n, n), dtype=bool)
    for i, js in enumerate(key["near"]):
        close[i, js] = True
    t["verdict"] = verdict(t, judges)
    described = {"sign_test_p": B.sign_test(t["won"], t["lost"])["p"], "lead": t["won"] - t["lost"],
                 "lead_needed_with_near_items_together": lead_needed(won, close[np.ix_(at, at)])}
    split = collections.defaultdict(list)
    for i, x in enumerate(items):
        split["a housekeeping title" if x["admin"] else "no housekeeping title"].append(each[i])
        split["a tie in one of the counts" if x["tie"] else "no tie in either count"].append(each[i])
        split["one parent is below the other" if x["nested"] else "neither parent is below the other"].append(each[i])
    # a judge who names a parent counts one, whatever the other says
    votes = {s: sum(first[j][i] == s for j in first for i in every) for s in ARMS}
    return {"judges": judges, **t, "only_described": {**described, "votes": votes, **{
        k: count(v) for k, v in sorted(split.items())}}, "each": each}


def spans_after_the_cut(g):
    """The baseline's count of descendants, with its cut."""
    return Q.orders_of(g)[0]["cut"]


def built(rehearsal=False):
    """({file name: text} of the whole ballot, frozen.json as an object)."""
    items, close, about = ballot_items()
    if len(items) < DRAWN:
        raise SystemExit("fewer categories than planned")
    files, key = make(items, PROMPT.read_text(encoding="utf-8"))
    files["key.json"] = json.dumps({**key, "near": close}, ensure_ascii=False) + "\n"
    return files, {"rehearsal": rehearsal, "commit": F.git("rev-parse", "HEAD"), **about, "numpy": np.__version__,
                   "script_sha256": B.digest(Path(__file__).read_bytes()),
                   "pinned": {str(p.relative_to(C.REPO)): B.digest(p.read_bytes()) for p in PINNED},
                   "files": {name: B.digest(text) for name, text in sorted(files.items())}}


def ballot_items(most=DRAWN):
    """(the items for ``make``, what is near what, how the pool came about), from the two pinned graphs."""
    F.slice_titles({k: F.SLICES[k] for k in (DATA, OTHER)})                # stops if either isn't the pinned one
    g = C.load(DATA)
    rows, why = pool(g, set(C.load(OTHER).names))
    drawn = draw(rows, most)
    name = lambda v: g.names[v - 1]  # noqa: E731
    if EXAMPLES & {name(v) for row in drawn for v in row}:
        raise SystemExit("an example of the prompt is in the test")
    below = spans_after_the_cut(g)

    def tie(x, few, control):
        """Whether the first link had to settle either pick."""
        fits = D.eligible(g, CAP, x)
        return sum(below[p] == below[few] for p in fits) > 1 or sum(g.size[p] == g.size[control] for p in fits) > 1
    items = [{"category": name(x), "descendants": name(few), "children": name(control),
              "admin": any(F.ADMIN.search(name(v)) for v in (x, few, control)),
              "tie": tie(x, few, control),
              "nested": few in D.walk(control, g.down) or control in D.walk(few, g.down)} for x, few, control in drawn]
    close = near(g, drawn)
    about = {"pool": why, "drawn": len(drawn), "could_be_drawn": len(draw(rows, len(rows))),
             "graphs": {k: F.SLICES[k] for k in (DATA, OTHER)}, "cap": CAP, "seed": SEED,
             "others_near_each": round(float(close.sum(1).mean() - 1), 2), "most_near_one": int(close.sum(1).max() - 1)}
    return items, [np.flatnonzero(row).tolist() for row in close], about


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    do = ap.add_subparsers(dest="do", required=True)
    do.add_parser("draw")
    m, again, pin, s = (do.add_parser(x) for x in ("make", "check", "pin", "score"))
    for x in (m, again, pin, s):
        x.add_argument("ballot", type=Path)
    m.add_argument("--rehearsal", action="store_true", help="to try the code: not a ballot for judges")
    for x in (again, pin, s):
        x.add_argument("--frozen", required=True, help="the SHA-256 of frozen.json, as committed before any answer")
    s.add_argument("--answers", required=True, help="the SHA-256 of answers.json, as committed before the score")
    s.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.do == "draw":
        print(json.dumps(ballot_items()[2], indent=1))                     # numbers only, no title
        return
    if a.do == "make":
        if F.git("status", "--porcelain", "-uno") and not a.rehearsal:
            raise SystemExit("a tracked file was changed")
        files, frozen = built(a.rehearsal)
        a.ballot.mkdir(parents=True)                                       # an earlier ballot stops it here
        for name, text in files.items():
            (a.ballot / name).write_text(text, encoding="utf-8")
        B.new(a.ballot / "frozen.json", json.dumps(frozen, indent=1) + "\n")
        return
    frozen = B.frozen_at(a.ballot, a.frozen, __file__)
    if any(B.digest((C.REPO / p).read_bytes()) != sha for p, sha in frozen["pinned"].items()):
        raise SystemExit("not what was frozen")
    if a.do == "check":
        if {**built(frozen["rehearsal"])[1], "commit": None} != {**frozen, "commit": None}:
            raise SystemExit("made again, it isn't the same ballot")
        print("the same ballot")
        return
    said, used = B.said_in(a.ballot, frozen, SAYS)
    if a.do == "pin":
        B.new(a.ballot / "answers.json", json.dumps({"frozen_sha256": a.frozen, "files": used}, indent=1) + "\n")
        return
    pinned = (a.ballot / "answers.json").read_bytes()
    if B.digest(pinned) != a.answers or json.loads(pinned) != {"frozen_sha256": a.frozen, "files": used}:
        raise SystemExit("not the answers that were pinned")
    key = json.loads((a.ballot / "key.json").read_text(encoding="utf-8"))
    out = {"rehearsal": frozen["rehearsal"], **tally(key, said), "frozen_sha256": a.frozen, "answers_sha256": a.answers}
    text = json.dumps(out, indent=1) + "\n"
    B.new(a.out, text)
    print(json.dumps({k: v for k, v in out.items() if k != "each"}, indent=1))


if __name__ == "__main__":
    main()
