#!/usr/bin/env python3
"""Public loops with one link added by us, which is the wrong one. Links only, no encoder.

See docs/proposals/PARENT_LOOP_TEST_PLAN.md. A lower category is made a parent of one that lies above it, and everything on a way from
the one to the other is then a loop. No name in it has a family that the direction layer learned from, and within each of the
two sets no two loops share a name or a family. The two sets do share names, so they aren't independent of each other.

    python3 loops.py           prints the totals
    python3 loops.py --write   writes loop_roster.jsonl and loop_roster_receipt.json, and never over files that are there
"""
from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "pearltrees_parent_rules")]
import direction_pairs as dp  # noqa: E402
import feature_table as ft  # noqa: E402
import pins  # noqa: E402
import public_examples as pe  # noqa: E402
import softmax as sm  # noqa: E402

ROSTER, RECEIPT = HERE / "loop_roster.jsonl", HERE / "loop_roster_receipt.json"
CODE = ("pins.py", "public_examples.py", "feature_table.py", "softmax.py", "direction_pairs.py", "loops.py",
        "../pearltrees_parent_rules/parent_rules.py")
SETS = {"main": (2, 5), "two": (1, 1)}          # how many steps the upper category lies above the lower one
POOLS = ("test", "examples", "mixed")


def unseen(up, held):
    """{name: pool} of the names whose family the layer didn't learn from and that aren't in a loop already."""
    barred = {dp.family(h) for h in held}
    above = {c: dp.above(up, c) for c in up}
    out = {}
    for n in sorted(set(up) | {p for ps in up.values() for p in ps}):
        pool = "examples" if dp.family(n) in barred else "test" if dp.side(n) == "test" else None
        if pool and not any(n in above.get(p, ()) for p in up.get(n, ())):
            out[n] = pool
    return out


def no_loop(members, links):
    """Whether these links, child to parent, close no loop."""
    left, todo = set(members), True
    while todo:
        todo = [m for m in left if not any(c == m and p in left for c, p in links)]
        left -= set(todo)
    return not left


def one_cuts(members, links):
    """The links that would each do: without that one there's no loop."""
    return [i for i in range(len(links)) if no_loop(members, links[:i] + links[i + 1:])]


def down(up):
    out = defaultdict(list)
    for c, ps in up.items():
        for p in ps:
            out[p].append(c)
    return out


def below(under, members):
    """{member: categories below it}, with every link inside the loop taken out. It makes no difference which link was added."""
    out = {}
    for m in members:
        seen, todo = {m}, [m]
        while todo:
            x = todo.pop()
            for c in under.get(x, ()):
                if c not in seen and not (x in members and c in members):
                    seen.add(c)
                    todo.append(c)
        out[m] = len(seen) - 1
    return out


def harm(up, under, had, members, added, cut):
    """What the original links lose if `cut` goes and the added link stays: pairs of a category and one above it that are lost, pairs that
    are new and false, and the categories whose number of descendants is then wrong. `had` is what was above each category."""
    if cut == added:
        return {"pairs lost": 0, "false pairs": 0, "wrong counts": 0}
    after = dict(up)
    after[cut[0]] = [p for p in after[cut[0]] if p != cut[1]]
    after[added[0]] = [*after.get(added[0], ()), added[1]]
    touched, todo = set(members), list(members)
    while todo:
        for c in under.get(todo.pop(), ()):
            if c not in touched:
                touched.add(c)
                todo.append(c)
    lost, new, net = 0, 0, Counter()
    for c in touched:
        a, b = had.get(c, {c}), set(dp.above(after, c))
        lost, new = lost + len(a - b), new + len(b - a)
        net.update(b - a)
        net.subtract(a - b)
    return {"pairs lost": lost, "false pairs": new, "wrong counts": sum(v != 0 for v in net.values())}


def roster(up, held):
    """[{set, members, links, added, cuts, below, harm, steps, pool, group}], in an order set by a hash. Links are [child, parent],
    sorted by name, and `added` and `cuts` are places among them."""
    up, out = dp.clean(up), []
    free, under, above = unseen(up, held), down(up), {c: dp.above(up, c) for c in up}
    had = {c: set(a) for c, a in above.items()}
    for what, (low, high) in SETS.items():
        found, used = [], set()
        for y in sorted(free):
            for x, steps in above.get(y, {}).items():
                if low <= steps <= high and x in free:
                    inside = {z for z in above[y] if z == x or x in above.get(z, ())}
                    if inside <= set(free) and len({dp.family(z) for z in inside}) == len(inside):
                        found.append((dp.number("loop", y, x), y, x, steps, inside))
        for _, y, x, steps, inside in sorted(found, key=lambda f: f[:3]):
            families = {dp.family(z) for z in inside}
            if families & used:
                continue
            used |= families
            links = sorted([[c, p] for c in inside for p in up.get(c, ()) if p in inside] + [[x, y]])
            cuts, members = one_cuts(inside, links), sorted(inside)
            if len(cuts) < 2:
                continue                        # only the added link would do, so every rule is right
            pools = {free[z] for z in inside}
            lost = [harm(up, under, had, inside, [x, y], links[i]) for i in cuts] if what == "main" else []
            out.append({"set": what, "members": members, "links": links, "added": links.index([x, y]), "cuts": cuts, "steps": steps,
                        "below": below(under, inside), "harm": lost,
                        "pool": pools.pop() if len(pools) == 1 else "mixed",
                        "group": min(up.get(x) or [x], key=lambda p: (dp.number("group", p), p))})
    return out


def counts(loop):
    """The rival without a model: for each link, how many more descendants the parent has than the child. Exact, so that ties are ties."""
    return [Fraction(1 + loop["below"][p], 1 + loop["below"][c]) for c, p in loop["links"]]


def build():
    rows = pe.build()
    return roster(pe.read(pe.ENGLISH), {r["category"] for r in rows} | {p for r in rows for p in r["candidates"]})


def totals(rows):
    out = {}
    for what in SETS:
        mine = [r for r in rows if r["set"] == what]
        groups = [r["group"] for r in mine]
        out[what] = {"loops": len(mine), "groups": len(set(groups)), "effective groups": round(sm.effective(groups), 1) if mine else 0,
                     "names": len({m for r in mine for m in r["members"]}), "links": sum(len(r["links"]) for r in mine),
                     "more than one way up": sum(len(r["links"]) > len(r["members"]) for r in mine),
                     **{k: {str(v): n for v, n in sorted(Counter(of(r) for r in mine).items())} for k, of in (
                         ("steps", lambda r: r["steps"]), ("links to choose from", lambda r: len(r["cuts"])), ("pool", lambda r: r["pool"]))}}
    return out


def original():
    """Hash of the links that the loops were added to, and of everything above each category there."""
    up = dp.clean(pe.read(pe.ENGLISH))
    return {"links": sha(ft.dump([[c, *ps] for c, ps in sorted(up.items())])),
            "above": sha(ft.dump([[c, *sorted(dp.above(up, c))] for c in sorted(up)]))}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def approved(roster_sha, receipt_sha):
    """The list, if it and its receipt are the ones that were approved, and the receipt fits this code, the slices and their links."""
    data, said = ROSTER.read_bytes(), RECEIPT.read_bytes()
    if [sha(data), sha(said)] != [roster_sha, receipt_sha]:
        raise SystemExit("the list of loops, or its receipt, isn't the one that was approved")
    receipt = json.loads(said)
    if receipt["roster"] != roster_sha or receipt["code"] != pins.code(CODE):
        raise SystemExit("the receipt is for another list, or for other code")
    if receipt["slices"] != pins.SLICES or pins.wrong_slices() or receipt["original"] != original():
        raise SystemExit("not the links that the loops were added to")
    rows = [json.loads(v) for v in data.decode().splitlines()]
    if receipt["totals"] != json.loads(json.dumps(totals(rows))):
        raise SystemExit("the totals aren't those of the list")
    return rows


def mark(links):
    """Hash of one loop's links in their order, so that a score can't end up at another loop."""
    return sha(ft.dump([links]))


def main(argv=None):
    write = (sys.argv[1:] if argv is None else argv) == ["--write"]
    if pins.wrong_slices():
        raise SystemExit("not the pinned slices")
    if write and (ROSTER.exists() or RECEIPT.exists()):
        raise SystemExit("the list is there already")
    rows = build()
    if write:
        data = ft.dump(rows)
        done = {"roster": sha(data), "slices": pins.SLICES, "original": original(), "totals": totals(rows),
                "code": pins.code(CODE)}
        with open(ROSTER, "xb") as f:
            f.write(data)
        with open(RECEIPT, "x", encoding="utf-8") as f:
            json.dump(done, f, indent=1)
    print(json.dumps(totals(rows), indent=1))


if __name__ == "__main__":
    main()
