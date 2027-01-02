#!/usr/bin/env python3
"""The questions about Wikipedia's real loops, for two models. Links and names only, and no model is asked.

See docs/proposals/REAL_LOOPS_READING_PLAN.md. A knot is a set of categories that lie above and below each other. Every pair
of categories in it that has a link, in either direction, is one question, and the question doesn't say how the link runs.

    python3 questions.py GRAPH --plain plain.json --plain-sha256 HEX --commit HASH --out FOLDER

FOLDER has to be new. items.jsonl holds what the readers see, key.json what they mustn't, and frozen.json the hashes of both. Only totals are printed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
LOOPS = REPO / "examples" / "ptx_category_neighbours"
sys.path[:0] = [str(HERE), str(LOOPS), str(HERE.parent / "parent_softmax"), str(HERE.parent / "pearltrees_parent_rules")]
import full_graph_loops as F  # noqa: E402
import public_examples as pe  # noqa: E402

READERS = ("claude", "terra")
SMALL, LARGE = 2, 14                                    # a knot is read if it has so many categories
SIZE, CONTEXT, AGAIN = 30, 5, 40
PLAIN = {"under": 24, "neither": 6}
SAYS = ("1 under 2", "2 under 1", "either", "neither", "unsure")
NEEDS = {"questions.py": ("full_graph_loops.py", "cycle_cuts.py", "descendants.py", "categories.py", "public_examples.py"), "readers.py": ("summaries.py",),
         "editors.py": (), "cuts.py": ("cycle_cuts.py", "descendants.py")}
PROMPT = """Below are pairs of categories that sort the articles of an encyclopedia. Each pair has a number, and its two categories are called 1 and 2. The pairs have nothing to do with each other.

For each pair, say which category belongs under the other. "Under" means that it's a part, a kind or a reasonable topic of the other, so that someone browsing the other would expect to find it there. Being related isn't enough.

  1 under 2   category 1 belongs under category 2, and not the other way round
  2 under 1   category 2 belongs under category 1, and not the other way round
  either      each could reasonably be under the other
  neither     neither belongs under the other
  unsure      you can't tell

With each category are a few of the categories that it's in, and a few that are in it. They're only there to show what the name means. They are a selection, and they may hold mistakes.

Judge each pair by itself, and don't look anything up. Answer with one line for each pair, in the same order, and nothing else: the number, a full stop, a space, and one of the five answers. For example: "7. 2 under 1".

"""


def sha(data):
    return hashlib.sha256(data if isinstance(data, bytes) else data.encode()).hexdigest()


def number(*words):
    return int(sha("\n".join(words)), 16)


def dump(rows):
    return "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows).encode()


def code(*names):
    """Hashes of these files here, and of what each of them takes from elsewhere. So a change to one step leaves the others as they are."""
    out = {}
    for name in names:
        for f in (HERE / name, *(d / n for n in NEEDS[name] for d in (LOOPS, HERE.parent / "parent_softmax") if (d / n).exists())):
            out[str(f.relative_to(REPO))] = sha(f.read_bytes())
    return out


def find(titles, p, c):
    """Every knot: {members, links as [child, parent] in the file's order, below: how many categories lie below each member with
    the links inside the knot out, itself: members filed under themselves}. Those links go without a question."""
    groups, places, at = F.find_groups(len(titles), p, c)
    below = F.Below(len(titles), p, c, at)
    out = []
    for vs, own in zip(groups, places):
        small = len(vs) <= LARGE
        out.append({"members": [titles[v] for v in vs], "links": [[titles[c[j]], titles[p[j]]] for j in own if p[j] != c[j]],
                    "itself": [titles[c[j]] for j in own if p[j] == c[j]], "below": [len(below(v)) for v in vs] if small else None})
    return out


def neighbours(titles, p, c, asked):
    """{name: {parents, subcategories}}: up to five of each, by a hash of the two names. `asked` is {name: names to leave out}."""
    place = {t: i for i, t in enumerate(titles) if t in asked}
    want = np.array(sorted(place.values()), np.int64)
    found = {t: {"parents": set(), "subcategories": set()} for t in asked}
    for mine, other, kind in ((c, p, "parents"), (p, c, "subcategories")):
        for j in np.flatnonzero(np.isin(mine, want)).tolist():
            found[titles[mine[j]]][kind].add(titles[other[j]])
    return {t: {kind: [pe.plain(x) for x in sorted((x for x in got if x != t and x not in asked[t] and not pe.housekeeping(x)),
                                                   key=lambda x: (number(kind, t, x), x))[:CONTEXT]]
                for kind, got in both.items()} for t, both in found.items()}


def plain_cases(listed, titles, tied):
    """The first 24 with one under the other and 6 with neither that are in the graph and in no knot, half of the 24 each way round."""
    known, out = set(titles), []
    if len({frozenset(v) for kind in PLAIN for v in listed[kind]}) != sum(len(listed[kind]) for kind in PLAIN):
        raise SystemExit("a plain case is there twice")
    for kind, many in PLAIN.items():
        fit = [v for v in listed[kind] if set(v) <= known and not set(v) & tied][:many]
        if len(fit) < many:
            raise SystemExit(f"only {len(fit)} of the {many} plain cases with '{kind}' are in the graph")
        for i, (child, parent) in enumerate(sorted(fit, key=lambda v: number("plain", *v))):
            turned = i % 2 == 1
            out.append({"first": parent if turned else child, "second": child if turned else parent,
                        "answer": "neither" if kind == "neither" else "2 under 1" if turned else "1 under 2"})
    return out


def packets(groups, reader):
    """[[item]], each item once. Two items of one group are never together. `groups` is {item: group}."""
    n = -(-len(groups) // SIZE)
    mine = {}
    for i in sorted(groups, key=lambda i: number(reader, i)):
        mine.setdefault(groups[i], []).append(i)
    out = [[] for _ in range(n)]
    for g in sorted(mine, key=lambda g: (-len(mine[g]), number(reader, "group", str(g)))):
        if len(mine[g]) > n:
            raise SystemExit("a knot has more questions than there are sessions")
        for i, packet in zip(mine[g], sorted(out, key=len)):
            packet.append(i)
    if max(map(len, out)) > SIZE:
        raise RuntimeError("a packet is too long")
    return [sorted(packet, key=lambda i: number(reader, "place", i)) for packet in out]


def message(packet, items):
    def one(k, name, of):
        said = [f"   {kind}: {' | '.join(of[kind]) or '(none shown)'}" for kind in ("parents", "subcategories")]
        return "\n".join([f"   {k}: {name}", *said])
    return PROMPT + "\n".join(f"{n}.\n{one(1, i['first'], i['about first'])}\n{one(2, i['second'], i['about second'])}\n"
                              for n, i in enumerate((items[k] for k in packet), 1)).rstrip("\n")


def build(titles, p, c, listed):
    """(items, key): what the readers see, and what they mustn't."""
    knots = find(titles, p, c)
    tied = {m for k in knots for m in k["members"]}
    read = [k for k in knots if SMALL <= len(k["members"]) <= LARGE]
    plain, asked, rows = plain_cases(listed, titles, tied), {}, []
    for g, k in enumerate(read):
        for pair in sorted({tuple(sorted(v)) for v in k["links"]}):
            a, b = sorted(pair, key=lambda x: number("first", *pair, x))
            rows.append({"first": a, "second": b, "kind": "question", "group": f"knot {g}"})
        asked.update(dict.fromkeys(k["members"], set(k["members"])))
    once = {}
    for r in sorted(rows, key=lambda r: number("again", r["first"], r["second"])):
        once.setdefault(r["group"], r)
    again = list(once.values())[:AGAIN]
    if len(again) < AGAIN:
        raise SystemExit("too few knots to ask 40 questions twice")
    rows += [{"first": r["second"], "second": r["first"], "kind": "again", "group": r["group"]} for r in again]
    for i, r in enumerate(plain):
        rows.append({"first": r["first"], "second": r["second"], "kind": "plain", "answer": r["answer"], "group": f"plain {i}"})
        for x, y in ((r["first"], r["second"]), (r["second"], r["first"])):
            asked.setdefault(x, set()).add(y)
    about = neighbours(titles, p, c, asked)
    rows.sort(key=lambda r: number("id", r["first"], r["second"]))
    items = [{"id": f"q{i:04}", "first": pe.plain(r["first"]), "second": pe.plain(r["second"]), "about first": about[r["first"]],
              "about second": about[r["second"]]} for i, r in enumerate(rows)]
    groups = {i["id"]: r["group"] for i, r in zip(items, rows)}
    key = {"rows": {i["id"]: r for i, r in zip(items, rows)}, "knots": read,
           "filed under itself": sorted(x for k in knots for x in k["itself"]), "sizes": {str(n): m for n, m in sorted(Counter(len(k["members"]) for k in knots).items())},
           "packets": {reader: packets(groups, reader) for reader in READERS}}
    return items, key


def totals(items, key):
    kinds = Counter(r["kind"] for r in key["rows"].values())
    return {"knots to read": len(key["knots"]), "all knots by size": key["sizes"],
            "links": sum(len(k["links"]) for k in key["knots"]), "questions": kinds["question"], "asked twice": kinds["again"], "plain cases": kinds["plain"],
            "most questions in a knot": max(Counter(r["group"] for r in key["rows"].values() if r["kind"] == "question").values()),
            "links from a category to itself": len(key["filed under itself"]),
            "sessions for each reader": {r: len(v) for r, v in key["packets"].items()},
            "characters to send": {r: sum(len(message(p, {i["id"]: i for i in items})) for p in v) for r, v in key["packets"].items()}}


def frozen(items, key, notes):
    by = {i["id"]: i for i in items}
    return {**notes, "items": sha(dump(items)), "key": sha(dump([key])), "totals": totals(items, key), "code": code("questions.py"),
            "messages": {r: [sha(message(p, by)) for p in v] for r, v in key["packets"].items()}}


def load(folder, want):
    """(items by id, key, frozen), if they're the ones that were approved and this is the code that made them."""
    data = (Path(folder) / "frozen.json").read_bytes()
    if sha(data) != want:
        raise SystemExit("these aren't the questions that were approved")
    was = json.loads(data)
    items, key = [json.loads(v) for v in (Path(folder) / "items.jsonl").read_bytes().splitlines()], json.loads((Path(folder) / "key.json").read_bytes())
    if frozen(items, key, {k: was[k] for k in ("graph", "plain", "commit")}) != was:
        raise SystemExit("the questions, or the code, aren't the ones that were frozen")
    return {i["id"]: i for i in items}, key, was


def save(folder, items, key, notes):
    folder = Path(folder)
    folder.mkdir(mode=0o700)
    data = (json.dumps(frozen(items, key, notes), indent=1) + "\n").encode()
    for name, what in (("items.jsonl", dump(items)), ("key.json", dump([key])), ("frozen.json", data)):
        keep(folder / name, what)
    return sha(data)


def keep(path, data):
    """Write a file once, readable only, and read it back."""
    with open(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o400), "wb") as f:
        f.write(data)
    if Path(path).read_bytes() != data:
        raise SystemExit(f"{path} wasn't written whole")


def at_commit(want):
    """Stop unless this is a clean checkout of the approved commit."""
    git = lambda *a: subprocess.run(["git", "-C", str(HERE), *a], check=True, capture_output=True, text=True).stdout.strip()
    if git("rev-parse", "HEAD") != want or git("status", "--porcelain", "--untracked-files=all", "--", str(REPO / "prototypes"), str(REPO / "examples")):
        raise SystemExit("not a clean checkout of the approved commit")


def as_counted(key, was):
    """Whether these are all the knots that were counted in December, by size, with the links from a category to itself."""
    return key["sizes"] == was["sizes"] and len(key["filed under itself"]) == was["graph"]["links_to_itself"] and sum(key["sizes"].values()) == was["groups"]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("graph")
    ap.add_argument("--plain", type=Path, required=True)
    ap.add_argument("--plain-sha256", required=True)
    ap.add_argument("--commit", required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    at_commit(a.commit)
    if a.out.exists():
        raise SystemExit("the folder is there already")
    listed = a.plain.read_bytes()
    if sha(listed) != a.plain_sha256:
        raise SystemExit("these aren't the plain cases that were approved")
    was = json.loads((LOOPS / "results" / "full_graph_loops.json").read_text())
    titles, p, c, notes = F.read(a.graph)
    if notes["sha256"] != was["graph"]["sha256"]:
        raise SystemExit("this isn't the graph whose loops were counted")
    items, key = build(titles, p, c, json.loads(listed))
    if not as_counted(key, was):
        raise SystemExit("not the knots that were counted before")
    done = save(a.out, items, key, {"graph": notes["sha256"], "plain": a.plain_sha256, "commit": a.commit})
    print(json.dumps({"frozen.json": done, **totals(items, key)}, indent=1))


if __name__ == "__main__":
    main()
