#!/usr/bin/env python3
"""Folders with several possible parents, read from a Pearltrees RDF export.

Steps 1 to 3 of docs/proposals/PEARLTREES_PARENT_TEST_PLAN.md: read the export, gather each folder's
candidate parents, drop a folder whole when its candidates can't be compared, and measure every candidate.

The roster that the rules see lists candidates in order of their number and doesn't say which one is the main
parent. The answers are returned apart from it, and no function here compares the two.

PRIVACY: ids and titles stay in the returned objects. Errors and `structure` hold totals only.
"""
from __future__ import annotations

import io
import re
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict

RDF = "{http://www.w3.org/1999/02/22-rdf-syntax-ns#}"
ID = re.compile(r"/id(\d+)")
KINDS = ("Tree", "RefPearl", "AliasPearl", "SectionPearl", "PagePearl", "UserAccount")

NESTED = "one candidate inside another"
OUTSIDE = "a linked candidate outside the export"
PRIVATE = "a private candidate"
TOP = "a top folder as candidate"


class PoolError(ValueError):
    """The export breaks an assumption of the plan. The message never names a folder."""


def key(uri):
    """A folder's number, or its whole address where it has none (the account's top folder)."""
    if not uri:
        return None
    m = ID.search(uri)
    return m.group(1) if m else uri.strip()


class Export:
    def __init__(self):
        self.title, self.privacy, self.parent, self.filed = {}, {}, {}, {}
        self.shortcuts = []                     # (target, holder, position, date)
        self.headings = defaultdict(list)       # holder -> [(position, heading)]
        self.urls = defaultdict(set)            # holder -> addresses, character for character
        self.root = None

    def finish(self):
        if self.root not in self.title:
            raise PoolError("the export doesn't name its top folder")
        if set(self.parent) - set(self.title) or set(self.parent.values()) - set(self.title):
            raise PoolError("a main-parent link leaves the export")
        self.children = defaultdict(set)
        for c, p in self.parent.items():
            self.children[p].add(c)
        self.above = {}
        for x in self.title:
            chain, seen, v = [], {x}, x
            while v in self.parent:
                v = self.parent[v]
                if v in seen:
                    raise PoolError("main parents form a loop")
                seen.add(v)
                chain.append(v)
            self.above[x] = chain
        # Every folder but the top one has a main parent. The one exception Pearltrees makes is the inbox
        # ("drop zone"). It is found by that, never by its title, and a second exception stops the run.
        loose = [x for x in self.title if x not in self.parent and x != self.root]
        if len(loose) > 1:
            raise PoolError(f"{len(loose)} folders besides the top one have no main parent, expected one inbox")
        self.inbox = loose[0] if loose else None
        self.public = {x for x in self.title
                       if all(self.privacy[a] == "0" for a in [x, *self.above[x]])}
        for h in self.headings.values():
            h.sort()
        return self

    def heading(self, holder, position):
        """Kind of the heading a shortcut sits under: super, sub, none (above any heading) or other."""
        last = [t for p, t in self.headings.get(holder, ()) if p < position]
        return heading_kind(last[-1]) if last else "none"

    def inside(self, z, skip):
        """z and every folder in it along main parents, without `skip` and what `skip` holds."""
        seen, todo = {z}, [z]
        while todo:
            for c in self.children.get(todo.pop(), ()):
                if c != skip and c not in seen:
                    seen.add(c)
                    todo.append(c)
        return seen


def heading_kind(text):
    """Headings are read as exported, lower case, letters and spaces only. The order of the tests counts."""
    n = re.sub(r"[^a-z ]", "", text.lower()).strip()
    if re.search(r"super ?cat", n):
        return "super"
    if not n:
        return "none"
    if re.search(r"see|nav|naiv|old|related|previous|next|reference", n):
        return "other"
    return "sub" if re.search(r"sub ?(cat|top)", n) else "other"


def read_export(data: bytes) -> Export:
    """Read an export from its bytes, so that the caller hashes exactly what was read."""
    e = Export()
    for _ev, el in ET.iterparse(io.BytesIO(data), events=("end",)):
        kind = el.tag.rsplit("}", 1)[-1]
        if kind not in KINDS:
            continue
        text, link = {}, {}
        for c in el:
            name = c.tag.rsplit("}", 1)[-1]
            text[name] = c.text or "" if name == "identifier" else (c.text or "").strip()
            if c.get(RDF + "resource"):
                link[name] = c.get(RDF + "resource")
        holder, target = key(link.get("parentTree")), key(link.get("seeAlso"))
        if kind == "UserAccount":
            if "rootTree" in link:
                if e.root is not None and e.root != key(link["rootTree"]):
                    raise PoolError("the export names two top folders")
                e.root = key(link["rootTree"])
        elif kind == "Tree":
            x = key(el.get(RDF + "about"))
            if x in e.title:
                raise PoolError("a folder is listed twice")
            e.title[x], e.privacy[x] = text.get("title", ""), text.get("privacy", "")
        elif holder is None:
            raise PoolError("an entry has no folder")
        elif kind == "RefPearl":
            if e.parent.setdefault(target, holder) != holder:
                raise PoolError("a folder has two main parents")
            e.filed[target] = min(text.get("inTreeSinceDate", ""), e.filed.get(target, "9999"))
        elif kind == "AliasPearl":
            e.shortcuts.append((target, holder, int(text["posOrder"]), text.get("inTreeSinceDate", "")))
        elif kind == "SectionPearl":
            e.headings[holder].append((int(text["posOrder"]), text.get("description", "")))
        else:
            if not text.get("identifier", "").strip():
                raise PoolError("a bookmark has no address")
            e.urls[holder].add(text["identifier"])
        el.clear()
    return e.finish()


def branch(e, x, depth=3):
    """The folder `depth` levels below the top one that x sits in, or x itself when x is higher up."""
    chain = [a for a in [x, *e.above[x]] if a != e.root]
    return chain[-depth] if len(chain) >= depth else x


def gather(e):
    """(candidates, reasons, counts). `candidates` maps each usable folder to its set of candidates.

    The main parent is added to the set like any other candidate, and every reason to drop a folder is judged
    on the set alone.
    """
    linked, bad, how, since = defaultdict(set), defaultdict(set), defaultdict(set), {}
    inbox_links = 0
    for target, holder, position, date in e.shortcuts:
        kind = e.heading(holder, position)
        if kind == "other":
            continue
        x, z = (holder, target) if kind == "super" else (target, holder)
        if x not in e.parent or x == z:
            continue
        if e.inbox is not None and e.inbox in (x, z):
            inbox_links += 1
            continue
        if x not in e.public:
            continue
        unfit = OUTSIDE if z not in e.title else TOP if z == e.root else PRIVATE if z not in e.public else None
        if unfit:
            bad[x].add(unfit)
            continue
        if x in e.above[z]:
            continue                            # inside the folder itself, so it can't be its parent
        linked[x].add(z)
        how[x, z].add("super" if kind == "super" else "listed")
        since[x, z] = min(date, since.get((x, z), "9999"))
    counts = Counter({"inbox links ignored": inbox_links})
    # A folder whose only links are unfit ones has no second home to compare, so it never enters.
    counts["linked folders"] = len(linked)
    usable = {}
    for x in sorted(linked):
        main = e.parent[x]                      # public, since everything above a public folder is
        if main == e.inbox:
            counts["filed in the inbox"] += 1
            continue
        c = linked[x] | {main}
        if main == e.root:
            bad[x].add(TOP)
        if any(a in e.above[b] for a in c for b in c):
            bad[x].add(NESTED)
        if bad[x]:
            counts["dropped"] += 1
            for reason in bad[x]:
                counts[reason] += 1
        elif len(c) < 2:
            counts["only the main parent is linked"] += 1
        else:
            usable[x] = frozenset(c)
            since[x, main] = min(e.filed[x], since.get((x, main), "9999"))
    return usable, how, since, counts


def measure(e, x, z):
    held = e.inside(z, x)
    if any(a not in e.public for a in held):
        raise PoolError("a private folder sits inside a candidate")
    folders = len(held) - 1
    size = folders + len(set().union(*(e.urls.get(a, ()) for a in held)))
    pointed = {t for a in held for t in e.holds.get(a, ())} - held - {x}
    return {"children": len(e.children.get(z, set()) - {x}), "folders": folders, "size": size,
            "size_with_shortcuts": size + len(pointed), "depth": len(e.above[z])}


def build(e):
    """(roster, answers, counts). Only `answers` knows the main parents, and only the grading reads it."""
    e.holds = defaultdict(set)
    for target, holder, _p, _d in e.shortcuts:
        if target:
            e.holds[holder].add(target)
    usable, how, since, counts = gather(e)
    roster, answers = [], {}
    for x, c in usable.items():
        roster.append({"id": x, "title": e.title[x], "candidates": [
            {"id": z, "title": e.title[z], "linked": since[x, z], **measure(e, x, z)} for z in sorted(c)]})
        main = e.parent[x]
        kinds = {k for z in c if z != main for k in how[x, z]}
        answers[x] = {"main": main, "branch": branch(e, x), "year": e.filed[x][:4],
                      "link": kinds.pop() if len(kinds) == 1 else "both"}
    return roster, answers, counts


# ---- structure: totals that need no score ------------------------------------------------------------------

def lowest(values):
    """Indexes of the smallest value. Every rule is a smallest-value rule, so ties are handled in one place."""
    m = min(values)
    return frozenset(i for i, v in enumerate(values) if v == m)


def _groups(items, joined):
    up = list(range(len(items)))

    def find(a):
        while up[a] != a:
            up[a] = up[up[a]]
            a = up[a]
        return a
    for i, a in enumerate(items):
        for j in range(i):
            if joined(a, items[j]):
                up[find(i)] = find(j)
    return Counter(find(i) for i in range(len(items))).values()


def _shape(sizes):
    sizes = sorted(sizes, reverse=True)
    return {"groups": len(sizes), "largest": sizes[:3],
            "effective": round(sum(sizes) ** 2 / sum(s * s for s in sizes), 1) if sizes else 0}


def structure(e, roster, answers, counts):
    """What the plan states about the pool. It never sets a rule's pick beside the main parent."""
    sets = [frozenset(c["id"] for c in r["candidates"]) for r in roster]
    homes = [{branch(e, z) for z in s} | {answers[r["id"]]["branch"]} for r, s in zip(roster, sets)]
    pick = {k: [lowest([c[k] for c in r["candidates"]]) for r in roster]
            for k in ("children", "folders", "size", "size_with_shortcuts")}

    def related(a, b):
        return any(u == v or u in e.above[v] or v in e.above[u] for u in a for v in b)
    n = len(roster)
    return {
        "folders in the export": len(e.title),
        "linked folders": counts["linked folders"],
        "inbox links ignored": counts["inbox links ignored"],
        "left out": {k: counts[k] for k in ("dropped", NESTED, OUTSIDE, PRIVATE, TOP,
                                            "only the main parent is linked", "filed in the inbox")},
        "usable folders": n,
        "number of candidates": {str(k): v for k, v in sorted(Counter(map(len, sets)).items())},
        "blind pick, percent": round(100 * sum(1 / len(s) for s in sets) / n, 1) if n else None,
        "ties": {k: sum(len(p) > 1 for p in v) for k, v in pick.items()},
        "children and folders never agree": sum(not a & b for a, b in zip(pick["children"], pick["folders"])),
        "bookmarks change the pick outright": sum(not a & b for a, b in zip(pick["folders"], pick["size"])),
        "shortcuts change the pick": sum(a != b for a, b in zip(pick["size"], pick["size_with_shortcuts"])),
        "empty but for shortcuts": sum(any(c["size"] == 0 < c["size_with_shortcuts"] for c in r["candidates"])
                                       for r in roster),
        "untitled": sum(not t.strip() for r in roster for t in [r["title"]] + [c["title"] for c in r["candidates"]]),
        "dependence": {
            "branch": _shape(Counter(a["branch"] for a in answers.values()).values()),
            "shared candidate": _shape(_groups(sets, lambda a, b: bool(a & b))),
            "branches joined by candidates": _shape(_groups(homes, lambda a, b: bool(a & b))),
            "overlapping candidates": _shape(_groups(sets, related)),
        },
    }
