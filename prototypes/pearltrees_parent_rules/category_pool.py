#!/usr/bin/env python3
"""Folders of John's that stand for Wikipedia categories, with every parent Wikipedia gives the category.

See docs/proposals/PEARLTREES_PARENT_TEST_PLAN.md. A folder stands for a category when its section for wiki references
holds exactly one English Wikipedia category page. The candidates come from the full category graph, never from
Pearltrees. John's main parent is only used to keep folders where his choice is one of those candidates.

The roster that the rules see lists candidates by name and doesn't say which one is the main parent. The answers are
returned apart from it, and no function here sets a rule's pick beside an answer.

PRIVACY: category names and folder numbers stay in the returned objects. Errors and `structure` hold totals only.
"""
from __future__ import annotations

import hashlib
import io
import re
import xml.etree.ElementTree as ET
from array import array
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import unquote, urlsplit

RDF = "{http://www.w3.org/1999/02/22-rdf-syntax-ns#}"
ID = re.compile(r"/id(\d+)")
KINDS = ("Tree", "RefPearl", "SectionPearl", "PagePearl", "UserAccount")
DATE = re.compile(r"20\d\d-(0[1-9]|1[0-2])-(0[1-9]|[12]\d|3[01])T([01]\d|2[0-3]):[0-5]\d:[0-5]\d")    # sorts as text
BEFORE = "2026-01-01"           # a moved entry gets a new date, so an old date also means not moved since


class PoolError(ValueError):
    """The input breaks an assumption of the plan. The message never names a folder or a category."""


def key(uri):
    """A folder's number, or its whole address where it has none (the account's top folder)."""
    if not uri:
        return None
    m = ID.search(uri)
    return m.group(1) if m else uri.strip()


def name(text):
    """A category's name as it is compared: spaces for underscores, one at a time, and a capital first letter."""
    t = " ".join(text.replace("_", " ").split())
    return t[:1].upper() + t[1:]


def category(address):
    """Name of the English Wikipedia category an address leads to, else None."""
    try:
        u = urlsplit(address.strip())
        host = (u.hostname or "").lower()
    except ValueError:
        return None
    if host not in ("en.wikipedia.org", "en.m.wikipedia.org", "wikipedia.org"):
        return None
    if not u.path.startswith("/wiki/"):
        return None
    page = unquote(u.path[len("/wiki/"):]).replace("_", " ").strip()
    return name(page[len("category:"):]) or None if page.lower().startswith("category:") else None


def wiki_heading(text):
    return bool(re.search(r"wiki|encyclop", text.lower()))


# ---- one account -------------------------------------------------------------------------------------------

class Export:
    """An account's folders. An export can be cut short, so a folder whose way up to the top isn't all there, or that
    has two main parents, is counted and never used."""

    def __init__(self):
        self.privacy, self.parent, self.filed, self.double = {}, {}, {}, set()
        self.entries = defaultdict(list)        # folder -> [(position, is a heading, text)]
        self.root = None

    def finish(self):
        if self.root not in self.privacy:
            raise PoolError("the export doesn't name its top folder")
        self.above = {}
        for x in self.privacy:
            chain, v = [], x
            while v in self.parent and v != self.root:
                v = self.parent[v]
                if v in chain or v == x:
                    raise PoolError("main parents form a loop")
                chain.append(v)
            self.above[x] = chain
        whole = lambda x: x == self.root or (self.above[x] and self.above[x][-1] == self.root)
        self.cut = {x for x in self.privacy if not whole(x)}
        self.public = {x for x in self.privacy if x not in self.cut
                       and all(self.privacy.get(a) == "0" and a not in self.double for a in [x, *self.above[x]])}
        self.stands_for = {}
        for x in self.public:
            inside, found = False, set()
            for _n, heading, text in sorted(self.entries[x], key=lambda v: v[0]):
                if heading:
                    inside = wiki_heading(text)
                elif inside:
                    found |= {category(text)} - {None}
            if len(found) == 1:
                self.stands_for[x] = found.pop()
        return self


def read_export(data: bytes) -> Export:
    """Read an export from its bytes, so that the caller hashes exactly what was read."""
    e = Export()
    for _ev, el in ET.iterparse(io.BytesIO(data), events=("end",)):
        kind = el.tag.rsplit("}", 1)[-1]
        if kind not in KINDS:
            continue
        text, link = {}, {}
        for c in el:
            tag = c.tag.rsplit("}", 1)[-1]
            text[tag] = (c.text or "").strip()
            if c.get(RDF + "resource"):
                link[tag] = c.get(RDF + "resource")
        holder = key(link.get("parentTree"))
        if kind == "UserAccount":
            if "rootTree" in link:
                if e.root not in (None, key(link["rootTree"])):
                    raise PoolError("the export names two top folders")
                e.root = key(link["rootTree"])
        elif kind == "Tree":
            x = key(el.get(RDF + "about"))
            if x in e.privacy:
                raise PoolError("a folder is listed twice")
            e.privacy[x] = text.get("privacy", "")
        elif holder is None:
            raise PoolError("an entry has no folder")
        elif kind == "RefPearl":
            x = key(link.get("seeAlso"))
            if e.parent.setdefault(x, holder) != holder:
                e.double.add(x)
            e.filed[x] = max(text.get("inTreeSinceDate", ""), e.filed.get(x, ""))
        else:
            heading = kind == "SectionPearl"
            said = text.get("description" if heading else "identifier", "")
            e.entries[holder].append((int(text["posOrder"]), heading, said))
        el.clear()
    return e.finish()


# ---- the category graph ------------------------------------------------------------------------------------

class Graph:
    """Each category's parents, links down, children and number of categories below it.

    Lines are `child<TAB>parent`. Categories are numbered as they first appear, the child before the parent, and the
    counts file holds one 32-bit number for each in that order. A category's parents keep the order of their lines.

    `below` is used as it was counted: distinct categories below, where categories on one cycle don't count each other.
    `links` counts lines, as closest/3 does. `children` leaves out a link from a category to itself. A repeated line
    would make the two differ in another way, so it stops the run.
    """

    def __init__(self, tsv, counts):
        number, self.up, self.links = {}, defaultdict(list), Counter()
        digest = hashlib.sha256()
        with open(tsv, "rb") as f:
            for i, line in enumerate(f):
                digest.update(line)
                a = line.rstrip(b"\r\n").split(b"\t")
                if len(a) != 2:
                    raise PoolError("a line of the graph isn't a child and a parent")
                if i == 0 and a == [b"child", b"parent"]:
                    continue
                c = number.setdefault(a[0], len(number))
                p = number.setdefault(a[1], len(number))
                self.up[c].append(p)
                self.links[p] += 1
        if any(len(set(ps)) < len(ps) for ps in self.up.values()):
            raise PoolError("the graph repeats a link")
        own = {c for c, ps in self.up.items() if c in ps}
        self.children = Counter(self.links)
        self.children.subtract(own)
        data = Path(counts).read_bytes()
        self.below = array("I")
        if self.below.itemsize != 4:
            raise PoolError("this computer's integers aren't 32 bits")
        self.below.frombytes(data)
        if len(self.below) != len(number):
            raise PoolError("the counts don't fit the graph")
        self.hashes = {"graph": digest.hexdigest(), "counts": hashlib.sha256(data).hexdigest()}
        self.size = {"categories": len(number), "links": sum(self.links.values()), "links to itself": len(own)}
        self.names, self.number, twice = [], {}, set()
        for raw, i in number.items():
            n = name(raw.decode("utf-8", "replace"))
            self.names.append(n)
            if self.number.setdefault(n, i) != i:
                twice.add(n)
        for n in twice:                         # two categories that read the same can't be told apart
            del self.number[n]

    def parents(self, i):
        """Parents in the order of their lines, without a link to itself."""
        return [p for p in self.up.get(i, ()) if p != i]


# ---- folders to test ----------------------------------------------------------------------------------------

def branch(e, x, within):
    """The folder two levels below `within` that x sits in, or the highest one there is above x."""
    chain = [x, *e.above[x]]
    chain = chain[:chain.index(within)]
    return chain[-2] if len(chain) > 1 else chain[-1]


def build(e, g, within=None, before=BEFORE, skip=()):
    """(roster, answers, counts). Only `answers` knows the main parents, and only the grading reads it.

    Folders have to be below `within` and filed earlier than `before`. Categories in `skip` are left out.
    """
    within = within or e.root
    if within not in e.privacy:
        raise PoolError("the folder to stay inside isn't in the export")
    counts, kept = Counter(), {}
    stands = e.stands_for
    for x in sorted(stands, key=lambda x: (e.filed.get(x, ""), x)):
        p = e.parent.get(x)
        if p not in stands or stands[p] == stands[x]:
            continue
        counts["pairs"] += 1
        if within not in e.above[x]:
            counts["outside the named folder"] += 1
            continue
        if not DATE.fullmatch(e.filed[x]):
            raise PoolError("an entry has no date, or one in another format")
        if e.filed[x] >= before:
            counts["filed too late"] += 1
            continue
        counts["pairs kept"] += 1
        c, main = g.number.get(stands[x]), g.number.get(stands[p])
        if c is None or main is None:
            counts["not in the graph"] += 1
        elif main not in g.parents(c):
            counts["the main parent isn't a parent on Wikipedia"] += 1
        elif len(g.parents(c)) < 2:
            counts["only one parent on Wikipedia"] += 1
        elif stands[x] in skip:
            counts["in the other set"] += 1
        elif c in kept:
            counts["a category seen before"] += 1       # the folder filed first stands for it
        else:
            kept[c] = x
    have = defaultdict(set)
    for y, n in stands.items():
        have[n].add(y)
    roster, answers = [], {}
    for c, x in kept.items():
        ps = g.parents(c)
        ident = str(c)
        roster.append({"id": ident, "title": g.names[c], "candidates": sorted((
            {"id": str(p), "title": g.names[p], "children": g.children[p], "links": g.links[p], "below": g.below[p],
             "order": n}
            for n, p in enumerate(ps)), key=lambda v: (v["title"], v["id"]))})
        main = str(g.number[stands[e.parent[x]]])
        # Parents that John had a folder for when he filed x, as far as dates show: the main parent, and any other
        # folder with an earlier date. A folder moved since has a later date and isn't counted. Nor is one inside x,
        # or one whose date isn't in the one format that can be compared as text.
        earlier = lambda y: (DATE.fullmatch(e.filed.get(y, "")) and e.filed[y] < e.filed[x] and x not in e.above[y])
        homes = [str(p) for p in ps if str(p) == main or any(map(earlier, have.get(g.names[p], ())))]
        answers[ident] = {"main": main, "branch": branch(e, x, within), "year": e.filed[x][:4], "homes": sorted(homes)}
    order = sorted(range(len(roster)), key=lambda i: roster[i]["title"])
    return [roster[i] for i in order], answers, counts


def with_homes(roster, answers):
    """The folders where John had a folder for two or more of the parents, with only those parents as candidates."""
    return [{**r, "candidates": [c for c in r["candidates"] if c["id"] in answers[r["id"]]["homes"]]}
            for r in roster if len(answers[r["id"]]["homes"]) > 1]


# ---- structure: totals that need no score ------------------------------------------------------------------

def lowest(values):
    """Indexes of the smallest value. Every rule is a smallest-value rule, so ties are handled in one place."""
    m = min(values)
    return frozenset(i for i, v in enumerate(values) if v == m)


def _shape(labels):
    sizes = sorted(Counter(labels).values(), reverse=True)
    return {"groups": len(sizes), "largest": sizes[:3],
            "effective": round(sum(sizes) ** 2 / sum(s * s for s in sizes), 1) if sizes else 0}


def _joined(sets):
    """A label for each set, shared by sets that are linked through common members."""
    up = {}

    def find(a):
        while up.setdefault(a, a) != a:
            a = up[a]
        return a
    for s in sets:
        first, *rest = s
        for b in rest:
            up[find(b)] = find(first)
    return [find(next(iter(s))) for s in sets]


def describe(roster, rules):
    """Totals about candidates and about where the rules differ from each other."""
    n, picks = len(roster), {k: [f(r) for r in roster] for k, f in rules.items()}
    # The first link breaks a tie here, and only here, so that two rules can be compared without an answer.
    one = lambda p, r: min(p, key=lambda i: r["candidates"][i]["order"])
    apart = lambda a, b: sum(one(p, r) != one(q, r) for p, q, r in zip(picks[a], picks[b], roster))
    return {
        "folders": n,
        "number of candidates": {str(k): v for k, v in sorted(Counter(len(r["candidates"]) for r in roster).items())},
        "blind pick, percent": round(100 * sum(1 / len(r["candidates"]) for r in roster) / n, 1) if n else None,
        "ties": {k: sum(len(p) > 1 for p in v) for k, v in picks.items()},
        "descendants and children differ": apart("descendants", "children"),
        "descendants and the first link differ": apart("descendants", "first link"),
        "no parent with 2 to 32 children": sum(not p for p in picks["closest/3"]),
    }


def structure(e, g, built, rules):
    """What the plan states about one set. It never sets a rule's pick beside the main parent."""
    roster, answers, counts = built
    order = ("pairs", "outside the named folder", "filed too late", "pairs kept", "not in the graph",
             "the main parent isn't a parent on Wikipedia", "only one parent on Wikipedia", "in the other set",
             "a category seen before")
    return {
        "folders in the export": len(e.privacy), "cut off from the top": len(e.cut), "two main parents": len(e.double),
        "counts": {k: counts[k] for k in order},
        "all Wikipedia parents": describe(roster, rules),
        "parents John has folders for": describe(with_homes(roster, answers), rules),
        "dependence": {"branch": _shape(a["branch"] for a in answers.values()),
                       "same main parent": _shape(a["main"] for a in answers.values()),
                       "shared candidate": _shape(_joined([sorted(c["id"] for c in r["candidates"]) for r in roster]))},
    }
