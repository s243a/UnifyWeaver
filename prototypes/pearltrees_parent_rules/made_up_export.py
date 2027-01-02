#!/usr/bin/env python3
"""Made-up Pearltrees exports and a made-up category graph for the tests and rehearsals. Every name is invented.

  python3 made_up_export.py NEWDIR --seed 1 --folders 600
"""
from __future__ import annotations

import argparse
import json
import random
from array import array
from pathlib import Path
from xml.sax.saxutils import escape, quoteattr

ACCOUNT = "https://www.pearltrees.com/made_up"
WIKI = "Wiki / Encyclopedia type References"


def address(x):
    return ACCOUNT if x == "top" else f"{ACCOUNT}/f/id{x}"


def page(title):
    return "https://en.wikipedia.org/wiki/Category:" + title.replace(" ", "_")


class MadeUp:
    def __init__(self):
        self.body, self.at = [], {}
        self.folder("top")

    def _entry(self, kind, holder, inner, date="2025-01-01T00:00:00"):
        n = self.at[holder] = self.at.get(holder, 0) + 1
        self.body.append(f'<pt:{kind} rdf:about={quoteattr(f"{address(holder)}#item{n}")}>{inner}'
                         f'<pt:parentTree rdf:resource={quoteattr(address(holder))}/>'
                         f'<pt:inTreeSinceDate>{date}</pt:inTreeSinceDate><pt:posOrder>{n}</pt:posOrder></pt:{kind}>')

    def folder(self, x, parent=None, stands=None, date="2025-01-01T00:00:00", private=False):
        """A folder, filed in `parent`, with the page of category `stands` in its wiki section."""
        self.body.append(f'<pt:Tree rdf:about={quoteattr(address(x))}><dcterms:title><![CDATA[Secret {x}]]>'
                         f'</dcterms:title><pt:privacy>{int(private)}</pt:privacy></pt:Tree>')
        if parent is not None:
            self.main(x, parent, date)
        if stands is not None:
            self.heading(x, WIKI)
            self.page(x, page(stands))
        return x

    def main(self, x, parent, date="2025-01-01T00:00:00"):
        self._entry("RefPearl", parent, f'<rdfs:seeAlso rdf:resource={quoteattr(address(x))}/>', date)

    def heading(self, holder, text):
        self._entry("SectionPearl", holder, f"<dcterms:description><![CDATA[{text}]]></dcterms:description>")

    def page(self, holder, url):
        self._entry("PagePearl", holder, f"<dcterms:identifier>{escape(url)}</dcterms:identifier>")

    def text(self):
        return ('<?xml version="1.0" encoding="UTF-8"?>\n<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#" '
                'xmlns:rdfs="http://www.w3.org/2000/01/rdf-schema#" xmlns:dcterms="http://purl.org/dc/elements/1.1/" '
                'xmlns:sioc="http://rdfs.org/sioc/ns#" xmlns:pt="http://www.pearltrees.com/rdf/0.1/#">\n'
                f'<sioc:UserAccount rdf:about="{ACCOUNT}#sioc"><pt:rootTree rdf:resource="{ACCOUNT}"/></sioc:UserAccount>\n'
                + "\n".join(self.body) + "\n</rdf:RDF>\n")


def graph_files(links):
    """(tsv, counts) of (child, parent) names. Categories on one cycle don't count each other, as in the real counts."""
    number, down = {}, {}
    for c, p in links:
        number.setdefault(c, len(number))
        number.setdefault(p, len(number))
        down.setdefault(p, set()).add(c)
    under = {}
    for x in number:
        seen, todo = under.setdefault(x, set()), [x]
        while todo:
            for c in down.get(todo.pop(), ()):
                if c not in seen:
                    seen.add(c)
                    todo.append(c)
    below = array("I", [sum(x not in under[c] for c in under[x] - {x}) for x in number])
    text = "child\tparent\n" + "".join(f"{c}\t{p}\n".replace(" ", "_") for c, p in links)
    return text.encode(), below.tobytes()


WORDS = ("river bridge stone garden copper lantern violin harbor meadow cipher engine glacier orchard pigment "
         "satchel thunder turbine walnut zephyr almanac").split()


def random_world(seed, folders=400):
    """{"groups", "old", "graph", "counts"}: two accounts that file categories of one random graph."""
    r = random.Random(seed)
    names = [f"{r.choice(WORDS).capitalize()} {r.choice(WORDS)} {i}" for i in range(folders)]
    links = [(names[i], names[j]) for i in range(1, folders)
             for j in r.sample(range(max(0, i // 8), i), min(i - i // 8, r.randint(1, 5)))]
    up = {}
    for c, p in links:
        up.setdefault(c, []).append(p)
    out = {}
    for k, (start, share) in {"groups": (9000000, 0.7), "old": (8000000, 0.15)}.items():
        m, where = MadeUp(), {}
        for i, n in enumerate(names):
            homes = [where[p] for p in up.get(n, ()) if p in where]
            if i and not homes or r.random() > max(share, i < 5):
                continue
            x = str(start + i)
            year = r.choice((2014, 2024, 2025, 2025, 2026)) if k == "groups" else r.choice((2014, 2015))
            m.folder(x, r.choice(homes) if homes else "top", n, f"{year}-0{r.randint(1, 9)}-11T08:00:00",
                     i > 9 and r.random() < 0.02)
            if r.random() < 0.05:
                m.page(x, page(r.choice(names)))
            where[n] = x
        out[k] = m.text().encode()
    out["graph"], out["counts"] = graph_files(links)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("folder", type=Path, help="a new folder")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--folders", type=int, default=600)
    a = ap.parse_args()
    a.folder.mkdir()
    for k, data in random_world(a.seed, a.folders).items():
        (a.folder / k).write_bytes(data)
    (a.folder / "expect.json").write_text(json.dumps({}))
