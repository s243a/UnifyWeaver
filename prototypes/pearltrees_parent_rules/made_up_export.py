#!/usr/bin/env python3
"""Made-up Pearltrees exports for the tests and rehearsals. Every name and number in them is invented.

  python3 made_up_export.py --seed 1 --folders 1500 > export.rdf
"""
from __future__ import annotations

import argparse
import random
from xml.sax.saxutils import escape, quoteattr

ACCOUNT = "https://www.pearltrees.com/made_up"


def address(x):
    return ACCOUNT if x == "top" else f"{ACCOUNT}/f/id{x}"


class MadeUp:
    def __init__(self):
        self.body, self.at = [], {}
        self.folder("top", "Top")

    def _next(self, holder):
        self.at[holder] = self.at.get(holder, 0) + 1
        return self.at[holder]

    def _entry(self, kind, holder, inner, date="2025-01-01T00:00:00"):
        n = self._next(holder)
        self.body.append(f'<pt:{kind} rdf:about={quoteattr(f"{address(holder)}#item{n}")}>{inner}'
                         f'<pt:parentTree rdf:resource={quoteattr(address(holder))}/>'
                         f'<pt:inTreeSinceDate>{date}</pt:inTreeSinceDate><pt:posOrder>{n}</pt:posOrder></pt:{kind}>')

    def folder(self, x, title=None, parent=None, date="2025-01-01T00:00:00", private=False):
        self.body.append(f'<pt:Tree rdf:about={quoteattr(address(x))}><dcterms:title><![CDATA[{title or f"Folder {x}"}]]>'
                         f'</dcterms:title><pt:privacy>{int(private)}</pt:privacy></pt:Tree>')
        if parent is not None:
            self.main(x, parent, date)
        return x

    def main(self, x, parent, date="2025-01-01T00:00:00"):
        self._entry("RefPearl", parent, f'<rdfs:seeAlso rdf:resource={quoteattr(address(x))}/>', date)

    def shortcut(self, holder, target, date="2025-01-01T00:00:00"):
        self._entry("AliasPearl", holder, f'<rdfs:seeAlso rdf:resource={quoteattr(address(target))}/>', date)

    def heading(self, holder, text):
        self._entry("SectionPearl", holder, f"<dcterms:description><![CDATA[{text}]]></dcterms:description>")

    def page(self, holder, url):
        self._entry("PagePearl", holder, f"<dcterms:title>x</dcterms:title><dcterms:identifier>{escape(url)}</dcterms:identifier>")

    def text(self):
        return ('<?xml version="1.0" encoding="UTF-8"?>\n<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#" '
                'xmlns:rdfs="http://www.w3.org/2000/01/rdf-schema#" xmlns:dcterms="http://purl.org/dc/elements/1.1/" '
                'xmlns:sioc="http://rdfs.org/sioc/ns#" xmlns:pt="http://www.pearltrees.com/rdf/0.1/#">\n'
                f'<sioc:UserAccount rdf:about="{ACCOUNT}#sioc"><pt:rootTree rdf:resource="{ACCOUNT}"/></sioc:UserAccount>\n'
                + "\n".join(self.body) + "\n</rdf:RDF>\n")


HEADINGS = ("Super Categories", "Supercategories", "super categoreis", "Subtopics", "Subcategories / Subtopics", "See Also",
            "Navigate Up", "naivgate up", "Old location", "Wiki / Encyclopedia type References", "123", "", "Meta",
            "See also subtopics", "Related super categories")
WORDS = ("river bridge stone garden copper lantern violin harbor meadow cipher engine glacier orchard pigment "
         "satchel thunder turbine walnut zephyr almanac").split()


def random_export(seed, folders=300):
    """A random export with an inbox, links that leave it, and every kind of heading."""
    r, m = random.Random(seed), MadeUp()
    ids = [str(9000000 + i) for i in range(folders)]
    year = lambda: f"{r.choice((2014, 2015, 2019, 2025, 2025, 2025, 2026))}-0{r.randint(1, 9)}-11T08:{r.randint(10, 59)}:00"
    inbox = m.folder("8999999", "An inbox")
    for i, x in enumerate(ids):
        m.folder(x, " ".join(r.sample(WORDS, r.randint(1, 3))), "top" if i < 8 else ids[r.randrange(max(0, i // 6), i)],
                 year())
    for _ in range(folders * 3):
        holder, roll = r.choice(ids + [inbox] * (folders // 20) + ["top"]), r.random()
        if roll < 0.35:
            m.page(holder, f"https://example.org/{r.randrange(folders)}" + r.choice(("", "/", "?a=1&b=2")))
        elif roll < 0.6:
            m.heading(holder, r.choice(HEADINGS))
        else:
            m.shortcut(holder, r.choice(ids) if r.random() < 0.95 else r.choice(("top", inbox, "7000001")), year())
    return m.text()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--folders", type=int, default=1500)
    a = ap.parse_args()
    print(random_export(a.seed, a.folders), end="")
