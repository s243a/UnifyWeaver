#!/usr/bin/env python3
"""The first lines of the Wikipedia article behind each category of the 302 public examples to learn from.

    python3 intros.py --out FOLDER        needs the internet; FOLDER is new and outside the repository

A category's article is the one its page names as its main article, else the one with the same name. Redirects are followed, and a
page that only lists meanings isn't used. The text is under Wikipedia's licence and stays in FOLDER. `receipt.json` names the
pages and versions without their text. This makes no score, so it may be run again after an error, into another folder.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "pearltrees_parent_rules")]
import feature_table as ft  # noqa: E402
import pins  # noqa: E402
from public_examples import plain  # noqa: E402

PUBLIC_TABLE = "6419d24cd1795d4b4e908ecc3a271a024717b4f0d5ad66d74c04cc80ab7fe358"
API = "https://en.wikipedia.org/w/api.php"
AGENT = "category-intro-reader/1.0 (research script; python-urllib)"
WORDS, PAUSE = 150, 1.0
MAIN = re.compile(r"\{\{\s*(?:cat(?:egory)?[ _]?main(?:[ _]article)?|main[ _]article[ _]for[ _]category)\s*(?:\|([^{}]*))?\}\}", re.I)


def fit_side(data):
    """The examples to learn from, out of the public table with the approved hash."""
    if hashlib.sha256(data).hexdigest() != PUBLIC_TABLE:
        raise SystemExit("this isn't the public table")
    return [r for r in map(json.loads, data.decode().splitlines()) if r["side"] == "fit"]


def names(rows):
    return sorted({plain(t) for r in rows for t in [r["category"], *(c["name"] for c in r["candidates"])]})


def main_article(wikitext, category):
    """The first article that the category's page names as its main one, or None."""
    m = MAIN.search(wikitext)
    if not m:
        return None
    given = [v.strip() for v in (m.group(1) or "").split("|") if v.strip() and "=" not in v]
    return plain(re.sub(r"^\[\[:?|\]\]$", "", given[0]).split("#")[0]) if given else category


def shorten(text):
    """The first two paragraphs, and no more than WORDS words."""
    parts = [" ".join(p.split()) for p in text.split("\n") if p.strip()]
    return " ".join(" ".join(parts[:2]).split()[:WORDS])


def online(params):
    url = API + "?" + urllib.parse.urlencode({**params, "action": "query", "format": "json", "formatversion": 2, "maxlag": 5})
    for wait in (5, 20, 60, None):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": AGENT}), timeout=60) as f:
                got = json.load(f)
            if "error" not in got:
                time.sleep(PAUSE)
                return got
            reason = got["error"].get("code")
        except OSError as e:
            reason = type(e).__name__
        if wait is None:
            raise SystemExit(f"Wikipedia didn't answer: {reason}")
        time.sleep(wait)


def ask(get, titles, size, **params):
    """{title asked for: its page}, with redirects followed."""
    out = {}
    for i in range(0, len(titles), size):
        part = titles[i:i + size]
        pages, moved, more = {}, {}, {}
        while True:
            got = get({**params, **more, "titles": "|".join(part), "redirects": 1})
            q = got.get("query", {})
            moved.update({v["from"]: v["to"] for k in ("normalized", "redirects") for v in q.get(k, [])})
            for p in q.get("pages", []):
                pages.setdefault(p["title"], {}).update(p)
            more = got.get("continue")
            if not more:
                break
        for t in part:
            at, seen = t, set()
            while at in moved and at not in seen:
                seen.add(at)
                at = moved[at]
            out[t] = pages.get(at, {"missing": True})
    return out


def collect(categories, get):
    """[{category, how, page, version, text}]. `how` is "main", "same name" or None where there is no article."""
    cats = ask(get, [f"Category:{c}" for c in categories], 50, prop="revisions", rvprop="content", rvslots="main")
    wanted = {}
    for c in categories:
        rev = cats[f"Category:{c}"].get("revisions")
        named = main_article(rev[0]["slots"]["main"].get("content", ""), c) if rev else None
        wanted[c] = ([("main", named)] if named else []) + [("same name", c)]
    pages = ask(get, sorted({t for v in wanted.values() for _how, t in v}), 20, prop="extracts|revisions|pageprops", exintro=1,
                explaintext=1, exlimit=20, rvprop="ids", ppprop="disambiguation")
    out = []
    for c in categories:
        line = {"category": c, "how": None, "page": None, "version": None, "text": ""}
        for how, t in wanted[c]:
            p = pages[t]
            text = shorten(p.get("extract", ""))
            if text and p.get("ns") == 0 and "disambiguation" not in p.get("pageprops", {}):
                line = {"category": c, "how": how, "page": p["title"], "version": p["revisions"][0]["revid"], "text": text}
                break
        out.append(line)
    return out


def receipt(lines):
    return {"categories": len(lines), **{str(h): sum(r["how"] == h for r in lines) for h in ("main", "same name", None)},
            "intros": hashlib.sha256(ft.dump(lines)).hexdigest(), "most words": WORDS,
            "pages": [{k: r[k] for k in ("category", "how", "page", "version")} for r in lines]}


def main(argv=None, get=online):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    out = Path(ap.parse_args(argv).out).resolve()
    if pins.ROOT in [out, *out.parents]:
        raise SystemExit("the text can't go in the repository")
    lines = collect(names(fit_side(pins.TABLE.read_bytes())), get)
    os.mkdir(out, 0o700)
    (out / "intros.jsonl").write_bytes(ft.dump(lines))
    got = receipt(lines)
    (out / "receipt.json").write_text(json.dumps(got, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in got.items() if k != "pages"}, indent=1))


if __name__ == "__main__":
    main()
