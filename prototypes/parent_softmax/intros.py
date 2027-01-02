#!/usr/bin/env python3
"""The first lines of the Wikipedia article behind each category of the 302 public examples to learn from.

    python3 intros.py --out FOLDER        needs the internet; FOLDER is new and outside the repository

A category's article is the one its page names as its main article, else the one with the same name. Redirects are followed, and a
page that only lists meanings isn't used. The text is under Wikipedia's licence and stays in FOLDER. `receipt.json` names the
pages and versions, with a hash in place of each text. This makes no score, so it may be run again after an error, into another folder.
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
        except (OSError, ValueError) as e:
            reason = type(e).__name__
        if wait is None:
            raise SystemExit(f"Wikipedia didn't answer: {reason}")
        time.sleep(wait)


def need(ok, what):
    if not ok:
        raise SystemExit("not what Wikipedia should answer: " + what)


def ask(get, titles, size, **params):
    """{title asked for: its page}, with redirects followed. Each title has to come back, as a page or as one that doesn't exist."""
    out = {}
    for i in range(0, len(titles), size):
        part = titles[i:i + size]
        pages, moved, more = {}, {}, {}
        for _ in range(100):
            got = get({**params, **more, "titles": "|".join(part), "redirects": 1})
            need(isinstance(got.get("query"), dict), "an answer without pages")
            q = got["query"]
            moved.update({v["from"]: v["to"] for k in ("normalized", "redirects") for v in q.get(k, [])})
            for p in q.get("pages", []):
                pages.setdefault(p["title"], {}).update(p)
            more = got.get("continue")
            if not more:
                break
        need(not more, "it didn't come to an end")
        for t in part:
            at, seen = t, []
            while at in moved and at not in seen:
                seen.append(at)
                at = moved[at]
            need(at in pages, "a title is missing from the answer")
            p = pages[at]
            need(p.get("missing") is True or p.get("invalid") is True or (p.get("pageid") and p.get("revisions")), "a page without a version")
            out[t] = p
    return out


FIELDS = {"category", "category page", "category version", "how", "asked", "page", "page number", "version", "why", "text"}


def collect(categories, get):
    """One line for each category, with FIELDS. `how` is "main", "same name" or None, and then `why` says what was found instead."""
    cats = ask(get, [f"Category:{c}" for c in categories], 50, prop="revisions", rvprop="ids|content", rvslots="main")
    wanted = {}
    for c in categories:
        named, rev = None, cats[f"Category:{c}"].get("revisions")
        if rev:
            source = rev[0].get("slots", {}).get("main", {}).get("content")
            need(isinstance(source, str), "a category page without its text")
            named = main_article(source, c)
        wanted[c] = ([("main", named)] if named else []) + [("same name", c)]
    pages = ask(get, sorted({t for v in wanted.values() for _how, t in v}), 20, prop="extracts|revisions|pageprops", exintro=1,
                explaintext=1, exlimit=20, rvprop="ids", ppprop="disambiguation")
    out = []
    for c in categories:
        at, why = cats[f"Category:{c}"], []
        line = {**dict.fromkeys(FIELDS), "category": c, "category page": at.get("pageid"), "text": "",
                "category version": at["revisions"][0]["revid"] if "revisions" in at else None}
        for how, t in wanted[c]:
            p = pages[t]
            if "revisions" not in p:
                why.append(f"{how}: no such article")
            elif p.get("ns") != 0:
                why.append(f"{how}: not an article")
            elif "disambiguation" in p.get("pageprops", {}):
                why.append(f"{how}: a list of meanings")
            else:
                need(isinstance(p.get("extract"), str), "an article without its first lines")
                text = shorten(p["extract"])
                if text:
                    line.update({"how": how, "asked": t, "page": p["title"], "page number": p["pageid"],
                                 "version": p["revisions"][0]["revid"], "text": text})
                    break
                why.append(f"{how}: no first lines")
        if line["how"] is None:
            line["why"] = "; ".join(why)
        out.append(line)
    return out


def check(lines, categories):
    """Stop unless there is one whole line for each category, and no text is longer than it may be."""
    def good(r):
        if set(r) != FIELDS or not isinstance(r["text"], str) or len(r["text"].split()) > WORDS:
            return False
        if r["how"] is None:
            return r["text"] == "" and bool(r["why"]) and r["page"] is None
        return r["how"] in ("main", "same name") and bool(r["text"]) and r["why"] is None and all(r[k] for k in ("page", "page number", "version"))
    if [r.get("category") for r in lines] != categories or not all(map(good, lines)):
        raise SystemExit("the intros aren't whole, or are for other categories")


def receipt(lines, began, ended):
    """All but the text, which is there as a hash. The first lines are those that Wikipedia gave at that time. Its answer names the
    version beside them, which doesn't prove that they were cut from exactly that version."""
    return {"categories": len(lines), **{str(h): sum(r["how"] == h for r in lines) for h in ("main", "same name", None)},
            "intros": hashlib.sha256(ft.dump(lines)).hexdigest(), "most words": WORDS, "began": began, "ended": ended,
            "code": pins.code(("intros.py",)),
            "pages": [{**{k: v for k, v in r.items() if k != "text"}, "words": len(r["text"].split()),
                       "text, sha256": hashlib.sha256(r["text"].encode()).hexdigest()} for r in lines]}


def main(argv=None, get=online):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    out = Path(ap.parse_args(argv).out).resolve()
    if pins.ROOT in [out, *out.parents]:
        raise SystemExit("the text can't go in the repository")
    now = lambda: time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    wanted, began = names(fit_side(pins.TABLE.read_bytes())), now()
    lines = collect(wanted, get)
    check(lines, wanted)
    got = receipt(lines, began, now())
    os.mkdir(out, 0o700)
    for name, data in (("intros.jsonl", ft.dump(lines)), ("receipt.json", json.dumps(got, indent=1, ensure_ascii=False).encode() + b"\n")):
        with open(os.open(out / name, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as f:
            f.write(data)
    print(json.dumps({k: v for k, v in got.items() if k != "pages"}, indent=1))


if __name__ == "__main__":
    main()
