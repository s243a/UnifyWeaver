#!/usr/bin/env python3
"""What Wikipedia's editors did with the loops since April 2026: today's parents of each category in a knot, read once.

    python3 editors.py ids PAGE_SQL_GZ QUESTIONS --frozen-sha256 HEX --out ids.json       April's page numbers, offline
    python3 editors.py fetch QUESTIONS --frozen-sha256 HEX --ids ids.json --ids-sha256 HEX --out FOLDER

See docs/proposals/REAL_LOOPS_READING_PLAN.md. A category is known by its page number, so a new name isn't taken for a removed link.
One whose number isn't in April's list is asked for by name, marked, and kept out of the check that decides. Only counts are printed: what came back stays
unopened until the readers' answers are in.
"""
from __future__ import annotations

import argparse
import gzip
import json
import re
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE)]
import questions as q  # noqa: E402

API = "https://en.wikipedia.org/w/api.php"
AGENT = "category-loop-check/1.0"
BATCH, PAUSE, TRIES, MOST = 50, 1.0, 4, 400
ROW = re.compile(rb"\((\d+),14,'((?:[^'\\]|\\.)*)',")
GONE = "Category:Wikipedia soft redirected categories"


def members(key):
    return sorted({m for k in key["knots"] for m in k["members"]})


def page_ids(path, wanted):
    """{name: page number} for the wanted categories, from a dump of Wikipedia's page table."""
    want, out = {w.encode(): w for w in wanted}, {}
    with gzip.open(path, "rb") as f:
        for line in f:
            if line.startswith(b"INSERT INTO"):
                for number, title in ROW.findall(line):
                    title = re.sub(rb"\\(.)", rb"\1", title)
                    if title in want:
                        if out.setdefault(want[title], int(number)) != int(number):
                            raise SystemExit("one name has two page numbers")
    return out


def get(params):
    """One answer of Wikipedia's API. Waits and asks again when it's busy, and stops after four tries."""
    url = API + "?" + urllib.parse.urlencode(params)
    for n in range(TRIES):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": AGENT}), timeout=60) as r:
                got = json.loads(r.read())
            if "error" not in got:
                return got
            why = str(got["error"].get("code"))
            if why != "maxlag":
                break
        except (OSError, ValueError) as e:
            why = type(e).__name__
        time.sleep(5 * 2 ** n)
    raise SystemExit(f"Wikipedia didn't answer: {why}")


def pages(field, batch, ask, count):
    """Every page of a batch with all its parents. Follows the API until it says that the batch is complete."""
    params = {"action": "query", "format": "json", "formatversion": "2", "maxlag": "5", "prop": "categories|info", "cllimit": "max", field: "|".join(batch)}
    out, more = {}, {}
    while True:
        count[0] += 1
        if count[0] > MOST:
            raise SystemExit("more requests than planned")
        got = ask({**params, **more})
        for i, page in enumerate(got["query"]["pages"]):
            one = out.setdefault(page.get("title") or page.get("pageid") or i, {**page, "categories": []})
            one["categories"] += [v["title"] for v in page.get("categories", ())]
        asked = {v["to"]: v["from"] for v in got["query"].get("normalized", ())}
        for one in out.values():
            one["asked"] = asked.get(one.get("title"), one.get("asked") or one.get("title"))
        if "continue" not in got:
            if not got.get("batchcomplete"):
                raise SystemExit("an answer isn't complete")
            return list(out.values())
        more = got["continue"]


def fetch(names, ids, ask=get, pause=PAUSE):
    """({name: {number, sure, title today, state, parents today}}, requests made)."""
    out, count = {}, [0]
    by_number = {str(ids[n]): n for n in names if n in ids}
    by_title = {"Category:" + n.replace("_", " "): n for n in names if n not in ids}
    for field, known in (("pageids", by_number), ("titles", by_title)):
        for i in range(0, len(known), BATCH):
            batch = sorted(known)[i:i + BATCH]
            for page in pages(field, batch, ask, count):
                name = known.get(str(page.get("pageid")) if field == "pageids" else page.get("title"), known.get(page.get("asked")))
                if name is None or name in out:
                    raise SystemExit("an answer about a page that wasn't asked for")
                state = ("deleted" if page.get("missing") or page.get("invalid") else
                         "redirect" if page.get("redirect") or GONE in page["categories"] else "moved out" if page.get("ns") != 14 else "there")
                out[name] = {"number": page.get("pageid"), "sure": field == "pageids", "title": page.get("title"), "state": state,
                             "parents": sorted(page["categories"])}
            time.sleep(pause)
    if set(out) != set(names):
        raise SystemExit("some categories weren't answered")
    return out, count[0]


def since(knot, today):
    """What became of a knot: {sure, whole, links today, taken out, settled}. Whole means that every category is still there."""
    mine = {m: today[m] for m in knot["members"]}
    whole = all(v["state"] == "there" for v in mine.values())
    out = {"sure": all(v["sure"] for v in mine.values()), "whole": whole, "taken out": [], "settled": None}
    if whole:
        now = {(c, p) for c in mine for p in mine if c != p and mine[p]["title"] in mine[c]["parents"]}
        out["taken out"] = [v for v in knot["links"] if tuple(v) not in now]
        out["settled"] = free_of_loops(knot["members"], now)
    return out


def free_of_loops(names, links):
    """Whether child-to-parent links close no loop: take off what has no parent left, again and again."""
    left = set(names)
    while True:
        top = {m for m in left if not any(c == m and p in left for c, p in links)}
        if not top:
            return not left
        left -= top


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="what", required=True)
    a = sub.add_parser("ids")
    a.add_argument("dump")
    b = sub.add_parser("fetch")
    for p in (a, b):
        p.add_argument("questions", type=Path)
        p.add_argument("--frozen-sha256", required=True)
        p.add_argument("--out", type=Path, required=True)
    b.add_argument("--ids", type=Path, required=True)
    b.add_argument("--ids-sha256", required=True)
    a = ap.parse_args(argv)
    if a.out.exists():
        raise SystemExit("that's there already")
    _, key, _ = q.load(a.questions, a.frozen_sha256)
    names = members(key)
    if a.what == "ids":
        found = page_ids(a.dump, names)
        data = (json.dumps(found, indent=0, sort_keys=True, ensure_ascii=False) + "\n").encode()
        a.out.write_bytes(data)
        print(json.dumps({"ids.json": q.sha(data), "categories": len(names), "with a number": len(found)}))
        return
    data = a.ids.read_bytes()
    if q.sha(data) != a.ids_sha256:
        raise SystemExit("these aren't the page numbers that were approved")
    a.out.mkdir(mode=0o700)
    (a.out / "started.json").write_text(json.dumps({"frozen": a.frozen_sha256, "ids": a.ids_sha256}) + "\n")
    began = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    today, requests = fetch(names, json.loads(data))
    data = (json.dumps({"frozen": a.frozen_sha256, "ids": a.ids_sha256, "began": began, "requests": requests, "code": q.code(), "today": today},
                       indent=0, sort_keys=True, ensure_ascii=False) + "\n").encode()
    (a.out / "editors.json").write_bytes(data)
    print(json.dumps({"editors.json": q.sha(data), "categories": len(today), "requests": requests}))


if __name__ == "__main__":
    main()
