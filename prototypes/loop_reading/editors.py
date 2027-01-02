#!/usr/bin/env python3
"""What Wikipedia's editors did with the loops since April 2026: today's parents of each category in a knot, read once.

    python3 editors.py ids PAGE_SQL_GZ QUESTIONS --frozen-sha256 HEX --commit HASH --out ids.json       April's page numbers, offline
    python3 editors.py fetch QUESTIONS --frozen-sha256 HEX --ids ids.json --ids-sha256 HEX --out FOLDER

See docs/proposals/REAL_LOOPS_READING_PLAN.md. A category is known by its page number. One whose number isn't in
April's list is asked for by name. A page that lies in a category names it in its text, so after a renaming an old name can stay behind, and nobody can
tell from the names alone whether a link went. So a knot with a new name, or without a number, is shown apart and kept out of the check that decides. Only counts are printed: what came back stays
unopened until the readers' answers are in.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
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
GRAPH_CHANGED = "2026-08-06"                          # full_graph_loops.json


def members(key):
    return sorted({m for k in key["knots"] for m in k["members"]})


def page_ids(path, wanted):
    """({name: page number} of the wanted categories, {hash, bytes, when the dump was made}), from a dump of Wikipedia's page table."""
    want, out, hashed, made, size = {w.encode(): w for w in wanted}, {}, hashlib.sha256(), None, 0
    with open(path, "rb") as f:
        while piece := f.read(1 << 24):
            hashed.update(piece)
            size += len(piece)
    with gzip.open(path, "rb") as f:
        for line in f:
            if line.startswith(b"INSERT INTO"):
                for number, title in ROW.findall(line):
                    title = re.sub(rb"\\(.)", rb"\1", title)
                    if title in want and out.setdefault(want[title], int(number)) != int(number):
                        raise SystemExit("one name has two page numbers")
            elif line.startswith(b"-- Dump completed on"):
                made = line.decode().split("on", 1)[1].strip()
    if len(set(out.values())) != len(out):
        raise SystemExit("one page number has two names")
    return out, {"sha256": hashed.hexdigest(), "bytes": size, "made": made}


def same_dump(found, names, notes):
    """Stop unless this can be the dump that the graph was made from. Every category in a knot has a parent, and the graph took its name from
    this table, so none may be missing. The graph file was last changed on August 6, so the dump has to be older."""
    missing = len(set(names) - set(found))
    if missing:
        raise SystemExit(f"{missing} of {len(names)} categories aren't in this dump, so the graph wasn't made from it")
    if not notes["made"] or not "2026-01-01" < notes["made"] < GRAPH_CHANGED:
        raise SystemExit(f"the dump was made on {notes['made']}, which doesn't fit the graph")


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
    """What became of a knot: {sure, whole, renamed, taken out, settled}. Whole means that every category is still there. Links go by April's
    names, and only a knot where all of them still hold is sure."""
    mine, title = {m: today[m] for m in knot["members"]}, lambda m: "Category:" + q.pe.plain(m)
    whole = all(v["state"] == "there" for v in mine.values())
    renamed = [m for m, v in mine.items() if v["state"] == "there" and v["title"] != title(m)]
    out = {"sure": all(v["sure"] for v in mine.values()) and not renamed, "whole": whole, "renamed": renamed, "taken out": [], "settled": None}
    if whole:
        now = {(c, p) for c in mine for p in mine if c != p and {title(p), mine[p]["title"]} & set(mine[c]["parents"])}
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
        p.add_argument("--commit", required=True)
        p.add_argument("--out", type=Path, required=True)
    b.add_argument("--ids", type=Path, required=True)
    b.add_argument("--ids-sha256", required=True)
    a = ap.parse_args(argv)
    q.at_commit(a.commit)
    if a.out.exists():
        raise SystemExit("that's there already")
    _, key, _ = q.load(a.questions, a.frozen_sha256)
    names = members(key)
    if a.what == "ids":
        found, notes = page_ids(a.dump, names)
        same_dump(found, names, notes)
        data = (json.dumps({"frozen": a.frozen_sha256, "commit": a.commit, "code": q.code("editors.py"), "dump": notes, "ids": found}, indent=0, sort_keys=True,
                           ensure_ascii=False) + "\n").encode()
        q.keep(a.out, data)
        print(json.dumps({"ids.json": q.sha(data), "categories": len(names), "with a number": len(found), "dump": notes}, indent=1))
        return
    data = a.ids.read_bytes()
    if q.sha(data) != a.ids_sha256:
        raise SystemExit("these aren't the page numbers that were approved")
    was = json.loads(data)
    if was["frozen"] != a.frozen_sha256:
        raise SystemExit("the page numbers are for other questions")
    a.out.mkdir(mode=0o700)
    q.keep(a.out / "started.json", json.dumps({"frozen": a.frozen_sha256, "ids": a.ids_sha256}).encode())
    began = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    today, requests = fetch(names, was["ids"])
    data = (json.dumps({"frozen": a.frozen_sha256, "ids": a.ids_sha256, "commit": a.commit, "began": began, "requests": requests, "code": q.code("editors.py"),
                        "today": today}, indent=0, sort_keys=True, ensure_ascii=False) + "\n").encode()
    q.keep(a.out / "editors.json", data)
    print(json.dumps({"editors.json": q.sha(data), "categories": len(today), "requests": requests}))


if __name__ == "__main__":
    main()
