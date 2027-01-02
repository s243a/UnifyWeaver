#!/usr/bin/env python3
"""A text for each of the 754 public categories: its article's first lines where that article fits, else a summary by a model.

    python3 summaries.py plan  --intros FOLDER/intros.jsonl                          what would be sent, by count and hash. Sends nothing
    python3 summaries.py write --intros FOLDER/intros.jsonl --plan-sha256 HEX --out WORK      needs `claude`, signed in; WORK is outside the repository

`why_not` is the fixed rule for an article that doesn't fit. The model gets names and nothing else, in packets of 20 that never hold
two names from one example. Each packet is a new session without tools, notes or settings. A try is written down before it's sent, and
one that got no answer is never sent again. An answer in another form is kept, and its packet goes once to one more session.
WORK keeps every answer and the programs' logs, which hold account details and stay there. `receipt.json` holds no text.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "pearltrees_parent_rules")]
import feature_table as ft  # noqa: E402
import intros  # noqa: E402
import parent_rules as rules  # noqa: E402
import pins  # noqa: E402

INTROS = "1382cbf26302e94d0b5898ab61b16305191409844dc1f54969b1a51a8e6b97b7"
MODEL, SIZE, TIMEOUT = "claude-sonnet-5-6", 20, 1800
COMMAND = ["claude", "-p", "--model", MODEL, "--safe-mode", "--tools", "", "--strict-mcp-config", "--setting-sources", "",
           "--disable-slash-commands", "--system-prompt", "You answer what the message asks.", "--output-format", "stream-json", "--verbose"]
PROBE = "Say the word ready and nothing else."
PROMPT = """Below are the names of categories that sort the articles of an encyclopedia, each with a number. They have nothing to do with each other.

Write a short, neutral description of each: what the name means, and what kind of articles belong in the category. Two to four plain sentences, at most 120 words.

- Go by the name alone, and take it literally. If it gives a time, a place or a way of sorting, say exactly that.
- Say where you're unsure. Don't make up facts, examples or numbers.
- Don't say which broader or narrower categories it belongs with.
- If you can't tell what a name means, write only the word unclear.

Answer with one line for each category, in the same order, and nothing else. Start each line with its number and a full stop, like "7. ".

"""
LISTS = re.compile(r"^(lists?|outline|glossary|index|timeline) of\b|^glossaries of\b", re.I)


def stem(title):
    """The title without capitals or the ending of a plural, to compare two titles."""
    def one(w):
        for end, new in (("ies", "y"), ("ches", "ch"), ("shes", "sh"), ("sses", "ss"), ("xes", "x")):
            if w.endswith(end) and len(w) > len(end) + 1:
                return w[:-len(end)] + new
        return w[:-1] if w.endswith("s") and not w.endswith("ss") and len(w) > 3 else w
    return " ".join(map(one, rules.clean_title(title).casefold().split()))


def why_not(line):
    """Why the article found for a category isn't used, or None if it is."""
    if line["how"] is None:
        return line["why"]
    if LISTS.search(line["page"]):
        return "a list, outline, glossary, index or timeline"
    if line["how"] == "same name" and stem(line["page"]) != stem(line["category"]):
        return "the same name leads to another title"
    return None


def packets(names, rows):
    """The names in packets, in an order that only depends on them, where no packet holds two names from one example."""
    apart = {n: set() for n in names}
    for r in rows:
        group = {intros.plain(t) for t in [r["category"], *(c["name"] for c in r["candidates"])]} & set(names)
        for n in group:
            apart[n] |= group - {n}
    out = [[] for _ in range(-(-len(names) // SIZE))]
    for n in sorted(names, key=lambda n: (-len(apart[n]), hashlib.sha256(n.encode()).hexdigest())):
        free = [p for p in out if len(p) < SIZE and not apart[n] & set(p)]
        if not free:
            free = [[]]
            out.append(free[0])
        min(free, key=len).append(n)
    return [sorted(p, key=lambda n: hashlib.sha256(n.encode()).hexdigest()) for p in out]


def message(names):
    return PROMPT + "".join(f"{i}. {n}\n" for i, n in enumerate(names, 1))


def answers(reply, names):
    """{name: its text, "" for unclear}, or None if the answer isn't in the form that was asked for."""
    got = [re.fullmatch(r"(\d+)\. (\S.*)", v.strip()) for v in reply.splitlines() if v.strip()]
    if not all(got) or [int(m[1]) for m in got] != list(range(1, len(names) + 1)):
        return None
    texts = [" ".join(m[2].split()) for m in got]
    if any(len(t.split()) > intros.WORDS for t in texts):
        return None
    return {n: "" if t.rstrip(".").casefold() == "unclear" else t for n, t in zip(names, texts)}


def read(data, rows):
    if hashlib.sha256(data).hexdigest() != INTROS:
        raise SystemExit("these aren't the intros that were approved")
    lines = [json.loads(v) for v in data.decode().splitlines()]
    intros.check(lines, intros.names(rows))
    return lines


def plan(lines, rows):
    reasons = {r["category"]: why_not(r) for r in lines}
    sent = packets([n for n, why in reasons.items() if why], rows)
    return sent, {"categories": len(lines), "article kept": sum(v is None for v in reasons.values()), "to write": sum(map(len, sent)),
                  "packets": len(sent), "reasons": dict(Counter(v for v in reasons.values() if v).most_common()), "intros": INTROS,
                  "messages": [hashlib.sha256(message(p).encode()).hexdigest() for p in sent], "command": COMMAND,
                  "code": pins.code(("summaries.py", "intros.py"))}


def digest(what):
    return hashlib.sha256(json.dumps(what, sort_keys=True).encode()).hexdigest()


def session(text):
    """One new session in an empty folder: (exit code, what it printed)."""
    with tempfile.TemporaryDirectory() as empty:
        try:
            p = subprocess.run(COMMAND, input=text.encode(), cwd=empty, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=TIMEOUT)
            return p.returncode, p.stdout
        except subprocess.TimeoutExpired as e:
            return None, e.stdout or b""


def heard(log):
    """(the answer, what the program says about its session). Stops if it was given more than the message, or another model answered."""
    def need(ok, what):
        if not ok:
            raise SystemExit("not a clean session: " + what)
    try:
        events = [json.loads(v) for v in log.decode().splitlines() if v.strip()]
    except ValueError:
        raise SystemExit("not a clean session: the log can't be read") from None
    first = [e for e in events if e.get("subtype") == "init"]
    last = [e for e in events if e.get("type") == "result"]
    said = [e["message"] for e in events if e.get("type") == "assistant"]
    need(len(first) == len(last) == 1 and said and not last[0].get("is_error") and isinstance(last[0].get("result"), str), "the log isn't whole")
    first = first[0]
    need(not any(first.get(k) for k in ("tools", "mcp_servers", "slash_commands", "skills")), "it was given tools")
    need(all(p.get("path") == "builtin" for p in first.get("plugins", [])), "it was given a plugin")
    need(re.fullmatch(re.escape(MODEL) + r"(-\d{8})?(\[\w+\])?", first["model"]) and {m["model"] for m in said} == {first["model"].split("[")[0]}, "the model")
    need(all(c.get("type") in ("text", "thinking", "redacted_thinking") for m in said for c in m["content"]), "a tool was asked for")
    return last[0]["result"], {"model": first["model"], "version": first["claude_code_version"], "session": first["session_id"]}


def new(path, data):
    """Never over something that's there."""
    data = data if isinstance(data, bytes) else json.dumps(data, indent=1, ensure_ascii=False).encode() + b"\n"
    with open(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    return hashlib.sha256(data).hexdigest()


def ask(work, name, text, ask_model):
    """One try, written down first. (the answer, what the receipt says of it)"""
    began = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    if (work / f"{name}.try").exists():
        raise SystemExit(f"{name} was sent before and has no answer. Nothing was sent")
    new(work / f"{name}.try", {"began": began, "message": hashlib.sha256(text.encode()).hexdigest()})
    code, log = ask_model(text)
    kept = new(work / f"{name}.log", log)
    if code:
        raise SystemExit(f"{name}: the program stopped with {code}")
    if code is None:
        raise SystemExit(f"{name}: no answer in time")
    reply, who = heard(log)
    return reply, {"name": name, "began": began, "message": hashlib.sha256(text.encode()).hexdigest(), **who, "log": kept,
                   "answer": hashlib.sha256(reply.encode()).hexdigest()}


def write(work, sent, ask_model):
    """({name: text}, all tries). Every session has to have the model and the version of the first one."""
    _ready, first = ask(work, "start", PROBE, ask_model)
    tries, texts = [first], {}
    for i, names in enumerate(sent):
        for k in ("", "_again"):
            reply, got = ask(work, f"p{i:02}{k}", message(names), ask_model)
            tries.append({**got, "in form": (found := answers(reply, names)) is not None})
            if [got["model"], got["version"]] != [first["model"], first["version"]] or got["session"] in {t["session"] for t in tries[:-1]}:
                raise SystemExit(f"{got['name']}: not the model and version of the first session, or its session again")
            if found is not None:
                break
        else:
            raise SystemExit(f"p{i:02}: twice in another form")
        texts |= found
    return texts, tries


def joined(lines, texts):
    """One line for each category. `origin` is "Wikipedia", "model", or "name" where the model couldn't tell what the name means."""
    out = []
    for r in lines:
        why = why_not(r)
        text = r["text"] if why is None else texts[r["category"]]
        out.append({"category": r["category"], "origin": "Wikipedia" if why is None else "model" if text else "name", "why": why, "text": text})
    return out


def check(both, lines):
    """Stop unless these are whole and follow from the articles by the rule."""
    def good(t, r):
        why = why_not(r)
        return (set(t) == {"category", "origin", "why", "text"} and t["category"] == r["category"] and t["why"] == why and isinstance(t["text"], str)
                and len(t["text"].split()) <= intros.WORDS and (t["origin"] == "Wikipedia" and t["text"] == r["text"] if why is None
                                                               else t["origin"] == ("model" if t["text"] else "name")))
    if len(both) != len(lines) or not all(map(good, both, lines)):
        raise SystemExit("the texts aren't whole, or don't follow from the articles")


def main(argv=None, ask_model=session):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("what", choices=("plan", "write"))
    ap.add_argument("--intros", required=True)
    ap.add_argument("--plan-sha256", help="hash of the plan that was approved")
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    rows = intros.fit_side(pins.TABLE.read_bytes())
    lines = read(Path(a.intros).read_bytes(), rows)
    sent, was = plan(lines, rows)
    if a.what == "plan":
        print(json.dumps({**was, "plan": digest(was)}, indent=1))
        return
    if digest(was) != a.plan_sha256:
        raise SystemExit("this isn't the plan that was approved")
    work = Path(a.out or ap.error("--out is needed")).resolve()
    if pins.ROOT in [work, *work.parents]:
        raise SystemExit("the texts can't go in the repository")
    os.mkdir(work, 0o700)
    texts, tries = write(work, sent, ask_model)
    both = joined(lines, texts)
    check(both, lines)
    got = {"plan": a.plan_sha256, "texts": new(work / "texts.jsonl", ft.dump(both)), "origins": dict(Counter(t["origin"] for t in both)),
           "asked again": sum(t["name"].endswith("_again") for t in tries), **was, "tries": tries,
           "categories and hashes": [{**{k: t[k] for k in ("category", "origin", "why")}, "words": len(t["text"].split()),
                                      "text, sha256": hashlib.sha256(t["text"].encode()).hexdigest()} for t in both]}
    new(work / "written.jsonl", ft.dump([t for t in both if t["origin"] != "Wikipedia"]))
    new(work / "receipt.json", got)
    print(json.dumps({k: got[k] for k in ("plan", "texts", "origins", "asked again", "to write", "packets")}, indent=1))


if __name__ == "__main__":
    main()
