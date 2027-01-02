#!/usr/bin/env python3
"""A text for each of the 754 public categories: its article's first lines where that article fits, else a summary by a model.

    python3 summaries.py plan  --intros FOLDER/intros.jsonl                          what would be sent, by count and hash. Sends nothing
    python3 summaries.py write --intros FOLDER/intros.jsonl --plan-sha256 HEX        once. Needs `claude`, signed in

`why_not` is the fixed rule for an article that doesn't fit. The model gets names and nothing else, in packets of 20 that never hold
two names from one example. Each packet is a new session without tools, notes or settings, and its log has to
show one turn with one answer and nothing else. An answer in another form is kept, and its packet goes once to one more session.
Anything else that goes wrong stops everything. WORK is always the same folder, so there is no second run, also after a crash. It
keeps every try and the programs' logs, which hold account details and stay there. `receipt.json` holds no text.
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
WORK = Path.home() / "parent-summaries-1"
MODEL, SIZE, MOST, TIMEOUT = "claude-sonnet-5-6", 20, 120, 1800
COMMAND = ["claude", "-p", "--model", MODEL, "--safe-mode", "--tools", "", "--strict-mcp-config", "--setting-sources", "",
           "--disable-slash-commands", "--system-prompt", "You answer what the message asks.", "--output-format", "stream-json", "--verbose"]
READY, UNCLEAR = "ready", "unclear"
PROBE = "Answer with this one word, in small letters, and nothing else, not even a full stop: ready"
PROMPT = f"""Below are the names of categories that sort the articles of an encyclopedia, each with a number. They have nothing to do with each other.

Write a short, neutral description of each: what the name means, and what kind of articles belong in the category. Two to four plain sentences, at most {MOST} words.

- Go by the name alone, and take it literally. If it gives a time, a place or a way of sorting, say exactly that.
- Say where you're unsure. Don't make up facts, examples or numbers.
- Don't say which broader or narrower categories it belongs with.
- If you can't tell what a name means, write only the word {UNCLEAR}.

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
    if any(len(t.split()) > MOST or t != UNCLEAR and t.strip(".").casefold() == UNCLEAR for t in texts):
        return None
    return {n: "" if t == UNCLEAR else t for n, t in zip(names, texts)}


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
    """One new session in an empty folder, with nothing of a session that this may run in: (exit code, what it printed)."""
    with tempfile.TemporaryDirectory() as empty:
        try:
            p = subprocess.run(COMMAND, input=text.encode(), cwd=empty, env={k: v for k, v in os.environ.items() if not k.startswith("CLAUDE")},
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=TIMEOUT)
            return p.returncode, p.stdout
        except subprocess.TimeoutExpired as e:
            return None, e.stdout or b""


QUIET = {"system init", "system thinking_tokens", "assistant", "rate_limit_event", "result"}


def heard(log):
    """(the answer, what the program says about its session), from a log of one turn with one answer. Stops if it holds anything else."""
    def need(ok, what):
        if not ok:
            raise SystemExit("not a clean session: " + what)
    need(log.endswith(b"\n"), "the log is cut short")
    try:
        events = [json.loads(v) for v in log.decode().splitlines() if v.strip()]
        kinds = [f"system {e.get('subtype')}" if e["type"] == "system" else e["type"] for e in events]
        need(set(kinds) <= QUIET, "it did more than answer")
        need(kinds[:1] == ["system init"] and kinds[-1] == "result" and kinds.count("system init") == kinds.count("result") == 1, "the log isn't whole")
        first, last, said = events[0], events[-1], [e["message"] for e in events if e["type"] == "assistant"]
        need(len({e["session_id"] for e in events if "session_id" in e}) == 1, "more than one session")
        need(first["tools"] == [] and first["mcp_servers"] == [] and not any(first.get(k) for k in ("slash_commands", "skills")), "it was given tools")
        need(all(p.get("path") == "builtin" for p in first.get("plugins") or []), "it was given a plugin")
        need(re.fullmatch(re.escape(MODEL) + r"(-\d{8})?(\[\w+\])?", first["model"]) and {m["model"] for m in said} == {first["model"].split("[")[0]}, "the model")
        blocks = [c for m in said for c in m["content"]]
        need({c["type"] for c in blocks} <= {"text", "thinking", "redacted_thinking"}, "a tool was asked for")
        need(last["is_error"] is False and last["subtype"] == "success" and last["num_turns"] == 1 and len({m["id"] for m in said}) == 1, "not one whole answer")
        need("".join(c["text"] for c in blocks if c["type"] == "text").strip() == last["result"].strip() != "", "the answer isn't the one it gave")
        return last["result"], {"model": first["model"], "version": first["claude_code_version"], "session": first["session_id"]}
    except (ValueError, KeyError, TypeError, AttributeError):
        raise SystemExit("not a clean session: the log can't be read") from None


def new(path, data):
    """Never over something that's there."""
    data = data if isinstance(data, bytes) else json.dumps(data, indent=1, ensure_ascii=False).encode() + b"\n"
    with open(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    return hashlib.sha256(data).hexdigest()


def sha(text):
    return hashlib.sha256(text if isinstance(text, bytes) else text.encode()).hexdigest()


def told(work, name, text):
    """(the answer in a try's log, what the receipt says of it)"""
    sent, log = json.loads((work / f"{name}.try").read_bytes()), (work / f"{name}.log").read_bytes()
    if sent["message"] != sha(text):
        raise SystemExit(f"{name}: another message was sent")
    reply, who = heard(log)
    return reply, {**sent, **who, "log": sha(log), "answer": sha(reply)}


def ask(work, name, text, ask_model):
    """One try, written down before it's sent. The program's output is kept, however it ends."""
    new(work / f"{name}.try", {"began": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "message": sha(text)})
    code, log = ask_model(text)
    new(work / f"{name}.log", log)
    if code != 0:
        raise SystemExit(f"{name}: " + ("no answer in time" if code is None else f"the program stopped with {code}"))
    return told(work, name, text)


def write(sent, one):
    """({name: text}, all tries), from `one(name of the try, message)`. First a message that isn't about any category."""
    def new_session(name, text):
        reply, got = one(name, text)
        if tries and ([got["model"], got["version"]] != [tries[0]["model"], tries[0]["version"]] or got["session"] in {t["session"] for t in tries}):
            raise SystemExit(f"{name}: not the model and version of the first session, or an old session")
        tries.append({"name": name, **got})
        return reply
    tries, texts = [], {}
    if new_session("start", PROBE).strip() != READY:
        raise SystemExit("start: not the word that was asked for. No category was sent")
    for i, names in enumerate(sent):
        for name in (f"p{i:02}", f"p{i:02}_again"):
            found = answers(new_session(name, message(names)), names)
            tries[-1]["in form"] = found is not None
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
        if set(t) != {"category", "origin", "why", "text"} or t["category"] != r["category"] or t["why"] != why or not isinstance(t["text"], str):
            return False
        if why is None:
            return t["origin"] == "Wikipedia" and t["text"] == r["text"]
        return t["origin"] == ("model" if t["text"] else "name") and len(t["text"].split()) <= MOST
    if len(both) != len(lines) or not all(map(good, both, lines)):
        raise SystemExit("the texts aren't whole, or don't follow from the articles")


def receipt(was, both, tries):
    return {"plan": digest(was), "texts": sha(ft.dump(both)), "origins": dict(Counter(t["origin"] for t in both)),
            "asked again": sum(t["name"].endswith("_again") for t in tries), **was, "tries": tries,
            "categories and hashes": [{**{k: t[k] for k in ("category", "origin", "why")}, "words": len(t["text"].split()), "text, sha256": sha(t["text"])}
                                      for t in both]}


def audit(work, want, lines, rows):
    """The texts in WORK, made again from the programs' own logs. Stops unless the receipt with this hash says the same."""
    data = (work / "receipt.json").read_bytes()
    if sha(data) != want:
        raise SystemExit("this isn't the receipt that was approved")
    sent, was = plan(lines, rows)
    texts, tries = write(sent, lambda name, text: told(work, name, text))
    both = joined(lines, texts)
    check(both, lines)
    names = {t["name"] for t in tries}
    if (json.loads(data) != json.loads(json.dumps(receipt(was, both, tries))) or (work / "texts.jsonl").read_bytes() != ft.dump(both)
            or {f.name for f in work.iterdir()} != {f"{n}.{k}" for n in names for k in ("try", "log")} | {"texts.jsonl", "written.jsonl", "receipt.json"}):
        raise SystemExit("the receipt or the texts aren't what the logs say")
    return both, was


def main(argv=None, ask_model=session):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("what", choices=("plan", "write"))
    ap.add_argument("--intros", required=True)
    ap.add_argument("--plan-sha256", help="hash of the plan that was approved")
    a = ap.parse_args(argv)
    rows = intros.fit_side(pins.TABLE.read_bytes())
    lines = read(Path(a.intros).read_bytes(), rows)
    sent, was = plan(lines, rows)
    if a.what == "plan":
        print(json.dumps({**was, "plan": digest(was)}, indent=1))
        return
    if digest(was) != a.plan_sha256:
        raise SystemExit("this isn't the plan that was approved")
    try:
        os.mkdir(WORK, 0o700)
    except FileExistsError:
        raise SystemExit(f"{WORK.name} is there already: this was run before, and there is no second try") from None
    texts, tries = write(sent, lambda name, text: ask(WORK, name, text, ask_model))
    both = joined(lines, texts)
    check(both, lines)
    got = receipt(was, both, tries)
    new(WORK / "texts.jsonl", ft.dump(both))
    new(WORK / "written.jsonl", ft.dump([t for t in both if t["origin"] != "Wikipedia"]))
    done = new(WORK / "receipt.json", got)
    audit(WORK, done, lines, rows)
    print(json.dumps({**{k: got[k] for k in ("plan", "texts", "origins", "asked again", "to write", "packets")}, "receipt": done}, indent=1))


if __name__ == "__main__":
    main()
