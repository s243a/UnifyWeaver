#!/usr/bin/env python3
"""Ask the two readers, each in clean sessions: Claude Sonnet and GPT-6.1 Terra. Sends messages on the signed-in accounts.

    python3 readers.py probe                                                       once: one harmless word from each
    python3 readers.py read QUESTIONS --frozen-sha256 HEX --probe-sha256 HEX       once: all questions

See docs/proposals/REAL_LOOPS_READING_PLAN.md. WORK is always the same folder, so there is no second run. Every session starts in an
empty folder. Its whole log is kept and has to show one turn with one answer, the right model and no tool. Anything else stops
everything, and so does an error. Only a whole, clean answer in another form lets that one packet go to one more session.
Codex doesn't name the model in what it prints, so its own record of the session is read too. Nothing of the answers is printed.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "parent_softmax")]
import questions as q  # noqa: E402
import summaries  # noqa: E402

WORK = Path.home() / "loop-reading-1"
TERRA, TIMEOUT = "gpt-6.1-terra", 1800
CODEX = ["codex", "exec", "--json", "--ignore-user-config", "--ignore-rules", "--skip-git-repo-check", "--sandbox", "read-only", "--model", TERRA,
         "-c", 'web_search="disabled"', "-c", "project_doc_max_bytes=0", "-c", 'model_reasoning_effort="medium"',
         "--disable", "shell_tool", "--disable", "apps", "--disable", "hooks", "--disable", "multi_agent", "--disable", "view_image", "-"]
COMMANDS = {"claude": summaries.COMMAND, "terra": CODEX}
PROBE, READY = summaries.PROBE, summaries.READY


def need(ok, what):
    if not ok:
        raise SystemExit("not a clean session: " + what)


def lines(data, what):
    need(data.endswith(b"\n"), f"{what} is cut short")
    try:
        return [json.loads(v) for v in data.decode().splitlines() if v.strip()]
    except ValueError:
        raise SystemExit(f"not a clean session: {what} can't be read") from None


def codex_record(log):
    """Codex's own record of the session that this log is from."""
    first = lines(log, "the log")[0]
    need(first.get("type") == "thread.started" and re.fullmatch(r"[0-9a-f-]{20,}", str(first.get("thread_id"))), "the log doesn't start with a session")
    home = Path(os.environ.get("CODEX_HOME") or Path.home() / ".codex")
    found = list((home / "sessions").rglob(f"*{first['thread_id']}.jsonl"))
    need(len(found) == 1, f"{len(found)} records of it")
    return found[0].read_bytes()


def run(reader, text):
    """One new session in an empty folder: (exit code, what it printed, what it printed on the side, Codex's record of it)."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("CLAUDE")}
    with tempfile.TemporaryDirectory() as empty:
        try:
            p = subprocess.run(COMMANDS[reader], input=text.encode(), cwd=empty, env=env, capture_output=True, timeout=TIMEOUT)
        except subprocess.TimeoutExpired as e:
            return None, e.stdout or b"", e.stderr or b"", b""
    record, aside = b"", p.stderr
    if reader == "terra" and p.returncode == 0:
        try:
            record = codex_record(p.stdout)
        except SystemExit as e:                         # kept first, and refused after that
            aside += f"\n{e}\n".encode()
    return p.returncode, p.stdout, aside, record


def claude_heard(log, record, text):
    return summaries.heard(log)


def terra_heard(log, record, text):
    """(the answer, what the two logs say about the session). They have to tell of one turn with the message, maybe thinking, and the answer."""
    try:
        events = lines(log, "the log")
        kinds = [e["type"] + (f" {e['item']['type']}" if e["type"].startswith("item.") else "") for e in events]
        need(kinds[:2] == ["thread.started", "turn.started"] and kinds[-1] == "turn.completed", "the log isn't whole")
        need(set(kinds[2:-1]) <= {f"item.{v} {k}" for v in ("started", "updated", "completed") for k in ("reasoning", "agent_message")}, "it did more than answer")
        said = [e["item"]["text"] for e in events if e["type"] == "item.completed" and e["item"]["type"] == "agent_message"]
        need(len(said) == 1 and said[0].strip(), "not one answer")
        need(record, "Codex's own record of it wasn't found")
        rows = lines(record, "the record")
        metas, turns = [r["payload"] for r in rows if r["type"] == "session_meta"], [r["payload"] for r in rows if r["type"] == "turn_context"]
        need(len(metas) == 1 and metas[0]["id"] == events[0]["thread_id"], "the record is of another session")
        need({r["type"] for r in rows} <= {"session_meta", "turn_context", "response_item", "event_msg", "world_state"}, "the record holds something unknown")
        need(turns and {t["model"] for t in turns} == {TERRA}, "the model")
        parts = [r["payload"] for r in rows if r["type"] == "response_item"]
        need({v["type"] for v in parts} <= {"message", "reasoning"}, "a tool was asked for")
        words = {role: ["".join(c.get("text", "") for c in v["content"]) for v in parts if v["type"] == "message" and v["role"] == role]
                 for role in ("user", "developer", "assistant")}
        need(all(v["role"] in words for v in parts if v["type"] == "message"), "a message from someone unknown")
        need(sum(w.strip() == text.strip() for w in words["user"]) == 1 and words["user"][-1].strip() == text.strip(), "not the message that was sent")
        need(not any("AGENTS.md" in w or "<INSTRUCTIONS>" in w for w in words["user"][:-1] + words["developer"]), "it was given someone's notes")
        need([w.strip() for w in words["assistant"]] == [said[0].strip()], "the answer isn't the one it gave")
        return said[0], {"model": TERRA, "version": metas[0]["cli_version"], "session": metas[0]["id"]}
    except (KeyError, TypeError, IndexError, AttributeError):
        raise SystemExit("not a clean session: the logs have another form") from None


HEARD = {"claude": claude_heard, "terra": terra_heard}


def told(work, name, reader, text):
    """(the answer of a try, what the receipt says of it), from the logs that were kept."""
    sent, log, record = json.loads((work / f"{name}.try").read_bytes()), (work / f"{name}.log").read_bytes(), (work / f"{name}.record").read_bytes()
    if sent["message"] != q.sha(text) or sent["reader"] != reader:
        raise SystemExit(f"{name}: another message was sent")
    reply, who = HEARD[reader](log, record, text)
    return reply, {"name": name, **sent, **who, "log": q.sha(log), "record": q.sha(record), "answer": q.sha(reply)}


def ask(work, name, reader, text, runner):
    """One try, written down before it's sent. All that the program said is kept, however it ends."""
    summaries.new(work / f"{name}.try", {"reader": reader, "began": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "message": q.sha(text)})
    status, log, aside, record = runner(reader, text)
    for end, data in (("log", log), ("aside", aside), ("record", record)):
        summaries.new(work / f"{name}.{end}", data)
    if status != 0:
        raise SystemExit(f"{name}: " + ("no answer in time" if status is None else f"the program stopped with {status}"))
    return told(work, name, reader, text)


def answers(reply, packet):
    """{item: answer}, or None if the reply isn't in the form that was asked for."""
    got = [re.fullmatch(r"(\d+)\. (.+?)\.?", v.strip()) for v in reply.splitlines() if v.strip()]
    if not all(got) or [int(m[1]) for m in got] != list(range(1, len(packet) + 1)) or not {m[2].casefold() for m in got} <= set(q.SAYS):
        return None
    return {i: m[2].casefold() for i, m in zip(packet, got)}


def probe(work, runner=run):
    work.mkdir(mode=0o700)
    out = {"commands": COMMANDS, "code": q.code(), "tries": []}
    for reader in q.READERS:
        reply, got = ask(work, f"probe_{reader}", reader, PROBE, runner)
        if reply.strip() != READY:
            raise SystemExit(f"{reader}: not the word that was asked for")
        out["tries"].append(got)
    return summaries.new(work / "probe.json", out)


def probed(work, want):
    """{reader: (model, version)} of the probe with this hash, read again from its logs."""
    data = (work / "probe.json").read_bytes()
    if q.sha(data) != want:
        raise SystemExit("this isn't the probe that was approved")
    was = json.loads(data)
    if was["commands"] != COMMANDS or was["code"] != q.code() or [told(work, t["name"], t["reader"], PROBE)[1] for t in was["tries"]] != was["tries"]:
        raise SystemExit("the probe was made with other code or commands, or its logs have changed")
    return {t["reader"]: (t["model"], t["version"]) for t in was["tries"]}, {t["session"] for t in was["tries"]}


def read(folder, want, probe_sha, work, runner=run):
    items, key, _ = q.load(folder, want)
    who, seen = probed(work, probe_sha)
    summaries.new(work / "reading_started.json", {"frozen": want, "probe": probe_sha})
    got, tries = {r: {} for r in q.READERS}, []
    for n in range(max(len(v) for v in key["packets"].values())):
        for reader in q.READERS:                        # in turn, so that trouble with either shows early
            packet = key["packets"][reader][n]
            text = q.message(packet, items)
            for name in (f"{reader}_{n:02}", f"{reader}_{n:02}_again"):
                reply, told_of = ask(work, name, reader, text, runner)
                if (told_of["model"], told_of["version"]) != who[reader] or told_of["session"] in seen:
                    raise SystemExit(f"{name}: not the model and version of the probe, or an old session")
                seen.add(told_of["session"])
                found = answers(reply, packet)
                tries.append({**told_of, "packet": n, "in form": found is not None})
                if found is not None:
                    break
            else:
                raise SystemExit(f"{reader}_{n:02}: twice in another form")
            got[reader] |= found
            print(f"{reader}: {n + 1} of {len(key['packets'][reader])}", file=sys.stderr, flush=True)
    done = summaries.new(work / "answers.json", got)
    return summaries.new(work / "receipt.json", {"frozen": want, "probe": probe_sha, "answers": done, "code": q.code(), "tries": tries})


def audit(folder, want, work, receipt_sha):
    """The answers, made again from the kept logs. Stops unless the receipt with this hash says the same."""
    items, key, _ = q.load(folder, want)
    data, kept = (work / "receipt.json").read_bytes(), (work / "answers.json").read_bytes()
    was = json.loads(data)
    if q.sha(data) != receipt_sha or was["frozen"] != want or was["code"] != q.code() or was["answers"] != q.sha(kept):
        raise SystemExit("this isn't the receipt that was approved, or its answers")
    probed(work, was["probe"])
    got, wanted = {r: {} for r in q.READERS}, {(r, n) for r in q.READERS for n in range(len(key["packets"][r]))}
    for t in was["tries"]:
        packet = key["packets"][t["reader"]][t["packet"]]
        reply, told_of = told(work, t["name"], t["reader"], q.message(packet, items))
        found = answers(reply, packet)
        if {**told_of, "packet": t["packet"], "in form": found is not None} != t:
            raise SystemExit(f"{t['name']}: the log doesn't fit the receipt")
        if found is not None:
            wanted.remove((t["reader"], t["packet"]))
            got[t["reader"]] |= found
    if wanted or got != json.loads(kept):
        raise SystemExit("the answers don't follow from the logs")
    return got


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="what", required=True)
    sub.add_parser("probe")
    for name in ("read", "audit"):
        p = sub.add_parser(name)
        p.add_argument("questions", type=Path)
        p.add_argument("--frozen-sha256", required=True)
        p.add_argument("--probe-sha256" if name == "read" else "--receipt-sha256", required=True)
    a = ap.parse_args(argv)
    if a.what == "probe":
        print(json.dumps({"probe.json": probe(WORK)}))
    elif a.what == "read":
        print(json.dumps({"receipt.json": read(a.questions, a.frozen_sha256, a.probe_sha256, WORK)}))
    else:
        got = audit(a.questions, a.frozen_sha256, WORK, a.receipt_sha256)
        print(json.dumps({"answers": {r: len(v) for r, v in got.items()}}))


if __name__ == "__main__":
    main()
