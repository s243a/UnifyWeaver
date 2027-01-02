#!/usr/bin/env python3
"""Ask the two readers, each in clean sessions: Claude Sonnet and GPT-6.1 Terra. Sends messages on the signed-in accounts.

    python3 readers.py probe --commit HASH                                                       once: one harmless word, twice from each
    python3 readers.py read QUESTIONS --frozen-sha256 HEX --probe-sha256 HEX --commit HASH       once: all questions
    python3 readers.py audit QUESTIONS --frozen-sha256 HEX --receipt-sha256 HEX                  the answers again, from the kept logs alone

See docs/proposals/REAL_LOOPS_READING_PLAN.md. WORK is always the same folder, so there is no second run. Every session starts in an
empty folder. Its whole log is kept and has to show one turn with one answer, the right model and no tool. Anything else stops
everything, and so does an error. Only a whole, clean answer in another form lets that one packet go to one more session.
Codex doesn't name the model in what it prints, so its own record of the session is read too.

The probe also fixes the frame: the program's file and version, and everything that a session holds before the message. Each later
session has to have the same. Two probes of each reader show whether that holds still. Nothing of the answers is printed.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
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
# What Codex may note in its record beside the messages. Any other kind stops the reading.
EVENTS = {"task_started", "turn_started", "user_message", "agent_message", "agent_reasoning", "token_count", "task_complete", "turn_complete"}
ENDS = ("try", "end", "log", "aside", "record")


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


def program(reader):
    """The program behind a reader: its file, that file's hash and its version."""
    found = shutil.which(COMMANDS[reader][0])
    need(found, f"{COMMANDS[reader][0]} isn't installed")
    path = os.path.realpath(found)
    version = subprocess.run([path, "--version"], capture_output=True, text=True, timeout=60)
    need(version.returncode == 0 and version.stdout.strip(), "the program doesn't tell its version")
    return {"path": path, "sha256": q.sha(Path(path).read_bytes()), "version": version.stdout.strip()}


def run(reader, text, path):
    """One new session in an empty folder: (exit code, that folder, what it printed, what it printed on the side, Codex's record of it)."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("CLAUDE")}
    with tempfile.TemporaryDirectory() as empty:
        try:
            p = subprocess.run([path, *COMMANDS[reader][1:]], input=text.encode(), cwd=empty, env=env, capture_output=True, timeout=TIMEOUT)
        except subprocess.TimeoutExpired as e:
            return None, empty, e.stdout or b"", e.stderr or b"", b""
    record, aside = b"", p.stderr
    if reader == "terra" and p.returncode == 0:
        try:
            record = codex_record(p.stdout)
        except SystemExit as e:                         # kept first, and refused after that
            aside += f"\n{e}\n".encode()
    return p.returncode, empty, p.stdout, aside, record


CHANGES = {"session_id", "uuid", "id", "turn_id", "timestamp", "current_date"}


def still(what, folder):
    """The same thing without what differs from one session to the next: the empty folder, numbers of sessions and turns, and the time."""
    if isinstance(what, dict):
        return {k: still(v, folder) for k, v in what.items() if k not in CHANGES}
    if isinstance(what, (list, tuple)):
        return [still(v, folder) for v in what]
    if isinstance(what, str):
        name = os.path.basename(folder)
        return re.sub(r"<current_date>.*?</current_date>", "<current_date/>", what.replace(folder, "FOLDER").replace(name, "FOLDER"))
    return what


def frame(what, folder):
    return q.sha(json.dumps(still(what, folder), sort_keys=True))


def claude_heard(log, record, text, folder):
    reply, who = summaries.heard(log)
    need(record == b"", "a record that doesn't belong to it")
    return reply, {**who, "frame": frame(json.loads(log.splitlines()[0]), folder)}


def terra_heard(log, record, text, folder):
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
        meta, turn = ([v["payload"] for v in rows if v["type"] == kind] for kind in ("session_meta", "turn_context"))
        need(len(meta) == 1 and rows[0]["type"] == "session_meta" and meta[0]["id"] == events[0]["thread_id"], "the record is of another session")
        need(len(turn) == 1, f"{len(turn)} turns")
        need(turn[0]["model"] == TERRA, "the model")
        need({v["type"] for v in rows} <= {"session_meta", "turn_context", "response_item", "event_msg", "world_state"}, "the record holds something unknown")
        need({v["payload"]["type"] for v in rows if v["type"] == "event_msg"} <= EVENTS, "something else happened in it")
        parts = [v["payload"] for v in rows if v["type"] == "response_item"]
        need({v["type"] for v in parts} <= {"message", "reasoning"}, "a tool was asked for")
        words = [(v["role"], "".join(c["text"] for c in v["content"])) for v in parts if v["type"] == "message"]
        at = [i for i, v in enumerate(words) if v == ("user", text)]
        need(len(at) == 1, "not the message that was sent, once and word for word")
        need(words[at[0] + 1:] == [("assistant", said[0])], "after the message comes something else than the one answer")
        before = words[:at[0]]
        need({role for role, _ in before} <= {"user", "developer", "system"}, "it had answered before")
        need(not any("AGENTS.md" in w or "<INSTRUCTIONS>" in w for _, w in before), "it was given someone's notes")
        held = [before, meta[0], turn[0], [v["payload"] for v in rows if v["type"] == "world_state"]]
        return said[0], {"model": TERRA, "version": meta[0]["cli_version"], "session": meta[0]["id"], "frame": frame(held, folder)}
    except (KeyError, TypeError, IndexError, AttributeError):
        raise SystemExit("not a clean session: the logs have another form") from None


HEARD = {"claude": claude_heard, "terra": terra_heard}


def told(work, name, reader, text):
    """(the answer of a try, what the receipt says of it), from what was kept of it."""
    sent, end, log, aside, record = ((work / f"{name}.{e}").read_bytes() for e in ENDS)
    sent, end = json.loads(sent), json.loads(end)
    if sent["message"] != q.sha(text) or sent["reader"] != reader:
        raise SystemExit(f"{name}: another message was sent")
    if end["status"] != 0:
        raise SystemExit(f"{name}: " + ("no answer in time" if end["status"] is None else f"the program stopped with {end['status']}"))
    reply, who = HEARD[reader](log, record, text, end["folder"])
    return reply, {"name": name, **sent, **who, "log": q.sha(log), "aside": q.sha(aside), "record": q.sha(record), "answer": q.sha(reply)}


def ask(work, name, reader, text, runner, path):
    """One try, written down before it's sent. All that the program said is kept, however it ends, and only then looked at."""
    summaries.new(work / f"{name}.try", {"reader": reader, "began": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "message": q.sha(text)})
    status, folder, log, aside, record = runner(reader, text, path)
    for end, data in (("log", log), ("aside", aside), ("record", record), ("end", {"status": status, "folder": folder})):
        summaries.new(work / f"{name}.{end}", data)
    return told(work, name, reader, text)


def answers(reply, packet):
    """{item: answer}, or None if the reply isn't in the form that was asked for."""
    got = [re.fullmatch(r"(\d+)\. (.+?)\.?", v.strip()) for v in reply.splitlines() if v.strip()]
    if not all(got) or [int(m[1]) for m in got] != list(range(1, len(packet) + 1)) or not {m[2].casefold() for m in got} <= set(q.SAYS):
        return None
    return {i: m[2].casefold() for i, m in zip(packet, got)}


PROBES = [(reader, f"probe_{reader}_{n}") for n in (1, 2) for reader in q.READERS]
WHO = ("model", "version", "frame")


def known(tries):
    """{reader: what every session of it has to have}, from the probes. Stops unless both of a reader's agree."""
    out = {}
    for t in tries:
        if out.setdefault(t["reader"], {k: t[k] for k in WHO}) != {k: t[k] for k in WHO}:
            raise SystemExit(f"{t['reader']}: its two probes differ in {[k for k in WHO if out[t['reader']][k] != t[k]]}")
    if len({t["session"] for t in tries}) != len(tries):
        raise SystemExit("an old session")
    return out


def probe(work, commit, runner=run, programs=program):
    work.mkdir(mode=0o700)
    using, tries = {reader: programs(reader) for reader in q.READERS}, []
    summaries.new(work / "probe_started.json", {"commit": commit, "programs": using})
    for reader, name in PROBES:
        reply, got = ask(work, name, reader, PROBE, runner, using[reader]["path"])
        if reply.strip() != READY:
            raise SystemExit(f"{reader}: not the word that was asked for")
        tries.append(got)
    return summaries.new(work / "probe.json", {"commit": commit, "programs": using, "commands": COMMANDS, "code": q.code("readers.py"), "tries": tries, "has": known(tries)})


def probed(work, want):
    """The probe with this hash, followed again from its logs."""
    data = (work / "probe.json").read_bytes()
    if q.sha(data) != want:
        raise SystemExit("this isn't the probe that was approved")
    was, tries = json.loads(data), []
    for reader, name in PROBES:
        reply, got = told(work, name, reader, PROBE)
        if reply.strip() != READY:
            raise SystemExit(f"{name}: not the word that was asked for")
        tries.append(got)
    if was["commands"] != COMMANDS or was["code"] != q.code("readers.py") or was["tries"] != tries or was["has"] != known(tries):
        raise SystemExit("the probe was made with other code or commands, or its logs have changed")
    return was


def follow(items, key, was, hear):
    """(every answer, all tries), in the one order that's allowed. `hear(name, reader, message)` asks, or reads what was kept. So asking and
    checking go by the same rules: each session new, and the same program, model and frame as in the probe."""
    got, tries, seen = {r: {} for r in q.READERS}, [], {t["session"] for t in was["tries"]}
    for n in range(max(len(v) for v in key["packets"].values())):
        for reader in q.READERS:                        # in turn, so that trouble with either shows early
            packet = key["packets"][reader][n]
            for name in (f"{reader}_{n:02}", f"{reader}_{n:02}_again"):
                reply, of = hear(name, reader, q.message(packet, items))
                if of["session"] in seen:
                    raise SystemExit(f"{name}: an old session")
                if {k: of[k] for k in WHO} != was["has"][reader]:
                    raise SystemExit(f"{name}: not as in the probe: {[k for k in WHO if of[k] != was['has'][reader][k]]}")
                seen.add(of["session"])
                found = answers(reply, packet)
                tries.append({**of, "packet": n, "in form": found is not None})
                if found is not None:
                    break
            else:
                raise SystemExit(f"{reader}_{n:02}: twice in another form")
            got[reader] |= found
    return got, tries


def read(folder, want, probe_sha, commit, work, runner=run, programs=program):
    items, key, _ = q.load(folder, want)
    was = probed(work, probe_sha)
    if was["programs"] != {reader: programs(reader) for reader in q.READERS}:
        raise SystemExit("a program isn't the one of the probe any more")
    summaries.new(work / "reading_started.json", {"frozen": want, "probe": probe_sha, "commit": commit})

    def hear(name, reader, text):
        print(name, file=sys.stderr, flush=True)
        return ask(work, name, reader, text, runner, was["programs"][reader]["path"])
    got, tries = follow(items, key, was, hear)
    done = summaries.new(work / "answers.json", got)
    return summaries.new(work / "receipt.json", {"frozen": want, "probe": probe_sha, "commit": commit, "answers": done, "code": q.code("readers.py"), "tries": tries})


def audit(folder, want, work, receipt_sha):
    """The answers, followed again from the kept logs by the rules of the reading. Stops unless the receipt with this hash says the same, and unless
    the folder holds the files of these tries and no others."""
    items, key, _ = q.load(folder, want)
    data, kept = (work / "receipt.json").read_bytes(), (work / "answers.json").read_bytes()
    said = json.loads(data)
    if q.sha(data) != receipt_sha or said["frozen"] != want or said["code"] != q.code("readers.py") or said["answers"] != q.sha(kept):
        raise SystemExit("this isn't the receipt that was approved, or its answers")
    got, tries = follow(items, key, probed(work, said["probe"]), lambda name, reader, text: told(work, name, reader, text))
    if got != json.loads(kept) or tries != said["tries"]:
        raise SystemExit("the answers or the receipt don't follow from the logs")
    names = [name for _, name in PROBES] + [t["name"] for t in tries]
    there = {f"{name}.{e}" for name in names for e in ENDS} | {"probe_started.json", "probe.json", "reading_started.json", "answers.json", "receipt.json"}
    if {f.name for f in work.iterdir()} != there:
        raise SystemExit("the folder holds other files than those of the reading")
    return got


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="what", required=True)
    for name, more in (("probe", ("--commit",)), ("read", ("--frozen-sha256", "--probe-sha256", "--commit")), ("audit", ("--frozen-sha256", "--receipt-sha256"))):
        p = sub.add_parser(name)
        if name != "probe":
            p.add_argument("questions", type=Path)
        for m in more:
            p.add_argument(m, required=True)
    a = ap.parse_args(argv)
    if a.what == "audit":
        print(json.dumps({"answers": {r: len(v) for r, v in audit(a.questions, a.frozen_sha256, WORK, a.receipt_sha256).items()}}))
        return
    q.at_commit(a.commit)
    if a.what == "probe":
        print(json.dumps({"probe.json": probe(WORK, a.commit)}))
    else:
        print(json.dumps({"receipt.json": read(a.questions, a.frozen_sha256, a.probe_sha256, a.commit, WORK)}))


if __name__ == "__main__":
    main()
