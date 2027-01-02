"""Tests of the summaries for categories without a fitting article, with a stand-in for the model. No session is started."""
import hashlib
import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "pearltrees_parent_rules")]
import feature_table as ft  # noqa: E402
import intros  # noqa: E402
import pins  # noqa: E402
import summaries as s  # noqa: E402

NONE = {**dict.fromkeys(intros.FIELDS), "why": "same name: no such article", "text": ""}


def line(category, page=None, how="same name"):
    return {**NONE, "category": category} if page is None else {
        **NONE, "category": category, "how": how, "page": page, "page number": 1, "version": 2, "why": None, "text": f"{page} is a secret toy."}


@pytest.mark.parametrize("category, page, how, kept", [
    ("Companies", "Company", "same name", True), ("Units of measurement", "Unit of measurement", "same name", True), ("Churches", "Church", "same name", True),
    ("Canadian engineers", "Engineers Canada", "same name", False), ("18th century in music", "18th century", "same name", False),
    ("American musicians", "Music of the United States", "main", True), ("Cities in Texas", "List of municipalities in Texas", "main", False),
    ("Branches of biology", "Outline of biology", "main", False), ("Lists", "List", "same name", True), ("Seas", None, None, False)])
def test_which_articles_fit(category, page, how, kept):
    assert (s.why_not(line(category, page, how)) is None) == kept


def test_no_packet_holds_two_names_of_one_example():
    rows = intros.fit_side(pins.TABLE.read_bytes())
    names = intros.names(rows)[::2]
    sent = s.packets(names, rows)
    assert sorted(n for p in sent for n in p) == names and max(map(len, sent)) <= s.SIZE and sent == s.packets(names[::-1], rows[::-1])
    at = {n: i for i, p in enumerate(sent) for n in p}
    for r in rows:
        mine = {intros.plain(t) for t in [r["category"], *(c["name"] for c in r["candidates"])]} & set(at)
        assert len({at[n] for n in mine}) == len(mine)
    close = [{"category": "a", "candidates": [{"name": n} for n in "bcd"]}]
    assert sorted(map(len, s.packets(list("abcd"), close))) == [1, 1, 1, 1]


@pytest.mark.parametrize("reply, want", [
    ("1. About kites.\n\n2. unclear", {"K": "About kites.", "R": ""}), ("1. a\n2. Unclear.", None), ("1. a\n2. b\n3. c", None), ("2. a\n1. b", None), ("1. a", None),
    ("Here you are:\n1. a\n2. b", None), ("1. a\nmore\n2. b", None), ("1. " + "a " * 121 + "\n2. b", None), ("1. \n2. b", None), ("", None)])
def test_the_form_of_an_answer(reply, want):
    assert s.answers(reply, ["K", "R"]) == want


def log(reply, session="s1", model=s.MODEL, also=(), said=None, turns=1, error=False, kind="text", ids=("m1",), **first):
    start = {"type": "system", "subtype": "init", "tools": [], "mcp_servers": [], "model": model, "claude_code_version": "2", **first}
    answers = [{"type": "assistant", "message": {"id": i, "model": s.MODEL, "content": [{"type": "thinking", "thinking": "x"}, {"type": kind, "text": reply}]}} for i in ids]
    end = {"type": "result", "subtype": "success", "is_error": error, "num_turns": turns, "result": reply if said is None else said}
    return "".join(json.dumps({**v, "session_id": session}) + "\n" for v in (start, {"type": "rate_limit_event"}, *answers, *also, end)).encode()


START = {"type": "system", "subtype": "init"}


@pytest.mark.parametrize("bad", [
    log("x", tools=["Bash"]), log("x", model="another"), log("x", skills=["a"]), log("x", plugins=[{"path": "/a"}]), log("x", mcp_servers=["a"]),
    log("x", said="y"), log("", said=""), log("x", turns=2), log("x", error=True), log("x", kind="tool_use"), log("x", ids=("m1", "m2")), log("x", ids=()),
    log("x", also=[{"type": "user", "message": {}}]), log("x", also=[{"type": "system", "subtype": "hook"}]), log("x", also=[{"type": "new kind"}]),
    log("x", also=[START]), log("x", also=[{"type": "result"}]), log("x") + log("x"), log("x").split(b"\n", 1)[1], log("x")[:-1], log("x")[:-20] + b"\n",
    log("x").rsplit(b"\n", 2)[0] + b"\n", log("x") + b'{"type": "rate_limit_event"}\n', log("x").replace(b'"session_id": "s1"', b'"session_id": "s2"', 1), b"no\n", b"\n", b""])
def test_only_a_clean_session_counts(bad):
    assert s.heard(log("ready\n", said="ready")) == ("ready", {"model": s.MODEL, "version": "2", "session": "s1"})
    with pytest.raises(SystemExit, match="not a clean session"):
        s.heard(bad)


@pytest.fixture
def step(tmp_path, monkeypatch):
    """(how to run it, the sessions' messages, WORK). `say` changes the answer to a message, given its number."""
    cats = ["Kites", "Red things", "Ropes", "Seas"]
    rows = [{"category": "Red things", "candidates": [{"name": n} for n in cats if n != "Red things"]}]
    lines = [line("Kites", "Kite"), line("Red things"), line("Ropes", "Cord"), line("Seas")]
    data, sent = ft.dump(lines), []
    (tmp_path / "intros").write_bytes(data)
    monkeypatch.setattr(s, "INTROS", hashlib.sha256(data).hexdigest())
    monkeypatch.setattr(s, "WORK", tmp_path / "work")
    monkeypatch.setattr(intros, "fit_side", lambda _d: rows)
    want = s.digest(s.plan(lines, rows)[1])

    def run(say=lambda i, t: t, plan=want):
        def model(text):
            i = len(sent)
            sent.append(text)
            got = say(i, "ready" if text == s.PROBE else "1. unclear" if "1. Seas" in text else "1. Things of a secret kind.")
            return (0, log(got, f"s{i}")) if isinstance(got, str) else got
        s.main(["write", "--intros", str(tmp_path / "intros"), "--plan-sha256", plan], ask_model=model)
    run.audit = lambda: s.audit(s.WORK, s.sha((s.WORK / "receipt.json").read_bytes()), lines, rows)
    return run, sent, tmp_path / "work"


def test_writing_them(step, capsys):
    run, sent, work = step
    with pytest.raises(SystemExit, match="plan that was approved"):
        run(plan="0" * 64)
    assert not sent and not work.exists()
    run()
    texts = [json.loads(v) for v in (work / "texts.jsonl").read_text().splitlines()]
    assert {t["category"]: (t["origin"], t["text"]) for t in texts} == {
        "Kites": ("Wikipedia", "Kite is a secret toy."), "Red things": ("model", "Things of a secret kind."),
        "Ropes": ("model", "Things of a secret kind."), "Seas": ("name", "")}
    assert len(sent) == 4 and sent[0] == s.PROBE and not any("Kites" in t or "Cord" in t or "toy" in t for t in sent)
    receipt = (work / "receipt.json").read_text()
    assert "secret" not in receipt + capsys.readouterr().out and "Kite" not in (work / "written.jsonl").read_text()
    assert json.loads(receipt)["texts"] == hashlib.sha256((work / "texts.jsonl").read_bytes()).hexdigest()
    assert all(f.stat().st_mode & 0o77 == 0 for f in (work, *work.iterdir()))
    with pytest.raises(SystemExit, match="no second try"):
        run()
    assert len(sent) == 4


def test_another_form_is_asked_once_more(step):
    run, sent, work = step
    run(lambda i, t: "Sure!" if i == 1 else t)
    got = json.loads((work / "receipt.json").read_text())
    assert len(sent) == 5 and sent[1] == sent[2] and got["asked again"] == 1 and [t.get("in form") for t in got["tries"]] == [None, False, True, True, True]


@pytest.mark.parametrize("say, match, messages", [
    (lambda i, t: "Ready" if i == 0 else t, "No category was sent", 1), (lambda i, t: "ready." if i == 0 else t, "No category was sent", 1),
    (lambda i, t: "Sure!" if i else t, "twice in another form", 3), (lambda i, t: (1, b"down") if i == 2 else t, "stopped with 1", 3),
    (lambda i, t: (None, b"") if i == 1 else t, "no answer in time", 2), (lambda i, t: (0, log(t, "s0")) if i == 1 else t, "an old session", 2),
    (lambda i, t: (0, log(t, "new", claude_code_version="3")) if i == 1 else t, "model and version", 2),
    (lambda i, t: (0, log(t, "new", said="1. Mine.")) if i == 1 else t, "isn't the one it gave", 2)])
def test_what_stops_it(step, say, match, messages):
    run, sent, work = step
    with pytest.raises(SystemExit, match=match):
        run(say)
    assert len(sent) == messages and not (work / "texts.jsonl").exists() and len(list(work.glob("*.log"))) == messages
    with pytest.raises(SystemExit, match="no second try"):
        run()
    assert len(sent) == messages


def test_the_audit_goes_back_to_the_logs(step):
    run, _sent, work = step
    run(lambda i, t: "Sure!" if i == 1 else t)
    both, _was = run.audit()
    assert s.ft.dump(both) == (work / "texts.jsonl").read_bytes()
    good = {f: f.read_bytes() for f in work.iterdir()}
    receipt = json.loads((work / "receipt.json").read_text())

    def spoil(name, data):
        (work / name).write_bytes(data)
        with pytest.raises((SystemExit, FileNotFoundError)):
            run.audit()
        for f in work.iterdir():
            f.unlink() if f not in good else f.write_bytes(good[f])
        run.audit()
    for name in ("p00.log", "p00_again.log", "start.log", "p01.log"):
        spoil(name, log("1. Something else.", "other"))
    spoil("p01.try", json.dumps({"began": "x", "message": "0" * 64}).encode())
    spoil("texts.jsonl", good[work / "texts.jsonl"].replace(b"secret", b"public"))
    spoil("p02_again.log", b"x")
    for k in ("plan", "origins", "asked again", "messages", "command", "tries"):
        spoil("receipt.json", json.dumps({**receipt, k: 0}).encode())
    with pytest.raises(SystemExit, match="receipt that was approved"):
        s.audit(work, "0" * 64, [], [])


def test_texts_that_do_not_follow_from_the_articles():
    lines = [line("Kites", "Kite"), line("Seas")]
    both = s.joined(lines, {"Seas": "Large waters."})
    s.check(both, lines)
    for i, change in ((0, {"text": "Mine."}), (0, {"origin": "model"}), (1, {"origin": "Wikipedia"}), (1, {"text": ""}), (1, {"text": "a " * 121}), (1, {"why": None})):
        with pytest.raises(SystemExit, match="aren't whole"):
            s.check([{**t, **change} if j == i else t for j, t in enumerate(both)], lines)
    with pytest.raises(SystemExit):
        s.check(both[:1], lines)
