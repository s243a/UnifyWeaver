"""Tests and a whole rehearsal on a made-up graph, with stand-ins for both readers and for Wikipedia. Nothing is sent and nothing is fetched."""
import gzip
import itertools
import json
import random
from pathlib import Path

import cuts
import editors
import numpy as np
import pytest
import questions as q
import readers


def graph(seed=0, knots=60):
    """(titles, parents, children, {name: depth in the true order}). Each knot is a chain from broad to narrow, with a link from the top back to the bottom."""
    rng, links, depth = random.Random(seed), [], {}
    for k in range(knots):
        size = rng.choice([2, 2, 3, 4, 6])
        names = [f"Topic_{k}_level_{i}" for i in range(size)]
        depth.update({n: i for i, n in enumerate(names)})
        links += [(names[i + 1], names[i]) for i in range(size - 1)] + [(names[0], names[-1])]
        for i, n in enumerate(names):
            links += [(n, f"Field_{k}_{j}") for j in range(7)] + [(f"Kind_{k}_{i}_{j}", n) for j in range((size - i) * 2)]
    links += [("Alone", "Alone"), ("Alone", "Field_0_0")] + [(f"Big_{i}", f"Big_{(i + 1) % 20}") for i in range(20)]
    for i in range(40):
        links += [(f"Small_thing_{i}", f"Large_thing_{i}"), (f"Small_thing_{i}", "Things"), (f"Large_thing_{i}", "Things")]
    rng.shuffle(links)
    at = {}
    for c, p in links:
        at.setdefault(c, len(at))
        at.setdefault(p, len(at))
    return list(at), np.array([at[p] for _, p in links]), np.array([at[c] for c, _ in links]), depth


PLAIN = {"under": [[f"Small_thing_{i}", f"Large_thing_{i}"] for i in range(30)] + [["Not_there", "Things"]],
         "neither": [[f"Small_thing_{i}", f"Large_thing_{i + 1}"] for i in range(30, 38)]}


@pytest.fixture(scope="module")
def made():
    titles, p, c, depth = graph()
    return *q.build(titles, p, c, PLAIN), depth


def test_what_is_asked(made):
    items, key, _ = made
    rows, by = key["rows"], {i["id"]: i for i in items}
    kinds = [r["kind"] for r in rows.values()]
    assert (kinds.count("again"), kinds.count("plain"), len(key["knots"]), key["filed under itself"]) == (40, 30, 60, ["Alone"])
    assert (key["sizes"]["1"], key["sizes"]["20"], sum(key["sizes"].values())) == (1, 1, 62)
    links = [tuple(v) for k in key["knots"] for v in k["links"]]
    asked = {frozenset((r["first"], r["second"])) for r in rows.values() if r["kind"] == "question"}
    assert asked == {frozenset(v) for v in links} and kinds.count("question") == len(asked)
    ways = [((r["first"], r["second"]) in links, (r["second"], r["first"]) in links) for r in rows.values() if r["kind"] == "question"]
    shown = [child_first for child_first, parent_first in ways if child_first != parent_first]
    assert 0.3 < sum(shown) / len(shown) < 0.7                # which comes first says nothing about the link
    assert [sum(r.get("answer") == s for r in rows.values()) for s in ("1 under 2", "2 under 1", "neither")] == [12, 12, 6]
    once = {frozenset((r["first"], r["second"])): r for r in rows.values() if r["kind"] == "question"}
    for r in rows.values():
        if r["kind"] == "again":
            was = once[frozenset((r["first"], r["second"]))]
            assert (was["first"], was["second"]) == (r["second"], r["first"])
    assert set(by[next(iter(by))]) == {"id", "first", "second", "about first", "about second"}


def test_what_is_shown_beside_a_name(made):
    items, key, _ = made
    knot = {m: {q.pe.plain(x) for x in k["members"]} for k in key["knots"] for m in k["members"]}
    for i in items:
        r = key["rows"][i["id"]]
        for name, about in ((r["first"], i["about first"]), (r["second"], i["about second"])):
            shown = about["parents"] + about["subcategories"]
            assert max(map(len, about.values())) <= q.CONTEXT and not set(shown) & knot.get(name, set())
            if r["kind"] == "plain":
                assert not {i["first"], i["second"]} & set(shown)
    titles, p, c, _ = graph()
    flipped = q.neighbours(titles, p, c, {"Topic_0_level_0": {"Topic_0_level_1"}})
    assert len(flipped["Topic_0_level_0"]["parents"]) == 5
    assert q.neighbours(["A", "B", "Hidden_categories", "C"], np.array([1, 2, 1]), np.array([0, 0, 3]), {"A": set(), "B": {"C"}}) == {
        "A": {"parents": ["B"], "subcategories": []}, "B": {"parents": [], "subcategories": ["A"]}}


def test_packets_keep_a_knot_apart(made):
    _, key, _ = made
    for reader in q.READERS:
        packets = key["packets"][reader]
        assert sorted(i for p in packets for i in p) == sorted(key["rows"]) and max(map(len, packets)) <= q.SIZE
        for p in packets:
            groups = [key["rows"][i]["group"] for i in p]
            assert len(set(groups)) == len(groups)
    assert key["packets"]["claude"] != key["packets"]["terra"]
    with pytest.raises(SystemExit, match="more questions"):
        q.packets({f"q{i}": "one" for i in range(3)}, "claude")


def test_the_same_graph_gives_the_same_questions(made):
    titles, p, c, _ = graph()
    items, key = q.build(titles, p, c, PLAIN)
    assert q.dump(items) == q.dump(made[0]) and q.dump([key]) == q.dump([made[1]])
    with pytest.raises(SystemExit, match="there twice"):
        q.build(titles, p, c, {**PLAIN, "neither": PLAIN["neither"] + [PLAIN["under"][0][::-1]]})
    with pytest.raises(SystemExit, match="plain cases"):
        q.build(titles, p, c, {**PLAIN, "neither": PLAIN["neither"][:5]})
    text = q.message(key["packets"]["claude"][0], {i["id"]: i for i in items})
    assert text.startswith(q.PROMPT) and "knot" not in text and "loop" not in text and "link" not in text and "again" not in text


def truth(row, depth):
    """What a reader who knows the made-up order would say."""
    if "answer" in row:
        return row["answer"]
    a, b = depth[row["first"]], depth[row["second"]]
    return "1 under 2" if a > b else "2 under 1"


FOLDER = "/tmp/empty{}"


def claude_log(reply, n, model=readers.summaries.MODEL, **first):
    start = {"type": "system", "subtype": "init", "tools": [], "mcp_servers": [], "model": model, "claude_code_version": "2.1", "cwd": FOLDER.format(n), **first}
    said = {"type": "assistant", "message": {"id": "m", "model": model, "content": [{"type": "text", "text": reply}]}}
    end = {"type": "result", "subtype": "success", "is_error": False, "num_turns": 1, "result": reply}
    return q.dump([{**v, "session_id": f"c{n}"} for v in (start, said, end)])


def message(role, text):
    return {"type": "response_item", "payload": {"type": "message", "role": role, "content": [{"type": "input_text", "text": text}]}}


def terra_log(reply, n, text, model=readers.TERRA, notes="<environment_context>{}<current_date>{}</current_date>", extra=(), more=(), after=(), turns=1):
    who = f"{n:08}-0000-0000-0000-000000000000"
    log = [{"type": "thread.started", "thread_id": who}, {"type": "turn.started"}, *extra,
           {"type": "item.completed", "item": {"type": "agent_message", "text": reply}}, {"type": "turn.completed", "usage": {}}]
    record = [{"type": "session_meta", "payload": {"id": who, "cli_version": "0.160.0", "cwd": FOLDER.format(n)}},
              *[{"type": "turn_context", "payload": {"model": model, "turn_id": f"t{n}"}}] * turns, message("user", notes.format(FOLDER.format(n), n)),
              message("user", text), {"type": "event_msg", "payload": {"type": "task_started"}}, *more, message("assistant", reply), *after]
    return q.dump(log), q.dump(record)


class Stand:
    """Both readers: each says what `answer(reader, row)` gives for the rows that the message holds."""
    def __init__(self, key, answer, spoil=None):
        self.key, self.answer, self.spoil, self.n, self.seen = key, answer, spoil or {}, 0, []

    def __call__(self, reader, text, path):
        self.n += 1
        if text == readers.PROBE:
            reply = "ready"
        else:
            packet = next(p for p in self.key["packets"][reader] if q.message(p, self.items) == text)
            reply = "\n".join(f"{i}. {self.answer(reader, self.key['rows'][k])}" for i, k in enumerate(packet, 1))
        self.seen.append(reader)
        assert path == f"/bin/{reader}"
        status, log, aside, record = self.spoil[self.n](reader, text, reply, self.n) if self.n in self.spoil else self.whole(reader, text, reply)
        return status, FOLDER.format(self.n), log, aside, record

    def whole(self, reader, text, reply):
        if reader == "claude":
            return 0, claude_log(reply, self.n), b"", b""
        log, record = terra_log(reply, self.n, text)
        return 0, log, b"", record


@pytest.fixture
def setup(made, tmp_path):
    items, key, depth = made
    want = q.save(tmp_path / "questions", items, key, {"graph": "g", "plain": "p", "commit": "c"})

    def start(answer, spoil=None):
        stand = Stand(key, answer, spoil)
        stand.items = {i["id"]: i for i in items}
        return stand, tmp_path / "questions", want, tmp_path / "work"
    return start, key, depth


PROGRAMS = lambda reader: {"path": f"/bin/{reader}", "sha256": "h", "version": "1"}


def probe(work, stand):
    return readers.probe(work, "c", stand, PROGRAMS)


def read(folder, want, done, work, stand):
    return readers.read(folder, want, done, "c", work, stand, PROGRAMS)


def wikipedia(key, removed, ids, renamed=(), gone=()):
    """A stand-in for the API, which pages its answers. Every link is there but those in `removed`."""
    up = {m: {f"Field {m}"} for k in key["knots"] for m in k["members"]}
    name = lambda m: "Category:" + m.replace("_", " ") + (" new" if m in renamed else "")
    for k in key["knots"]:
        for c, p in k["links"]:
            if (c, p) not in removed:
                up[c].add(name(p))

    def ask(params):
        by = {str(v): k for k, v in ids.items()} if "pageids" in params else {name(m): m for m in up}
        field = "pageids" if "pageids" in params else "titles"
        batch, at = [by[x] for x in params[field].split("|")], int(params.get("clcontinue", 0))
        pages = []
        for m in batch:
            one = {"missing": True, "pageid": ids.get(m)} if m in gone else {"pageid": ids.get(m, 7), "ns": 14, "title": name(m),
                                                                                "categories": [{"title": t} for t in sorted(up[m])[at:at + 1]]}
            pages.append({k: v for k, v in one.items() if v is not None and v != []})
        more = at + 1 < max(len(up[m]) for m in batch)
        return {"query": {"pages": pages}, **({"continue": {"clcontinue": str(at + 1), "continue": "||"}} if more else {"batchcomplete": True})}
    return ask


def wrong_links(key, depth):
    return {(c, p) for k in key["knots"] for c, p in k["links"] if depth[c] < depth[p]}


def test_a_whole_rehearsal(setup):
    start, key, depth = setup
    stand, folder, want, work = start(lambda reader, row: truth(row, depth))
    receipt = read(folder, want, probe(work, stand), work, stand)
    answers = readers.audit(folder, want, work, receipt)
    assert stand.seen[:6] == ["claude", "terra"] * 3
    names, back = editors.members(key), wrong_links(key, depth)
    ids = {n: i + 1000 for i, n in enumerate(names) if n not in key["knots"][0]["members"]}
    today, requests = editors.fetch(names, ids, wikipedia(key, back, ids, renamed=set(key["knots"][1]["members"]), gone={key["knots"][2]["members"][0]}), 0)
    items, key2, _ = q.load(folder, want)
    result, knots = cuts.work_out(items, key2, answers, today)
    assert result["list"] and result["knots"] == {"settled": 60, "open": 0, "too tangled": 0} and all(v["passes"] for v in result["readers"].values())
    assert {tuple(k["links"][i]) for k in knots for i in k["cut"]} == back and result["links that go"] == 60
    assert result["editors"]["by page number and name"] == {"knots": 58, "every category is still there": 57, "settled by editors": 57, "settled by both": 57,
                                                            "the chosen cut was made by editors": 57, "one just as good was": 57, "at least one link of it went": 57}
    assert result["editors"]["renamed or without a number, decides nothing"]["knots"] == 2 and result["editors"]["verdict"] == "passes"
    listed = cuts.table(key2, knots, result)
    assert listed.count("\n") == 62 and "Alone\tAlone\tfiled under itself" in listed
    assert requests > 2
    assert not any(n in json.dumps(result) for n in names)     # totals only


def test_readers_who_guess_give_no_list(setup):
    start, key, depth = setup
    rng = random.Random(1)
    stand, folder, want, work = start(lambda reader, row: truth(row, depth) if reader == "claude" else rng.choice(q.SAYS))
    answers = readers.audit(folder, want, work, read(folder, want, probe(work, stand), work, stand))
    ids = {n: i for i, n in enumerate(editors.members(key))}
    today, _ = editors.fetch(editors.members(key), ids, wikipedia(key, set(), ids), 0)
    result, knots = cuts.work_out(*q.load(folder, want)[:2], answers, today)
    assert not result["list"] and result["why not"] == ["terra missed a bar"] and cuts.table(key, knots, result) is None
    assert result["editors"]["verdict"] == "no outside check, too few"


def test_editors_who_cut_elsewhere_stop_the_list(setup):
    start, key, depth = setup
    items, key2, _ = q.load(start(None)[1], start(None)[2])
    answers = {r: {i: truth(row, depth) for i, row in key["rows"].items()} for r in q.READERS}
    ids = {n: i for i, n in enumerate(editors.members(key))}
    other = {tuple(next(v for v in k["links"] if depth[v[0]] > depth[v[1]])) for k in key["knots"]}
    result, _ = cuts.work_out(items, key2, answers, editors.fetch(editors.members(key), ids, wikipedia(key, other, ids), 0)[0])
    assert result["editors"]["verdict"] == "fails" and result["why not"] == ["the cuts aren't those of Wikipedia's editors"]


@pytest.mark.parametrize("at, spoil, why", [
    (1, lambda r, t, a, n: (0, claude_log(a, n, tools=["Bash"]), b"", b""), "given tools"),
    (1, lambda r, t, a, n: (1, b"", b"limit", b""), "stopped with 1"),
    (1, lambda r, t, a, n: (None, b"", b"", b""), "no answer in time"),
    (1, lambda r, t, a, n: (0, claude_log("Ready!", n), b"", b""), "not the word"),
    (1, lambda r, t, a, n: (0, claude_log(a, n, model="claude-other"), b"", b""), "the model"),
    (2, lambda r, t, a, n: (0, *(lambda v: (v[0], b"", v[1]))(terra_log(a, n, t, model="gpt-other"))), "the model"),
    (2, lambda r, t, a, n: (0, *(lambda v: (v[0], b"", v[1]))(terra_log(a, n, t, notes="# AGENTS.md instructions for /home"))), "someone's notes"),
    (2, lambda r, t, a, n: (0, *(lambda v: (v[0], b"", v[1]))(terra_log(a, n, t, extra=[{"type": "item.completed", "item": {"type": "web_search"}}]))), "more than answer"),
    (2, lambda r, t, a, n: (0, *(lambda v: (v[0], b"", v[1]))(terra_log(a, n, t, more=[{"type": "response_item", "payload": {"type": "function_call"}}]))), "a tool"),
    (2, lambda r, t, a, n: (0, *(lambda v: (v[0][:-30], b"", v[1]))(terra_log(a, n, t))), "cut short"),
    (2, lambda r, t, a, n: (0, *(lambda v: (v[0], b"", v[1]))(terra_log(a, n, t + " more"))), "not the message"),
    (2, lambda r, t, a, n: (0, terra_log(a, n, t)[0], b"", terra_log(a, 9, t)[1]), "another session"),
    (2, lambda r, t, a, n: (0, *(lambda v: (v[0], b"", v[1]))(terra_log(a, n, t, turns=2))), "2 turns"),
    (2, lambda r, t, a, n: (0, *(lambda v: (v[0], b"", v[1]))(terra_log(a, n, t, more=[message("user", "And another thing")]))), "something else than"),
    (2, lambda r, t, a, n: (0, *(lambda v: (v[0], b"", v[1]))(terra_log(a, n, t, after=[message("assistant", "more")]))), "something else than"),
    (2, lambda r, t, a, n: (0, *(lambda v: (v[0], b"", v[1]))(terra_log(a, n, t, more=[message("user", t)]))), "once and word for word"),
    (2, lambda r, t, a, n: (0, *(lambda v: (v[0], b"", v[1]))(terra_log(a, n, t, more=[{"type": "event_msg", "payload": {"type": "web_search_begin"}}]))), "something else happened"),
    (3, lambda r, t, a, n: (0, claude_log(a, n, permissionMode="other"), b"", b""), "differ in .'frame'"),
    (4, lambda r, t, a, n: (0, *(lambda v: (v[0], b"", v[1]))(terra_log(a, n, t, notes="Be brief."))), "differ in .'frame'"),
    (3, lambda r, t, a, n: (0, claude_log(a, 1, cwd=FOLDER.format(3)), b"", b""), "an old session"),
    (2, lambda r, t, a, n: (0, terra_log(a, n, t)[0], b"", b""), "wasn't found"),
    (2, lambda r, t, a, n: (0, terra_log(a, n, t)[0], b"", terra_log("other", n, t)[1]), "something else than the one answer")])
def test_a_probe_that_is_not_clean_stops(setup, at, spoil, why):
    start, _, depth = setup
    stand, _, _, work = start(lambda reader, row: truth(row, depth), {at: spoil})
    with pytest.raises(SystemExit, match=why):
        probe(work, stand)
    assert not (work / "probe.json").exists() and (work / f"{readers.PROBES[at - 1][1]}.log").exists()
    with pytest.raises(FileExistsError):
        probe(work, stand)


def test_another_form_gets_one_more_session_and_an_error_none(setup, tmp_path):
    start, key, depth = setup
    bad = lambda r, t, a, n: (0, claude_log("Here you are:\n" + a, n), b"", b"")
    stand, folder, want, work = start(lambda reader, row: truth(row, depth), {5: bad})
    done = probe(work, stand)
    receipt = read(folder, want, done, work, stand)
    assert (work / "claude_00_again.log").exists() and not (work / "terra_00_again.log").exists()
    assert readers.audit(folder, want, work, receipt)["claude"] == {i: truth(r, depth) for i, r in key["rows"].items()}
    with pytest.raises(FileExistsError):
        read(folder, want, done, work, stand)
    (work / "stray").write_text("x")
    with pytest.raises(SystemExit, match="other files"):
        readers.audit(folder, want, work, receipt)
    (work / "stray").unlink()
    for name, old, new, why in (("terra_01.log", b"1 under 2", b"2 under 1", "something else than"), ("claude_02.end", b"0", b"1", "stopped with 1"),
                                ("claude_02.log", b"c", b"d", "can't be read|clean session"), ("probe_terra_2.record", b"0.160.0", b"0.161.0", "logs have changed")):
        was = (work / name).read_bytes()
        (work / name).write_bytes(was.replace(old, new, 1))
        with pytest.raises(SystemExit, match=why):
            readers.audit(folder, want, work, receipt)
        (work / name).write_bytes(was)
    assert len(readers.audit(folder, want, work, receipt)) == 2
    for spoil, why in (({5: bad, 6: bad}, "twice in another form"), ({5: lambda *v: (1, b"", b"", b"")}, "stopped with 1"),
                       ({5: lambda r, t, a, n: (0, claude_log(a, 1), b"", b"")}, "an old session"),
                       ({5: lambda r, t, a, n: (0, claude_log(a, n, claude_code_version="2.2"), b"", b"")}, "not as in the probe")):
        stand, folder, want, _ = start(lambda reader, row: truth(row, depth), spoil)
        other = tmp_path / why.split()[0]
        with pytest.raises(SystemExit, match=why):
            read(folder, want, probe(other, stand), other, stand)
        assert not (other / "answers.json").exists()


@pytest.mark.parametrize("reply, want", [
    ("1. 1 under 2\n2. Either.", {"a": "1 under 2", "b": "either"}), ("1. 1 under 2", None), ("2. either\n1. either", None), ("1. maybe\n2. either", None),
    ("1. either\n2. either\n3. either", None), ("", None), ("Sure:\n1. either\n2. either", None)])
def test_the_form_of_an_answer(reply, want):
    assert readers.answers(reply, ["a", "b"]) == want


def test_a_session_of_codex_is_kept_with_its_own_record(tmp_path, monkeypatch):
    """With a small program in place of Codex: it writes both logs as Codex does, and the record lands beside other sessions."""
    log, record = terra_log("ready", 5, "hello")
    (tmp_path / "log").write_bytes(log)
    place = tmp_path / "home" / "sessions" / "2027" / "01"
    place.mkdir(parents=True)
    (place / "rollout-x-00000004-0000-0000-0000-000000000000.jsonl").write_text("{}\n")
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "home"))
    monkeypatch.setitem(readers.COMMANDS, "terra", ["cat", str(tmp_path / "log")])
    status, folder, got, aside, kept = readers.run("terra", "hello", "/bin/cat")
    assert (status, got, kept) == (0, log, b"") and b"0 records" in aside and not Path(folder).exists()
    (place / "rollout-x-00000005-0000-0000-0000-000000000000.jsonl").write_bytes(record)
    status, folder, got, aside, kept = readers.run("terra", "hello", "/bin/cat")
    assert (status, got, aside, kept) == (0, log, b"", record) and readers.terra_heard(got, kept, "hello", folder)[1]["model"] == readers.TERRA
    assert readers.program("terra")["version"] and len(readers.program("terra")["sha256"]) == 64


def test_the_two_commands():
    assert readers.COMMANDS["claude"][:3] == ["claude", "-p", "--model"] and 'web_search="disabled"' in readers.CODEX and readers.CODEX[-1] == "-"
    assert "--sandbox" in readers.CODEX and readers.CODEX[readers.CODEX.index("--sandbox") + 1] == "read-only"


def test_other_questions_or_code_are_refused(setup, monkeypatch):
    _, folder, want, _ = setup[0](None)
    with pytest.raises(SystemExit, match="approved"):
        q.load(folder, "0" * 64)
    (folder / "items.jsonl").chmod(0o600)
    (folder / "items.jsonl").write_bytes((folder / "items.jsonl").read_bytes().replace(b"Topic 1 ", b"Topic 2 ", 1))
    with pytest.raises(SystemExit, match="frozen"):
        q.load(folder, want)


def knot(links, below=None):
    members = sorted({m for v in links for m in v})
    return {"members": members, "links": [list(v) for v in links], "below": below or [0] * len(members)}


def says(links, **odd):
    return {v: dict(zip(q.READERS, odd.get("".join(v), ("right", "right")))) for v in links}


def test_only_what_both_call_wrong_goes():
    links = [("b", "a"), ("a", "b")]
    for two, state in ((("wrong way round", "neither"), "settled"), (("wrong way round", "right"), "open"), (("wrong way round", "either"), "open"),
                       (("unsure", "neither"), "open"), (("either", "either"), "open"), (("right", "right"), "open")):
        got = cuts.choose(knot(links), says(links, ab=two))
        assert got["state"] == state and got["cut"] == ([1] if state == "settled" else None)


def test_which_of_several_goes():
    links = [("b", "a"), ("c", "b"), ("a", "c")]
    no, back = ("neither", "neither"), ("wrong way round", "wrong way round")
    assert cuts.choose(knot(links), says(links, ba=no, ac=back)) == {"state": "settled", "cut": [2], "as good": [[0], [2]], "picked by": "both say the wrong way round"}
    assert cuts.choose(knot(links, [9, 3, 1]), says(links, ba=no, ac=no))["cut"] == [2]
    by = cuts.choose(knot(links, [1, 1, 1]), says(links, ba=no, cb=no, ac=no))
    assert by["cut"] == [0] and by["picked by"] == "file order" and by["as good"] == [[0], [1], [2]]


def test_smallest_sets_against_trying_everything():
    rng = random.Random(3)
    for _ in range(300):
        n = rng.randint(2, 5)
        links = [v for v in itertools.permutations("abcde"[:n], 2) if rng.random() < 0.5]
        wrong = {i for i in range(len(links)) if rng.random() < 0.7}
        names = "abcde"[:n]
        want = []
        for size in range(len(wrong) + 1):
            want = [list(v) for v in itertools.combinations(sorted(wrong), size)
                    if editors.free_of_loops(names, [x for i, x in enumerate(links) if i not in v])]
            if want:
                break
        assert cuts.smallest(links, wrong) == want


def test_a_knot_that_is_too_tangled_stays_open(monkeypatch):
    links = list(itertools.permutations("abcdef", 2))
    monkeypatch.setattr(cuts, "STEPS", 50)
    got = cuts.choose(knot(links), {v: dict.fromkeys(q.READERS, "neither") for v in links})
    assert got == {"state": "too tangled", "cut": None, "as good": [], "picked by": None}


def test_swapped_answers_are_turned_back():
    rows = {"x": {"first": "a", "second": "b", "kind": "question"}, "y": {"first": "b", "second": "a", "kind": "again"}}
    for one, two, same, clear in (("1 under 2", "2 under 1", 1, 1), ("1 under 2", "1 under 2", 0, 1), ("unsure", "unsure", 1, 0), ("either", "neither", 0, 0)):
        got = cuts.checks(rows, {"x": one, "y": two})
        assert (got["same again"], got["clear both times"]) == (same, clear) and not got["passes"]
    assert cuts.said(rows, {"claude": {"x": "1 under 2"}})[("b", "a")] == {"claude": "wrong way round"}


def test_what_editors_did():
    k = knot([("b", "a"), ("a", "b")])
    page = lambda title, *up: {"number": 1, "sure": True, "title": "Category:" + title, "state": "there", "parents": ["Category:" + x for x in up]}
    gone = {"sure": True, "whole": True, "renamed": [], "taken out": [["a", "b"]], "settled": True}
    assert editors.since(k, {"a": page("a"), "b": page("b", "a")}) == gone
    for tag in ("a", "A new"):                          # renamed, and the page below names it by the old name or by the new one
        assert editors.since(k, {"a": page("A new"), "b": page("b", tag)}) == {**gone, "sure": False, "renamed": ["a"]}
    assert editors.since(k, {"a": page("a", "b"), "b": page("b", "a")})["settled"] is False
    assert editors.since(k, {"a": {**page("a"), "state": "redirect"}, "b": page("b")})["settled"] is None
    three = knot([("b", "a"), ("c", "b"), ("a", "c")])
    new = editors.since(three, {"a": page("a", "b"), "b": page("b", "a"), "c": page("c", "b")})
    assert new["taken out"] == [["a", "c"]] and new["settled"] is False     # one link went, and a new one made another loop


def test_only_the_chosen_cut_counts_for_the_bar():
    links = [["b", "a"], ["a", "b"]]
    one = {"links": links, "state": "settled", "cut": [0], "as good": [[0], [1]]}
    after = {"sure": True, "whole": True, "settled": True, "taken out": [["a", "b"]]}
    got = cuts.outside([(one, after)] * 20)
    assert got["verdict"] == "fails" and got["by page number and name"]["one just as good was"] == 20
    assert cuts.outside([({**one, "cut": [1]}, after)] * 12 + [(one, after)] * 8)["verdict"] == "passes"
    assert cuts.outside([(one, after)] * 19)["verdict"].startswith("no outside check")
    assert cuts.outside([(one, {**after, "sure": False})] * 30)["verdict"].startswith("no outside check")


def test_page_numbers_from_a_dump(tmp_path):
    path = tmp_path / "page.sql.gz"
    with gzip.open(path, "wb") as f:
        f.write("CREATE TABLE x;\nINSERT INTO `page` VALUES (12,0,'Kites',0,'x'),(13,14,'Kites',0,'x'),(14,14,'Women\\'s_(s)port',0),(15,14,'É',1,'a');\n".encode())
    assert editors.page_ids(path, ["Kites", "Women's_(s)port", "É", "Gone"])[0] == {"Kites": 13, "Women's_(s)port": 14, "É": 15}


def test_only_the_dump_behind_the_graph_will_do(tmp_path):
    path = tmp_path / "page.sql.gz"
    row = "INSERT INTO `page` VALUES (13,14,'Kites',0,'x'),(14,14,'Toys',0,'x');\n"

    def dump(text, day="2026-05-02 10:11:12"):
        with gzip.open(path, "wb") as f:
            f.write((text + f"-- Dump completed on {day}\n").encode())
        return editors.page_ids(path, ["Kites", "Toys"])
    found, notes = dump(row)
    editors.same_dump(found, ["Kites", "Toys"], notes)
    assert notes["sha256"] == q.sha(path.read_bytes()) and notes["bytes"] == path.stat().st_size and notes["made"].startswith("2026-05-02")
    with pytest.raises(SystemExit, match="1 of 3"):
        editors.same_dump(found, ["Kites", "Toys", "Gone"], notes)
    with pytest.raises(SystemExit, match="doesn't fit"):
        editors.same_dump(*(lambda v: (v[0], ["Kites", "Toys"], v[1]))(dump(row, "2026-12-01 00:00:00")))
    for bad, why in ((row.replace("(14,", "(13,"), "two names"), (row.replace("'Toys'", "'Kites'"), "two page numbers")):
        with pytest.raises(SystemExit, match=why):
            dump(bad)


def test_all_knots_have_to_be_those_that_were_counted(made):
    key = made[1]
    was = {"sizes": key["sizes"], "groups": 62, "graph": {"links_to_itself": 1}}
    assert q.as_counted(key, was)
    for change in ({"sizes": {**key["sizes"], "20": 2}}, {"groups": 61}, {"graph": {"links_to_itself": 0}}):
        assert not q.as_counted(key, {**was, **change})


def test_a_change_to_the_readers_leaves_the_questions(setup, monkeypatch):
    _, folder, want, _ = setup[0](None)
    assert not any(f.endswith(("/readers.py", "/cuts.py", "/editors.py")) for f in json.loads((folder / "frozen.json").read_text())["code"])
    monkeypatch.setitem(q.NEEDS, "readers.py", ())
    q.load(folder, want)
    assert (folder / "key.json").stat().st_mode & 0o777 == 0o400
    with pytest.raises(SystemExit, match="clean checkout"):
        q.at_commit("0" * 40)


def test_an_answer_that_is_not_complete_stops():
    page = {"pageid": 1, "ns": 14, "title": "Category:A"}
    with pytest.raises(SystemExit, match="isn't complete"):
        editors.fetch(["A"], {"A": 1}, lambda p: {"query": {"pages": [page]}}, 0)
    with pytest.raises(SystemExit, match="more requests"):
        editors.fetch(["A"], {"A": 1}, lambda p: {"query": {"pages": [page]}, "continue": {"clcontinue": "x"}}, 0)
    with pytest.raises(SystemExit, match="wasn't asked"):
        editors.fetch(["A"], {"A": 1}, lambda p: {"query": {"pages": [{**page, "pageid": 2}]}, "batchcomplete": True}, 0)


def test_the_real_graph_is_pinned(tmp_path, monkeypatch):
    (tmp_path / "g.tsv").write_text("child\tparent\na\tb\nb\ta\n")
    (tmp_path / "plain.json").write_text("{}")
    monkeypatch.setattr(q, "at_commit", lambda want: None)
    with pytest.raises(SystemExit, match="isn't the graph"):
        q.main([str(tmp_path / "g.tsv"), "--plain", str(tmp_path / "plain.json"), "--plain-sha256", q.sha(b"{}"), "--commit", "x", "--out", str(tmp_path / "out")])
    assert not (tmp_path / "out").exists() and Path(q.HERE / "plain.json").exists() is False
