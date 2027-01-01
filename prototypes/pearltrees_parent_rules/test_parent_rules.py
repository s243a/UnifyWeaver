#!/usr/bin/env python3
"""Tests on made-up exports only: no encoder weights and no real folder."""
from __future__ import annotations

import copy
import json
import random
import sys
from fractions import Fraction
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import filing_pool as pool  # noqa: E402
import grading  # noqa: E402
import parent_rules as rules  # noqa: E402
import run  # noqa: E402
from made_up_export import MadeUp, random_export  # noqa: E402

INBOX, X, A, B = "500", "100", "200", "300"     # the tested folder X sits in A, and B lists it too


def base():
    """top > {1 > A > X, 2 > B}, an inbox, and three pages in A against one in B."""
    m = MadeUp()
    m.folder(INBOX, "New things")
    m.folder("1", "One", "top")
    m.folder("2", "Two", "top")
    m.folder(A, "Stone bridge", "1")
    m.folder(B, "Garden", "2")
    m.folder(X, "Bridge", A, "2025-03-01T00:00:00")
    for i in range(3):
        m.page(A, f"https://example.org/a{i}")
    m.page(B, "https://example.org/b")
    return m


def read(m):
    return pool.read_export((m.text() if isinstance(m, MadeUp) else m).encode())


def built(m):
    roster, answers, counts = pool.build(read(m))
    return {r["id"]: r for r in roster}, answers, counts


def ids(entry):
    return [c["id"] for c in entry["candidates"]]


def sizes(entry, field="size"):
    return {c["id"]: c[field] for c in entry["candidates"]}


# ---- which links count -------------------------------------------------------------------------------------

@pytest.mark.parametrize("text,kind", [
    ("Super Categories", "super"), ("Supercategories:", "super"), ("super categoreis", "super"),
    ("Subtopics", "sub"), ("Subcategories / Subtopics (AI)", "sub"), ("subcategoreis", "sub"),
    ("See Also", "other"), ("see also subtopics", "other"), ("Navigate Up", "other"), ("naivgate up", "other"),
    ("Old location", "other"), ("Related pages", "other"), ("Meta", "other"), ("", "none"), ("123 *", "none")])
def test_headings(text, kind):
    assert pool.heading_kind(text) == kind


@pytest.mark.parametrize("heading,counts", [(None, True), ("Subtopics", True), ("See also", False), ("Navigate up", False),
                                            ("Anything else", False)])
def test_listed_by_another_folder(heading, counts):
    m = base()
    if heading:
        m.heading(B, heading)
    m.shortcut(B, X)
    roster, answers, _ = built(m)
    assert (X in roster) == counts
    if counts:
        assert ids(roster[X]) == [A, B] and answers[X]["main"] == A and answers[X]["link"] == "listed"


def test_super_category_is_read_the_other_way_round():
    m = base()
    m.heading(X, "Super Categories")
    m.shortcut(X, B)
    roster, answers, _ = built(m)
    assert list(roster) == [X] and ids(roster[X]) == [A, B] and answers[X]["link"] == "super"


def test_only_the_last_heading_above_a_shortcut_counts():
    m = base()
    m.heading(B, "See also")
    m.heading(B, "Subtopics")
    m.shortcut(B, X)
    m.heading(B, "See also")
    assert X in built(m)[0]


def test_inbox_links_add_no_candidate():
    m = base()
    m.shortcut(INBOX, X)
    roster, _, counts = built(m)
    assert not roster and counts["inbox links ignored"] == 1
    m.shortcut(B, X)
    assert ids(built(m)[0][X]) == [A, B]


def test_inbox_is_found_without_its_title_and_must_be_the_only_one():
    m = base()
    assert read(m).inbox == INBOX
    m.folder("501", "Loose")
    with pytest.raises(pool.PoolError, match="2 folders besides the top one"):
        read(m)


def test_a_folder_filed_in_the_inbox_is_left_out():
    m = base()
    m.folder("101", "Waiting", INBOX)
    m.shortcut(B, "101")
    roster, _, counts = built(m)
    assert "101" not in roster and counts["filed in the inbox"] == 1


def test_link_to_the_main_parent_or_into_the_folder_adds_nothing():
    m = base()
    m.shortcut(A, X)
    m.folder("110", "Inner", X)
    m.shortcut("110", X)
    roster, _, counts = built(m)
    assert not roster and counts["only the main parent is linked"] == 1


# ---- a folder is dropped whole, whichever candidate is at fault ----------------------------------------------

def spoiled(reason, main):
    """X with homes A and B, and a third that can't be compared. `main` is where X is really filed."""
    m = MadeUp()
    m.folder(INBOX)
    m.folder("1", None, "top")
    m.folder("2", None, "top")
    m.folder("3", None, "top")
    m.folder(A, None, "1")
    m.folder(B, None, "2")
    third = {"nested": "1", "nested below": "400", "private": "401", "outside": "999", "top": "top"}[reason]
    m.folder("400", None, A)
    m.folder("401", None, "3", private=True)
    m.folder(X, None, {"A": A, "B": B, "third": third}[main])
    for z in (A, B, third):
        m.shortcut(z, X) if reason != "outside" or z != third else (m.heading(X, "Super categories"), m.shortcut(X, z))
    return m


@pytest.mark.parametrize("reason,name,main", [
    (r, n, main) for r, n in (("nested", pool.NESTED), ("nested below", pool.NESTED), ("private", pool.PRIVATE),
                              ("outside", pool.OUTSIDE), ("top", pool.TOP)) for main in ("A", "B", "third")
    # filed there, X itself would be private or its main parent missing
    if not (main == "third" and r in ("private", "outside"))])
def test_dropped_whole(reason, name, main):
    roster, _, counts = built(spoiled(reason, main))
    assert X not in roster and counts["dropped"] == 1 and counts[name] == 1


def test_private_folders_and_what_they_hold_are_never_tested():
    m = base()
    m.folder("600", None, "1", private=True)
    m.folder("601", None, "600")
    m.shortcut(B, "601")
    assert "601" not in built(m)[0]


# ---- stops ---------------------------------------------------------------------------------------------------

def test_stops():
    m = base()
    m.folder("600", "Secret name", B, private=True)
    m.shortcut(B, X)
    with pytest.raises(pool.PoolError, match="private folder sits inside") as err:
        built(m)
    assert "Secret" not in str(err.value) and "600" not in str(err.value)
    m = base()
    m.main(X, B)
    with pytest.raises(pool.PoolError, match="two main parents"):
        read(m)
    m = base()
    m.folder("700", None, "701")
    m.folder("701", None, "700")
    with pytest.raises(pool.PoolError, match="loop"):
        read(m)
    m = base()
    m.folder(X)
    with pytest.raises(pool.PoolError, match="listed twice"):
        read(m)
    for nothing in ("", "  "):
        m = base()
        m.page(A, nothing)
        with pytest.raises(pool.PoolError, match="no address"):
            read(m)


# ---- size ----------------------------------------------------------------------------------------------------

def test_size_leaves_out_the_tested_folder_for_every_candidate():
    m = base()
    m.shortcut(B, X)
    before = built(m)[0][X]
    assert sizes(before) == {A: 3, B: 1}
    for i in range(20):
        m.page(X, f"https://example.org/x{i}")
    m.folder("120", None, X)
    m.folder("121", None, "120")
    assert built(m)[0][X] == before


def test_size_counts_addresses_once_and_literally():
    m = base()
    m.shortcut(B, X)
    m.folder("210", None, A)
    m.page("210", "https://example.org/a0")     # the same address, deeper
    m.page("210", "https://example.org/a0/")    # a different string
    m.page("210", "https://EXAMPLE.org/a0")
    m.page("210", " https://example.org/a0")    # white space is part of the string too
    got = built(m)[0][X]
    assert sizes(got)[A] == 1 + 3 + 3 and sizes(got, "folders")[A] == 1 and sizes(got, "children")[A] == 1


def test_shortcuts_count_only_in_the_version_beside_it():
    m = base()
    m.shortcut(B, X)
    m.shortcut(B, "1")
    m.shortcut(B, "1")
    m.folder("210", None, A)
    m.shortcut(A, "210")                        # already counted as a folder in A
    got = built(m)[0][X]
    assert sizes(got) == {A: 4, B: 1} and sizes(got, "size_with_shortcuts") == {A: 4, B: 2}


def test_first_link_date_of_each_home():
    m = base()
    m.shortcut(B, X, "2024-05-01T00:00:00")
    m.shortcut(B, X, "2026-05-01T00:00:00")
    got = built(m)[0][X]
    assert sizes(got, "linked") == {A: "2025-03-01T00:00:00", B: "2024-05-01T00:00:00"}
    assert rules.REFERENCE["linked first"](got) == {1}


# ---- rules -----------------------------------------------------------------------------------------------------

def entry(*values, titles=None, title="bridge"):
    return {"id": "9", "title": title, "candidates": [
        {"id": str(i), "title": (titles or "abcdef")[i], "size": v, "size_with_shortcuts": v, "children": v, "folders": v,
         "depth": v, "linked": str(v)} for i, v in enumerate(values)]}


def test_ties_and_the_combined_rule():
    assert rules.SIZE(entry(3, 1, 1)) == {1, 2} and rules.REFERENCE["biggest"](entry(3, 1, 1)) == {0}
    one, two, tie = frozenset({0}), frozenset({1}), frozenset({0, 1})
    assert rules.combined(one, one) == one
    assert rules.combined(one, two) is None and rules.combined(tie, one) is None and rules.combined(tie, tie) is None


def test_meaning_sees_cleaned_titles_only_and_rounds():
    asked = []

    def encode(text):
        asked.append(text)
        return {"query: river & bridge": [1, 0], "passage: near": [1, 0.0001], "passage: nearly": [1, 0.0002],
                "passage: far": [0, 1]}[text]
    rule = rules.meaning(encode)
    got = rule(entry(0, 0, 0, title=" river\n &amp;  bridge ", titles=["near", "nearly", "far"]))
    assert got == {0, 1}                        # apart only past the sixth decimal
    rule(entry(0, 0, title="river & bridge", titles=["far", "near"]))
    assert len(asked) == 4                      # each text once


@pytest.mark.parametrize("bad", [[], [0.0, 0.0], [float("nan"), 1.0], [float("inf"), 1.0], [1.0, 0.0, 0.0]])
def test_a_broken_vector_stops_the_run(bad):
    rule = rules.meaning(lambda text: bad if text == "passage: b" else [1.0, 0.5])
    with pytest.raises(rules.VectorError) as err:
        rule(entry(0, 0))
    assert "passage" not in str(err.value)


def test_the_answer_cannot_reach_a_rule():
    """Relabel the answer with the tree left as it is: the roster and every pick stay, and only the grades move."""
    roster, answers, _ = pool.build(read(random_export(3)))
    assert len(roster) > 100 and all(ids(r) == sorted(ids(r)) for r in roster)
    assert all(set(r) == {"id", "title", "candidates"} for r in roster)
    assert {k for r in roster for c in r["candidates"] for k in c} == {
        "id", "title", "linked", "children", "folders", "size", "size_with_shortcuts", "depth"}
    frozen = copy.deepcopy(roster)
    near = rules.meaning(rules.fake)
    picks = {"size": [rules.SIZE(r) for r in roster], "meaning": [near(r) for r in roster]}
    both = [rules.combined(s, m) for s, m in zip(*picks.values())]
    other = {r["id"]: {**answers[r["id"]], "main": next(z for z in ids(r) if z != answers[r["id"]]["main"])}
             for r in roster}
    first, _ = grading.grade(roster, answers, picks, both)
    second, _ = grading.grade(roster, other, picks, both)
    assert roster == frozen and first["rules"] != second["rules"]
    assert first["both or no answer"]["no answer"] == second["both or no answer"]["no answer"]


def test_candidates_are_the_same_wherever_the_folder_is_filed():
    """Swap the main home with the linked one. Nothing about either candidate may change but the link dates."""
    def one(main, other):
        m = MadeUp()
        for i, p in (("1", "top"), ("2", "top"), (A, "1"), (B, "2")):
            m.folder(i, None, p)
        m.page(A, "https://example.org/a")
        m.folder(X, None, main)
        m.page(X, "https://example.org/x")
        m.shortcut(other, X)
        return built(m)[0][X]
    assert one(A, B) == one(B, A)


# ---- grading ---------------------------------------------------------------------------------------------------

def graded(size_right, mean_right, branches=None, tie=(), extra=None):
    """Two candidates each, "0" always the main parent."""
    n = len(size_right)
    roster = [{"id": f"f{i}", "candidates": [{"id": "0", "size": 1, "size_with_shortcuts": 1},
                                             {"id": "1", "size": 1, "size_with_shortcuts": 1}]} for i in range(n)]
    answers = {f"f{i}": {"main": "0", "branch": (branches or ["b"] * n)[i], "year": "2025", "link": "both", **(extra or {})}
               for i in range(n)}
    pick = lambda v, i: frozenset({0, 1}) if i in tie else frozenset({0 if v else 1})
    picks = {"size": [pick(v, i) for i, v in enumerate(size_right)],
             "meaning": [frozenset({0 if v else 1}) for v in mean_right]}
    return grading.grade(roster, answers, picks, [rules.combined(s, m) for s, m in zip(*picks.values())])


def test_totals_by_hand():
    got, details = graded([1, 1, 0, 0, 1, 1], [1, 0, 1, 0, 1, 1], tie={5})
    assert got["rules"]["size"] == {"right": 3.5, "percent": 58.3, "ties": 1}
    assert got["rules"]["meaning"]["right"] == 4
    assert got["meaning against size, folder by folder"] == {
        "both right": 2, "only meaning right": 1, "only size right": 1, "neither right": 1, "a tie in either": 1}
    both = got["both or no answer"]
    assert (both["right"], both["wrong"], both["no answer"]) == (2, 1, 3)
    assert details["size and meaning"]["they differ"] == {
        "folders": 2, "blind pick, percent": 50.0, "size": {"right": 1, "percent": 50.0},
        "meaning": {"right": 1, "percent": 50.0}, "both or no answer": {"right": 0, "wrong": 0, "no answer": 2}}
    assert got["comparisons"]["meaning against size"]["lead, points"] == 8.3


def test_credit_is_shared_in_a_tie():
    e = entry(1, 1, 1)
    assert grading.credit({0, 1}, e, "1") == Fraction(1, 2) and grading.credit({0, 1}, e, "2") == 0


def test_wording_needs_ten_points_and_every_large_branch():
    b = ["p"] * 40 + ["q"] * 30 + ["r"] * 20 + ["s"] * 10
    even = [Fraction(1, 10)] * 100
    none = "no clear difference on this set"
    assert grading.judge(even, b) == ("fits this set better", True)
    assert grading.judge([-d for d in even], b) == ("fits this set worse", True)
    assert grading.judge([Fraction(99, 1000)] * 100, b) == (none, True)
    assert grading.judge([Fraction(1, 2)] * 40 + [Fraction(0)] * 60, b) == (none, False)
    assert grading.judge([Fraction(1, 2)] * 40 + [Fraction(-1, 100)] * 60, b) == (none, False)
    assert grading.judge([Fraction(0)] * 100, b) == (none, False)
    assert grading.largest_branches(["z", "a", "a", "z", "m"]) == ["a", "z", "m"]


def test_blind_spread_matches_every_labelling():
    roster = [{"candidates": [0] * k} for k in (2, 3, 2)]
    picks = [frozenset({0}), frozenset({0, 1}), frozenset({1})]
    scores = sorted(float(sum(Fraction(a in p, len(p)) for a, p in zip((i, j, k), picks)))
                    for i in range(2) for j in range(3) for k in range(2))
    got = grading.blind_spread(picks, roster)
    assert got["average"] == round(sum(scores) / 12, 1)
    assert got["middle 90%"] == [scores[0], scores[11]]


# ---- what is published ---------------------------------------------------------------------------------------------

def test_no_count_of_a_few_folders_can_be_worked_out():
    """Two sets with the same whole-set totals, and very different small groups, publish the same thing."""
    size, mean = [1] * 30 + [0] * 30, [1, 0] * 30
    spread = ["p", "q", "r", "s", "t", "u"] * 10
    one, seen = graded(size, mean, spread)
    for seed in range(40):
        r = random.Random(seed)
        order = r.sample(range(60), 60)
        two, other = graded([size[i] for i in order], [mean[i] for i in order], spread,
                            extra={"year": str(2000 + seed), "link": "super"})
        assert two["rules"] == one["rules"] and other != seen
        for k in two:                           # only the yes or no on the largest branches may move
            if k != "comparisons":
                assert two[k] == one[k]
        for name, c in two["comparisons"].items():
            assert set(c) == {"lead, points", "wording", "same side without each of the three largest branches"}
            assert c["lead, points"] == one["comparisons"][name]["lead, points"]


def test_public_totals_name_no_group():
    got, details = graded([1, 0, 1, 1], [0, 1, 1, 1], ["b-one", "b-two", "b-two", "b-two"], extra={"year": "1999"})
    text = json.dumps(got)
    assert not any(w in text for w in ("b-one", "b-two", "1999", "year", "link", "shortcuts\": {\"yes"))
    assert details["branch"]["b-one"]["folders"] == 1


# ---- the three steps -----------------------------------------------------------------------------------------------

@pytest.fixture
def ready(tmp_path):
    f = tmp_path / "export.rdf"
    f.write_text(random_export(7, 400), encoding="utf-8")
    e = pool.read_export(f.read_bytes())
    (tmp_path / "expect.json").write_text(json.dumps(pool.structure(e, *pool.build(e))))
    return tmp_path


def freeze(t, private="private", manifest="manifest.json"):
    run.main(["freeze", str(t / "export.rdf"), "--made-up", "--expect", str(t / "expect.json"), "--private", str(t / private),
              "--manifest", str(t / manifest)])


def score(t, private="private", out="result.json", manifest="manifest.json", approved=None):
    approved = approved or run.sha((t / manifest).read_bytes())
    run.main(["score", "--made-up", "--private", str(t / private), "--manifest", str(t / manifest),
              "--manifest-sha256", approved, "--out", str(t / out)])


def refused(call, *args, match, **kw):
    with pytest.raises(SystemExit, match=match):
        call(*args, **kw)


def test_freeze_then_score_once(ready, capsys):
    run.main(["structure", str(ready / "export.rdf"), "--made-up", "--expect", str(ready / "expect.json")])
    freeze(ready)
    score(ready)
    out = capsys.readouterr()
    public = (ready / "result.json").read_text() + (ready / "manifest.json").read_text() + out.out + out.err
    e = pool.read_export((ready / "export.rdf").read_bytes())
    assert not any(x in public for x in e.title) and not any(t in public for t in e.title.values() if " " in t)
    assert {p.name for p in (ready / "private").iterdir()} == run.FROZEN | {"SCORED", "picks.json", "details.json"}
    assert all(p.stat().st_mode & 0o077 == 0 for p in [ready / "private", *(ready / "private").iterdir()])
    refused(score, ready, out="second.json", match="already scored once")
    refused(freeze, ready, manifest="second.json", match="exists already")


@pytest.mark.parametrize("name", ["roster.json", "answers.json", "freeze.json"])
def test_a_change_after_the_freeze_stops_the_score(ready, name):
    freeze(ready)
    p = ready / "private" / name
    old = p.read_text()
    p.write_text(old.replace("2025", "2024") if name != "freeze.json" else old.replace('"folders":', '"folders":1'))
    refused(score, ready, match="changed since the freeze")
    assert not (ready / "private" / "SCORED").exists() and not (ready / "result.json").exists()


def test_a_change_of_code_or_plan_stops_the_score(ready, monkeypatch):
    freeze(ready)
    (ready / "plan.md").write_text("another plan")
    monkeypatch.setattr(run, "PLAN", ready / "plan.md")
    refused(score, ready, match="changed since the freeze: plan")


def test_another_freeze_of_the_same_export_cannot_stand_in(ready):
    freeze(ready)
    freeze(ready, "private2", "manifest2.json")
    assert (ready / "private/roster.json").read_bytes() == (ready / "private2/roster.json").read_bytes()
    refused(score, ready, "private2", match="changed since the freeze: freeze")
    first = run.sha((ready / "manifest.json").read_bytes())
    refused(score, ready, "private2", manifest="manifest2.json", approved=first, match="manifest that was approved")
    score(ready)


def test_a_crash_before_the_answers_leaves_the_one_chance(ready, monkeypatch):
    freeze(ready)
    with monkeypatch.context() as m:
        m.setattr(rules, "fake", lambda _text: [0.0])
        refused(score, ready, match="empty, zero or non-finite")
    score(ready)


def test_a_crash_after_the_answers_does_not(ready, monkeypatch):
    freeze(ready)

    def broken(*_args):
        raise RuntimeError
    with monkeypatch.context() as m:
        m.setattr(grading, "grade", broken)
        with pytest.raises(RuntimeError):
            score(ready)
    refused(score, ready, match="already scored once")


def test_answers_are_opened_after_the_picks_are_saved(ready, monkeypatch):
    freeze(ready)
    seen = []
    loads = json.loads

    def watch(data, *a, **k):
        got = loads(data, *a, **k)
        if isinstance(got, dict) and any(isinstance(v, dict) and "main" in v for v in got.values()):
            seen.append({p.name for p in (ready / "private").iterdir()})
        return got
    monkeypatch.setattr(run.json, "loads", watch)
    score(ready)
    assert seen == [run.FROZEN | {"SCORED", "picks.json"}]


def test_nothing_is_overwritten(ready):
    export = (ready / "export.rdf").read_bytes()
    refused(freeze, ready, manifest="export.rdf", match="nothing is overwritten")
    refused(freeze, ready, manifest="private/manifest.json", match="can't go in the private folder")
    assert not (ready / "private").exists() and (ready / "export.rdf").read_bytes() == export
    freeze(ready)
    for out, why in (("export.rdf", "overwritten"), ("manifest.json", "overwritten"),
                     ("private/answers.json", "private folder"), ("private/SCORED", "private folder")):
        refused(score, ready, out=out, match=why)
    (ready / "dangling.json").symlink_to(ready / "nowhere")
    refused(score, ready, out="dangling.json", match="overwritten")
    score(ready)


def test_a_file_that_appears_in_between_is_kept(tmp_path):
    (tmp_path / "taken").write_text("first")
    (tmp_path / "link").symlink_to(tmp_path / "nowhere")
    for name in ("taken", "link"):
        refused(run.write_new, tmp_path / name, b"second", match="nothing is overwritten")
    assert (tmp_path / "taken").read_text() == "first" and not (tmp_path / "nowhere").exists()


def test_private_folder_is_new_and_only_for_this_user(ready):
    (ready / "private").mkdir()
    refused(freeze, ready, match="makes a new one")
    (ready / "private").rmdir()
    (ready / "elsewhere").mkdir()
    (ready / "link").symlink_to(ready / "elsewhere")
    refused(freeze, ready, "link/private", match="goes through a link")
    (ready / "checkout" / ".git").mkdir(parents=True)
    refused(freeze, ready, "checkout/private", match="git checkout")
    assert not (ready / "manifest.json").exists()
    freeze(ready)
    d = ready / "private"
    d.chmod(0o750)
    refused(score, ready, match="other users")
    d.chmod(0o700)
    (d / "roster.json").chmod(0o644)
    refused(score, ready, match="other users")
    (d / "roster.json").chmod(0o600)
    (d / "extra").touch()
    refused(score, ready, match="exactly what the freeze wrote")


def test_a_drive_that_ignores_permissions_is_refused(ready, monkeypatch):
    """A Windows drive seen from WSL shows every folder as open to all, whatever mode was asked for."""
    real = Path.mkdir
    monkeypatch.setattr(Path, "mkdir", lambda self, mode=0o777, **k: (real(self, mode, **k), self.chmod(0o777))[0])
    refused(freeze, ready, match="other users")
    assert not list((ready / "private").iterdir())


def test_made_up_and_real_runs_cannot_be_mixed(ready):
    f, expect = str(ready / "export.rdf"), str(ready / "expect.json")
    refused(run.main, ["structure", f], match="made-up account only")
    refused(run.main, ["structure", f, "--made-up"], match="--expect goes with --made-up")
    real = (ready / "export.rdf").read_text().replace(run.MADE_UP, "https://www.pearltrees.com/someone")
    (ready / "real.rdf").write_text(real)
    refused(run.main, ["structure", str(ready / "real.rdf"), "--made-up", "--expect", expect], match="made-up account only")
    refused(run.main, ["structure", str(ready / "real.rdf"), "--expect", expect], match="--expect goes with --made-up")
    refused(run.main, ["structure", str(ready / "real.rdf")], match="isn't the one in the plan")
