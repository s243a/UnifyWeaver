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


def read(m, tmp_path):
    f = tmp_path / "export.rdf"
    f.write_text(m.text() if isinstance(m, MadeUp) else m, encoding="utf-8")
    return pool.read_export(f)


def built(m, tmp_path):
    roster, answers, counts = pool.build(read(m, tmp_path))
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
def test_listed_by_another_folder(tmp_path, heading, counts):
    m = base()
    if heading:
        m.heading(B, heading)
    m.shortcut(B, X)
    roster, answers, _ = built(m, tmp_path)
    assert (X in roster) == counts
    if counts:
        assert ids(roster[X]) == [A, B] and answers[X]["main"] == A and answers[X]["link"] == "listed"


def test_super_category_is_read_the_other_way_round(tmp_path):
    m = base()
    m.heading(X, "Super Categories")
    m.shortcut(X, B)
    roster, answers, _ = built(m, tmp_path)
    assert list(roster) == [X] and ids(roster[X]) == [A, B] and answers[X]["link"] == "super"


def test_only_the_last_heading_above_a_shortcut_counts(tmp_path):
    m = base()
    m.heading(B, "See also")
    m.heading(B, "Subtopics")
    m.shortcut(B, X)
    m.heading(B, "See also")
    assert X in built(m, tmp_path)[0]


def test_inbox_links_add_no_candidate(tmp_path):
    m = base()
    m.shortcut(INBOX, X)
    roster, _, counts = built(m, tmp_path)
    assert not roster and counts["inbox links ignored"] == 1
    m.shortcut(B, X)
    assert ids(built(m, tmp_path)[0][X]) == [A, B]


def test_inbox_is_found_without_its_title_and_must_be_the_only_one(tmp_path):
    m = base()
    assert read(m, tmp_path).inbox == INBOX
    m.folder("501", "Loose")
    with pytest.raises(pool.PoolError, match="2 folders besides the top one"):
        read(m, tmp_path)


def test_a_folder_filed_in_the_inbox_is_left_out(tmp_path):
    m = base()
    m.folder("101", "Waiting", INBOX)
    m.shortcut(B, "101")
    roster, _, counts = built(m, tmp_path)
    assert "101" not in roster and counts["filed in the inbox"] == 1


def test_link_to_the_main_parent_or_into_the_folder_adds_nothing(tmp_path):
    m = base()
    m.shortcut(A, X)
    m.folder("110", "Inner", X)
    m.shortcut("110", X)
    roster, _, counts = built(m, tmp_path)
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
def test_dropped_whole(tmp_path, reason, name, main):
    roster, _, counts = built(spoiled(reason, main), tmp_path)
    assert X not in roster and counts["dropped"] == 1 and counts[name] == 1


def test_private_folders_and_what_they_hold_are_never_tested(tmp_path):
    m = base()
    m.folder("600", None, "1", private=True)
    m.folder("601", None, "600")
    m.shortcut(B, "601")
    assert "601" not in built(m, tmp_path)[0]


# ---- stops ---------------------------------------------------------------------------------------------------

def test_stops(tmp_path):
    m = base()
    m.folder("600", "Secret name", B, private=True)
    m.shortcut(B, X)
    with pytest.raises(pool.PoolError, match="private folder sits inside") as err:
        built(m, tmp_path)
    assert "Secret" not in str(err.value) and "600" not in str(err.value)
    m = base()
    m.main(X, B)
    with pytest.raises(pool.PoolError, match="two main parents"):
        read(m, tmp_path)
    m = base()
    m.folder("700", None, "701")
    m.folder("701", None, "700")
    with pytest.raises(pool.PoolError, match="loop"):
        read(m, tmp_path)
    m = base()
    m.folder(X)
    with pytest.raises(pool.PoolError, match="listed twice"):
        read(m, tmp_path)


# ---- size ----------------------------------------------------------------------------------------------------

def test_size_leaves_out_the_tested_folder_for_every_candidate(tmp_path):
    m = base()
    m.shortcut(B, X)
    before = built(m, tmp_path)[0][X]
    assert sizes(before) == {A: 3, B: 1}
    for i in range(20):
        m.page(X, f"https://example.org/x{i}")
    m.folder("120", None, X)
    m.folder("121", None, "120")
    assert built(m, tmp_path)[0][X] == before


def test_size_counts_addresses_once_and_literally(tmp_path):
    m = base()
    m.shortcut(B, X)
    m.folder("210", None, A)
    m.page("210", "https://example.org/a0")     # the same address, deeper
    m.page("210", "https://example.org/a0/")    # a different string
    m.page("210", "https://EXAMPLE.org/a0")
    got = built(m, tmp_path)[0][X]
    assert sizes(got)[A] == 1 + 3 + 2 and sizes(got, "folders")[A] == 1 and sizes(got, "children")[A] == 1


def test_shortcuts_count_only_in_the_version_beside_it(tmp_path):
    m = base()
    m.shortcut(B, X)
    m.shortcut(B, "1")
    m.shortcut(B, "1")
    m.folder("210", None, A)
    m.shortcut(A, "210")                        # already counted as a folder in A
    got = built(m, tmp_path)[0][X]
    assert sizes(got) == {A: 4, B: 1} and sizes(got, "size_with_shortcuts") == {A: 4, B: 2}


def test_first_link_date_of_each_home(tmp_path):
    m = base()
    m.shortcut(B, X, "2024-05-01T00:00:00")
    m.shortcut(B, X, "2026-05-01T00:00:00")
    got = built(m, tmp_path)[0][X]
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


def test_the_answer_cannot_reach_a_rule(tmp_path):
    """Relabel the answer with the tree left as it is: the roster and every pick stay, and only the grades move."""
    roster, answers, _ = pool.build(read(random_export(3), tmp_path))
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


def test_candidates_are_the_same_wherever_the_folder_is_filed(tmp_path):
    """Swap the main home with the linked one. Nothing about either candidate may change but the link dates."""
    def one(main, other):
        m = MadeUp()
        for i, p in (("1", "top"), ("2", "top"), (A, "1"), (B, "2")):
            m.folder(i, None, p)
        m.page(A, "https://example.org/a")
        m.folder(X, None, main)
        m.page(X, "https://example.org/x")
        m.shortcut(other, X)
        return built(m, tmp_path)[0][X]
    assert one(A, B) == one(B, A)


# ---- grading ---------------------------------------------------------------------------------------------------

def graded(size_right, mean_right, branches=None, tie=()):
    """Two candidates each, "0" always the main parent."""
    n = len(size_right)
    roster = [{"id": f"f{i}", "candidates": [{"id": "0", "size": 1, "size_with_shortcuts": 1},
                                             {"id": "1", "size": 1, "size_with_shortcuts": 1}]} for i in range(n)]
    answers = {f"f{i}": {"main": "0", "branch": (branches or ["b"] * n)[i], "year": "2025", "link": "both"}
               for i in range(n)}
    pick = lambda v, i: frozenset({0, 1}) if i in tie else frozenset({0 if v else 1})
    picks = {"size": [pick(v, i) for i, v in enumerate(size_right)],
             "meaning": [frozenset({0 if v else 1}) for v in mean_right]}
    return grading.grade(roster, answers, picks, [rules.combined(s, m) for s, m in zip(*picks.values())])[0]


def test_totals_by_hand():
    got = graded([1, 1, 0, 0, 1, 1], [1, 0, 1, 0, 1, 1], tie={5})
    assert got["rules"]["size"] == {"right": 3.5, "percent": 58.3, "ties": 1}
    assert got["rules"]["meaning"]["right"] == 4
    assert got["meaning against size, folder by folder"] == {
        "both right": 2, "only meaning right": 1, "only size right": 1, "neither right": 1, "a tie in either": 1}
    both = got["both or no answer"]
    assert (both["right"], both["wrong"], both["no answer"]) == (2, 1, 3)
    assert both["where the two rules differ"] == {"folders": 2, "size right": 1, "meaning right": 1, "blind pick, percent": 50.0}
    assert got["comparisons"]["meaning against size"]["lead, points"] == 8.3


def test_credit_is_shared_in_a_tie():
    e = entry(1, 1, 1)
    assert grading.credit({0, 1}, e, "1") == Fraction(1, 2) and grading.credit({0, 1}, e, "2") == 0


def test_wording_needs_ten_points_and_every_large_branch():
    b = ["p"] * 40 + ["q"] * 30 + ["r"] * 20 + ["s"] * 10
    even = [Fraction(1, 10)] * 100
    assert grading.verdict(even, b) == "fits this set better"
    assert grading.verdict([-d for d in even], b) == "fits this set worse"
    assert grading.verdict([Fraction(99, 1000)] * 100, b) == "no clear difference on this set"
    assert grading.verdict([Fraction(1, 2)] * 40 + [Fraction(0)] * 60, b) == "no clear difference on this set"
    assert grading.verdict([Fraction(1, 2)] * 40 + [Fraction(-1, 100)] * 60, b) == "no clear difference on this set"
    assert grading.largest_branches(["z", "a", "a", "z", "m"]) == ["a", "z", "m"]


def test_blind_spread_matches_every_labelling():
    roster = [{"candidates": [0] * k} for k in (2, 3, 2)]
    picks = [frozenset({0}), frozenset({0, 1}), frozenset({1})]
    scores = sorted(float(sum(Fraction(a in p, len(p)) for a, p in zip((i, j, k), picks)))
                    for i in range(2) for j in range(3) for k in range(2))
    got = grading.blind_spread(picks, roster)
    assert got["average"] == round(sum(scores) / 12, 1)
    assert got["middle 90%"] == [scores[0], scores[11]]


# ---- small groups ------------------------------------------------------------------------------------------------

def test_small_groups_are_merged():
    assert grading.merge_small(["a"] * 9 + ["b"] * 4 + ["c"] * 3) == ["a"] * 9 + [grading.OTHERS] * 7
    assert grading.merge_small(["a"] * 9 + ["b"] * 6 + ["c"]) == ["a"] * 9 + [grading.OTHERS] * 7
    assert grading.merge_small(["a"] * 9) == ["a"] * 9


def test_no_small_count_can_be_found_by_subtraction():
    """The withheld groups' sum is public. On random tables it is never one group's count and never small."""
    r = random.Random(5)
    for _ in range(3000):
        cells = {g: (r.randint(0, 14), r.randint(0, 14)) for g in "abcdef"[:r.randint(2, 6)]}
        hide = grading.withheld(cells)
        assert all(min(cells[g]) >= grading.SMALL for g in cells if g not in hide)
        if hide and len(hide) < len(cells):
            assert len(hide) > 1 and min(sum(cells[g][i] for g in hide) for i in (0, 1)) >= grading.SMALL


def test_leaving_a_branch_out_shows_no_withheld_count():
    b = ["p"] * 20 + ["q"] * 20 + ["r"] * 20
    right = [1] * 18 + [0] * 2 + [1, 0] * 10 + [1, 0] * 10
    got = graded(right, [1, 0] * 30, b)
    table, cmp = got["breakdowns"]["branch"], got["comparisons"]["size against a blind pick"]["without"]
    assert table["branch 1"]["size"] == "withheld" and cmp["branch 1"]["lead, points"] == "withheld"
    assert cmp["branch 1"]["side"] == "level"
    shown = [g for g in table if table[g]["size"] != "withheld"]
    assert all((cmp[g]["lead, points"] != "withheld") == (g in shown) for g in cmp)


# ---- the three steps -----------------------------------------------------------------------------------------------

@pytest.fixture
def ready(tmp_path):
    f = tmp_path / "export.rdf"
    f.write_text(random_export(7, 400), encoding="utf-8")
    e = pool.read_export(f)
    (tmp_path / "expect.json").write_text(json.dumps(pool.structure(e, *pool.build(e))))
    names = {k: str(tmp_path / k) for k in ("private", "manifest.json", "result.json", "expect.json")}
    return str(f), names


def freeze(ready):
    f, n = ready
    run.main(["freeze", f, "--expect", n["expect.json"], "--private", n["private"], "--manifest", n["manifest.json"],
              "--encoder", "fake"])


def score(ready):
    _, n = ready
    run.main(["score", "--private", n["private"], "--manifest", n["manifest.json"], "--out", n["result.json"],
              "--encoder", "fake"])


def test_freeze_then_score_once(ready, capsys):
    f, n = ready
    run.main(["structure", f, "--expect", n["expect.json"]])
    freeze(ready)
    score(ready)
    out = capsys.readouterr()
    public = Path(n["result.json"]).read_text() + Path(n["manifest.json"]).read_text() + out.out + out.err
    e = pool.read_export(f)
    assert not any(x in public for x in e.title) and not any(t in public for t in e.title.values() if " " in t)
    with pytest.raises(SystemExit, match="already scored once"):
        score(ready)
    with pytest.raises(SystemExit, match="already holds"):
        freeze(ready)


@pytest.mark.parametrize("name", ["roster.json", "answers.json"])
def test_a_change_after_the_freeze_stops_the_score(ready, name):
    freeze(ready)
    p = Path(ready[1]["private"]) / name
    p.write_text(p.read_text().replace("2025", "2024"))
    with pytest.raises(SystemExit, match=name.split(".")[0]):
        score(ready)
    assert not (Path(ready[1]["private"]) / "SCORED").exists() and not Path(ready[1]["result.json"]).exists()


def test_an_encoder_that_fails_leaves_the_one_chance(ready, monkeypatch):
    freeze(ready)

    def broken(_text):
        raise RuntimeError("no weights")
    monkeypatch.setattr(rules, "fake", broken)
    with pytest.raises(RuntimeError):
        score(ready)
    assert not (Path(ready[1]["private"]) / "SCORED").exists()


def test_structure_must_match_the_plan(ready):
    f, n = ready
    with pytest.raises(SystemExit, match="isn't the one in the plan") as err:
        run.main(["structure", f])              # against the real export's expected totals
    assert "usable folders" in str(err.value)


def test_private_folder_outside_git(ready, tmp_path):
    f, n = ready
    (tmp_path / "checkout" / ".git").mkdir(parents=True)
    inside = tmp_path / "checkout" / "deep" / "private"
    with pytest.raises(SystemExit, match="git checkout"):
        run.main(["freeze", f, "--expect", n["expect.json"], "--private", str(inside), "--manifest", n["manifest.json"],
                  "--encoder", "fake"])
    assert not inside.exists() and not Path(n["manifest.json"]).exists()
