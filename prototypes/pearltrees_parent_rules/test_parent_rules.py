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

import category_pool as pool  # noqa: E402
import grading  # noqa: E402
import parent_rules as rules  # noqa: E402
import run  # noqa: E402
from made_up_export import MadeUp, graph_files, page, random_world  # noqa: E402

# Categories of one small graph. Copper has three parents: Stone is small, River is large, Garden has no children else.
LINKS = [("Copper", "River"), ("Copper", "Stone"), ("Copper", "Garden"), ("Lantern", "River"), ("Violin", "River"),
         ("Harbor", "Violin"), ("Engine", "Stone"), ("Meadow", "Garden x"), ("River", "All"), ("Stone", "All"),
         ("Garden", "All"), ("Pigment", "Copper"), ("Garden", "Copper")]
X, A, B, C = "100", "200", "300", "400"         # X stands for Copper and sits in A, which stands for Stone


@pytest.fixture
def graph(tmp_path):
    return small(tmp_path, LINKS)


def small(folder, links):
    tsv, counts = graph_files(links)
    (folder / "g.tsv").write_bytes(tsv)
    (folder / "g.u32").write_bytes(counts)
    return pool.Graph(folder / "g.tsv", folder / "g.u32")


def base(**x):
    m = MadeUp()
    m.folder("1", "top")
    m.folder("2", "1")
    m.folder(A, "2", "Stone")
    m.folder(B, "2", "River")
    m.folder(X, A, **{"stands": "Copper", "date": "2025-03-01T00:00:00", **x})
    return m


def read(m):
    return pool.read_export(m.text().encode())


def named(roster):
    return {r["title"]: {c["title"]: (c["children"], c["below"], c["order"]) for c in r["candidates"]} for r in roster}


# ---- addresses and headings ---------------------------------------------------------------------------------

@pytest.mark.parametrize("url,want", [
    ("https://en.wikipedia.org/wiki/Category:Stone_bridges", "Stone bridges"),
    ("http://en.m.wikipedia.org/wiki/category:stone%20bridges#Pages", "Stone bridges"),
    ("https://en.wikipedia.org/wiki/Category:AC/DC_albums?from=B", "AC/DC albums"),
    ("https://en.wikipedia.org/wiki/Caf%C3%A9", None), ("https://en.wikipedia.org/wiki/Category:", None),
    ("https://fr.wikipedia.org/wiki/Category:Stone", None), ("https://example.org/wiki/Category:Stone", None),
    ("https://en.wikipedia.org.example.org/wiki/Category:Stone", None), ("http://[bad", None), ("", None)])
def test_category_addresses(url, want):
    assert pool.category(url) == want


def test_only_one_category_page_in_the_wiki_section_counts():
    def stands(*steps):
        m = base(stands=None)
        for kind, text in steps:
            getattr(m, kind)(X, text)
        return read(m).stands_for.get(X)
    copper, stone = ("page", page("Copper")), ("page", page("Stone"))
    wiki, other = ("heading", "Wiki / Encyclopedia type References"), ("heading", "See also")
    assert stands(wiki, copper) == "Copper"
    assert stands(stone, wiki, ("page", "https://example.org"), copper, copper, other, stone) == "Copper"
    assert stands(copper) is None and stands(other, copper) is None and stands(wiki, other, copper) is None
    assert stands(wiki, copper, stone) is None
    assert stands(wiki, ("page", "https://en.wikipedia.org/wiki/Copper")) is None


# ---- which folders are tested ---------------------------------------------------------------------------------

def test_candidates_are_every_wikipedia_parent(graph):
    roster, answers, counts = pool.build(read(base()), graph)
    assert named(roster) == {"Copper": {"Garden": (1, 1, 2), "River": (3, 6, 0), "Stone": (2, 4, 1)}}
    (answer,) = answers.values()
    assert graph.names[int(answer["main"])] == "Stone" and answer["branch"] == "2" and answer["year"] == "2025"
    assert {graph.names[int(p)] for p in answer["homes"]} == {"Stone", "River"}
    assert counts["pairs"] == counts["pairs kept"] == 1


@pytest.mark.parametrize("why,change,limits", [
    ("outside the named folder", {}, {"within": B}), ("filed too late", {"date": "2026-01-01T00:00:00"}, {}),
    ("in the other set", {}, {"skip": {"Copper"}}), ("not in the graph", {"stands": "Zephyr"}, {}),
    ("the main parent isn't a parent on Wikipedia", {"stands": "Lantern"}, {}),
    ("only one parent on Wikipedia", {"stands": "Engine"}, {})])
def test_left_out(graph, why, change, limits):
    roster, answers, counts = pool.build(read(base(**change)), graph, **limits)
    assert not roster and not answers and counts[why] == 1


def test_the_last_day_before_2026_still_counts(graph):
    assert pool.build(read(base(date="2025-12-31T23:59:59")), graph)[0]
    with pytest.raises(pool.PoolError, match="no date"):
        pool.build(read(base(date="")), graph)
    with pytest.raises(pool.PoolError, match="isn't in the export"):
        pool.build(read(base()), graph, within="7")


def test_a_private_folder_is_never_used(graph):
    assert not pool.build(read(base(private=True)), graph)[0]
    m = base()
    m.folder("50", "1", private=True)
    m.folder("51", "50", "River")
    m.folder("52", "51", "Copper")
    assert len(pool.build(read(m), graph)[0]) == 1


def test_the_folder_filed_first_stands_for_a_category(graph):
    m = base()
    m.folder("101", B, "Copper", "2024-01-01T00:00:00")
    roster, answers, counts = pool.build(read(m), graph)
    assert len(roster) == 1 and counts["a category seen before"] == 1
    assert graph.names[int(next(iter(answers.values()))["main"])] == "River"


def test_a_cut_export_is_read_and_its_loose_ends_are_not_used(graph):
    m = base()
    m.folder("60", "999", "River")              # its own home is missing from the export
    m.folder("61", "60", "Copper")
    m.folder("70", None, "Stone")               # no main parent at all, like the inbox
    m.folder("71", "70", "Copper")
    m.folder("80", A, "Stone")
    m.main("80", B)                             # two main parents
    m.folder("81", "80", "Copper")
    e = read(m)
    assert e.cut == {"60", "61", "70", "71"} and e.double == {"80"}
    assert not {"60", "61", "70", "71", "80", "81"} & set(e.stands_for)
    assert len(pool.build(e, graph)[0]) == 1


def test_stops():
    m = base()
    m.folder(X)
    with pytest.raises(pool.PoolError, match="listed twice"):
        read(m)
    m = base()
    m.folder("700", "701")
    m.folder("701", "700")
    with pytest.raises(pool.PoolError, match="loop"):
        read(m)


def test_homes_leave_out_a_folder_inside_the_tested_one(graph):
    def homes(m):
        return {graph.names[int(p)] for p in pool.build(read(m), graph)[1][str(graph.number["Copper"])]["homes"]}
    m = base()
    m.folder("110", X, "Garden", "2024-01-01T00:00:00")
    assert homes(m) == {"Stone", "River"}
    m.folder("111", B, "Garden", "2024-01-01T00:00:00")
    assert homes(m) == {"Stone", "River", "Garden"}


@pytest.mark.parametrize("date,counts", [
    ("2025-02-28T23:59:59", True), ("2025-03-01T00:00:00", False), ("2026-10-10T00:00:00", False),
    ("", False), ("unknown", False), ("2024", False), ("2024-01-01", False), ("2024-1-01T00:00:00", False),
    ("01/02/2024", False), ("2024-01-01T00:00:00+05:00", False), ("2024-13-01T00:00:00", False)])
def test_only_folders_filed_before_the_tested_one_enter_the_second_view(graph, date, counts):
    """The tested folder was filed on 2025-03-01. Its main parent always counts, whatever its own date."""
    m = MadeUp()
    m.folder(A, "top", "Stone", "2026-11-01T00:00:00")
    m.folder(B, "top", "River", date)
    m.folder(X, A, "Copper", "2025-03-01T00:00:00")
    roster, answers, _ = pool.build(read(m), graph)
    assert {graph.names[int(p)] for p in answers[roster[0]["id"]]["homes"]} == ({"Stone", "River"} if counts else {"Stone"})
    assert len(roster[0]["candidates"]) == 3 and bool(pool.with_homes(roster, answers)) == counts


def test_the_second_view_keeps_only_parents_with_a_folder(graph):
    roster, answers, _ = pool.build(read(base()), graph)
    (only,) = pool.with_homes(roster, answers)
    assert [c["title"] for c in only["candidates"]] == ["River", "Stone"]
    ident = roster[0]["id"]
    assert pool.with_homes(roster, {ident: {**answers[ident], "homes": [answers[ident]["main"]]}}) == []


# ---- the graph --------------------------------------------------------------------------------------------------

def test_a_link_to_itself_counts_only_for_closest(tmp_path):
    g = small(tmp_path, [("River", "River"), ("Copper", "River"), ("River", "All"), ("All", "Garden"), ("Garden", "River")])
    i = g.number["River"]
    assert [g.names[p] for p in g.parents(i)] == ["All"] and g.size["links to itself"] == 1
    assert (g.links[i], g.children[i]) == (3, 2)
    assert [g.below[g.number[n]] for n in ("River", "All", "Garden", "Copper")] == [1, 1, 1, 0]     # one cycle


def test_graph_stops(tmp_path):
    with pytest.raises(pool.PoolError, match="repeats a link"):
        small(tmp_path, [("Copper", "River"), ("Copper", "River")])
    small(tmp_path, [("Copper", "River"), ("Stone", "River")])
    (tmp_path / "g.u32").write_bytes(b"\0" * 8)
    with pytest.raises(pool.PoolError, match="don't fit"):
        pool.Graph(tmp_path / "g.tsv", tmp_path / "g.u32")
    (tmp_path / "g.tsv").write_text("child\tparent\na\tb\tc\n")
    with pytest.raises(pool.PoolError, match="isn't a child and a parent"):
        pool.Graph(tmp_path / "g.tsv", tmp_path / "g.u32")


def test_two_categories_that_read_the_same_are_not_used(tmp_path):
    g = small(tmp_path, [("copper", "River"), ("Copper", "River"), ("Copper", "Stone")])
    assert "Copper" not in g.number and "River" in g.number


# ---- rules -----------------------------------------------------------------------------------------------------

def entry(*values, titles=None, title="bridge"):
    """values: (children, below) or one number for both"""
    values = [v if isinstance(v, tuple) else (v, v) for v in values]
    return {"id": "9", "title": title, "candidates": [
        {"id": str(i), "title": (titles or "abcdef")[i], "children": c, "links": c, "below": b, "order": i}
        for i, (c, b) in enumerate(values)]}


def test_count_rules():
    e = entry((5, 9), (3, 20), (40, 7), (1, 1))
    assert {k: f(e) for k, f in rules.COUNTS.items()} == {
        "descendants": {3}, "children": {3}, "closest/3": {0}, "first link": {0}, "most descendants": {1}}
    assert rules.closest(entry((2, 9), (32, 9), (33, 1))) == {0}        # the first link wins a tie
    assert rules.closest(entry((1, 1), (33, 40))) == frozenset()
    e = entry((1, 1), (33, 40))
    e["candidates"][0]["links"], e["candidates"][1]["links"] = 2, 32    # its range is about links, not children
    assert rules.closest(e) == {0}


def test_ties_and_the_combined_rule():
    assert rules.DESCENDANTS(entry(3, 1, 1)) == {1, 2}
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


def test_the_answer_cannot_reach_a_rule(ready):
    """Move every folder to another of its homes: the candidates and every pick stay, and only the grades move."""
    g = pool.Graph(ready / "graph", ready / "counts")
    e = pool.read_export((ready / "groups").read_bytes())
    roster, answers, _ = pool.build(e, g)
    assert len(roster) > 60
    assert all(set(r) == {"id", "title", "candidates"} for r in roster)
    assert {k for r in roster for c in r["candidates"] for k in c} == {
        "id", "title", "children", "links", "below", "order"}
    assert all([c["title"] for c in r["candidates"]] == sorted(c["title"] for c in r["candidates"]) for r in roster)
    frozen = copy.deepcopy(roster)
    near = rules.meaning(rules.fake)
    picks = {k: [f(r) for r in roster] for k, f in {**rules.COUNTS, "meaning": near}.items()}
    both = [rules.combined(s, m) for s, m in zip(picks["descendants"], picks["meaning"])]
    other = {r["id"]: {**answers[r["id"]], "main": next(c["id"] for c in r["candidates"]
                                                        if c["id"] != answers[r["id"]]["main"])} for r in roster}
    first, _ = grading.grade(roster, answers, picks, both)
    second, _ = grading.grade(roster, other, picks, both)
    assert roster == frozen and first["rules"] != second["rules"]
    agree = "descendants and meaning agree, or no answer"
    assert first[agree]["no answer"] == second[agree]["no answer"]


def test_candidates_are_the_same_wherever_the_folder_is_filed(graph):
    def one(main):
        m = MadeUp()
        m.folder(A, "top", "Stone")
        m.folder(B, "top", "River")
        m.folder(X, main, "Copper")
        return pool.build(read(m), graph)[0]
    assert one(A) == one(B) != []


# ---- grading ---------------------------------------------------------------------------------------------------

def graded(desc, kids, mean, branches=None, tie=(), year="2025"):
    """Two candidates each, "0" always the main parent."""
    n = len(desc)
    roster = [{"id": f"f{i}", "candidates": [{"id": "0"}, {"id": "1"}]} for i in range(n)]
    answers = {f"f{i}": {"main": "0", "branch": (branches or ["b"] * n)[i], "year": year, "homes": []} for i in range(n)}
    pick = lambda vs, ties=(): [frozenset({0, 1}) if i in ties else frozenset({0 if v else 1}) for i, v in enumerate(vs)]
    picks = {"descendants": pick(desc, tie), "children": pick(kids), "meaning": pick(mean)}
    return grading.grade(roster, answers, picks,
                         [rules.combined(a, b) for a, b in zip(picks["descendants"], picks["meaning"])])


def test_totals_by_hand():
    got, details = graded([1, 1, 0, 0, 1, 1], [1, 1, 1, 1, 1, 0], [1, 0, 1, 0, 1, 1], tie={5})
    assert got["rules"]["descendants"] == {"right": 3.5, "percent": 58.3, "ties": 1, "no answer": 0}
    assert got["rules"]["meaning"]["right"] == 4 and got["rules"]["children"]["right"] == 5
    assert got["folder by folder"]["meaning and descendants"] == {
        "both right": 2, "only meaning right": 1, "only descendants right": 1, "neither right": 1, "a tie in either": 1}
    agree = got["descendants and meaning agree, or no answer"]
    assert (agree["right"], agree["wrong"], agree["no answer"]) == (2, 1, 3)
    assert details["descendants and children"]["they differ"]["folders"] == 2
    assert details["descendants and children"]["they differ"]["children"] == {"right": 2, "percent": 100.0}
    assert got["comparisons"]["meaning against descendants"]["lead, points"] == 8.3


def test_credit():
    e = entry(1, 1, 1)
    assert grading.credit({0, 1}, e, "1") == Fraction(1, 2) and grading.credit({0, 1}, e, "2") == 0
    assert grading.credit(frozenset(), e, "1") == 0


def test_wording_needs_ten_points_and_every_large_branch():
    b = ["p"] * 40 + ["q"] * 30 + ["r"] * 20 + ["s"] * 10
    even = [Fraction(10, 100)] * 100
    none = "no clear difference on this set"
    assert grading.judge(even, b) == ("fits this set better", True)
    assert grading.judge([-d for d in even], b) == ("fits this set worse", True)
    assert grading.judge([Fraction(99, 1000)] * 100, b) == (none, True)
    assert grading.judge([Fraction(1, 2)] * 40 + [Fraction(0)] * 60, b) == (none, False)
    assert grading.judge([Fraction(1, 2)] * 40 + [Fraction(-1, 100)] * 60, b) == (none, False)
    assert grading.judge([Fraction(0)] * 100, b) == (none, False)
    assert grading.largest_branches(["z", "a", "a", "z", "m"]) == ["a", "z", "m"]


def test_random_filing_gives_every_rule_a_blind_picks_score(tmp_path):
    right, blind, n = {}, 0, 0
    for seed in range(4):
        w = random_world(seed, 2000)
        (tmp_path / "graph").write_bytes(w["graph"])
        (tmp_path / "counts").write_bytes(w["counts"])
        roster, answers, _ = pool.build(pool.read_export(w["groups"]), pool.Graph(tmp_path / "graph", tmp_path / "counts"))
        for k, f in {**rules.COUNTS, "meaning": rules.meaning(rules.fake)}.items():
            right[k] = right.get(k, 0) + float(sum(grading.credit(f(r), r, answers[r["id"]]["main"]) for r in roster))
        blind += sum(1 / len(r["candidates"]) for r in roster)
        n += len(roster)
    assert n > 1500 and all(abs(v - blind) / n < 0.05 for v in right.values())


# ---- what is published ---------------------------------------------------------------------------------------------

def test_only_totals_of_the_whole_set_are_published():
    """Two sets with the same totals and very different small groups publish the same thing."""
    desc, kids, mean = [1] * 30 + [0] * 30, [1, 1, 0] * 20, [1, 0] * 30
    spread = ["p", "q", "r", "s", "t", "u"] * 10
    one, seen = graded(desc, kids, mean, spread)
    for seed in range(20):
        order = random.Random(seed).sample(range(60), 60)
        two, other = graded(*([v[i] for i in order] for v in (desc, kids, mean)), spread, year=str(2000 + seed))
        assert other != seen
        for k in two:                           # only the yes or no on the largest branches may move
            if k != "comparisons":
                assert two[k] == one[k]
        for k, c in two["comparisons"].items():
            assert set(c) == {"lead, points", "wording", "same side without each of the three largest branches"}
            assert c["lead, points"] == one["comparisons"][k]["lead, points"]


def test_the_second_view_gates_the_wording_and_shows_nothing_else():
    """Whatever the second view holds, only its direction and the wording that depends on it can move."""
    better, same = "fits this set better", "same side without each of the three largest branches"
    main, _ = graded([1] * 40 + [0] * 20, [0] * 60, [1, 0] * 30, ["p", "q", "r", "s"] * 15)
    k = "descendants against children"
    assert main["comparisons"][k]["wording"] == better
    seen = set()
    for seed in range(60):
        r = random.Random(seed)
        n, p = r.randint(20, 50), r.random()
        second, _ = graded(*([int(r.random() < q) for _ in range(n)] for q in (p, r.random(), r.random())))
        out = grading.gate(main, second)
        assert {a: b for a, b in out.items() if a != "comparisons"} == {a: b for a, b in main.items() if a != "comparisons"}
        for name, c in out["comparisons"].items():
            before, lead = main["comparisons"][name], second["comparisons"][name]["lead, points"]
            agrees = before["lead, points"] * lead > 0
            assert c == {"lead, points": before["lead, points"], same: before[same],
                         "wording": before["wording"] if agrees else grading.NO_DIFFERENCE,
                         "second view": "same direction" if agrees else "not the same direction"}
            seen.add((name, agrees))
    assert {(k, True), (k, False)} <= seen
    none = grading.gate(main, None)["comparisons"]
    assert all(c["wording"] == grading.NO_DIFFERENCE and c["second view"] == "too few folders" for c in none.values())
    level, _ = graded([1, 0], [0, 1], [1, 1])
    assert grading.gate(main, level)["comparisons"][k]["wording"] == grading.NO_DIFFERENCE


# ---- the three steps -----------------------------------------------------------------------------------------------

INSIDE = "9000000"


@pytest.fixture
def ready(tmp_path):
    for k, data in random_world(7).items():
        (tmp_path / k).write_bytes(data)
    (tmp_path / "expect.json").write_text("{}")
    return tmp_path


def inputs(t, **other):
    files = {**{k: t / k for k in run.INPUTS}, "expect": t / "expect.json", **other}
    return ["--inside", INSIDE, "--made-up"] + [v for k, f in files.items() if f for v in (f"--{k}", str(f))]


def freeze(t, private="private", manifest="manifest.json", **other):
    run.main(["freeze", *inputs(t, **other), "--private", str(t / private), "--manifest", str(t / manifest)])


def score(t, private="private", out="result.json", manifest="manifest.json", approved=None):
    approved = approved or run.sha((t / manifest).read_bytes())
    run.main(["score", "--made-up", "--private", str(t / private), "--manifest", str(t / manifest),
              "--manifest-sha256", approved, "--out", str(t / out)])


def refused(call, *args, match, **kw):
    with pytest.raises(SystemExit, match=match):
        call(*args, **kw)


def test_freeze_then_score_once(ready, capsys):
    run.main(["structure", *inputs(ready)])
    freeze(ready)
    score(ready)
    out = capsys.readouterr()
    public = (ready / "result.json").read_text() + (ready / "manifest.json").read_text() + out.out + out.err
    e = pool.read_export((ready / "groups").read_bytes())
    names = set(e.stands_for.values())
    assert names and not any(x in public for x in e.privacy) and not any(n in public for n in names)
    assert "Secret" not in public
    got = json.loads((ready / "result.json").read_text())
    assert set(got) == run.PUBLIC and not {run.HOMES, run.OLD} & set(got)
    assert all(c["second view"] in ("same direction", "not the same direction") for c in got["comparisons"].values())
    details = json.loads((ready / "private/details.json").read_text())
    assert set(details) == {run.MAIN, run.HOMES, run.OLD}
    assert got["folders"] == details[run.MAIN]["totals"]["folders"] > details[run.HOMES]["totals"]["folders"]
    assert {p.name for p in (ready / "private").iterdir()} == run.FROZEN | {"SCORED", "picks.json", "details.json"}
    assert all(p.stat().st_mode & 0o077 == 0 for p in [ready / "private", *(ready / "private").iterdir()])
    refused(score, ready, out="second.json", match="already scored once")
    refused(freeze, ready, manifest="second.json", match="exists already")


def test_a_small_second_view_leaves_no_wording(ready, monkeypatch):
    monkeypatch.setattr(run, "SCORED_IF", 1000)
    freeze(ready)
    score(ready)
    got = json.loads((ready / "result.json").read_text())["comparisons"].values()
    assert {(c["second view"], c["wording"]) for c in got} == {("too few folders", grading.NO_DIFFERENCE)}


def test_nothing_else_can_be_published(ready, monkeypatch):
    """The step that writes the result refuses a total of another view, were one to slip in."""
    freeze(ready)
    gate = grading.gate
    monkeypatch.setattr(grading, "gate", lambda main, second: {**gate(main, second), run.HOMES: second})
    refused(score, ready, match="isn't published")
    assert not (ready / "result.json").exists()


def test_the_plans_totals_have_to_match(ready):
    want = {run.MAIN: {"counts": {"pairs": 1}}, "graph": {"links": 2}}
    (ready / "expect.json").write_text(json.dumps(want))
    refused(run.main, ["structure", *inputs(ready)], match="pairs: [0-9]+, and the plan says 1")
    refused(freeze, ready, match="links: [0-9]+, and the plan says 2")
    assert not (ready / "private").exists()
    assert run.off({"a": {"b": 1}}, {"a": {"b": 1, "c": 5}}) == []
    assert run.off({"a": {"b": 1}}, {}) != [] and run.off({"a": 1}, {"a": {"b": 1}}) != []


def test_the_old_account_shares_no_category_with_the_newer_one(ready):
    freeze(ready)
    roster = json.loads((ready / "private/roster.json").read_text())
    one, two = ({r["id"] for r in roster[k]} for k in (run.MAIN, run.OLD))
    assert one and two and not one & two and {r["id"] for r in roster[run.HOMES]} <= one


@pytest.mark.parametrize("name,old,new", [
    ("roster.json", '"order":0', '"order":9'), ("answers.json", '"year":"2025"', '"year":"2024"'),
    ("freeze.json", '"before":"2026', '"before":"2027')])
def test_a_change_after_the_freeze_stops_the_score(ready, name, old, new):
    freeze(ready)
    p = ready / "private" / name
    assert old in p.read_text()
    p.write_text(p.read_text().replace(old, new))
    refused(score, ready, match="changed since the freeze")
    assert not (ready / "private" / "SCORED").exists() and not (ready / "result.json").exists()


def test_a_change_of_code_or_plan_stops_the_score(ready, monkeypatch):
    freeze(ready)
    (ready / "plan.md").write_text("another plan")
    monkeypatch.setattr(run, "PLAN", ready / "plan.md")
    refused(score, ready, match="changed since the freeze: plan")


def test_an_empty_set_is_not_frozen(ready):
    (ready / "empty").write_text(MadeUp().text())
    args = ["freeze", *inputs(ready, groups=ready / "empty"), "--private", str(ready / "private"), "--manifest",
            str(ready / "manifest.json")]
    args[args.index(INSIDE)] = run.MADE_UP
    refused(run.main, args, match="no folder is left")
    assert not (ready / "private").exists()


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
        if isinstance(got, dict) and any("main" in str(v)[:200] and isinstance(v, dict) for v in got.values()):
            seen.append({p.name for p in (ready / "private").iterdir()})
        return got
    monkeypatch.setattr(run.json, "loads", watch)
    score(ready)
    assert seen == [run.FROZEN | {"SCORED", "picks.json"}]


def test_nothing_is_overwritten(ready):
    export = (ready / "groups").read_bytes()
    refused(freeze, ready, manifest="groups", match="nothing is overwritten")
    refused(freeze, ready, manifest="private/manifest.json", match="can't go in the private folder")
    assert not (ready / "private").exists() and (ready / "groups").read_bytes() == export
    freeze(ready)
    for out, why in (("groups", "overwritten"), ("manifest.json", "overwritten"),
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
    def structure(made_up=True, **other):
        run.main(["structure", *(v for v in inputs(ready, **other) if made_up or v != "--made-up")])
    refused(structure, False, expect=None, match="made-up account only")
    refused(structure, expect=None, match="--expect goes with --made-up")
    for k in ("groups", "old"):
        text = (ready / k).read_text().replace(run.MADE_UP, "https://www.pearltrees.com/someone")
        (ready / f"real-{k}").write_text(text)
        refused(structure, **{k: ready / f"real-{k}"}, match="made-up account only")
    real = {k: ready / f"real-{k}" for k in ("groups", "old")}
    refused(structure, False, **real, match="--expect goes with --made-up")
    refused(structure, False, expect=None, **real, match="isn't the one in the plan")
