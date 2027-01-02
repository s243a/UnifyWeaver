"""Tests of the direction layer, the intro reader, the table and the screen, on made-up names and a stand-in encoder."""
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "pearltrees_parent_rules")]
import direction as dr  # noqa: E402
import direction_pairs as dp  # noqa: E402
import feature_table as ft  # noqa: E402
import intros  # noqa: E402
import meaning_gate as gate  # noqa: E402
import meaning_table as mt  # noqa: E402
import parent_rules as rules  # noqa: E402
import pins  # noqa: E402
import public_examples as pe  # noqa: E402
import softmax as sm  # noqa: E402
import summaries  # noqa: E402
from test_summaries import log as clean_log  # noqa: E402

# ---- pairs ---------------------------------------------------------------------------------------------------


def tree(depth=5, wide=3):
    """A tree of names like T.a.c.b, each below the name without its last letter."""
    up, level = {}, ["T"]
    for _ in range(depth):
        below = [f"{t}.{'abcdefgh'[i]}" for t in level for i in range(wide)]
        up.update({b: [b.rsplit(".", 1)[0]] for b in below})
        level = below
    return up


def test_pairs_say_what_they_are():
    up = tree()
    held = {"T.a", "T.b.b"}
    rows = dp.pairs(up, held)
    assert rows == dp.pairs(dict(reversed(up.items())), held) and {r["kind"] for r in rows} == set(dp.KINDS)
    for r in rows:
        c, o, k = r["child"], r["other"], r["kind"]
        assert not {c, o} & held and dp.side(c) == dp.side(o) and c != o
        if k in dr.STEPS:
            assert c.startswith(o + ".") and c.count(".") - o.count(".") == dr.STEPS[k]
        elif k == "sibling":
            assert c.rsplit(".", 1)[0] == o.rsplit(".", 1)[0] == r["group"]
        else:
            assert not c.startswith(o + ".") and not o.startswith(c + ".")
        assert r["group"] == c.rsplit(".", 1)[0]
    assert len({(r["child"], r["kind"]) for r in rows}) == len(rows)


def test_a_loop_gives_no_pair(monkeypatch):
    monkeypatch.setattr(dp, "side", lambda _n: "fit")
    rows = dp.pairs({"A": ["B"], "B": ["C"], "C": ["A"], "D": ["A"], "E": ["D", "Hidden categories", "E"], "Z": ["Y"]}, ())
    assert {(r["child"], r["other"]) for r in rows if r["kind"] in dr.STEPS} >= {("D", "A"), ("E", "D"), ("E", "A"), ("Z", "Y")}
    assert not any({r["child"], r["other"]} <= {"A", "B", "C"} for r in rows) and not any("Hidden" in r["other"] for r in rows)


def test_the_real_pairs_leave_out_every_public_example():
    rows, held = dp.build(), {t for r in pe.build() for t in [r["category"], *r["candidates"]]}
    both = [{dp.family(r[k]) for r in rows if dp.side(r["child"]) == s for k in ("child", "other")} for s in ("fit", "test")]
    assert len(held) == 1083 and not {dp.family(h) for h in held} & (both[0] | both[1]) and not both[0] & both[1]
    got = dp.totals(rows)
    assert [got[s][k]["pairs"] for s in ("fit", "test") for k in ("parent", "sibling")] == [6345, 5197, 1371, 885]


def test_families():
    assert {dp.family(n) for n in ("1950s_in_robotics", "1960s in Robotics", "21st in robotics")} == {"# in robotics"}
    assert dp.family("May_1968_events") == dp.family("June 1970 events") and dp.family("Mayors") == "mayors"
    assert dp.family("Caf\u00e9s") == dp.family("Cafe\u0301s") != dp.family("Cafes")


def test_far_links_count(monkeypatch):
    """A loop of six, and a category seven steps up: both are longer than the four steps that are learned."""
    monkeypatch.setattr(dp, "side", lambda _n: "fit")
    loop = {c: [d] for c, d in zip("ABCDEF", "BCDEFA")}
    assert not any({r["child"], r["other"]} <= set("ABCDEF") for r in dp.pairs({**loop, "X": ["A"]}, ()))
    line = {c: [d] for c, d in zip("GHIJKLM", "HIJKLMN")}
    assert not [r for r in dp.pairs(line, ()) if r["kind"] in ("sibling", "unrelated")]
    assert not any(r["kind"] == "sibling" for r in dp.pairs({**line, "G": ["H", "N"], "M": ["N"]}, ()) if r["group"] == "N")
    assert not any(r["kind"] == "parent" for r in dp.pairs({"Kites": ["kites"]}, ()))

# ---- the layer -----------------------------------------------------------------------------------------------


def world(seed=0, groups=60, dim=24, level=True):
    """Names as vectors: a shared topic, and one number that says how broad a name is unless `level` is off."""
    rng, rows, q, pairs = np.random.default_rng(seed), {}, [], []

    def name(n, topic, broad):
        v = topic + 0.25 * rng.normal(size=dim)
        v[0] = broad if level else 0
        rows[n] = len(q)
        q.append(v / np.linalg.norm(v))
    for g in range(groups):
        topic, hers = rng.normal(size=dim), "".join("abcdefghij"[int(i)] for i in str(g))       # letters, as numbers make no family
        for k, b in (("parent", 1), ("2 up", 2), ("3 up", 3), ("4 up", 4)):
            name(f"{hers} {k}", topic + 0.5 * b * rng.normal(size=dim), b)
        name(f"{hers} unrelated", rng.normal(size=dim), rng.integers(0, 5))
        for c in range(4):
            name(f"{hers} child {'wxyz'[c]}", topic, 0)
            name(f"{hers} twin {'wxyz'[c]}", topic, 0)
            pairs += [{"child": f"{hers} child {'wxyz'[c]}", "other": f"{hers} {'twin ' + 'wxyz'[c] if k == 'sibling' else k}", "kind": k,
                       "group": f"{hers} parent"}
                      for k in dp.KINDS]
    q = np.array(q)
    return pairs, rows, q, q


def test_the_drift_comes_from_the_distances():
    assert dr.drift([0.1, 0.2], [0.2, 0.4]) == pytest.approx(0.5)
    assert [dr.target(k, 0.5) for k in dp.KINDS] == [1, 0.5, 0.25, 0.125, 0, 0]
    for far in ([0.1], [0.3]):
        with pytest.raises(ValueError, match="closer"):
            dr.drift([0.3], far)


def test_the_layer_finds_direction_on_new_names():
    fit, rows, q, p = world()
    layer, gamma, miss = mt.learn(fit, rows, q, p)
    new, rows, q, p = world(seed=1)
    a, b = [rows[r["child"]] for r in new], [rows[r["other"]] for r in new]
    assert np.allclose(layer.score(q, p, a, b), -layer.score(q, p, b, a)) and 0 < gamma < 1
    assert layer.lam in dr.LAMBDAS and miss["loss"][str(layer.lam)] == min(miss["loss"].values())
    assert miss["pairs"] > 0 < miss["pairs held back"] and miss["pairs"] + miss["pairs held back"] < len(fit) and miss["gamma"] != gamma
    got = mt.test(new, layer, gamma, rows, q, p)
    assert got["upwards is scored above downwards"]["parent"]["percent"] > 90
    assert got["the same by plain closeness"]["parent"]["percent"] == 50            # the two roles are the same vector here
    assert got["the parent is scored above a sibling"]["direction"]["percent"] > 85
    kinds = got["by kind"]
    assert abs(kinds["sibling"]["mean direction"]) < 0.1 < kinds["4 up"]["mean direction"] and kinds["parent"]["mean direction"] > 0.3
    assert kinds["parent"]["distance by the drift"] < kinds["2 up"]["distance by the drift"] < kinds["unrelated"]["mean distance"]


def test_a_penalty_needs_rows_held_back():
    with pytest.raises(ValueError, match="held back"):
        dr.choose(np.ones((2, 1)), np.ones(2), np.ones((0, 1)), np.ones(0))


def test_the_layer_finds_nothing_where_there_is_nothing():
    fit, rows, q, p = world(level=False)
    layer, gamma, _miss = mt.learn(fit, rows, q, p)
    new, rows, q, p = world(seed=1, level=False)
    low, high = mt.test(new, layer, gamma, rows, q, p)["upwards is scored above downwards"]["parent"]["95% interval"]
    assert low < 50 < high


def test_the_fit_is_the_lowest_point():
    rng = np.random.default_rng(3)
    x, d = rng.normal(size=(80, 5)) * [1, 1e-3, 1, 1, 1], np.sign(rng.normal(size=80)) * 0.7
    m = dr.fit(x, d, 0.01)
    best = dr.loss(x / m.scale, d, m.w, 0.01)
    assert all(dr.loss(x / m.scale, d, m.w + e, 0.01) > best for e in 1e-3 * np.vstack([np.eye(5), -np.eye(5)]))


def test_loops_lose_their_weakest_link():
    links = [("a", "b"), ("b", "c"), ("c", "a"), ("x", "a"), ("c", "top"), ("d", "e"), ("e", "d")]
    score = {("a", "b"): 2, ("b", "c"): 1, ("c", "a"): -1, ("x", "a"): -5, ("c", "top"): -5, ("d", "e"): 1, ("e", "d"): 1}
    keep, cut = dr.acyclic(links, score)
    assert sorted(cut) == [("c", "a"), ("e", "d")] and sorted(keep + cut) == sorted(links)
    assert dr.acyclic(reversed(links), score)[1] == cut and dr.acyclic([("a", "a")], {("a", "a"): 9}) == ([], [("a", "a")])

# ---- intros --------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("text, want", [
    ("{{Cat main|Kite}}", "Kite"), ("{{catmain}}", "Kites"), ("x {{Category main article|Kite (toy)|Wind}} y", "Kite (toy)"),
    ("{{cat_main|article=x|[[Kite flying]]}}", "Kite flying"), ("{{Main article for category|Kite#Use}}", "Kite"), ("{{Main|Kite}}", None), ("", None)])
def test_the_main_article(text, want):
    assert intros.main_article(text, "Kites") == want


def test_only_two_paragraphs_are_kept():
    assert intros.shorten("One  two\n\n three.\nfour") == "One two three."
    assert len(intros.shorten("word " * 500).split()) == intros.WORDS and intros.shorten(" \n") == ""


PAGES = {"Kite": ("A kite is a toy.\nIt flies.\nMore.", 7), "Wind": ("May mean several things.", 8), "Rope": ("Rope is strong.", 9)}
SOURCE = {"Category:Kites": "{{Cat main|Kite}}", "Category:Winds": "{{Cat main|Wind}}"}


def wikipedia(params):
    """Answers in two parts, with a redirect from Ropes to Rope, and Wind as a page that lists meanings."""
    titles, pages = params["titles"].split("|"), []
    assert len(titles) <= (50 if titles[0].startswith("Category:") else 20) and params["redirects"] == 1
    if titles[0].startswith("Category:"):
        there = lambda t: {"pageid": 3, "revisions": [{"revid": 4, "slots": {"main": {"content": SOURCE.get(t, "")}}}]}
        return {"query": {"pages": [{"title": t, "ns": 14, **({"missing": True} if t == "Category:Gone" else there(t))} for t in titles]}}
    for t in titles:
        t = {"Ropes": "Rope"}.get(t, t)
        if t not in PAGES:
            pages.append({"title": t, "ns": 0, "missing": True})
        elif "part" in params:
            pages.append({"title": t, "ns": 0, "extract": PAGES[t][0]})
        else:
            pages.append({"title": t, "ns": 0, "pageid": 5, "revisions": [{"revid": PAGES[t][1]}],
                          **({"pageprops": {"disambiguation": ""}} if t == "Wind" else {})})
    return {"query": {"redirects": [{"from": "Ropes", "to": "Rope"}] if "Ropes" in titles else [], "pages": pages},
            **({} if "part" in params else {"continue": {"part": 2}})}


def test_reading_the_articles():
    cats = ["Gone", "Kites", "Ropes", "Winds"]
    lines = intros.collect(cats, wikipedia)
    intros.check(lines, cats)
    got = {r["category"]: [r[k] for k in ("how", "asked", "page", "version", "text", "category version", "why")] for r in lines}
    assert got == {"Gone": [None, None, None, None, "", None, "same name: no such article"],
                   "Kites": ["main", "Kite", "Kite", 7, "A kite is a toy. It flies.", 4, None],
                   "Ropes": ["same name", "Ropes", "Rope", 9, "Rope is strong.", 4, None],
                   "Winds": [None, None, None, None, "", 4, "main: a list of meanings; same name: no such article"]}


def spoiled(how):
    """Wikipedia's answer with one thing wrong."""
    def get(params):
        got = wikipedia(params)
        pages = got["query"]["pages"]
        if how == "no pages":
            return {}
        if how == "one short":
            pages.pop()
        if how == "endless":
            got["continue"] = {"x": 1}
        for p in pages:
            p.pop({"no version": "revisions", "no lines": "extract"}.get(how), None)
        return got
    return get


@pytest.mark.parametrize("how, match", [("no pages", "without pages"), ("one short", "title is missing"), ("endless", "come to an end"),
                                        ("no version", "without a version"), ("no lines", "without its first lines")])
def test_a_broken_answer_is_no_missing_article(how, match):
    with pytest.raises(SystemExit, match=match):
        intros.collect(["Kites", "Ropes"], spoiled(how))


@pytest.mark.parametrize("i, change", [(0, {"text": "x"}), (0, {"why": None}), (1, {"text": ""}), (1, {"text": "a " * 151}), (1, {"version": None}),
                                       (1, {"more": 1}), (1, {"category": "Q"})])
def test_intros_that_are_not_whole_are_refused(i, change):
    lines = intros.collect(["Gone", "Kites"], wikipedia)
    lines[i].update(change)
    with pytest.raises(SystemExit, match="aren't whole"):
        intros.check(lines, ["Gone", "Kites"])


def test_the_text_stays_out_of_the_repository(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(intros, "names", lambda _r: ["Kites", "Ropes"])
    with pytest.raises(SystemExit, match="repository"):
        intros.main(["--out", str(HERE / "x")], get=lambda _p: pytest.fail("it asked"))
    intros.main(["--out", str(tmp_path / "x")], get=wikipedia)
    receipt, data = (tmp_path / "x/receipt.json").read_text(), (tmp_path / "x/intros.jsonl").read_bytes()
    assert "toy" not in receipt + capsys.readouterr().out and json.loads(receipt)["intros"] == hashlib.sha256(data).hexdigest()
    assert json.loads(receipt)["pages"][1]["text, sha256"] == hashlib.sha256(b"Rope is strong.").hexdigest()
    assert [(tmp_path / "x" / n).stat().st_mode & 0o77 for n in ("", "intros.jsonl", "receipt.json")] == [0, 0, 0]
    with pytest.raises(FileExistsError):
        intros.main(["--out", str(tmp_path / "x")], get=wikipedia)


def test_only_the_fit_side_is_used():
    data = pins.TABLE.read_bytes()
    rows = intros.fit_side(data)
    assert len(rows) == 302 and len(intros.names(rows)) == 754 and data.count(b'"side": "test"') == 139
    with pytest.raises(SystemExit, match="isn't the public table"):
        intros.fit_side(data + b" ")

# ---- the table and the screen --------------------------------------------------------------------------------


def small():
    """Two examples, with names and distances as the stand-in encoder gives them."""
    rows = [{"category": "Red_kites", "group": "g", "side": "fit", "candidates": [{"name": "Kites"}, {"name": "Red_things"}]},
            {"category": "Long_ropes", "group": "h", "side": "fit", "candidates": [{"name": "Ropes"}, {"name": "Long_things"}]}]
    at, q, p = mt.vectors([t for r in rows for t in [r["category"], *(c["name"] for c in r["candidates"])]], rules.fake)
    for r in rows:
        for i, c in enumerate(r["candidates"]):
            c.update(below=5 + i, children=3, kept=i == 0, distance=round(1 - float(q[at[r["category"]]] @ p[at[c["name"]]]), 6))
    return rows


@pytest.fixture
def ready(tmp_path, monkeypatch):
    """The table step with two examples, the tree's pairs and the stand-in encoder, in a folder of its own."""
    rows, pairs = small(), dp.pairs(tree(), ())
    for name in ("STARTED", "LAYER", "TABLE", "RECEIPT"):
        monkeypatch.setattr(mt, name, tmp_path / name)
    for name in ("STARTED", "RESULT"):
        monkeypatch.setattr(gate, name, tmp_path / f"gate {name}")
    monkeypatch.setattr(intros, "fit_side", lambda _d: rows)
    monkeypatch.setattr(dp, "build", lambda: pairs)
    monkeypatch.setattr(mt.dr, "drift", lambda *_a: 0.5)
    monkeypatch.setattr(mt, "packages", lambda: {"python": "3"})
    monkeypatch.setattr(ft, "packages", lambda: {"python": "3"})
    monkeypatch.setattr(rules, "snapshot", lambda: tmp_path)
    monkeypatch.setattr(rules, "file_hashes", lambda _f: pins.ENCODER)
    monkeypatch.setattr(rules, "e5", lambda _f: lambda t: rules.fake(t, 16))
    none = {**dict.fromkeys(intros.FIELDS), "why": "same name: no such article", "text": ""}
    kite = {"how": "main", "page": "Kite", "page number": 5, "version": 7, "why": None, "text": "A kite is a red toy."}
    lines = [{**none, **(kite if c == "Kites" else {}), "category": c} for c in intros.names(rows)]
    (tmp_path / "intros").write_bytes(ft.dump(lines))
    monkeypatch.setattr(summaries, "INTROS", hashlib.sha256(ft.dump(lines)).hexdigest())
    monkeypatch.setattr(summaries, "WORK", tmp_path / "work")

    def model(text):
        names = re.findall(r"^(\d+)\. (.+)$", text, re.M)
        return 0, clean_log("\n".join(f"{i}. {'Strong toy cords.' if n == 'Ropes' else 'unclear'}" for i, n in names) or "ready", text)
    plan = summaries.digest(summaries.plan(lines, rows)[1])
    summaries.main(["write", "--intros", str(tmp_path / "intros"), "--plan-sha256", plan], ask_model=model)
    writer = hashlib.sha256((tmp_path / "work/receipt.json").read_bytes()).hexdigest()
    return rows, lambda want=writer: mt.main(["--intros", str(tmp_path / "intros"), "--writer-sha256", want])


def test_the_table_is_made_once_even_after_a_crash(ready, monkeypatch, capsys):
    _rows, run = ready
    with pytest.raises(SystemExit, match="was approved"):
        run("0" * 64)
    good, seen = rules.e5, []

    def dies(text):
        assert mt.STARTED.exists()
        seen.append(text)
        if len(seen) == 2:
            raise MemoryError
        return rules.fake(text, 16)
    monkeypatch.setattr(ft, "packages", lambda: {})
    with pytest.raises(SystemExit, match="other packages"):
        run()
    monkeypatch.setattr(ft, "packages", lambda: {"python": "3"})
    assert not mt.STARTED.exists()
    monkeypatch.setattr(rules, "e5", lambda _f: dies)
    with pytest.raises(MemoryError):
        run()
    monkeypatch.setattr(rules, "e5", good)
    with pytest.raises(SystemExit, match="no second try"):
        run()
    mt.STARTED.unlink()
    run()
    wrote = [f.read_text() for f in (mt.STARTED, mt.LAYER, mt.TABLE, mt.RECEIPT)]
    assert not any("toy" in t for t in wrote) and "toy" not in capsys.readouterr().out
    made, receipt = json.loads(wrote[1]), json.loads(wrote[3])
    assert len(made["w"]) == 48 and receipt["bound to"] == json.loads(wrote[0]) and [receipt[f"parents by {k}"] for k in mt.ORIGINS] == [1, 1, 2]
    far = {c["name"]: (c["origin"], c["article distance"] == c["content distance"]) for v in wrote[2].splitlines() for c in json.loads(v)["candidates"]}
    assert far == {"Kites": ("Wikipedia", True), "Ropes": ("model", False), "Red_things": ("name", True), "Long_things": ("name", True)}


def parts():
    return [json.loads(v) for v in mt.TABLE.read_text().splitlines()], json.loads(mt.RECEIPT.read_text()), json.loads(mt.STARTED.read_text())


def test_a_changed_table_is_refused(ready, monkeypatch):
    rows, run = ready
    monkeypatch.setattr(rules, "e5", lambda _f: rules.fake)
    run()
    lines, receipt, mark = parts()
    assert gate.checked(rows, lines, receipt, mark) == lines
    again = lambda ls: {**receipt, **mt.totals(ls), "table": hashlib.sha256(ft.dump(ls)).hexdigest()}
    for change in ({"direction": float("nan")}, {"direction": 1}, {"content distance": 2.5}, {"content distance": 0.9},
                   {"article distance": 0.9}, {"origin": "me"}, {"origin": "name"}, {"name": "Q"}, {"more": 1}):
        other = json.loads(json.dumps(lines))
        other[0]["candidates"][0].update(change)
        with pytest.raises(SystemExit, match="isn't the expected one"):
            gate.checked(rows, other, again(other), mark)
    other = json.loads(json.dumps(lines))
    other[1]["candidates"][0]["origin"] = "name"                    # then its distance has to be that of the names
    with pytest.raises(SystemExit, match="without any text"):
        gate.checked(rows, other, again(other), mark)
    for k in ("table", "parents", "examples", "parents by model"):
        with pytest.raises(SystemExit, match="isn't the expected one"):
            gate.checked(rows, lines, {**receipt, k: 99}, mark)
    for k in mark:
        if k != "names":
            with pytest.raises(SystemExit, match="isn't the expected one"):
                gate.checked(rows, lines, {**receipt, "bound to": {**mark, k: 0}}, {**mark, k: 0})
    with pytest.raises(SystemExit, match="the mark"):
        gate.checked(rows, lines, receipt, {**mark, "texts": "0"})


def planted(direction, content, n=160, groups=40, seed=5):
    """Examples where the answer follows one of the new features, both or none."""
    rng, rows, lines = np.random.default_rng(seed), [], []
    for i in range(n):
        k = 3
        far, up, near = rng.normal(0.15, 0.03, k), rng.normal(size=k), rng.normal(0.15, 0.03, k)
        z = direction * up - content * (near - 0.15) / 0.03 + rng.gumbel(size=k)
        cells = [{"name": str(j), "below": int(rng.integers(1, 99)), "children": int(rng.integers(1, 30)), "distance": float(far[j]), "kept": bool(j == z.argmax())}
                 for j in range(k)]
        rows.append({"category": str(i), "group": str(i % groups), "candidates": cells})
        lines.append({"category": str(i), "origin": "Wikipedia", "candidates": [
            {"name": str(j), "direction": float(up[j]), "article distance": float(near[j] if j or i % 2 == 0 else far[j]), "content distance": float(near[j]),
             "origin": "Wikipedia" if j or i % 2 == 0 else "model"} for j in range(k)]})
    return rows, lines


@pytest.mark.parametrize("direction, content", [(0, 0), (1.5, 0), (0, 1.5)])
def test_the_screen_finds_what_is_there(direction, content):
    got = gate.report(*planted(direction, content))
    assert (got["with direction"]["goes on"], got["with content and origin"]["goes on"]) == (direction > 0, content > 0)
    assert [v["examples"] for v in got["change with content and origin"].values()] == [80, 80]


def test_too_few_groups_never_pass():
    assert not gate.report(*planted(2, 0, groups=6))["with direction"]["goes on"]


def test_the_interval_is_wider_for_two_questions():
    lead, groups = list(np.random.default_rng(0).normal(size=90)), [str(i % 30) for i in range(90)]
    (a, b), (c, d) = gate.interval(lead, groups), sm.interval(lead, groups)
    assert a < c < d < b


def test_the_screen_runs_once_on_the_approved_table(ready, monkeypatch, capsys):
    rows, run = ready
    monkeypatch.setattr(rules, "e5", lambda _f: rules.fake)
    run()
    rows2, lines = planted(1, 1, n=60, groups=20)
    monkeypatch.setattr(intros, "fit_side", lambda _d: rows2)
    _l, receipt, _m = parts()
    data = ft.dump(lines)
    mt.TABLE.write_bytes(data)
    mt.RECEIPT.write_text(json.dumps({**receipt, **mt.totals(lines), "table": hashlib.sha256(data).hexdigest()}))
    one, two = [hashlib.sha256(f.read_bytes()).hexdigest() for f in (mt.TABLE, mt.RECEIPT)]
    go = lambda a=one, b=two: gate.main(["--table-sha256", a, "--receipt-sha256", b])
    for wrong in (("0" * 64, two), (one, "0" * 64)):
        with pytest.raises(SystemExit, match="was approved"):
            go(*wrong)
    assert not gate.STARTED.exists()
    with monkeypatch.context() as m:                                # it dies at the second fit
        fit, seen = sm.fit, []

        def dies(*args):
            assert gate.STARTED.exists()
            seen.append(1)
            if len(seen) == 2:
                raise MemoryError
            return fit(*args)
        m.setattr(sm, "fit", dies)
        with pytest.raises(MemoryError):
            go()
    with pytest.raises(SystemExit, match="no second try"):
        go()
    gate.STARTED.unlink()
    go()
    assert json.loads(gate.RESULT.read_text())["bound to"] == json.loads(json.dumps(json.loads(gate.STARTED.read_text())))
