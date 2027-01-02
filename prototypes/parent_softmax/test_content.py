"""Checks of the content feature on made-up graphs: python3 -m pytest -q prototypes/parent_softmax"""
import hashlib
import json
import random
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "pearltrees_parent_rules")]
import category_pool as pool  # noqa: E402
import content as ct  # noqa: E402
import content_gate as gate  # noqa: E402
import content_table as table  # noqa: E402
import feature_table as ft  # noqa: E402
import parent_rules as rules  # noqa: E402
import pins  # noqa: E402
import softmax as sm  # noqa: E402
from made_up_export import graph_files  # noqa: E402


def graph(tmp_path, links):
    tsv, counts = graph_files(links)
    (tmp_path / "g").write_bytes(tsv)
    (tmp_path / "c").write_bytes(counts)
    return pool.Graph(tmp_path / "g", tmp_path / "c")


def chosen(tmp_path, links, category="C", parents=("P", "Q")):
    g = graph(tmp_path, links)
    return [names for names, _n in ct.rosters(ct.Down(g), g.number[category], [g.number[p] for p in parents])]


BASE = [("C", "P"), ("C", "Q"), ("Tents", "P"), ("Kites", "P"), ("Drums", "Q"), ("Flutes", "Q")]


def test_the_parents_other_subcategories(tmp_path):
    p, q = chosen(tmp_path, BASE)
    assert sorted(p) == ["Kites", "Tents"] and sorted(q) == ["Drums", "Flutes"]


@pytest.mark.parametrize("more", [
    [("Zither", "C"), ("Zither", "Q")],                                                 # a child of C also sits in the other parent
    [("Lute", "C"), ("Zither", "Lute"), ("Zither", "Q")],                               # and further down
    [("Lute", "C"), ("Zither", "Lute"), ("Lute", "Zither"), ("Zither", "Q")],           # inside a loop
    [("Zither", "C"), ("zither", "Q"), ("zither", "Other")],                            # the same name again, as another category
    [("Container categories", "Q"), ("Articles without sources", "P"), ("Q", "Q")]])    # labels, and a link to itself
def test_nothing_of_the_category_moves_any_parent(tmp_path, more):
    """A word found nowhere else is planted below the category, under the alternative parent. Names and values stay."""
    links = BASE + more
    assert chosen(tmp_path, links) == chosen(tmp_path, BASE)
    g = graph(tmp_path, links)
    e, heard = ct.Encoder(lambda t: rules.fake(t)), set()
    values = [ct.distance(e, "C", names, 0.5) for names, _n in ct.rosters(ct.Down(g), g.number["C"], [g.number["P"], g.number["Q"]])]
    heard |= set(e.seen)
    assert not any("ither" in t or "ategories" in t for t in heard)
    e = ct.Encoder(rules.fake)
    assert values == [ct.distance(e, "C", names, 0.5) for names in chosen(tmp_path, BASE)]


def test_a_parent_in_a_loop_with_the_category(tmp_path):
    """Then the parent's other subcategories are below the category as well, and nothing is left."""
    p, q = chosen(tmp_path, BASE + [("P", "C")])
    assert p == [] and sorted(q) == ["Drums", "Flutes"]


@pytest.mark.parametrize("n", [0, 1, 2, 64, 65, 200])
def test_how_many_names_are_used(tmp_path, n):
    names = [f"Thing {i}" for i in range(n)]
    links = [("C", "P"), ("C", "Q")] + [(x, "P") for x in names]
    g = graph(tmp_path, links)
    ((used, there), _q) = ct.rosters(ct.Down(g), g.number["C"], [g.number["P"], g.number["Q"]])
    assert there == n and len(used) == min(n, 64) and set(used) <= set(names)
    value, stood_in = ct.distance(ct.Encoder(rules.fake), "C", used, 0.123)
    assert stood_in is (n < 2) and (value == 0.123 or n >= 2)
    shuffled = links[:]
    random.Random(1).shuffle(shuffled)
    assert chosen(tmp_path, shuffled)[0] == used                        # the order of the file doesn't matter


def test_names_that_read_the_same_count_once(tmp_path):
    p, _q = chosen(tmp_path, BASE + [("tents", "P"), ("TENTS", "P")])
    assert len(p) == 2 and {x.casefold() for x in p} == {"tents", "kites"}


def test_the_mean_of_the_cosines():
    v = {"query: C": [1, 0], "passage: A": [3, 0], "passage: B": [0, 2]}
    assert ct.distance(ct.Encoder(v.get), "C", ["A", "B"], 0.9) == (0.5, False)            # a mean vector would give 0.292893


def test_under_equals_a_plain_walk(tmp_path):
    r = random.Random(3)
    links = list({(f"N{r.randrange(60)}", f"N{r.randrange(60)}") for _ in range(110)})
    links = [(a, b) for a, b in links if a != b]
    g, kids = graph(tmp_path, links), {}
    for c, p in links:
        kids.setdefault(p, set()).add(c)
    down = ct.Down(g)
    for name, i in g.number.items():
        seen, todo = {name}, [name]
        while todo:
            for c in kids.get(todo.pop(), ()):
                if c not in seen:
                    seen.add(c)
                    todo.append(c)
        assert {g.names[j] for j in np.flatnonzero(down.under(i))} == seen


# ---- the table ---------------------------------------------------------------------------------------------

def made_up(tmp_path):
    links = BASE + [("Lone", "P"), ("Lone", "Solo")]
    g = graph(tmp_path, links)
    cell = lambda n, kept: {"name": n, "below": g.below[g.number[n]], "children": g.children[g.number[n]], "distance": 0.25, "kept": kept}
    rows = [{"category": "C", "group": "C", "side": "fit", "candidates": [cell("P", True), cell("Q", False)]},
            {"category": "Lone", "group": "C", "side": "fit", "candidates": [cell("P", False), cell("Solo", True)]}]
    return g, rows


def receipt_for(lines):
    """What `content_table.py` writes for these lines."""
    bound = {"inputs": table.INPUTS, "settings": table.SETTINGS, "code": pins.code(table.CODE), "packages": table.packages(),
             "names": table.totals(lines)["names"]}
    return {**table.totals(lines), "table": hashlib.sha256(ft.dump(lines)).hexdigest(), "bound to": bound}


def test_table(tmp_path):
    g, rows = made_up(tmp_path)
    used = table.choose(rows, g)
    lines = table.table(rows, used, rules.fake)
    assert [(c["names used"], c["stood in"]) for r in lines for c in r["candidates"]] == [
        (3, False), (2, False), (3, False), (0, True)]
    assert lines[1]["candidates"][1]["content"] == 0.25 and sorted(used[0][0][0]) == ["Kites", "Lone", "Tents"]
    assert gate.checked(rows, lines, receipt_for(lines)) == [r["candidates"] for r in lines]


@pytest.mark.parametrize("change", [
    {"content": 3.0}, {"content": float("nan")}, {"names used": 65}, {"names used": 2}, {"names used": True, "names there": True},
    {"names used": -1, "names there": -1, "stood in": True, "content": 0.25}, {"stood in": True}, {"name": "Q"}, {"more": 1},
    {"names used": 0, "names there": 0, "stood in": True, "content": 0.25}])
def test_a_changed_table_is_refused(tmp_path, change):
    """Each with a receipt that was made to fit it."""
    g, rows = made_up(tmp_path)
    lines = table.table(rows, table.choose(rows, g), rules.fake)
    lines[0]["candidates"][0].update(change)
    with pytest.raises(SystemExit, match="isn't the expected one"):
        gate.checked(rows, lines, receipt_for(lines))


def test_a_changed_receipt_is_refused(tmp_path):
    g, rows = made_up(tmp_path)
    lines = table.table(rows, table.choose(rows, g), rules.fake)
    good = receipt_for(lines)
    for k, v in {"table": "0", "examples": 3, "parents": 5, "stood in": 0, "names used": 1, "names": "0"}.items():
        with pytest.raises(SystemExit, match="isn't the expected one"):
            gate.checked(rows, lines, {**good, k: v})
    for k in good["bound to"]:
        with pytest.raises(SystemExit, match="isn't the expected one"):
            gate.checked(rows, lines, {**good, "bound to": {**good["bound to"], k: {}}})
    with pytest.raises(SystemExit, match="how many examples"):
        gate.checked(rows[:1], lines, good)


def test_the_table_is_made_once_even_after_a_crash(tmp_path, monkeypatch, capsys):
    g, rows = made_up(tmp_path)
    for name in ("STARTED", "TABLE", "RECEIPT"):
        monkeypatch.setattr(table, name, tmp_path / name)
    monkeypatch.setattr(table, "fit_side", lambda _d: rows)
    monkeypatch.setattr(table.ft, "refuse_other_inputs", lambda *_a: None)
    monkeypatch.setattr(rules, "snapshot", lambda: tmp_path)
    monkeypatch.setattr(rules, "file_hashes", lambda _f: {})
    run = lambda: table.main(["--graph", str(tmp_path / "g"), "--counts", str(tmp_path / "c")])
    monkeypatch.setattr(table.ft, "packages", lambda: {"python": "3.0"})
    with pytest.raises(SystemExit, match="other packages"):
        run()
    monkeypatch.setattr(table.ft, "packages", table.packages)

    def dies_at_the_second(seen=[]):                    # one list on purpose: it counts the calls
        def encode(text):
            assert (tmp_path / "STARTED").exists()
            seen.append(text)
            if len(seen) == 2:
                raise MemoryError
            return rules.fake(text)
        return encode
    rows[0]["candidates"][0]["children"] += 1
    monkeypatch.setattr(rules, "e5", lambda _f: dies_at_the_second())
    with pytest.raises(SystemExit, match="other counts"):           # nothing was encoded, so this may be tried again
        run()
    assert not (tmp_path / "STARTED").exists()
    rows[0]["candidates"][0]["children"] -= 1
    with pytest.raises(MemoryError):
        run()
    monkeypatch.setattr(rules, "e5", lambda _f: rules.fake)
    with pytest.raises(SystemExit, match="no second try"):
        run()
    (tmp_path / "STARTED").unlink()
    run()
    receipt = json.loads((tmp_path / "RECEIPT").read_text())
    lines = [json.loads(v) for v in (tmp_path / "TABLE").read_text().splitlines()]
    assert receipt == receipt_for(lines) and json.loads((tmp_path / "STARTED").read_text()) == receipt["bound to"]
    assert gate.checked(rows, lines, receipt)


def test_only_the_fit_side_is_read():
    data = pins.TABLE.read_bytes()
    rows = table.fit_side(data)
    assert len(rows) == 302 and {r["side"] for r in rows} == {"fit"} and data.count(b'"side": "test"') == 139
    with pytest.raises(SystemExit, match="isn't the public table"):
        table.fit_side(data + b" ")


# ---- the screen --------------------------------------------------------------------------------------------

def world(useful, seed=0, n=150, groups=25):
    """Examples where Simple English keeps the parent with the nearest content, or any parent at all."""
    r, rows, cells = np.random.default_rng(seed), [], []
    for i in range(n):
        k = int(r.integers(2, 5))
        content = np.round(r.uniform(0.05, 0.3, k), 6)
        best = int(content.argmin()) if useful and r.random() < 0.85 else int(r.integers(k))
        rows.append({"category": f"c{i}", "group": f"g{i % groups}", "side": "fit", "candidates": [
            {"name": str(j), "below": int(r.integers(2, 9999)), "children": int(r.integers(2, 99)),
             "distance": float(np.round(r.uniform(0.05, 0.3), 6)), "kept": j == best} for j in range(k)]})
        cells.append([{"name": str(j), "content": float(c), "names used": 20, "names there": 20, "stood in": False, "names": str(j)}
                      for j, c in enumerate(content)])
    return rows, cells


def test_the_screen_passes_a_planted_feature_and_stops_noise():
    got = gate.report(*world(True))
    assert got["goes on"] and got["change in log loss"] < -0.1 and got["weights, all examples"][gate.NEW]["content"] < -0.5
    assert not any(gate.report(*world(False, seed))["goes on"] for seed in range(3))


def test_each_condition_can_stop_it():
    groups = [f"g{i % 20}" for i in range(100)]
    better, flat = ([0.5] * 100, [1.0] * 100), ([0.9] * 100, [1.0] * 100)
    say = lambda new, base, g=groups: gate.decide({gate.NEW: new, gate.BASE: base}, g)
    assert say(better, flat)["goes on"]
    assert not say(flat, better)["holds"]["lower mean log loss"] and not say(flat, flat)["holds"]["interval below zero"]
    assert not say((better[0], [1.0] * 99 + [0.5]), flat)["goes on"]
    few = say(better, flat, ["a", "b"] * 50)
    assert not few["holds"]["enough groups"] and not few["goes on"]


def test_each_example_is_judged_by_a_fit_without_its_group(monkeypatch):
    rows, cells = world(True, n=40, groups=8)
    ex, fit, seen = gate.examples(rows, cells), sm.fit, []
    monkeypatch.setattr(sm, "fit", lambda es, c=None, lam=sm.LAM: seen.append({e.group for e in es}) or fit(es, c, lam))
    gate.measure(ex)
    assert len(seen) == 8 * len(gate.ARMS) and all(len(s) == 7 for s in seen)


def test_the_screen_runs_once_on_the_approved_table(tmp_path, monkeypatch, capsys):
    rows, cells = world(True, n=60, groups=20)
    lines = [{"category": r["category"], "candidates": cs} for r, cs in zip(rows, cells)]
    data, receipt = ft.dump(lines), json.dumps(receipt_for(lines)).encode()
    for name in ("TABLE", "RECEIPT"):
        monkeypatch.setattr(table, name, tmp_path / name)
    for name in ("STARTED", "RESULT"):
        monkeypatch.setattr(gate, name, tmp_path / f"gate {name}")
    monkeypatch.setattr(table, "fit_side", lambda _d: rows)
    table.TABLE.write_bytes(data)
    table.RECEIPT.write_bytes(receipt)
    one, two = hashlib.sha256(data).hexdigest(), hashlib.sha256(receipt).hexdigest()
    run = lambda a=one, b=two: gate.main(["--content-sha256", a, "--receipt-sha256", b])
    for wrong in (("0" * 64, two), (one, "0" * 64)):
        with pytest.raises(SystemExit, match="was approved"):
            run(*wrong)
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
            run()
    with pytest.raises(SystemExit, match="no second try"):
        run()
    gate.STARTED.unlink()
    run()
    got = json.loads(gate.RESULT.read_text())
    assert got["bound to"] == json.loads(gate.STARTED.read_text()) and got["goes on"] in (True, False)
    with pytest.raises(SystemExit, match="no second try"):
        run()
