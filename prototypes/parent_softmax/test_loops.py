"""Tests of the loop test, on made-up names and a stand-in encoder. Nothing here scores a loop of the real list."""
import hashlib
import json
from fractions import Fraction

import numpy as np
import pytest

from test_meaning import dp, dr, ft, mt, pe, pins, rules, sm
import loop_gate as gate
import loop_table as lt
import loops


@pytest.fixture(autouse=True)
def all_unseen(monkeypatch):
    monkeypatch.setattr(dp, "side", lambda _n: "test")


def chain(*names):
    return {c: [p] for c, p in zip(names, names[1:])}


ROWS = {**chain("ant", "bee", "cow", "dog"), "fly": ["ant"], "gnu": ["cow"], "hen": ["gnu"]}


def test_a_planted_loop():
    """ant below bee below cow below dog, with things under ant and under cow."""
    rows = [r for r in loops.roster(ROWS, ()) if r["set"] == "main"]
    assert rows
    for r in rows:
        x, y = r["links"][r["added"]]
        assert r["steps"] == dp.above(ROWS, y)[x] >= 2 and x not in ROWS.get(y, [])
        assert sorted({n for link in r["links"] for n in link}) == r["members"]
        assert r["cuts"] == list(range(len(r["links"]))) and r["pool"] == "test"
    names = [n for r in rows for n in r["members"]]
    assert len(set(names)) == len(names)


def one(up, lower, upper, monkeypatch):
    """The loop that is made by putting `upper` below `lower`."""
    monkeypatch.setattr(dp, "number", lambda kind, *n: 0 if n == (lower, upper) else 1)
    return loops.roster(up, ())[0]


def test_several_ways_up(monkeypatch):
    """ant has two ways up to dog, and both pass the link from dog to elk."""
    up = {"ant": ["bee", "cow"], "bee": ["dog"], "cow": ["dog"], "dog": ["elk"]}
    r = one(up, "ant", "elk", monkeypatch)
    assert r["steps"] == 3 and len(r["links"]) == 6 and len(r["members"]) == 5
    assert [r["links"][i] for i in r["cuts"]] == [["dog", "elk"], ["elk", "ant"]]
    for i in range(len(r["links"])):
        rest = r["links"][:i] + r["links"][i + 1:]
        on = {c: [p for a, p in rest if a == c] for c in r["members"]}
        loop = any(c in dp.above(on, p) for c in on for p in on[c])
        assert loop == (i not in r["cuts"]) == (not loops.no_loop(r["members"], rest))


def test_where_only_the_added_link_would_do():
    """Two ways up with nothing in common: whatever else is cut, a loop is left. Such loops aren't in the list."""
    up = {"ant": ["bee", "cow"], "bee": ["dog"], "cow": ["dog"]}
    links = [["ant", "bee"], ["ant", "cow"], ["bee", "dog"], ["cow", "dog"], ["dog", "ant"]]
    assert loops.one_cuts({"ant", "bee", "cow", "dog"}, links) == [4]
    assert not [r for r in loops.roster(up, ()) if r["set"] == "main"]


def test_only_unseen_names_outside_real_loops(monkeypatch):
    up = {**ROWS, "ape": ["bat"], "bat": ["cat"], "cat": ["ape"], "emu": ["ape"]}
    monkeypatch.setattr(dp, "side", lambda n: "fit" if n == "bee" else "test")
    free = loops.unseen(up, {"dog"})
    assert set(free) == {"ant", "cow", "dog", "fly", "gnu", "hen", "emu"} and free["dog"] == "examples" and free["ant"] == "test"
    for r in loops.roster(up, {"dog"}):
        assert set(r["members"]) <= set(free)
        assert r["pool"] == ("mixed" if "dog" in r["members"] and len(r["members"]) > 1 else "test")


def test_counts_see_the_loop_and_not_which_link_was_added(monkeypatch):
    """ant has fly below it, cow has gnu and hen, and bee has nothing of its own."""
    r = one(ROWS, "ant", "cow", monkeypatch)
    assert r["below"] == {"ant": 1, "bee": 0, "cow": 2}
    assert dict(zip(map(tuple, r["links"]), loops.counts(r))) == {("ant", "bee"): Fraction(1, 2), ("bee", "cow"): 3, ("cow", "ant"): Fraction(2, 3)}
    assert loops.counts({**r, "added": 0}) == loops.counts(r)
    assert gate.credit(r, loops.counts(r)) == 0 and gate.credit({**r, "added": 0}, loops.counts(r)) == 1


def brute(up):
    above = {c: set(dp.above(up, c)) - {c} for c in set(up) | {p for ps in up.values() for p in ps}}
    return {(c, a) for c, of in above.items() for a in of}


def test_the_harm_of_a_wrong_cut(monkeypatch):
    for lower, upper in (("ant", "cow"), ("ant", "dog")):
        r = one(ROWS, lower, upper, monkeypatch)
        for i, got in zip(r["cuts"], r["harm"]):
            cut, after = r["links"][i], {c: list(p) for c, p in ROWS.items()}
            after.setdefault(upper, []).append(lower)
            after[cut[0]].remove(cut[1])
            a, b = brute(ROWS), brute(after)
            n = {x: sum(p == x for _, p in a) - sum(p == x for _, p in b) for x in {p for _, p in a | b}}
            assert got == {"pairs lost": len(a - b), "false pairs": len(b - a), "wrong counts": sum(v != 0 for v in n.values())}
            assert any(got.values()) == (i != r["added"])


def loop(**more):
    return {"set": "main", "members": ["a", "b", "c"], "links": [["a", "b"], ["b", "c"], ["c", "a"]], "added": 2, "cuts": [0, 1, 2], "steps": 2,
            "below": {"a": 0, "b": 1, "c": 3}, "harm": [{"pairs lost": 4, "false pairs": 2, "wrong counts": 2}, {"pairs lost": 2, "false pairs": 1,
            "wrong counts": 0}, {"pairs lost": 0, "false pairs": 0, "wrong counts": 0}], "pool": "test", "group": "g", **more}


def test_ties_share_the_credit_and_the_harm():
    r = loop()
    assert gate.credit(r, [1, 2, 0]) == 1 and gate.credit(r, [0, 2, 1]) == 0 and gate.credit(r, [0, 2, 0]) == 0.5 and gate.credit(r, [1, 1, 1]) == 1 / 3
    assert gate.credit({**r, "cuts": [1, 2]}, [0, 2, 1]) == 1, "a link that wouldn't do on its own can't be cut"
    got = gate.report([({**r, "group": str(i)}, {"direction": [0.0, 2.0, 0.0], "closeness": [0.9, 0.8, 0.1]}) for i in range(4)])
    assert got["harm, mean for a loop"]["direction"] == {"pairs lost": 2.0, "false pairs": 1.0, "wrong counts": 1.0} and got["ties"]["direction"] == 4
    assert got["harm, mean for a loop"]["counts"] == {"pairs lost": 0.0, "false pairs": 0.0, "wrong counts": 0.0}


def test_strongest_first_may_lose_more():
    r = {"links": [["ant", "bee"], ["ant", "cow"], ["bee", "dog"], ["cow", "dog"], ["dog", "ant"]], "added": 4}
    assert gate.strongest_first(r, [3, 3, 3, 3, 1]) == (True, 0) and gate.strongest_first(r, [1, 1, 3, 3, 3]) == (False, 2)


def made_up(direction, counts, closeness, n=300, groups=200, seed=0):
    """Loops in which each rule finds the added link with the given chance."""
    rng, out = np.random.default_rng(seed), []
    for i in range(n):
        hit = rng.random(3) < (direction, counts, closeness)
        put = lambda ok: [1.0, 1.0, 0.5] if ok else [0.5, 1.0, 1.0]
        below = {"a": 0, "b": 1, "c": 3} if hit[1] else {"a": 5, "b": 0, "c": 9}
        out.append((loop(group=str(i % groups), below=below), {"direction": put(hit[0]), "closeness": put(hit[2])}))
    return out


@pytest.mark.parametrize("rates, goes, holds", [((0.95, 0.7, 0.7), True, [True, True]), ((0.7, 0.7, 0.4), False, [False, True]),
                                                ((0.9, 0.5, 0.9), False, [True, False]), ((0.5, 0.9, 0.9), False, [False, False])])
def test_direction_has_to_beat_both(rates, goes, holds):
    got = gate.report(made_up(*rates))
    assert got["goes on"] is goes and [got["direction ahead of"][k]["holds"] for k in gate.RIVALS] == holds
    assert got["right, percent"]["chance"] == 33.3 and got["enough groups"]


def test_too_few_groups_never_pass():
    got = gate.report(made_up(0.99, 0.4, 0.4, groups=149))
    assert not got["goes on"] and not got["enough groups"] and all(v["holds"] for v in got["direction ahead of"].values())


# ---- the run on the PC, and the one score --------------------------------------------------------------------


def stand_in(text):
    """A vector for a text, and nothing else."""
    return np.random.default_rng(int(hashlib.sha256(text.encode()).hexdigest()[:12], 16)).normal(size=12).tolist()


@pytest.fixture
def ready(tmp_path, monkeypatch):
    """Everything in place for the run, with a small made-up list."""
    rows = loops.roster({**ROWS, **chain("pea", "oat", "rye")}, ())
    known = [{"category": "fig", "candidates": [{"name": "nut"}, {"name": "yam"}]}]
    model = dr.Layer(np.random.default_rng(1).normal(size=36), np.ones(36), 0.1)
    row, q, p = mt.vectors(["fig", "nut", "yam"], stand_in)
    for c, v in zip(known[0]["candidates"], model.score(q, p, [0, 0], [1, 2])):
        c["direction"] = round(float(v), 6)
    layer = json.dumps({"w": model.w.tolist(), "scale": model.scale.tolist(), "penalty": 0.1}).encode()
    for mod, names in ((loops, ("ROSTER",)), (lt, ("STARTED", "TABLE", "RECEIPT")), (gate, ("STARTED", "RESULT")), (mt, ("LAYER", "TABLE"))):
        for n in names:
            monkeypatch.setattr(mod, n, tmp_path / f"{mod.__name__}_{n}")
    loops.ROSTER.write_bytes(ft.dump(rows))
    mt.LAYER.write_bytes(layer)
    mt.TABLE.write_bytes(ft.dump(known))
    sha = lambda f: hashlib.sha256(f.read_bytes()).hexdigest()
    monkeypatch.setattr(lt, "LAYER_SHA", sha(mt.LAYER))
    monkeypatch.setattr(lt, "SCORES_SHA", sha(mt.TABLE))
    monkeypatch.setattr(ft, "packages", mt.packages)
    monkeypatch.setattr(rules, "snapshot", lambda: "here")
    monkeypatch.setattr(rules, "file_hashes", lambda _f: pins.ENCODER)
    monkeypatch.setattr(rules, "e5", lambda _f: stand_in)
    return rows, sha


def test_the_table_is_made_once(ready, capsys):
    rows, sha = ready
    lt.main(["--roster-sha256", sha(loops.ROSTER)])
    got, said = lt.lines(lt.TABLE.read_bytes()), capsys.readouterr().out
    assert [len(g["direction"]) for g in got] == [len(r["links"]) for r in rows] and "direction" not in said and "closeness" not in said
    model = lt.layer(mt.LAYER.read_bytes())
    for r, g in zip(rows, got):
        row, q, p = mt.vectors(r["members"], stand_in)
        for (c, up), f, near in zip(r["links"], g["direction"], g["closeness"]):
            assert f == pytest.approx(model.score(q, p, [row[c]], [row[up]])[0], abs=1e-6) and near == pytest.approx(q[row[c]] @ p[row[up]], abs=1e-6)
    with pytest.raises(SystemExit, match="no second try"):
        lt.main(["--roster-sha256", sha(loops.ROSTER)])


def test_a_crash_is_final_and_another_encoder_scores_nothing(ready, monkeypatch):
    _, sha = ready
    with pytest.raises(SystemExit, match="roster|ROSTER"):
        lt.main(["--roster-sha256", "0" * 64])
    monkeypatch.setattr(rules, "e5", lambda _f: lambda t: stand_in(t + "!"))
    with pytest.raises(SystemExit, match="published scores"):
        lt.main(["--roster-sha256", sha(loops.ROSTER)])
    assert not lt.STARTED.exists()
    monkeypatch.setattr(rules, "e5", lambda _f: stand_in)
    monkeypatch.setattr(lt, "table", lambda *_: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        lt.main(["--roster-sha256", sha(loops.ROSTER)])
    with pytest.raises(SystemExit, match="no second try"):
        lt.main(["--roster-sha256", sha(loops.ROSTER)])


def test_the_score_runs_once_on_the_approved_table(ready, capsys):
    rows, sha = ready
    lt.main(["--roster-sha256", sha(loops.ROSTER)])
    want = ["--roster-sha256", sha(loops.ROSTER), "--table-sha256", sha(lt.TABLE), "--receipt-sha256", sha(lt.RECEIPT)]
    for i in (1, 3, 5):
        with pytest.raises(SystemExit, match="approved"):
            gate.main([*want[:i], "0" * 64, *want[i + 1:]])
    assert not gate.STARTED.exists()
    gate.main(want)
    got = json.loads(gate.RESULT.read_text())
    assert got["loops"] == sum(r["set"] == "main" for r in rows) and got["goes on"] is False and "nan" not in capsys.readouterr().out.lower()
    with pytest.raises(SystemExit, match="no second try"):
        gate.main(want)


@pytest.mark.parametrize("change, match", [
    (lambda g, r: g[0]["direction"].pop(), "fields"), (lambda g, r: g[0].update(closeness=[2.0] * len(g[0]["closeness"])), "a value"),
    (lambda g, r: g[0].update(direction=[float("nan")] * len(g[0]["direction"])), "a value"), (lambda g, r: g.pop(), "how many"),
    (lambda g, r: r["bound to"].update(layer="0"), "mark"), (lambda g, r: r.update({"largest gap to the published scores": 1.0}), "published")])
def test_a_changed_table_is_refused(ready, change, match):
    rows, sha = ready
    lt.main(["--roster-sha256", sha(loops.ROSTER)])
    got, receipt, started = lt.lines(lt.TABLE.read_bytes()), json.loads(lt.RECEIPT.read_text()), json.loads(lt.STARTED.read_text())
    assert gate.checked(rows, got, receipt, started, pins.code(lt.CODE))
    change(got, receipt)
    with pytest.raises(SystemExit, match=match):
        gate.checked(rows, got, receipt, started, pins.code(lt.CODE))


# ---- the real list, links only ------------------------------------------------------------------------------


def test_the_list_is_the_one_that_the_code_makes(monkeypatch):
    monkeypatch.undo()
    receipt, data = json.loads(loops.RECEIPT.read_text()), loops.ROSTER.read_bytes()
    rows = loops.build()
    assert ft.dump(rows) == data and hashlib.sha256(data).hexdigest() == receipt["roster"] and receipt["totals"] == loops.totals(rows)
    assert receipt["slices"] == pins.SLICES and receipt["code"] == pins.code(loops.CODE)
    learned = {dp.family(r[k]) for r in dp.build() if dp.side(r["child"]) == "fit" for k in ("child", "other")}
    up = dp.clean(pe.read(pe.ENGLISH))
    for what in loops.SETS:
        mine = [r for r in rows if r["set"] == what]
        names = [m for r in mine for m in r["members"]]
        families = {dp.family(n) for n in names}
        assert len(names) == len(set(names)) == len(families) and not families & learned
        for r in mine:
            upper, lower = r["links"][r["added"]]
            assert lower not in up.get(upper, []) and upper in dp.above(up, lower) and lower not in dp.above(up, upper)
            assert all(p in up[c] for i, (c, p) in enumerate(r["links"]) if i != r["added"]) and r["added"] in r["cuts"]
            assert all(loops.no_loop(r["members"], r["links"][:i] + r["links"][i + 1:]) == (i in r["cuts"]) for i in range(len(r["links"])))
    main = [r for r in rows if r["set"] == "main"]
    assert (len(main), receipt["totals"]["main"]["effective groups"]) == (330, 207.8)
    assert round(100 * float(np.mean([gate.credit(r, loops.counts(r)) for r in main])), 1) == 72.6, "known before the plan was fixed"
    assert sm.effective([r["group"] for r in main]) >= gate.FEWEST_GROUPS
