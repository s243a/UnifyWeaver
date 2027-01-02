"""Checks on made-up data: python3 -m pytest -q prototypes/parent_softmax"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import feature_table as ft  # noqa: E402
import pins  # noqa: E402
import public_examples as pub  # noqa: E402
import softmax as sm  # noqa: E402
import trial  # noqa: E402


def made_up(n, w, seed=0, groups=20):
    """Examples whose answer is drawn from a softmax with weights `w` on raw features."""
    r, out = np.random.default_rng(seed), []
    for i in range(n):
        x = r.normal(size=(r.integers(2, 7), len(w)))
        p = np.exp(sm.log_softmax(x @ np.array(w, float)))
        out.append(sm.Example(str(i), x, np.eye(len(x))[r.choice(len(x), p=p)], str(i % groups)))
    return out


def test_finds_planted_weights():
    m = sm.fit(made_up(3000, [-1.5, 0.0, -0.7]), lam=1e-6)
    assert np.allclose(m.w / m.sd, [-1.5, 0.0, -0.7], atol=0.15)


def test_gradient_and_hessian_match_differences():
    ex = made_up(30, [1, -1, 0.5], 3)
    xs, qs, w, h = [e.x for e in ex], [e.q for e in ex], np.array([0.3, -0.2, 0.9]), 1e-5
    _, g, hess = sm.loss(w, xs, qs, 0.01)
    for k in range(3):
        d = np.eye(3)[k] * h
        up, down = sm.loss(w + d, xs, qs, 0.01), sm.loss(w - d, xs, qs, 0.01)
        assert abs((up[0] - down[0]) / (2 * h) - g[k]) < 1e-7
        assert np.allclose((up[1] - down[1]) / (2 * h), hess[k], atol=1e-6)


def test_equals_a_plain_second_solver():
    ex = made_up(80, [1, -2, 0.5], 5)
    m = sm.fit(ex)
    xs, qs, w = [(e.x - m.mean) / m.sd for e in ex], [e.q for e in ex], np.zeros(3)
    for _ in range(1500):
        w = w - 0.5 * sm.loss(w, xs, qs, sm.LAM)[1]
    assert np.allclose(w, m.w, atol=1e-8) and m.gradient <= sm.GTOL


def test_order_and_lone_parents_change_nothing():
    ex = made_up(60, [1, -2, 0.5], 7)
    m = sm.fit(ex)
    turned = [sm.Example(e.key, e.x[::-1], e.q[::-1], e.group) for e in ex[::-1]]
    alone = [sm.Example("one", np.full((1, 3), 50.0), [1.0])]
    for other in (sm.fit(turned), sm.fit(ex + alone)):
        assert np.allclose(other.w, m.w, atol=1e-9)
    assert np.allclose(sm.probabilities(m, turned[0]), sm.probabilities(m, ex[-1])[::-1])
    assert np.allclose(sm.probabilities(m, alone[0]), [1.0])


def test_random_answers_score_like_a_blind_pick():
    ex = made_up(6000, [0, 0, 0], 11)
    m = sm.fit(ex[:3000])
    right = np.mean([sm.credit(sm.pick(sm.probabilities(m, e)), e) for e in ex[3000:]])
    assert abs(right - np.mean([1 / len(e.q) for e in ex[3000:]])) < 0.04 and np.abs(m.w).max() < 0.1


def test_one_feature_gets_the_weight():
    r, ex = np.random.default_rng(2), []
    for i in range(400):
        x = r.normal(size=(4, 3))
        ex.append(sm.Example(str(i), x, np.eye(4)[x[:, 1].argmin()]))
    m = sm.fit(ex)
    assert m.w[1] < -2 and abs(m.w[0]) < 0.3 and abs(m.w[2]) < 0.3
    one = sm.fit(ex, columns=(1,))
    assert all(sm.credit(sm.pick(sm.probabilities(one, e)), e) == 1 for e in ex)


def test_ties_share_the_credit():
    e = sm.Example("t", [[1, 2, 3], [1, 2, 3], [9, 9, 9]], [1, 0, 0])
    m = sm.Model(np.array([-1.0, 0, 0]), np.zeros(3), np.ones(3), (0, 1, 2), 1, 0)
    assert list(sm.pick(sm.probabilities(m, e))) == [0, 1] and sm.credit([0, 1], e) == 0.5
    assert sm.credit([2], e) == 0


def test_a_group_never_sees_itself(monkeypatch):
    ex, seen, real = made_up(40, [1, 1, 1], groups=4), [], sm.fit
    monkeypatch.setattr(sm, "fit", lambda part, *a: seen.append({e.group for e in part}) or real(part, *a))
    out = sm.out_of_group(ex)
    assert sorted(map(len, seen)) == [3] * 4 and len({frozenset(s) for s in seen}) == 4
    want = real([e for e in ex if e.group != "2"])
    assert np.allclose(out[2], sm.probabilities(want, ex[2]))


def test_threshold():
    top = [0.9] * 20 + [0.6] * 20 + [0.3] * 20
    right, groups = [1] * 18 + [0] * 2 + [1] * 12 + [0] * 8 + [0] * 20, [str(i % 5) for i in range(60)]
    assert sm.threshold(top, right, groups) == 0.6                      # 30 of 40
    assert sm.threshold(top, right, groups, wanted=0.8) == 0.9
    assert sm.threshold(top[:19], [1] * 19, groups[:19]) is None        # too few suggestions
    assert sm.threshold(top, right, ["a", "b", "c", "d"] * 15) is None  # too few groups
    assert sm.threshold([0.0] * 60, [1] * 60, groups) is None           # tied tops are never suggestions


def test_a_tied_top_is_not_sure():
    assert sm.sure(np.array([0.4, 0.4, 0.2])) == 0 and sm.sure(np.array([0.5, 0.3, 0.2])) == 0.5


def test_groups_count_in_the_interval():
    assert sm.effective(["a"] * 5 + ["b"] * 5) == pytest.approx(2)
    lead = [1] * 50 + [-1] * 50
    low, high = sm.interval(lead, ["a"] * 50 + ["b"] * 50, 500)
    assert (low, high) == (-1, 1)
    low, high = sm.interval(lead, [str(i) for i in range(100)], 2000)
    assert -0.3 < low < 0 < high < 0.3
    assert sm.without_largest([1, 1, 1, -1], ["a", "a", "a", "b"]) == -1 and sm.without_largest([1], ["a"]) is None


@pytest.mark.parametrize("x, q", [([[1, 2], [float("nan"), 1]], [1, 0]), ([[1, 2], [3, 4]], [1, 1]), ([[1, 2]], [1, 0]),
                                  ([], []), ([[1, 2], [3, 4]], [2, -1])])
def test_bad_examples_are_refused(x, q):
    with pytest.raises(ValueError):
        sm.Example("x", x, q)


def test_refuses_a_flat_feature_and_nothing_to_learn():
    with pytest.raises(ValueError, match="same value"):
        sm.fit([sm.Example("a", [[1, 1], [1, 2]], [1, 0])])
    with pytest.raises(ValueError, match="two candidates"):
        sm.fit([sm.Example("a", [[1, 1]], [1])])


# ---- public examples ---------------------------------------------------------------------------------------

def test_which_examples_count():
    en = {"A": ["P", "Q", "R"], "B": ["P", "Q"], "C": ["P", "Categories_requiring_diffusion"], "D": ["P", "Gone"],
          "E": ["P", "Q"], "Template_X": ["P", "Q"], "P": ["Top"]}
    si = {"A": ["Q", "Other"], "B": ["P", "Q"], "C": ["P"], "D": ["P"], "E": ["Else"], "Template_X": ["P"], "P": ["Top"],
          "Q": ["Top"], "Categories_requiring_diffusion": ["Top"]}
    got = pub.examples(en, si)
    assert got == [{"category": "A", "candidates": ["P", "Q"], "kept": ["Q"]}]      # R isn't in Simple English


def test_housekeeping_names():
    for n in ("Container_categories", "Categories requiring diffusion", "Template_Year", "Wikipedia_categories",
              "Hidden_categories", "All tracking categories", "Commons_category"):
        assert pub.housekeeping(n)
    for n in ("Biology", "Shipping containers", "Encyclopedias", "History of Wikipedia", "Web pages", "Commonsense reasoning"):
        assert not pub.housekeeping(n)


def test_no_parent_on_both_sides():
    rows = pub.build()
    sides = {}
    for r in rows:
        for p in r["candidates"]:
            assert sides.setdefault(p, r["side"]) == r["side"]
    t = pub.totals(rows)
    assert (t["examples"], t["exactly one kept"], t["groups"], t["largest groups"][0]) == (441, 294, 156, 68)


# ---- the table and the trial -------------------------------------------------------------------------------

LINKS = [("Cats", "Animals"), ("Cats", "Pets"), ("Dogs", "Animals"), ("Animals", "Life"), ("Pets", "Life")]


def small_graph(tmp_path, links=LINKS):
    sys.path.insert(0, str(ft.HERE.parent / "pearltrees_parent_rules"))
    import made_up_export as made
    tsv, counts = made.graph_files(links)
    (tmp_path / "g.tsv").write_bytes(tsv if isinstance(tsv, bytes) else tsv.encode())
    (tmp_path / "c.u32").write_bytes(counts)
    return ft.pool.Graph(tmp_path / "g.tsv", tmp_path / "c.u32")


def row(category, candidates, kept, side="fit", group=None):
    return dict(category=category, candidates=candidates, kept=kept, group=group or category, side=side)


def test_table_reads_the_full_graph(tmp_path):
    rows = [row("Cats", ["Animals", "Pets"], ["Pets"]), row("Dogs", ["Animals", "Unknown"], ["Animals"])]
    lines, missing = ft.table(rows, small_graph(tmp_path), ft.rules.fake)
    assert missing == {"Dogs": trial.ABSENT} and len(lines) == 1
    a, b = lines[0]["candidates"]
    assert (a["below"], a["children"], a["kept"]) == (2, 2, False) and (b["below"], b["children"], b["kept"]) == (1, 1, True)


def test_nothing_is_encoded_before_the_names_are_checked(tmp_path):
    def never(text):
        raise AssertionError("encoded")
    g = small_graph(tmp_path)
    with pytest.raises(SystemExit, match="same category"):
        ft.table([row("Cats", ["Animals", "animals"], ["animals"])], g, never)
    with pytest.raises(SystemExit, match="two examples"):
        ft.table([row("Cats", ["Animals", "Pets"], ["Pets"]), row("cats", ["Animals", "Pets"], ["Pets"])], g, never)
    with pytest.raises(SystemExit, match="both sides"):
        ft.table([row("Cats", ["Animals", "Pets"], ["Pets"]), row("Dogs", ["Animals", "Life"], ["Life"], "test")], g, never)


def test_other_inputs_are_refused(tmp_path):
    (tmp_path / "g").write_text("x")
    with pytest.raises(SystemExit, match="graph, counts, encoder"):
        ft.refuse_other_inputs(tmp_path / "g", tmp_path / "g", {})
    assert pins.wrong_slices() == []


def made_up_rows(n=300, seed=4, by="distance", groups=30):
    """(expected examples, table rows). The parent with the lowest `by` is the kept one."""
    r, expected, rows = np.random.default_rng(seed), [], []
    for i in range(n):
        cs = [dict(name=str(j), below=int(r.integers(1, 9999)), children=int(r.integers(1, 99)),
                   distance=float(r.random()), kept=False) for j in range(r.integers(2, 5))]
        best = int(np.argmin([c[by] for c in cs]))
        cs[best]["kept"] = True
        side, g = "test" if i % groups < groups // 3 else "fit", str(i % groups)
        expected.append(row(str(i), [c["name"] for c in cs], [str(best)], side, g))
        rows.append(dict(category=str(i), group=g, side=side, candidates=cs))
    return expected, rows


def receipt_for(expected, rows, missing=()):
    return {"expected": len(expected), "examples": len(rows), "left out": {m: trial.ABSENT for m in missing},
            "table": hashlib.sha256(trial.dump(rows)).hexdigest(), "roster": hashlib.sha256(trial.dump(expected)).hexdigest()}


def test_trial_finds_the_feature_that_decides():
    got = trial.score(made_up_rows()[1])
    assert got["right, percent"]["closest name"] == 100 and got["right, percent"]["all three"] > 90
    assert got["models"]["all three"]["weights"][2] < -2 and len(got["models"]) == 7
    assert got["log loss"]["all three"] < got["log loss"]["blind pick"]
    assert got["test"] == {"examples": 100, "groups": 10, "effective groups": 10.0}
    assert got["lead of all three"]["blind pick"]["wording"] == "picks better on these examples"
    assert got["lead of all three"]["closest name"]["wording"] == trial.NO_DIFFERENCE


def test_few_groups_give_no_interval():
    got = trial.score(made_up_rows(groups=15)[1])["lead of all three"]["blind pick"]
    assert got["95% interval"] is None and got["wording"] == "too few groups for one"
    one = trial.against([0.5, 0.5], ["a", "a"])
    assert one["without the largest group"] is None and one["95% interval"] is None


def test_changing_test_answers_leaves_the_weights():
    rows, other = made_up_rows()[1], made_up_rows()[1]
    for r in other:
        if r["side"] == "test":
            for c in r["candidates"]:
                c["kept"] = not c["kept"]
    a, b = trial.score(rows), trial.score(other)
    assert a["models"] == b["models"] and a["right, percent"] != b["right, percent"]


def test_a_saved_model_gives_the_same_probabilities():
    rows = made_up_rows()[1]
    m, e = trial.score(rows)["models"]["all three"], trial.example(rows[0])
    again = sm.Model(np.array(m["weights"]), np.array(m["mean"]), np.array(m["sd"]), (0, 1, 2), 1, 0)
    want = sm.fit([trial.example(r) for r in rows if r["side"] == "fit"])
    assert np.array_equal(sm.probabilities(again, e), sm.probabilities(want, e))


def test_the_expected_table_passes():
    expected, rows = made_up_rows(30)
    assert trial.checked(trial.dump(rows), receipt_for(expected, rows), expected) == rows
    fewer = [r for r in rows if r["category"] != "3"]
    assert trial.checked(trial.dump(fewer), receipt_for(expected, fewer, ["3"]), expected) == fewer


def swap(rows, **new):
    rows[2].update(new)


@pytest.mark.parametrize("change", [
    lambda rows: rows.pop(4), lambda rows: rows.reverse(), lambda rows: swap(rows, group="9"),
    lambda rows: swap(rows, side="other"), lambda rows: swap(rows, category="x"), lambda rows: swap(rows, more=1),
    lambda rows: rows[2]["candidates"].reverse(), lambda rows: rows[2]["candidates"].pop(),
    lambda rows: rows[2]["candidates"][0].update(kept=not rows[2]["candidates"][0]["kept"]),
    lambda rows: rows[2]["candidates"][0].update(below=-1), lambda rows: rows[2]["candidates"][0].update(children=1.5),
    lambda rows: rows[2]["candidates"][0].update(distance=float("nan")), lambda rows: rows[2]["candidates"][0].update(kept=1)])
def test_a_changed_table_is_refused(change):
    expected, rows = made_up_rows(30)
    change(rows)
    with pytest.raises(SystemExit, match="isn't the expected one"):
        trial.checked(trial.dump(rows), receipt_for(expected, rows), expected)


def test_a_changed_receipt_is_refused():
    expected, rows = made_up_rows(30)
    good = receipt_for(expected, rows)
    for bad in ({"table": "0"}, {"roster": "0"}, {"expected": 29}, {"left out": {"3": "another reason"}}, {"left out": {"x": trial.ABSENT}}):
        with pytest.raises(SystemExit, match="isn't the expected one"):
            trial.checked(trial.dump(rows), {**good, **bad}, expected)


def test_the_trial_runs_once(tmp_path, monkeypatch):
    expected, rows = made_up_rows()
    for k, n in (("TABLE", "t"), ("RECEIPT", "r"), ("STARTED", "s"), ("RESULT", "o")):
        monkeypatch.setattr(pins, k, tmp_path / n)
    monkeypatch.setattr(pub, "build", lambda: expected)
    receipt = {**receipt_for(expected, rows), "code": pins.code(pins.TABLE_CODE),
               "inputs": {**pins.SLICES, "graph": pins.GRAPH, "counts": pins.COUNTS, "encoder": pins.ENCODER}}
    (tmp_path / "t").write_bytes(trial.dump(rows))
    (tmp_path / "r").write_text(json.dumps(receipt))
    with pytest.raises(SystemExit, match="approved"):
        trial.main(["--table-sha256", "0"])
    assert not (tmp_path / "s").exists()
    real = trial.score
    monkeypatch.setattr(trial, "score", lambda rows: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        trial.main(["--table-sha256", receipt["table"]])
    monkeypatch.setattr(trial, "score", real)
    with pytest.raises(SystemExit, match="no second try"):
        trial.main(["--table-sha256", receipt["table"]])
    (tmp_path / "s").unlink()
    trial.main(["--table-sha256", receipt["table"]])
    assert json.loads((tmp_path / "o").read_text())["bound to"]["table"] == receipt["table"]


def test_a_group_on_both_sides_is_refused():
    rows = made_up_rows()[1]
    rows[0]["side"] = "fit" if rows[0]["side"] == "test" else "test"
    with pytest.raises(SystemExit, match="both sides"):
        trial.score(rows)
