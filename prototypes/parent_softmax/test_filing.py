"""Checks of the part for John's folders, on made-up accounts only: python3 -m pytest -q prototypes/parent_softmax"""
import json
import random
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "pearltrees_parent_rules")]
import category_pool as pool  # noqa: E402
import filing  # noqa: E402
import folders as fo  # noqa: E402
import parent_rules as rules  # noqa: E402
import pins  # noqa: E402
import run as first  # noqa: E402
import softmax as sm  # noqa: E402
import trial  # noqa: E402
from made_up_export import WORDS, MadeUp, graph_files  # noqa: E402

INSIDE = "1"
HOUSE = ("Container categories", "Articles lacking sources")


def world(seed=1, n=260, by=None):
    """Two accounts on one random graph, in twenty branches. `by` says how the main parent is chosen, else at random."""
    r = random.Random(seed)
    tops = [f"Top {w}" for w in WORDS]
    names = [f"{r.choice(WORDS).capitalize()} {r.choice(WORDS)} {i}" for i in range(n)]
    links = [(t, "All") for t in tops]
    for i, x in enumerate(names):
        links += [(x, p) for p in r.sample(tops + names[:i // 6], r.randint(2, 4))]
        if r.random() < 0.3:
            links.append((x, r.choice(HOUSE)))
    up, size = {}, {}
    for c, p in links:
        up.setdefault(c, []).append(p)
        size[p] = size.get(p, 0) + 1
    out = {}
    for k, (start, share) in {"groups": (9000000, 0.9), "old": (8000000, 0.1)}.items():
        m, where = MadeUp(), {}
        m.folder(INSIDE, "top")
        for j, t in enumerate([*tops, *HOUSE]):
            m.folder(str(start + 900000 + j), INSIDE, None)
            where[t] = m.folder(str(start + 800000 + j), str(start + 900000 + j), t, "2014-01-01T00:00:00")
        for i, x in enumerate(names):
            homes = [p for p in up[x] if p in where]
            if not homes or r.random() > share:
                continue
            main = by(homes, size) if by else r.choice(homes)
            month = r.choice(("2014-05", "2024-03", "2025-12", "2026-02", "2026-09", "2026-10", "2026-12") if k == "groups" else ("2015-01",))
            where[x] = m.folder(str(start + i), where[main], x, month + "-28T08:00:00")
        out[k] = m.text().encode()
    out["graph"], out["counts"] = graph_files(links)
    return out


@pytest.fixture
def ready(tmp_path):
    """Made-up inputs, and the manifest that the earlier test makes of them."""
    return prepare(tmp_path, world())


def prepare(t, made):
    for k, data in made.items():
        (t / k).write_bytes(data)
    (t / "expect.json").write_text("{}")
    first.main(["freeze", "--made-up", "--inside", INSIDE, "--expect", str(t / "expect.json"), "--private", str(t / "earlier"),
                "--manifest", str(t / "earlier.json"), *[v for k in first.INPUTS for v in (f"--{k}", str(t / k))]])
    return t


def inputs(t):
    return ["--made-up", "--inside", INSIDE, "--earlier-manifest", str(t / "earlier.json"),
            *[v for k in first.INPUTS for v in (f"--{k}", str(t / k))]]


def freeze(t, private="private", manifest="manifest.json"):
    filing.main(["freeze", *inputs(t), "--private", str(t / private), "--manifest", str(t / manifest)])


def score(t, private="private", manifest="manifest.json", approved=None):
    filing.main(["score", "--made-up", "--private", str(t / private), "--manifest", str(t / manifest),
                 "--manifest-sha256", approved or first.sha((t / manifest).read_bytes())])
    return json.loads((t / private / "result.json").read_text())


def refused(call, *args, match, **kw):
    with pytest.raises(SystemExit, match=match):
        call(*args, **kw)


def chosen(t):
    groups, old = (pool.read_export((t / k).read_bytes()) for k in ("groups", "old"))
    return groups, both(groups, old, pool.Graph(t / "graph", t / "counts"))


def both(groups, old, graph):
    sets = fo.earlier(groups, old, graph, INSIDE)
    return {**sets, **fo.newer(groups, graph, INSIDE, {r["title"] for r in sets[fo.LEARN][0]})}


# ---- which folders -----------------------------------------------------------------------------------------

def test_the_sets_are_apart_and_by_date(ready):
    e, sets = chosen(ready)
    filed = {name: [e.filed[x] for x, n in e.stands_for.items() if n == name] for name in e.stands_for.values()}
    titles = {k: {r["title"] for r in v[0]} for k, v in sets.items()}
    assert all(len(titles[k]) > 5 for k in titles)
    assert not titles[fo.LEARN] & (titles[fo.TEST] | titles[fo.LATER] | titles[fo.OLD]) and not titles[fo.TEST] & titles[fo.LATER]
    assert all(min(filed[t]) < "2026" for t in titles[fo.LEARN])
    assert all("2026" < min(filed[t]) < "2026-10" for t in titles[fo.TEST])
    assert all(min(filed[t]) >= "2026-10" for t in titles[fo.LATER])


def test_the_last_moment_before_october(ready):
    def one(date):
        m = MadeUp()
        m.folder(INSIDE, "top")
        m.folder("2", INSIDE, "Stone")
        m.folder("3", "2", "Copper", date)
        links = [("Copper", "Stone"), ("Copper", "River"), ("Stone", "All"), ("River", "All")]
        tsv, counts = graph_files(links)
        (ready / "g").write_bytes(tsv)
        (ready / "c").write_bytes(counts)
        e = pool.read_export(m.text().encode())
        got = both(e, pool.read_export(MadeUp().text().encode()), pool.Graph(ready / "g", ready / "c"))
        return [k for k, v in got.items() if v[0]]
    assert one("2025-12-31T23:59:59") == [fo.LEARN] and one("2026-01-01T00:00:00") == [fo.TEST]
    assert one("2026-09-30T23:59:59") == [fo.TEST] and one("2026-10-01T00:00:00") == [fo.LATER]


def entry(title, *parents):
    return {"id": title, "title": title, "candidates": [{"id": p, "title": p} for p in parents]}


def test_housekeeping_parents_go_and_a_housekeeping_answer_takes_the_folder_along():
    label = "Categories requiring diffusion"
    roster = [entry("A", "B", label, "C"), entry("D", "B", label, "C"), entry("E", "B", label), entry("Articles about F", "B", "C")]
    answers = {"A": {"main": "C"}, "D": {"main": label}, "E": {"main": "B"}, "Articles about F": {"main": "B"}}
    kept, known, left = fo.without_housekeeping(roster, answers)
    assert [(r["title"], [c["title"] for c in r["candidates"]]) for r in kept] == [("A", ["B", "C"])] and list(known) == ["A"]
    assert left == {"the main parent is housekeeping": 1, "only one parent is left": 1, "the category is housekeeping": 1}
    assert len(roster[0]["candidates"]) == 3


def test_features_are_worked_out_as_for_the_public_examples():
    import feature_table as ft

    class Graph:
        number, below, children = {"Stone bridge": 0, "Stone": 1, "River": 2}, [0, 4, 9], [0, 2, 3]
    rows = [{"category": "Stone_bridge", "candidates": ["River", "Stone"], "kept": ["Stone"], "group": "g", "side": "fit"}]
    public = ft.table(rows, Graph, rules.fake)[0][0]["candidates"]
    roster = [{"id": "0", "title": "Stone bridge", "candidates": [
        {"id": str(i), "title": t, "below": Graph.below[i], "children": Graph.children[i], "links": 0, "order": 0}
        for t, i in (("River", 2), ("Stone", 1))]}]
    mine = fo.measured(roster, rules.fake)[0]
    assert [trial.features(c) for c in mine] == [trial.features(c) for c in public]


# ---- the steps ---------------------------------------------------------------------------------------------

def test_count_freeze_and_score_once(ready, capsys):
    filing.main(["count", *inputs(ready)])
    freeze(ready)
    got = score(ready)
    out = capsys.readouterr()
    e = pool.read_export((ready / "groups").read_bytes())
    for text in (out.out + out.err, json.dumps(got), (ready / "manifest.json").read_text()):
        assert not any(f'"{x}"' in text for x in e.privacy) and not any(n in text for n in e.stands_for.values())
    test = got[fo.TEST]
    assert test["folders"] > 10 and set(test["right, percent"]) == {*fo.ARMS, *fo.RULES, fo.PUBLIC_MODEL, "blind pick"}
    assert set(test["lead of all three"]) == {*fo.RULES, fo.PUBLIC_MODEL, "blind pick"}
    assert "lead of all three" not in got[fo.LATER] and "lead of all three" not in got[fo.OLD]
    private = ready / "private"
    assert {p.name for p in private.iterdir()} == filing.FROZEN | {"SCORED", "model.json", "picks.json", "result.json"}
    assert all(p.stat().st_mode & 0o077 == 0 for p in [ready / "manifest.json", private, *private.iterdir()])
    refused(score, ready, match="already scored once")
    refused(freeze, ready, manifest="other.json", match="exists already")


def test_training_uses_the_hundred_only(ready, capsys):
    out = ready / "trained.json"
    train = ["train", *inputs(ready), "--out", str(out)]
    filing.main(train)
    got, text = json.loads(out.read_text()), capsys.readouterr().out
    e, sets = chosen(ready)
    assert not any(n in text for n in e.stands_for.values()) and out.stat().st_mode & 0o077 == 0
    assert got["learning folders, each with its branch left out"]["folders"] <= len(sets[fo.LEARN][0])
    assert not {fo.TEST, fo.LATER, fo.OLD} & set(got) and fo.PUBLIC_MODEL not in got["weights"]
    refused(filing.main, train, match="exists already")
    freeze(ready)
    assert score(ready)["learned"]["weights"][fo.ALL] == pytest.approx(got["weights"][fo.ALL], abs=1e-12)


def test_training_makes_no_set_of_new_folders(ready, monkeypatch):
    """Only the two frozen sets are built, and only the 100 are asked about."""
    heard, fake, spent = set(), rules.fake, {rules.clean_title(r["title"]) for r in chosen(ready)[1][fo.LEARN][0]}
    calls, build = [], pool.build

    def watch(e, g, within=None, before=pool.BEFORE, skip=()):
        calls.append(before)
        return build(e, g, within, before, skip)
    monkeypatch.setattr(pool, "build", watch)
    monkeypatch.setattr(fo, "newer", lambda *_a: pytest.fail("a set of new folders was made"))
    monkeypatch.setattr(rules, "fake", lambda text: heard.add(text) or fake(text))
    filing.main(["train", *inputs(ready), "--out", str(ready / "trained.json")])
    asked = {t[len("query: "):] for t in heard if t.startswith("query: ")}
    assert asked and asked <= spent and calls == [pool.BEFORE] * 2


@pytest.mark.parametrize("step", ["train", "freeze"])
def test_the_output_goes_only_where_nobody_else_can_reach(ready, monkeypatch, step):
    """Refused before an input is read. The same for the trained model and for the manifest."""
    def run(path):
        end = ["--out", str(path)] if step == "train" else ["--private", str(ready / "private"), "--manifest", str(path)]
        filing.main([step, *inputs(ready), *end])
    monkeypatch.setattr(filing, "read_earlier", lambda _a: pytest.fail("the inputs were read first"))
    safe = ready / "safe"
    safe.mkdir(mode=0o700)
    (ready / "link").symlink_to(safe)
    refused(run, ready / "link" / "x.json", match="goes through a link")
    (safe / "link.json").symlink_to(ready / "nowhere")
    refused(run, safe / "link.json", match="goes through a link")
    refused(run, ready / "missing" / "x.json", match="isn't there")
    safe.chmod(0o750)
    refused(run, safe / "x.json", match="other users could read")
    safe.chmod(0o700)
    (safe / "deep").mkdir(mode=0o700)
    safe.chmod(0o770)
    refused(run, safe / "deep" / "x.json", match="other users could change")
    safe.chmod(0o700)
    (safe / ".git").mkdir()
    refused(run, safe / "deep" / "x.json", match="git checkout")
    assert not list(safe.rglob("*.json")) or [p.name for p in safe.rglob("*.json")] == ["link.json"]
    assert not (ready / "private").exists()


def test_it_learns_how_folders_were_filed(tmp_path):
    """Filed by fewest children: the model finds it, and picks better than the closest name, which has nothing to go by."""
    t = prepare(tmp_path, world(3, 500, lambda homes, size: min(homes, key=lambda p: (size.get(p, 0), p))))
    freeze(t)
    got = score(t)
    right, weights = got[fo.TEST]["right, percent"], got["learned"]["weights"]
    assert weights["children alone"]["children"] < -1 and right[fo.ALL] > 65 > right["closest name"] + 10
    assert got[fo.TEST]["lead of all three"]["closest name"]["wording"] == "picks better on these folders"


def test_the_main_parents_of_new_folders_never_reach_the_fit(ready, monkeypatch):
    """Other answers, same model and same picks. And the file with the answers is opened after both are saved."""
    freeze(ready)
    d, saw, load = ready / "private", [], json.loads

    def watch(data, *a, **k):
        if data == (d / "answers.json").read_bytes():
            saw.append({p.name for p in d.iterdir()})
        return load(data, *a, **k)
    monkeypatch.setattr(json, "loads", watch)
    score(ready)
    assert saw and all({"SCORED", "model.json", "picks.json"} <= s for s in saw)
    monkeypatch.undo()
    before = [(d / n).read_bytes() for n in ("model.json", "picks.json")]
    new, answers = json.loads((d / "new.json").read_bytes()), json.loads((d / "answers.json").read_bytes())
    for s in fo.NEW:
        for r in new[s]:
            a = answers[s][r["id"]]
            a["main"] = next(c["id"] for c in r["candidates"] if c["id"] != a["main"])
    for n in ("SCORED", "model.json", "picks.json", "result.json"):
        (d / n).unlink()
    (d / "answers.json").write_bytes(first.dump(answers))
    (ready / "second.json").write_bytes(json.dumps(filing.manifest_of(d, {"fake": "no weights"})).encode())
    score(ready, manifest="second.json")
    assert [(d / n).read_bytes() for n in ("model.json", "picks.json")] == before


def test_a_crash_before_the_answers_leaves_the_one_chance(ready, monkeypatch):
    freeze(ready)
    with monkeypatch.context() as m:
        m.setattr(rules, "fake", lambda _t: [0.0])
        refused(score, ready, match="zero")
    assert not (ready / "private/SCORED").exists()
    with monkeypatch.context() as m:
        m.setattr(fo, "report", lambda *_a: 1 / 0)
        with pytest.raises(ZeroDivisionError):
            score(ready)
    refused(score, ready, match="already scored once")


@pytest.mark.parametrize("name", sorted(filing.FROZEN))
def test_a_change_after_the_freeze_stops_the_score(ready, name):
    freeze(ready)
    p = ready / "private" / name
    p.write_bytes(p.read_bytes() + b" ")
    refused(score, ready, match=f"changed since the freeze: {name}")
    refused(score, ready, approved="0" * 64, match="isn't the manifest")


def test_changed_code_stops_the_score(ready, monkeypatch):
    freeze(ready)
    monkeypatch.setattr(pins, "code", lambda names: dict.fromkeys(names, "other"))
    refused(score, ready, match="changed since the freeze: code")


def test_only_the_folders_of_the_earlier_test_are_learned_from(ready):
    """Another export, graph or earlier freeze is refused, and a real run needs the one manifest that was scored."""
    m = json.loads((ready / "earlier.json").read_text())
    for change in ({"roster": "0"}, {"answers": "0"}, {"inputs": {**m["inputs"], "old": "0"}}):
        (ready / "earlier.json").write_text(json.dumps({**m, **change}))
        refused(filing.main, ["count", *inputs(ready)], match="aren't the inputs or the folders")
    (ready / "earlier.json").write_text(json.dumps({**m, "made up": False}))
    refused(filing.main, ["count", *inputs(ready)], match="isn't the manifest of")
    args = type("Args", (), {"made_up": False, "earlier_manifest": ready / "earlier.json"})
    refused(filing.same_hundred, args, {}, {}, match="isn't the manifest of")
    result = json.loads((HERE.parent / "pearltrees_parent_rules" / "result.json").read_text())
    assert result["manifest"] == filing.EARLIER


def test_no_new_folder_means_no_freeze(ready, monkeypatch):
    monkeypatch.setattr(fo, "TEST_BEFORE", "2026-01-01")
    refused(freeze, ready, match="no new folder")
    assert not (ready / "private").exists() and not (ready / "manifest.json").exists()


def test_a_name_in_the_totals_stops_them():
    assert filing.nameless({"folders": 3}, {"Stone"})
    refused(filing.nameless, {"Stone": 3}, {"Stone"}, match="named")


# ---- totals ------------------------------------------------------------------------------------------------

def test_closest_span_is_the_real_rule():
    cell = lambda below, children, links, order: {"below": below, "children": children, "links": links, "order": order, "distance": 0.1}
    span = fo.RULES["closest_span/3"]
    assert span([cell(5, 1, 2, 1), cell(5, 2, 2, 0), cell(1, 1, 1, 2)]).tolist() == [1]       # links count, first link wins
    assert span([cell(5, 40, 40, 0), cell(3, 1, 1, 1)]).tolist() == []


def test_suggestions():
    known = [sm.Example("", np.zeros((2, 1)), q) for q in ([1, 0], [1, 0], [0, 1], [1, 0])]
    ps = [np.array(p) for p in ([0.9, 0.1], [0.6, 0.4], [0.8, 0.2], [0.5, 0.5])]
    assert fo.suggestions(known, ps, 0.7) == {"right": 1, "wrong": 1, "asks": 2}
    assert fo.suggestions(known, ps, 0.5) == {"right": 2, "wrong": 1, "asks": 1} and fo.suggestions(known, ps, None) is None


def test_few_branches_give_numbers_only():
    got = fo.against([1.0] * 9, list("aabbccdde"))
    assert got["95% interval"] is None and got["wording"] == "too few branches for one" and got["lead, points"] == 100
    assert fo.against([1.0] * 24, list("abcdefghijkl") * 2)["wording"] == "picks better on these folders"
    assert fo.against([0.0] * 24, list("abcdefghijkl") * 2)["wording"] == "no clear difference"


def test_the_public_model_is_read_back():
    m = fo.public_model(json.loads(pins.RESULT.read_text()))
    row = json.loads(pins.TABLE.read_text().splitlines()[0])
    e = trial.example(row)
    w = json.loads(pins.RESULT.read_text())["models"][fo.ALL]
    z = ((e.x - w["mean"]) / w["sd"]) @ w["weights"]
    assert np.allclose(sm.probabilities(m, e), np.exp(z) / np.exp(z).sum())
