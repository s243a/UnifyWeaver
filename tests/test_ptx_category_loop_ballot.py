# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""CPU checks for full_graph_entropy.py, loop_ballot.py and run_bounded.py of examples/ptx_category_neighbours:
entropy and clusters against plain walks, what a judge gets to see, what stops a ballot or a score, and the
score by hand."""

import base64
import contextlib
import gzip
import hashlib
import io
import json
import math
import random
import re
import sys
import tempfile
import types
import unittest
from collections import Counter
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "examples" / "ptx_category_neighbours")]

import cycle_cuts as K  # noqa: E402
import descendants as D  # noqa: E402
import encode_titles as E  # noqa: E402
import full_graph_cuts as G  # noqa: E402
import full_graph_entropy as H  # noqa: E402
import full_graph_loops as F  # noqa: E402
import loop_ballot as B  # noqa: E402
import meaning as M  # noqa: E402
import numpy as np  # noqa: E402
import run_bounded as R  # noqa: E402


def quiet(call, *args):
    with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
        return call(*args)


def by_name(texts, many=5):
    """Vectors that make the topic the rest of the title's number after division by ``many``."""
    return np.eye(many, 384)[[int(t.rsplit("t", 1)[1]) % many for t in texts]], {"encoder": "by name"}


def loops_graph(seed, pairs=12, triples=5, n=260):
    """Links (parent, child) of a graph with cycles of two and three over a forest."""
    rng = random.Random(seed)
    links, v, base = [], 0, 3 * (pairs + triples)
    for k in range(pairs + triples):
        size = 2 if k < pairs else 3
        vs = list(range(v, v + size))
        v += size
        links += [(a, b) for a in vs for b in vs if a != b and (size == 2 or rng.random() < 0.9 or b == a + 1)]
        links.append((vs[-1], vs[0]))
        for a in vs:
            links += [(a, rng.randrange(base, n)) for _ in range(rng.choice((0, 2, 3, 8)))]
    links += [(rng.randrange(base, i), i) for i in range(base + 1, n) if rng.random() < 0.7]
    links = list(dict.fromkeys(links))
    rng.shuffle(links)
    return [(f"t{p}", f"t{c}") for p, c in links]


class Roster(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.path = self.folder / "category_parent.tsv"

    def made(self, links, encode=by_name):
        self.path.write_text("child\tparent\n" + "".join(f"{c}\t{p}\n" for p, c in links), encoding="utf-8")
        loops = [r for r in quiet(F.count, self.path, set())[1] if r["usable"]]
        cuts = quiet(G.compare, self.path, loops)[1]
        return (*quiet(H.roster, self.path, loops, cuts, encode)[:2], loops, cuts)

    def test_entropy_against_plain_walks(self):
        seen = Counter()
        for seed in range(12):
            links = loops_graph(seed)
            many = 5 if seed < 9 else 1                              # with one topic every pair ties
            out, rows, loops, cuts = self.made(links, lambda t: by_name(t, many))
            groups = [set(r["titles"]) for r in loops]

            def below(v, own):
                down = {}
                for p, c in links:
                    if not (p in own and c in own):
                        down.setdefault(p, []).append(c)
                return set(D.walk(v, down)) - {v}
            want = {}
            for i, own in enumerate(groups):
                a, b = loops[i]["titles"][:2]
                found = [below(v, own) for v in (a, b)]
                if len(own) == 2 and len(found[0]) != len(found[1]) and min(map(len, found)) >= 2:
                    h = [M.entropy(list(Counter(int(t[1:]) % many for t in x).values())) for x in found]
                    want[i] = ("tie" if abs(h[0] - h[1]) < 1e-9 else
                               "as counts" if (h[0] > h[1]) == (len(found[0]) > len(found[1])) else "against counts")
            self.assertEqual({r["group"]: r["entropy"]["says"] for r in rows if r["entropy"]}, want)
            self.assertEqual(out["entropy_says"], dict(Counter(want.values())))
            seen.update(want.values())
            self.assertEqual([r["group"] for r in rows if r["primary"]],
                             [i for i, r in enumerate(cuts) if r["differ"] and r["tied"] == 1])
            for r in rows:                                           # links by place, and every cut leaves no cycle
                for js in r["cuts"].values():
                    self.assertEqual([links[j] for j in js], [tuple(r["links"][j]) for j in js])
                    at = {t: k for k, t in enumerate(r["titles"], 1)}
                    arcs = [(at[p], at[c]) for p, c in links if p in at and c in at]
                    self.assertTrue(K.acyclic(len(at), [a for a in arcs if a not in [
                        (at[r["links"][j][0]], at[r["links"][j][1]]) for j in js]]))
                    self.assertEqual(len(js), r["cut_size"])
            self.assert_clusters(links, rows)
        self.assertGreater(min(seen[x] for x in ("tie", "as counts", "against counts")), 5)

    def assert_clusters(self, links, rows):
        for name in ("primary", "entropy"):
            some = [r for r in rows if name in r.get("cluster", {})]
            near = {r["group"]: set(r["titles"]) for r in some}
            for p, c in links:
                for r in some:
                    if p in r["titles"] or c in r["titles"]:
                        near[r["group"]] |= {p, c}
            of = {g: {g} for g in near}
            for a in near:
                for b in near:
                    if near[a] & near[b] and of[a] is not of[b]:
                        both = of[a] | of[b]
                        of.update({g: both for g in both})
            self.assertEqual({r["group"]: r["cluster"][name] for r in some}, {g: min(x) for g, x in of.items()})

    def test_a_hub_joins_nothing(self):
        links = [("a", "b"), ("b", "a"), ("c", "d"), ("d", "c"), ("top", "a"), ("top", "c")]
        titles = sorted({t for x in links for t in x})
        p, c = (np.array([titles.index(x[k]) for x in links]) for k in (0, 1))
        two = [[0, 1], [2, 3]]
        self.assertEqual(H.clusters(two, p, c, titles, hub=2), ([0, 0], [(2, "top")]))
        self.assertEqual(H.clusters(two, p, c, titles, hub=1), ([0, 1], []))
        self.assertEqual(H.spread_of([0, 0, 2])["effective"], 1.8)

    def test_file_order_never_decides_for_entropy(self):
        self.assertEqual(H.decide([3, 3], [2, 2], [6, 4])[0], "tie")
        self.assertEqual(H.decide([9], [1, 1], [9, 2])[0], 1)
        self.assertEqual(H.decide([6000, 4000], [6030, 3970], [400_000, 10_000])[0], "the draw can't tell")
        self.assertEqual(H.decide([5000, 5000], [9000, 1000], [400_000, 10_000])[0], 0)

    def test_error_of_a_draw(self):
        rng, whole = np.random.default_rng(0), np.repeat(np.arange(6), [500, 300, 100, 60, 30, 10])
        for m in (100, 600):
            h = [M.entropy(np.bincount(rng.choice(whole, m, replace=False), minlength=6).tolist()) for _ in range(4000)]
            said = np.mean([H.error(np.bincount(rng.choice(whole, m, replace=False), minlength=6).tolist(), 1000)
                            for _ in range(200)])
            self.assertAlmostEqual(said / np.std(h), 1, delta=0.08)
        self.assertEqual(H.error([5, 5], 10), 0.0)

    def test_draws_are_the_same_each_time(self):
        found = np.arange(100)[::-1]
        with mock.patch.object(F, "SAMPLE", 30):
            one = H.some_of(found, 7)
            self.assertEqual(one.tolist(), H.some_of(np.sort(found), 7).tolist())
            self.assertNotEqual(one.tolist(), H.some_of(found, 8).tolist())
            self.assertEqual(len(set(one.tolist())), 30)

    def test_other_cuts_stop(self):
        links = loops_graph(1)
        *_, loops, cuts = self.made(links)
        i = next(i for i, r in enumerate(cuts) if r["differ"])
        for bad in ({"counts_cut": cuts[i]["file_order_cuts"]}, {"counts_cut": []}, {"titles": ["t1"]}):
            with self.assertRaises(RuntimeError, msg=bad):
                quiet(H.roster, self.path, loops, [{**r, **bad} if k == i else r for k, r in enumerate(cuts)], by_name)

    def commanded(self, seed=3):
        """The files of a run of the command on a graph with many loops, with vectors by name."""
        links = loops_graph(seed, pairs=60, triples=20, n=9000)
        *_, loops, cuts = self.made(links)
        lines = lambda rows: "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows)  # noqa: E731
        at = {n: self.folder / n for n in ("loops.jsonl", "cuts.jsonl", "full_graph_cuts.json", "meaning_gate.json",
                                           "out.json", "roster.jsonl")}
        at["loops.jsonl"].write_text(lines(loops))
        at["cuts.jsonl"].write_text(lines(cuts))
        sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()  # noqa: E731
        good = {**quiet(G.compare, self.path, loops)[0], "loops_sha256": sha(at["loops.jsonl"]),
                "groups_sha256": sha(at["cuts.jsonl"]), "commit": "old"}
        at["meaning_gate.json"].write_text(json.dumps({"titles": {"files": {"model": "1"}}}))

        def encode(texts, batch, at_once, files):
            self.assertEqual(files, {"model": "1"})
            return by_name(texts)[0], {"encoder": E.MODEL, "revision": E.REVISION, "prefix": E.PREFIX, "device": "cpu",
                                       "files": files}

        def run(commit="abc", status="", encode=encode, **changed):
            at["full_graph_cuts.json"].write_text(json.dumps({**good, **changed}))
            here = {"rev-parse": "abc", "status": status}
            with mock.patch.object(F, "git", lambda first, *_: here[first]), mock.patch.object(E, "e5", encode):
                quiet(H.main, [str(self.path), str(at["loops.jsonl"]), str(at["cuts.jsonl"]), "--commit", commit,
                               "--receipt", str(at["full_graph_cuts.json"]), "--gate", str(at["meaning_gate.json"]),
                               "--out", str(at["out.json"]), "--roster", str(at["roster.jsonl"])])
        return at, good, run, sha

    def test_the_run_stops_on_anything_else(self):
        at, good, run, sha = self.commanded()
        fewer = json.loads(json.dumps(good["groups"]))
        fewer["entropy_in_a_pair"]["could_go_against_counts"] -= 1

        def never(*_, **__):
            raise AssertionError("encoded although an input is wrong")

        def change(texts, *_, **__):
            self.path.write_text(self.path.read_text() + "x\ty\n")
            return by_name(texts)
        for bad in (dict(commit="abd"), dict(status=" M x"), dict(groups_sha256="0"), dict(loops_sha256="0"),
                    dict(graph={"sha256": "0"}), dict(groups=fewer)):
            with self.assertRaises(SystemExit, msg=bad):
                run(**{"encode": never, **bad})
        for encode in (lambda t, *_, **__: (by_name(t)[0] * 2, {}), lambda t, *_, **__: (by_name(t)[0][:, :99], {}),
                       lambda t, *_, **__: (by_name(t)[0][1:], {}), lambda t, *_, **__: (by_name(t)[0] * np.nan, {})):
            with self.assertRaises(E.BadTitles):
                run(encode=encode)
        self.assertRaises(SystemExit, run, encode=change)
        self.assertFalse(at["out.json"].exists() or at["roster.jsonl"].exists())

    def test_from_the_command_to_a_score(self):
        at, good, run, sha = self.commanded()
        run()
        self.assertRaises(SystemExit, run)
        out, parts = json.loads(at["out.json"].read_text()), sorted(self.folder.glob("roster.jsonl.b64.*"))
        self.assertEqual(gzip.decompress(base64.b64decode("".join(p.read_text().strip() for p in parts))),
                         at["roster.jsonl"].read_bytes())
        self.assertEqual((out["roster_parts"], out["roster_sha256"]), (len(parts), sha(at["roster.jsonl"])))

        ballot, result = self.folder / "ballot", self.folder / "result.json"

        def call(*args):
            with mock.patch.object(B, "RESULTS", self.folder), mock.patch.object(M, "TOPICS", 5), \
                    mock.patch.object(F, "git", lambda first, *_: {"rev-parse": "abc", "status": ""}[first]):
                quiet(B.main, [str(x) for x in args])

        def stops(*args):
            with self.assertRaises((SystemExit, OSError), msg=args):
                call(*args)

        # a roster that isn't what the run must give makes no ballot
        text, lines = at["out.json"].read_text(), at["roster.jsonl"].read_text()
        rows = [json.loads(x) for x in lines.splitlines()]

        def spoiled(change=None, **changed):
            some = json.loads(json.dumps(rows))
            if change:
                change(some)
            data = "".join(json.dumps(r) + "\n" for r in some)
            at["roster.jsonl"].write_text(data)
            at["out.json"].write_text(json.dumps({**out, "roster_sha256": hashlib.sha256(data.encode()).hexdigest(), **changed}))
            stops("make", at["roster.jsonl"], "--entropy", at["out.json"], "--out", ballot)
            self.assertFalse(ballot.exists())
        k = next(i for i, r in enumerate(rows) if r["entropy"] and r["entropy"]["says"] == "against counts")
        one = lambda rows: rows[k]["entropy"]  # noqa: E731
        spoiled(planned=False)
        spoiled(encoder={**out["encoder"], "files": {}})
        spoiled(entropy_goes_to_the_judges=not out["entropy_goes_to_the_judges"])
        spoiled(cuts_sha256="0")
        spoiled(numbers=64)
        spoiled(lambda rows: rows.pop())
        spoiled(lambda rows: one(rows).update(says="as counts"))
        spoiled(lambda rows: one(rows).update(h=one(rows)["h"][::-1]))
        spoiled(lambda rows: one(rows).update(topic_counts=one(rows)["topic_counts"][::-1]))
        spoiled(lambda rows: rows[k]["cuts"].update(entropy=rows[k]["cuts"]["counts"]))
        spoiled(lambda rows: [r["cluster"].update(primary=1) for r in rows if r["primary"]],
                clusters_primary={**out["clusters_primary"], "effective": 1.0})
        at["out.json"].write_text(text)
        at["roster.jsonl"].write_text(lines + " ")
        stops("make", at["roster.jsonl"], "--entropy", at["out.json"], "--out", ballot)
        at["roster.jsonl"].write_text(lines)

        call("make", at["roster.jsonl"], "--entropy", at["out.json"], "--out", ballot)
        stops("make", at["roster.jsonl"], "--entropy", at["out.json"], "--out", ballot)
        frozen = sha(ballot / "frozen.json")
        self.assertFalse(json.loads((ballot / "frozen.json").read_text())["rehearsal"])
        pin = ["pin", ballot, "--frozen", frozen]
        stops(*pin)                                                                 # no answers yet
        packets = [p for p in ballot.glob("*.txt")]
        for p in packets:
            self.assertNotRegex(p.read_text().split("nothing else.")[1], r"(?i)count|order|entropy|cut|group")
            numbers = re.findall(r"^(\d{3})  ", p.read_text(), re.M)
            p.with_name(p.stem + ".answers.txt").write_text("".join(f"{n} yes\n" for n in numbers))
        stops(*pin)                                                                 # nor who the judges were
        told = {j: {"model": j + "-1", "how": "a fresh session", "packets": {
            p.stem: {"session": f"s {p.stem}", "blind": "saw the packet only"} for p in packets if p.stem.startswith(j)}}
                for j in B.JUDGES}
        packet = lambda **x: {**told, "gemini": {**told["gemini"], "packets": {  # noqa: E731
            **told["gemini"]["packets"], "gemini_00": {"session": "s gemini_00", "blind": "saw the packet only", **x}}}}
        for bad in ({"claude": "one", "gemini": "two"}, {"claude": told["claude"]},
                    {**told, "gemini": {**told["gemini"], "packets": {}}}, {**told, "gemini": {**told["gemini"], "model": " "}},
                    packet(session="s claude_00"), packet(session=""), packet(blind=""), packet(failed="s 9")):
            (ballot / "judges.json").write_text(json.dumps(bad))
            stops(*pin)
        (ballot / "judges.json").write_text(json.dumps(told))
        for extra in ("claude_00.answers2.txt", "claude_99.bad.txt"):
            (ballot / extra).write_text("001 yes\n")
            stops(*pin)
            (ballot / extra).unlink()
        (ballot / "gemini_00.bad.txt").write_text("sorry\n")
        for bad in (told, packet(failed="s gemini_01")):                            # who failed has to be there, and be another
            (ballot / "judges.json").write_text(json.dumps(bad))
            stops(*pin)
        (ballot / "judges.json").write_text(json.dumps(packet(failed="s 9")))
        stops("pin", ballot, "--frozen", "0" * 64)
        call(*pin)
        stops(*pin)
        answers = sha(ballot / "answers.json")

        def score(frozen=frozen, answers=answers):
            return ["score", at["roster.jsonl"], ballot, "--frozen", frozen, "--answers", answers, "--out", result]
        stops(*score(frozen="0"))
        stops(*score(answers="0"))
        for path in (packets[0], packets[0].with_name(packets[0].stem + ".answers.txt"), ballot / "key.json",
                     ballot / "judges.json", at["roster.jsonl"]):
            before = path.read_text()
            path.write_text(before.replace("yes", "no") if "answers" in path.name else before + " ")
            stops(*score())
            path.write_text(before)
        self.assertFalse(result.exists())
        call(*score())
        self.assertEqual(json.loads(result.read_text())["primary"]["even"], out["clusters_primary"]["groups"])
        stops(*score())

    def test_a_rehearsal_says_so(self):
        at, good, run, sha = self.commanded()
        run()
        out = json.loads(at["out.json"].read_text())
        at["out.json"].write_text(json.dumps({**out, "planned": False}))
        with mock.patch.object(B, "RESULTS", self.folder):
            quiet(B.main, ["make", str(at["roster.jsonl"]), "--entropy", str(at["out.json"]), "--rehearsal",
                           "--out", str(self.folder / "ballot")])
        self.assertTrue(json.loads((self.folder / "ballot" / "frozen.json").read_text())["rehearsal"])


class Encoder(unittest.TestCase):
    def test_in_parts_as_in_one(self):
        """With stand-ins for the two libraries, which CI doesn't have."""
        with tempfile.TemporaryDirectory() as folder:
            snapshot = Path(folder) / E.REVISION
            snapshot.mkdir()
            (snapshot / "model").write_text("weights")
            loaded = []

            class Model:
                def __init__(self, path, **how):
                    loaded.append((path, how))

                def parameters(self):
                    return [types.SimpleNamespace(device=types.SimpleNamespace(type="cpu"))]

                def encode(self, texts, **how):
                    return np.array([[len(t), ord(t[-1])] for t in texts], dtype=np.float32)
            parts = {"huggingface_hub": types.SimpleNamespace(snapshot_download=lambda *_, **__: str(snapshot)),
                     "sentence_transformers": types.SimpleNamespace(SentenceTransformer=Model)}
            texts, files = [f"title {k}" for k in range(11)], E.files_of(snapshot)
            with mock.patch.dict(sys.modules, parts), mock.patch.dict("os.environ"):
                whole, about = quiet(E.e5, texts, 64)
                some, _ = quiet(E.e5, texts, 64, 4, files)
                self.assertEqual((some.tolist(), len(some), about["files"]), (whole.tolist(), 11, files))
                self.assertEqual(loaded[0][1], {"device": "cpu", "trust_remote_code": False})
                with self.assertRaises(E.BadTitles):
                    quiet(E.e5, texts, 64, 4, {"model": "0"})
            self.assertEqual(len(loaded), 2)                                        # other files are never loaded


class Bounded(unittest.TestCase):
    def ran(self, code, **limits):
        with tempfile.TemporaryDirectory() as folder:
            log = Path(folder) / "log"
            out = R.run([sys.executable, "-c", code], log, **{"most": 2**30, "seconds": 20, "look": 0.05, **limits})
            self.assertRaises(FileExistsError, R.run, ["true"], log, 1, 1)
            return (*out, log.read_text())

    def test_limits(self):
        code, why, peak, log = self.ran("print('hello'); raise SystemExit(3)")
        self.assertEqual((code, why), (3, None))
        self.assertIn("hello", log)
        self.assertIn("exit 3", log)
        # a child of the command counts, and doesn't outlive it
        child = "import subprocess, sys, time; subprocess.run([sys.executable, '-c', {!r}])"
        code, why, peak, log = self.ran(child.format("import time; x = bytearray(300 << 20); time.sleep(60)"), most=200 << 20)
        self.assertEqual(why, "memory")
        self.assertGreater(peak, 200 << 20)
        code, why, _, log = self.ran("print('begun', flush=True); import time; time.sleep(60)", seconds=0.5)
        self.assertEqual(why, "time")
        self.assertIn("begun", log)
        self.assertEqual(self.ran("import time; time.sleep(60)", reserve=2**60)[1], "too little memory free")


def fake_rows(n, larger=0, entropy=0):
    """``n`` pairs, ``larger`` groups of three and ``entropy`` pairs of the other set."""
    rows, j = [], 0
    for g in range(n + larger + entropy):
        titles = [f"g{g}_{x}" for x in "abc"[:3 if n <= g < n + larger else 2]]
        a, b = titles[:2]
        links = {str(j): [a, b], str(j + 1): [b, a]}
        cuts = {"file_order": [j], "counts": [j + 1], "entropy": [j]}
        if len(titles) == 3:                                    # both cut one more link, the same one
            links[str(j + 2)] = [b, titles[2]]
            cuts = {"file_order": [j, j + 2], "counts": [j + 1, j + 2]}
        j += 3
        rows.append({"group": g, "titles": titles, "admin": g % 10 == 0, "links": links, "cuts": cuts,
                     "primary": g < n + larger, "cluster": {"primary": g, "entropy": g},
                     "cluster_with_hubs": {"primary": g // 2, "entropy": g},
                     "entropy": {"says": "against counts"} if g >= n + larger else None})
    return rows


class Ballot(unittest.TestCase):
    def made(self, rows, entropy=True):
        return B.make(rows, entropy, "How.\n\n")

    def said(self, key, answer):
        return {j: {n: answer(j, key["links"][i], n) for n, i in numbers.items()} for j, numbers in key["numbers"].items()}

    def test_what_a_judge_gets(self):
        rows = fake_rows(70, 30, 25)
        files, key = self.made(rows)
        self.assertEqual((files, key), self.made(json.loads(json.dumps(rows))))
        self.assertEqual(len(key["links"]), 2 * 125)                                # the link both cut isn't asked
        self.assertEqual(len(key["repeats"]), 20)
        orders = []
        for judge in B.JUDGES:
            asked, order = Counter(), []
            for name in sorted(f for f in files if f.startswith(judge)):
                lines = [x for x in files[name].splitlines() if re.match(r"\d{3}  ", x)]
                numbers = [x[:3] for x in lines]
                at = [key["numbers"][judge][n] for n in numbers]
                for x, i in zip(lines, at):
                    up, down = key["links"][i]["titles"]
                    self.assertEqual(x[5:], f"{down} | {up}".replace("_", " "))
                self.assertEqual(len({frozenset(key["links"][i]["titles"]) for i in at}), len(at))
                self.assertLessEqual(len(at), 60)
                asked.update(at)
                order += at
            self.assertEqual({i for i, k in asked.items() if k == 2}, set(key["repeats"]))
            self.assertEqual((len(asked), max(asked.values())), (250, 2))
            orders.append(order)
        self.assertNotEqual(*orders)
        self.assertTrue(all("primary" in key["links"][i]["sets"] for i in key["repeats"]))
        self.assertEqual(len(self.made(rows, entropy=False)[1]["links"]), 200)

    def test_score_by_hand(self):
        rows = fake_rows(60, 20, 25)
        key = self.made(rows)[1]
        # counts cut the link (b, a). In groups 0 to 59 it is the bad one, in 60 to 69 the good one;
        # 70 to 74 come out even, and 75 to 79 have a link one judge can't say.

        def answer(judge, link, number):
            g, first = link["group"], link["titles"][0].endswith("_a")
            if g < 60:
                return "yes" if first else "no" if judge == "claude" else "partly" if g < 10 else "no"
            if g < 70:
                return "no" if first else "yes"
            return "partly" if g < 75 else "unsure" if first and judge == "gemini" else "yes"
        out = B.tally(rows, True, key, self.said(key, answer))
        t = out["primary"]
        self.assertEqual([t[k] for k in ("won", "lost", "even", "unresolved", "decided")], [60, 10, 5, 5, 70])
        self.assertEqual((t["wins_needed"], t["verdict"]), (44, "counts choose better links than file order"))
        self.assertAlmostEqual(t["power_at_two_in_three"], 0.79, 2)
        self.assertEqual(t["two_categories"], {"won": 60})
        self.assertEqual([[x[k] for k in ("won", "lost", "decided")] for x in t["if_every_unresolved_one_were"].values()],
                         [[65, 10, 75], [60, 15, 75]])
        both = out["judges"]["primary"]
        self.assertEqual((both["both_unsure"], both["one_unsure"]), (0, 5))
        self.assertAlmostEqual(both["agreement_where_both_could_say"], 145 / 155)
        self.assertEqual(sum(t["without_admin_titles"].values()), 72)
        self.assertAlmostEqual(out["judges"]["primary"]["agreement"], 1 - 15 / 160)
        self.assertEqual(out["judges"]["same_again"], {"claude": 20, "gemini": 20})
        self.assertEqual(out["entropy"]["unresolved"], 25)
        self.assertIn("exploratory", out["entropy"]["verdict"])

    def test_the_link_with_the_lower_score_should_go(self):
        rows = fake_rows(1)
        for up, down, want in (("yes", "no", "won"), ("partly", "yes", "lost"), ("no", "no", "even"),
                               ("unsure", "no", "unresolved")):
            score = {0: B.SAYS[up], 1: B.SAYS[down]}                                # counts cut link 1
            B.groups_of(rows, False)
            self.assertEqual(B.one_set("primary", rows, score, B.SETS["primary"])[1], [[0, want]])

    def test_only_the_first_copy_counts(self):
        rows = fake_rows(50)
        key = self.made(rows)[1]
        seen = set()

        def answer(judge, link, number):
            again = (judge, link["link"]) in seen
            seen.add((judge, link["link"]))
            good = link["titles"][0].endswith("_a")
            return "yes" if good != again else "no"
        said = {j: {n: answer(j, key["links"][numbers[n]], n) for n in sorted(numbers)} for j, numbers in key["numbers"].items()}
        out = B.tally(rows, False, key, said)
        self.assertEqual(out["primary"]["won"], 50)
        self.assertEqual(out["judges"]["same_again"], {"claude": 0, "gemini": 0})
        self.assertEqual(out["primary"]["verdict"], "can't be judged this way")

    def test_verdicts(self):
        def said(won, lost, cluster=None, agree=0.9, again=20, hubs=None):
            t = {"won": won, "lost": lost, "decided": won + lost, **B.sign_test(won, lost)}
            cluster = cluster or list(range(won + lost))
            for name, c in (("", cluster), ("_with_hubs", hubs or cluster)):
                t["effective_clusters" + name] = B.effective(c)
                t["interval_by_cluster" + name] = B.interval([1] * won + [0] * lost, c)
            text, hangs = B.verdict(t, {"primary": {"agreement": agree}, "same_again": {"a": 20, "b": again}})
            self.assertEqual(hangs, bool(hubs))
            return text
        self.assertEqual(said(60, 20), "counts choose better links than file order")
        self.assertEqual(said(60, 20, hubs=[0] * 80), "counts choose better links than file order")
        self.assertEqual(said(20, 60), "file order chooses better links than counts")
        self.assertEqual(said(40, 38), "no difference shown")
        self.assertEqual(said(39, 0), "inconclusive: too few groups decided")
        self.assertEqual(said(60, 20, agree=0.69), "can't be judged this way")
        self.assertEqual(said(60, 20, again=13), "can't be judged this way")
        self.assertEqual(said(60, 20, [0] * 60 + list(range(1, 21))), "inconclusive: too few groups that stand apart")
        self.assertEqual(said(50, 30, [k // 4 for k in range(50)] + [13 + k // 3 for k in range(30)]),
                         "inconclusive: the sign test and the clusters disagree")

    def test_sign_test(self):
        self.assertEqual([B.sign_test(n, 0)["wins_needed"] for n in (5, 20, 40, 70, 96)], [None, 15, 27, 44, 59])
        self.assertAlmostEqual(B.sign_test(59, 37)["p"], 0.03155, 5)
        self.assertAlmostEqual(B.sign_test(59, 37)["power_at_two_in_three"], 0.8823, 4)
        self.assertEqual(B.sign_test(3, 3)["p"], 1.0)

    def test_answers(self):
        packet = "Do it.\n\n001  A | B\n002  C 1 | D\n"
        self.assertEqual(B.answers(packet, "001 yes\n\n002: No\n"), {"001": "yes", "002": "no"})
        for bad in ("001 yes\n", "001 yes\n002 maybe\n", "001 yes\n001 no\n002 no\n", "Here:\n001 yes\n002 no\n", "001 yes\n003 no\n"):
            with self.assertRaises(ValueError, msg=bad):
                B.answers(packet, bad)


if __name__ == "__main__":
    unittest.main()
