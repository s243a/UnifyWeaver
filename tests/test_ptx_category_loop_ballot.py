# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""CPU checks for full_graph_entropy.py and loop_ballot.py of examples/ptx_category_neighbours: entropy and
clusters against plain walks, what a judge gets to see, and the score by hand."""

import contextlib
import hashlib
import io
import json
import math
import random
import re
import sys
import tempfile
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


def quiet(call, *args):
    with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
        return call(*args)


def by_name(texts, many=5):
    """Vectors that make the topic the rest of the title's number after division by ``many``."""
    return np.eye(many)[[int(t.rsplit("t", 1)[1]) % many for t in texts]], {"encoder": "by name"}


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

    def test_from_the_command_to_a_score(self):
        links = loops_graph(3, pairs=40, triples=20, n=900)
        *_, loops, cuts = self.made(links)
        lines = lambda rows: "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows)  # noqa: E731
        files = {n: self.folder / n for n in ("loops.jsonl", "cuts.jsonl", "receipt.json", "out.json", "roster.jsonl")}
        files["loops.jsonl"].write_text(lines(loops))
        files["cuts.jsonl"].write_text(lines(cuts))
        sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()  # noqa: E731
        good = {"loops_sha256": sha(files["loops.jsonl"]), "groups_sha256": sha(files["cuts.jsonl"]), "commit": "old",
                "graph": {"sha256": sha(self.path)}}

        def run(commit="abc", status="", **changed):
            files["receipt.json"].write_text(json.dumps({**good, **changed}))
            here = {"rev-parse": "abc", "status": status}
            with mock.patch.object(F, "git", lambda first, *_: here[first]), mock.patch.object(E, "e5",
                                                                                               lambda t, *_, **__: by_name(t)):
                quiet(H.main, [str(self.path), str(files["loops.jsonl"]), str(files["cuts.jsonl"]), "--commit", commit,
                               "--receipt", str(files["receipt.json"]), "--out", str(files["out.json"]),
                               "--roster", str(files["roster.jsonl"])])
        for bad in (dict(commit="abd"), dict(status=" M x"), dict(groups_sha256="0"), dict(loops_sha256="0"),
                    dict(graph={"sha256": "0"})):
            with self.assertRaises(SystemExit, msg=bad):
                run(**bad)
            self.assertFalse(files["out.json"].exists() or files["roster.jsonl"].exists())
        run()
        self.assertRaises(SystemExit, run)
        import base64
        import gzip
        out, parts = json.loads(files["out.json"].read_text()), sorted(self.folder.glob("roster.jsonl.b64.*"))
        self.assertEqual(gzip.decompress(base64.b64decode("".join(p.read_text().strip() for p in parts))),
                         files["roster.jsonl"].read_bytes())
        self.assertEqual((out["roster_parts"], out["roster_sha256"]), (len(parts), sha(files["roster.jsonl"])))

        ballot, result = self.folder / "ballot", self.folder / "result.json"
        make = ["make", str(files["roster.jsonl"]), "--entropy", str(files["out.json"]), "--out", str(ballot)]
        quiet(B.main, make)
        self.assertRaises(FileExistsError, quiet, B.main, make)
        score = ["score", str(files["roster.jsonl"]), str(ballot), "--out", str(result)]
        self.assertRaises(SystemExit, quiet, B.main, score)                         # no answers yet
        packets = [p for p in ballot.glob("*.txt")]
        for p in packets:
            self.assertNotRegex(p.read_text().split("nothing else.")[1], r"(?i)count|order|entropy|cut|group|\d{4}")
            numbers = re.findall(r"^(\d{3})  ", p.read_text(), re.M)
            p.with_name(p.stem + ".answers.txt").write_text("".join(f"{n} yes\n" for n in numbers))
        quiet(B.main, score)
        self.assertEqual(json.loads(result.read_text())["primary"]["even"], out["clusters_primary"]["groups"])
        result.unlink()
        packets[0].write_text(packets[0].read_text() + " ")
        self.assertRaises(SystemExit, quiet, B.main, score)                         # a packet was changed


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
        def said(won, lost, cluster=None, agree=0.9, again=20):
            t = {"won": won, "lost": lost, "decided": won + lost, **B.sign_test(won, lost)}
            cluster = cluster or list(range(won + lost))
            t["effective_clusters"] = B.effective(cluster)
            t["interval_by_cluster"] = B.interval([1] * won + [0] * lost, cluster)
            return B.verdict(t, {"primary": {"agreement": agree}, "same_again": {"a": 20, "b": again}})
        self.assertEqual(said(60, 20), "counts choose better links than file order")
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
