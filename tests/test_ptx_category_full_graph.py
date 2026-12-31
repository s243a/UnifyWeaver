# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""CPU checks for full_graph_loops.py and full_graph_cuts.py of examples/ptx_category_neighbours:
groups, cuts and categories below against cycle_cuts.py, meaning.py and plain walks, on the
slices and on small graphs."""

import contextlib
import hashlib
import io
import json
import math
import random
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "examples" / "ptx_category_neighbours")]

import categories as C  # noqa: E402
import cycle_cuts as K  # noqa: E402
import descendants as D  # noqa: E402
import full_graph_cuts as G  # noqa: E402
import full_graph_loops as F  # noqa: E402
import meaning as M  # noqa: E402
import numpy as np  # noqa: E402


def quiet(call, *args):
    with contextlib.redirect_stderr(io.StringIO()):
        return call(*args)


class FullGraph(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "category_parent.tsv"

    def write(self, links):
        self.path.write_text("child\tparent\n" + "".join(f"{c}\t{p}\n" for p, c in links), encoding="utf-8")
        return self.path

    def test_slices_as_cycle_cuts(self):
        for name in ("wide_enwiki", "wide_simplewiki"):
            g = C.load(name)
            arcs = [(p, c) for c, p in g.links]
            out, rows, _ = quiet(F.count, REPO / "data" / "benchmark" / name / "category_parent.tsv", set())
            want = sorted((len(vs), len(own)) for vs, own in K.cyclic_parts(g.n, arcs))
            self.assertEqual(sorted((r["size"], r["links"]) for r in rows), want)
            self.assertEqual(sum(r["cut"] for r in rows if "cut" in r), 8)
            self.assertEqual((out["graph"]["categories"], out["graph"]["links"]), (g.n, len(g.links)))

    def test_small_graphs(self):
        for seed in range(150):
            rng = random.Random(seed)
            n = rng.randint(2, 14)
            arcs = list(dict.fromkeys((rng.randint(1, n), rng.randint(1, n)) for _ in range(rng.randint(1, 2 * n))))
            rng.shuffle(arcs)
            out, rows, _ = quiet(F.count, self.write([(f"t{p}", f"t{c}") for p, c in arcs]), set())
            parts = K.cyclic_parts(n, arcs)
            want = sorted((len(vs), len(own)) for vs, own in parts)
            self.assertEqual(sorted((r["size"], r["links"]) for r in rows), want, seed)
            inside = {k for _, own in parts for k in own}
            at = {v: i for i, (vs, _) in enumerate(parts) for v in vs}

            def walked(v, gone):
                down = {}
                for k, (p, c) in enumerate(arcs):
                    if k not in gone:
                        down.setdefault(p, []).append(c)
                return len(D.walk(v, down)) - 1
            sets = {frozenset(f"t{v}" for v in vs): K.smallest_sets(own, 10**6, [])[0] for vs, own in parts}
            for r in rows:
                if not r["usable"]:
                    continue
                found = sets[frozenset(r["titles"])]
                self.assertEqual((r["cut"], r["choices"]), (len(found[0]), len(found)), seed)
                own = set(parts[at[int(r["titles"][0][1:])]][1])
                for t, b, every in zip(r["titles"], r["below"], r["below_all_groups_out"]):
                    self.assertEqual((b, every), (walked(int(t[1:]), own), walked(int(t[1:]), inside)), (seed, t))
            self.assertEqual(sum(r["usable"] for r in rows), sum(len(s) > 1 for s in sets.values()), seed)
            size = {}
            for p, _ in arcs:
                size[p] = size.get(p, 0) + 1
            tied = 0
            for x in range(1, n + 1):
                groups = [at[p] for p, c in arcs if c == x and p != x and p in at and 2 <= size[p] <= F.CAP]
                tied += len(groups) > len(set(groups))
            self.assertEqual(out["picks_that_can_tie_in_a_group"], tied, seed)

    def test_known_titles_repeats_and_limits(self):
        pair = [("a", "b"), ("b", "a"), ("a", "x"), ("a", "y"), ("b", "x"), ("a", "b"), ("s", "s")]
        out, rows, _ = quiet(F.count, self.write(pair), {"zzz"})
        self.assertEqual(out["graph"]["repeated_links"], 1)
        self.assertEqual(out["usable"]["two_categories"], 1)
        self.assertEqual(out["usable"]["two_and_counts_differ"], 1)
        self.assertEqual(out["usable"]["two_and_entropy_could_differ"], 1)
        self.assertEqual((out["titles_below_in_sets_up_to_the_sample"], out["titles_below_at_most"]), (2, 2))
        self.assertEqual(out["states"], {"a choice": {"groups": 1, "two_categories": 1},          # a and b
                                         "one smallest cut": {"groups": 1, "two_categories": 0}})  # s under itself
        self.assertEqual(quiet(F.count, self.path, {"b"})[0]["usable"]["groups"], 0)
        with mock.patch.object(F, "SAMPLE", 1):                                     # a has 2 below, b has 1
            out = quiet(F.count, self.path, set())[0]
        self.assertEqual((out["titles_below_in_sets_up_to_the_sample"], out["sets_over_the_sample"],
                          out["titles_below_at_most"]), (1, 1, 2))

    def test_groups_that_run_into_a_limit_are_shown(self):
        ring = [(f"r{i}", f"r{(i + 1) % 61}") for i in range(61)]
        out = quiet(F.count, self.write(ring + [("a", "b"), ("b", "a")]), {"a"})[0]
        self.assertEqual(out["states_of_fresh"], {"too large to try": {"groups": 1, "two_categories": 0}})
        self.assertEqual((out["groups"], out["fresh"], out["usable"]["groups"]), (2, 1, 0))
        with mock.patch.object(F, "MOST_STEPS", 1):
            out = quiet(F.count, self.path, set())[0]
        self.assertEqual(out["states_of_fresh"]["not settled"], {"groups": 1, "two_categories": 1})

    def test_reversals_and_ties_apart(self):
        # Below u is the pair p, q, and below q a lot: with every group's links out, u loses it.
        links = [("u", "v"), ("v", "u"), ("u", "p"), ("p", "q"), ("q", "p"), ("q", "1"), ("q", "2"),
                 ("v", "x"), ("v", "y")]
        out, rows, _ = quiet(F.count, self.write(links), set())
        row = next(r for r in rows if "u" in r["titles"])
        found = dict(zip(row["titles"], zip(row["below"], row["below_all_groups_out"])))
        self.assertEqual(found, {"u": (4, 1), "v": (2, 2)})
        self.assertEqual((out["usable"]["two_and_reversed_with_all_groups_out"],
                          out["usable"]["two_and_a_tie_on_one_side_only"]), (1, 0))
        out = quiet(F.count, self.write(links[:-1]), set())[0]["usable"]            # 4 to 1, then 1 to 1
        self.assertEqual((out["two_and_reversed_with_all_groups_out"], out["two_and_a_tie_on_one_side_only"]), (0, 1))

    def test_bad_files_stop_the_run(self):
        for data in (b"parent\tchild\na\tb\n", b"child\tparent\na\n", b"child\tparent\na\tb\tc\n",
                     b"child\tparent\n\tb\n", b"child\tparent\na\tb\n\n", b"child\tparent\na\t\xff\n"):
            self.path.write_bytes(data)
            with self.assertRaises(SystemExit, msg=data):
                F.read(self.path)

    def test_command(self):
        out, groups = self.path.with_name("o.json"), self.path.with_name("g.jsonl")
        graph = str(self.write([("a", "b"), ("b", "a")]))
        here = {"rev-parse": "abc", "status": ""}

        def run(commit="abc", **changed):
            with mock.patch.object(F, "git", lambda first, *_: {**here, **changed}[first]), \
                    contextlib.redirect_stdout(io.StringIO()):
                quiet(F.main, [graph, "--commit", commit, "--out", str(out), "--groups", str(groups)])
        for bad in (lambda: run("abd"), lambda: run(status=" M x")):
            self.assertRaises(SystemExit, bad)
            self.assertFalse(out.exists())
        run()
        self.assertEqual(json.loads(out.read_text())["usable"]["groups"], 1)
        self.assertEqual(json.loads(groups.read_text())["titles"], ["b", "a"])
        self.assertRaises(SystemExit, run)                                          # the files are there now

    def compared(self, links):
        """compare() on what count() found, and the rows of count()."""
        path = self.write(links)
        old = [r for r in quiet(F.count, path, set())[1] if r["usable"]]
        return (*quiet(G.compare, path, old)[:2], old)

    def test_counts_against_file_order_by_hand(self):
        # Both links of a pair can go. More lies below b, so counts cut "a > b"; file order cuts the first.
        more = [("b", "x"), ("b", "y"), ("a", "z")]
        for pair, differ in (([("b", "a"), ("a", "b")], True), ([("a", "b"), ("b", "a")], False)):
            out, (row,), _ = self.compared(pair + more)
            self.assertEqual((row["counts_cut"], row["file_order_cuts"], row["differ"], row["tied"]),
                             (["a > b"], [" > ".join(pair[0])], differ, 1))
            self.assertEqual(out["groups"]["entropy_in_a_pair"],
                             {"could_go_against_counts": 0, "could_settle_a_tie": 0, "neither": 1,
                              "titles_below_at_most": 0})
            self.assertEqual(out["the_test_of_counts_against_file_order"], "infeasible")
        out, (row,), _ = self.compared([("b", "a"), ("a", "b")] + more + [("a", "w")])      # 2 and 2 below
        self.assertEqual((row["differ"], row["tied"], row["tied_only_as_percentiles"]), (False, 2, False))
        self.assertEqual(out["groups"]["all"]["counts_tie"], 1)
        self.assertEqual(out["groups"]["entropy_in_a_pair"]["could_settle_a_tie"], 1)
        out, _, _ = self.compared([("b", "a"), ("a", "b")] + more + [("a", "w"), ("b", "v")])
        self.assertEqual(out["groups"]["entropy_in_a_pair"]["could_go_against_counts"], 1)
        self.assertEqual(out["groups"]["entropy_in_a_pair"]["titles_below_at_most"], 5)
        self.assertEqual([G.verdict(n)[:14] for n in (39, 40, 69, 70)],
                         ["infeasible", "can reach the ", "can reach the ", "can reach the "])
        self.assertEqual(G.verdict(40), G.verdict(69))
        self.assertNotEqual(G.verdict(69), G.verdict(70))

    def test_counts_against_file_order_by_plain_walks(self):
        usable = ties = same_rule = 0
        for seed in range(250):
            rng = random.Random(seed)
            n = rng.randint(4, 14)
            arcs = list(dict.fromkeys((rng.randint(1, n), rng.randint(1, n)) for _ in range(rng.randint(n, 2 * n))))
            rng.shuffle(arcs)
            out, rows, old = self.compared([(f"t{p}", f"t{c}") for p, c in arcs])
            parts = K.cyclic_parts(n, arcs)
            of = {v: set(own) for vs, own in parts for v in vs}
            inside = set().union(*of.values()) if of else set()

            def walked(v, but=None):
                down = {}
                for k, (p, c) in enumerate(arcs):
                    if k != but and k not in of.get(v, ()):
                        down.setdefault(p, []).append(c)
                return set(D.walk(v, down)) - {v}
            free = []
            for k, (p, c) in enumerate(arcs):
                if k not in inside and c not in (rest := walked(p, k)):
                    free.append(math.log1p(len(rest)) - math.log1p(len(walked(c))))
            self.assertEqual((out["links_drawn"]["used"], out["links_drawn"]["parent_has_more"]),
                             (len(free), sum(d > 1e-12 for d in free)), seed)
            rank = M.Rank(free)
            by_titles = {frozenset(r["titles"]): r for r in rows}
            for vs, own in parts:
                row = by_titles.get(frozenset(f"t{v}" for v in vs))
                sets = K.smallest_sets(own, 10**6, [])[0]
                self.assertEqual(row is None, len(sets) == 1)
                if row is None:
                    continue
                wide = {v: math.log1p(len(walked(v))) for v in vs}
                total = [round(math.fsum(float(rank(wide[own[k][0]] - wide[own[k][1]])) for k in s), M.DIGITS)
                         for s in sets]
                name = lambda s: [f"t{own[k][0]} > t{own[k][1]}" for k in s]  # noqa: E731
                self.assertEqual((row["counts_cut"], row["file_order_cuts"], row["tied"]),
                                 (name(sets[total.index(min(total))]), name(sets[0]), total.count(min(total))), seed)
                usable, ties = usable + 1, ties + (row["tied"] > 1)
            if len(parts) == 1 and rows:                   # with one group both ways of counting are the same
                g = C.Graph("small", [f"t{v}" for v in range(1, n + 1)], [(c, p) for p, c in arcs])
                choice = M.Meaning(g, np.eye(n), [0] * n).cut(M.Weights(distance=0.0))
                self.assertEqual(rows[0]["counts_cut"], [f"t{arcs[k][0]} > t{arcs[k][1]}" for k in choice.links], seed)
                self.assertEqual((rows[0]["tied"] > 1, rows[0]["tied_only_as_percentiles"]),
                                 (bool(choice.tied), bool(choice.collapsed)), seed)
                same_rule += 1
        self.assertGreater(min(usable, ties, same_rule), 40)

    def test_links_are_drawn_the_same_way_each_time(self):
        rng = random.Random(1)
        links = [("t0", "t1"), ("t1", "t0")] + [(f"t{rng.randrange(i)}", f"t{i}") for i in range(2, 400)]
        with mock.patch.object(G, "DRAWN", 50):
            one, two = self.compared(links)[0]["links_drawn"], self.compared(links)[0]["links_drawn"]
        self.assertEqual(one, two)
        self.assertEqual((one["drawn"], one["used"]), (50, 50))                     # a tree: no other way down
        self.assertEqual(self.compared(links)[0]["links_drawn"]["drawn"], 398)

    def test_another_graph_than_the_census_stops(self):
        path = self.write([("a", "b"), ("b", "a"), ("a", "x")])
        old = quiet(F.count, path, set())[1]
        self.write([("a", "b"), ("b", "a"), ("a", "x"), ("a", "y")])
        with self.assertRaises(RuntimeError):
            quiet(G.compare, path, old)

    def test_command_of_the_cuts(self):
        graph = self.write([("a", "b"), ("b", "a"), ("a", "x")])
        found, _, _ = quiet(F.count, graph, set())
        rows = [r for r in quiet(F.count, graph, set())[1] if r["usable"]]
        data = "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows)
        loops, census = self.path.with_name("loops.jsonl"), self.path.with_name("census.json")
        out, groups = self.path.with_name("o.json"), self.path.with_name("g.jsonl")
        loops.write_text(data)
        good = {"groups_sha256": hashlib.sha256(data.encode()).hexdigest(), "graph": found["graph"], "commit": "old"}

        def run(commit="abc", status="", **changed):
            census.write_text(json.dumps({**good, **changed}))
            here = {"rev-parse": "abc", "status": status}
            with mock.patch.object(F, "git", lambda first, *_: here[first]), contextlib.redirect_stdout(io.StringIO()):
                quiet(G.main, [str(graph), str(loops), "--commit", commit, "--census", str(census),
                               "--out", str(out), "--groups", str(groups)])
        for bad in (dict(commit="abd"), dict(status=" M x"), dict(groups_sha256="0"), dict(graph={"sha256": "0"})):
            with self.assertRaises(SystemExit, msg=bad):
                run(**bad)
            self.assertFalse(out.exists() or groups.exists())
        run()
        self.assertEqual(json.loads(out.read_text())["groups"]["all"]["groups"], 1)
        self.assertEqual(json.loads(groups.read_text())["counts_cut"], ["b > a"])
        self.assertRaises(SystemExit, run)                                          # the files are there now

    def test_slices_are_the_pinned_ones(self):
        self.assertGreater(len(F.slice_titles()), 30_000)
        with self.assertRaises(SystemExit):
            F.slice_titles({"wide_enwiki": "0" * 64})


if __name__ == "__main__":
    unittest.main()
