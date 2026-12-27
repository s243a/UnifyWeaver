# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""CPU checks for full_graph_loops.py of examples/ptx_category_neighbours: groups, cuts and
categories below against cycle_cuts.py and plain walks, on the slices and on small graphs."""

import contextlib
import io
import json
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
import full_graph_loops as F  # noqa: E402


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

    def test_slices_are_the_pinned_ones(self):
        self.assertGreater(len(F.slice_titles()), 30_000)
        with self.assertRaises(SystemExit):
            F.slice_titles({"wide_enwiki": "0" * 64})


if __name__ == "__main__":
    unittest.main()
