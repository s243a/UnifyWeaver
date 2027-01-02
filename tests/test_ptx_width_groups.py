# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""CPU checks for examples/ptx_category_neighbours/width_groups.py, on a small graph:
all four builds answer every row, and its GPU stage runs dry and stops at a wrong
row. The compiler's side is in test_ptx_widths.py."""

import contextlib
import io
import json
import re
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "examples" / "ptx_category_neighbours"))
sys.path.insert(0, str(REPO / "tests"))

import categories as C  # noqa: E402
import width_groups as G  # noqa: E402
from test_ptx_category_neighbours import random_graph  # noqa: E402

REAL = G.groups_text


def small(_name="small"):
    g = random_graph(5, n=24, links=60)
    g.name = "wide_simplewiki"
    return g


def groups(data, build):
    """groups_wide_simplewiki.pl for the small graph: steps of 1, 2 and 3 parents."""
    text = REAL(data, build)
    if text is None:
        return None
    for a, b in (("max_answers(27)", f"max_answers({small().max_parents})"), ("[3, 7, 10]", "[1, 2, 3]"),
                 ("/4-3]", "/4-1]"), ("/4-7]", "/4-2]"), ("/4-10]", "/4-3]")):
        text = text.replace(a, b)
    return text


def on_small(test):
    return mock.patch.object(C, "load", small)(mock.patch.object(G, "groups_text", groups)(test))


class GroupsFileTest(unittest.TestCase):
    def test_what_each_build_takes(self):
        for data in ("wide_simplewiki", "wide_enwiki"):
            both, tables, kernels = (G.groups_text(data, b) for b in ("groups", "padding", "widths"))
            self.assertIsNone(G.groups_text(data, "one"))
            self.assertEqual((both.count("padding(["), both.count(":- ptx_predicate(")), (3, 5))
            self.assertEqual((tables.count("padding(["), tables.count(":- ptx_predicate(")), (3, 0))
            self.assertEqual((kernels.count("padding(["), kernels.count(":- ptx_predicate(")), (0, 5))
            self.assertEqual(tables.count(":- ptx_table("), 3)

    def test_the_declared_widths_are_the_graphs(self):
        for data in ("wide_simplewiki", "wide_enwiki"):
            most = re.search(r"broader/4, +\[max_answers\((\d+)\)", G.groups_text(data, "groups"))[1]
            self.assertEqual(int(most), C.load(data).max_parents)


@unittest.skipUnless(shutil.which("swipl") and G.R.HAVE_TORCH, "needs swipl and torch")
class BuildsTest(unittest.TestCase):
    @on_small
    def test_every_build_is_right(self):
        cells = {}
        for pred in ("related/3", "near3/8"):
            for build in G.BUILDS:
                rec = G.check("wide_simplewiki", pred, build)
                self.assertNotIn("refused", rec)
                self.assertEqual((rec["wrong"], rec["swi_wrong"]), (0, 0), rec)
                if build in ("widths", "groups"):
                    self.assertEqual(set(rec["alone_wrong"].values()), {0}, rec)
                    self.assertEqual(sum(rec["answered"].values()), rec["rows"])
                    self.assertEqual(sum(rec["batch"]["start"].values()), 262144)
                    self.assertEqual(any(rec["moved_on"].values()), pred == "near3/8", rec)
                size = G.sizes("wide_simplewiki", pred, build)
                cells[pred, build] = size["cells"]
                ops = [k["ir_ops"] for k in size["kernels"]]
                self.assertEqual(ops, sorted(ops))
            self.assertLess(cells[pred, "groups"], cells[pred, "one"])
            self.assertLess(cells[pred, "groups"], cells[pred, "widths"])

    @on_small
    def test_a_wrong_row_shows(self):
        # A kernel that says 1 more than it found, on the narrowest width only.
        real = G.on_arrays

        def spoiled(op):
            real(op)
            inner = op._launch_rows

            def launch(kin, out, *rest):
                inner(kin, out, *rest)
                if len(op.rp.case["ops"]) < 120:
                    out[:, 0] += 1
            op._launch_rows = launch
            return op
        with mock.patch.object(G, "on_arrays", spoiled):
            rec = G.check("wide_simplewiki", "related/3", "groups")
        self.assertGreater(rec["wrong"], 0)
        self.assertGreater(rec["alone_wrong"]["1"], 0)

    @on_small
    def test_gpu_stage_runs_dry(self):
        job, refused, _ = G.gpu_job("wide_simplewiki", "near/4", G.BUILDS, [8, 40], 1, 3)
        self.assertEqual(refused, {})
        self.assertEqual(len(job["want"]), 40)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "job.json"

            def run():
                path.write_text(json.dumps(job))
                with contextlib.redirect_stdout(io.StringIO()) as out:
                    code = G.child(str(path), True)
                return code, json.loads(out.getvalue()[7:])
            code, res = run()
            self.assertEqual((code, set(res["builds"])), (0, set(G.BUILDS)))
            for b, one in res["builds"].items():
                self.assertEqual((one["wrong"], one["checked"]), (0, 40 + len(job["edges"])))
                self.assertEqual(set(one["ms"]), {"8", "40"})
                self.assertEqual(set(one["rows"]), {"8", "40"} if b in ("widths", "groups") else set())
            steps = res["builds"]["groups"]["steps_ms"]["40"]
            self.assertTrue({"sort", "gather", "scatter"} < set(steps), steps)
            (first, *more), *rest = job["want"][7]
            job["want"][7] = [[first + 1, *more], *rest]
            code, res = run()
            self.assertEqual((code, [one["wrong"] for one in res["builds"].values()]), (3, [1] * 4))
            self.assertEqual([one["ms"] for one in res["builds"].values()], [{}] * 4)

    @unittest.skipIf(G.R.HAVE_TORCH and G.R.torch.cuda.is_available(), "needs no CUDA")
    def test_gpu_needs_a_gpu(self):
        with contextlib.redirect_stderr(io.StringIO()) as err, mock.patch.object(sys, "argv", ["w", "gpu"]):
            self.assertEqual(G.main(), 1)
        self.assertIn("no CUDA device", err.getvalue())


if __name__ == "__main__":
    unittest.main()
