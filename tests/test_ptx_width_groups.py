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

    def gpu(self, *more):
        """main()'s gpu stage on the simulator: exit code, receipts, stderr."""
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "gpu.jsonl"
            argv = ["w", "gpu", "--dry-run", "--data", "wide_simplewiki", "--preds", "near/4", "--R", "8,40",
                    "--warmups", "1", "--trials", "3", "--out", str(out), *more]
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()) as err, \
                    mock.patch.object(sys, "argv", argv):
                code = G.main()
            recs = [json.loads(l) for l in out.read_text().splitlines()] if out.exists() else []
            with contextlib.redirect_stdout(io.StringIO()) as said:
                whole = G.report([str(out)]) if recs else None
        return code, recs, err.getvalue(), whole, said.getvalue()

    @on_small
    def test_gpu_stage_runs_dry(self):
        code, recs, _, whole, said = self.gpu()
        self.assertEqual((code, [r["kind"] for r in recs]), (0, ["gpu_start", "gpu", "gpu_end"]))
        self.assertTrue(whole)
        self.assertIn("Not the run that decides", said)
        builds = recs[1]["builds"]
        self.assertEqual(set(builds), set(G.BUILDS))
        for b, one in builds.items():
            self.assertEqual(one["wrong"], 0)
            self.assertGreater(one["checked"], 40)
            self.assertEqual({n: [len(v) for v in ms.values()] for n, ms in one["ms"].items()}, {"8": [3, 3], "40": [3, 3]})
            self.assertEqual(set(one["rows"]), {"8", "40"} if b in ("widths", "groups") else set())
        self.assertEqual(len({json.dumps(one["answers_sha256"]) for one in builds.values()}), 1)

    @on_small
    def test_nothing_is_timed_after_a_wrong_row(self):
        job, _, _ = G.gpu_job("wide_simplewiki", "near/4", G.BUILDS, [8, 40], 1, 3)
        (first, *more), *rest = job["want"][7]
        job["want"][7] = [[first + 1, *more], *rest]
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "job.json").write_text(json.dumps(job))
            with contextlib.redirect_stdout(io.StringIO()) as out:
                code = G.child(str(Path(d) / "job.json"), True)
        res = json.loads(out.getvalue()[7:])
        self.assertEqual((code, [one["wrong"] for one in res["builds"].values()]), (3, [1] * 4))
        self.assertEqual([one["ms"] for one in res["builds"].values()], [{}] * 4)
        want = G.expected("wide_simplewiki", "near/4", job, {})
        self.assertEqual(sum("rows wrong" in p for p in G.problems(want, 3, True, res)), 4)

    @on_small
    def test_a_receipt_with_anything_missing_is_refused(self):
        job, _, _ = G.gpu_job("wide_simplewiki", "near/4", G.BUILDS, [8, 40], 1, 3)
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "job.json").write_text(json.dumps(job))
            with contextlib.redirect_stdout(io.StringIO()) as out:
                self.assertEqual(G.child(str(Path(d) / "job.json"), True), 0)
        text = out.getvalue()[7:]
        want = G.expected("wide_simplewiki", "near/4", job, {})
        self.assertEqual(G.problems(want, 3, True, json.loads(text)), [])
        self.assertTrue(G.problems(want, 3, True, {}))
        self.assertTrue(G.problems(want, 3, False, json.loads(text)))      # the simulator is no card

        def spoiled(change):
            res = json.loads(text)
            change(res, res["builds"]["groups"])
            self.assertEqual(len(G.problems(want, 3, True, res)), 1, G.problems(want, 3, True, res))
        spoiled(lambda r, g: r["builds"].pop("one"))
        spoiled(lambda r, g: g.update(checked=g["checked"] - 1))
        spoiled(lambda r, g: g["ms"].pop("8"))
        spoiled(lambda r, g: g["ms"]["40"]["resident"].pop())
        spoiled(lambda r, g: g["ms"]["40"]["end_to_end"].__setitem__(0, float("nan")))
        spoiled(lambda r, g: g["ms"]["40"]["end_to_end"].__setitem__(0, 0.0))
        spoiled(lambda r, g: g["jit_s"].pop())
        spoiled(lambda r, g: g["jit_s"].__setitem__(0, float("inf")))
        spoiled(lambda r, g: g["answers_sha256"].update({"8": "0"}))
        spoiled(lambda r, g: r["rows_sha256"].update({"8": "0"}))
        spoiled(lambda r, g: g["rows"]["8"]["start"].__setitem__(0, 9))
        spoiled(lambda r, g: g["steps_ms"]["8"].pop("sort"))

    @on_small
    def test_only_the_known_refusals_pass(self):
        known = {("wide_simplewiki", "near/4", "one"): "anything"}
        with mock.patch.object(G, "REFUSED", known):                      # expected, and it compiled
            code, recs, err, whole, said = self.gpu()
        self.assertEqual((code, [r["kind"] for r in recs], whole), (1, ["gpu_stopped"], False))
        self.assertIn("a refusal was expected", err)
        self.assertIn("did not get to its end: wide_simplewiki near/4 one: compiled", said)
        real = G.make
        for why, go in (("list_items_past_limit(9)", 1), ("anything else", 1), ("this: anything", 0)):
            with mock.patch.object(G, "make", lambda g, b, p: why if b == "one" else real(g, b, p)), \
                    mock.patch.object(G, "REFUSED", known if why != "anything else" else {}):
                code, recs, _, _, _ = self.gpu()
            self.assertEqual(code, go, why)
        self.assertEqual(set(recs[1]["builds"]), {"padding", "widths", "groups"})

    @on_small
    def test_a_receipt_is_never_overwritten(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "gpu.jsonl"
            out.write_text("")                                            # a start that was cut off
            with contextlib.redirect_stderr(io.StringIO()) as err, mock.patch.object(
                    sys, "argv", ["w", "gpu", "--dry-run", "--out", str(out)]):
                self.assertEqual(G.main(), 1)
            self.assertEqual(out.read_text(), "")
        self.assertIn("needs a new file", err.getvalue())

    def test_the_run_is_of_one_clean_commit(self):
        sha = "a" * 40
        for head, wanted, fine in ((sha, sha, True), (sha + "+", sha, False), (sha, "b" * 40, False),
                                   (sha, None, False), (sha, sha[:9], False)):
            with mock.patch.object(G.N, "commit", lambda: head):
                if fine:
                    self.assertEqual(G.at_commit(wanted), sha)
                else:
                    with self.assertRaises(G.Stop):
                        G.at_commit(wanted)

    def whole_run(self, related=(10, 7), agg=(10, 9)):
        """A receipt of the default run on a card, as it should be."""
        ns, sha = list(map(str, G.DECIDES["R"])), "a" * 40
        wants, jobs = [], []
        for d, p in G.DECIDES["roster"]:
            refused = {b: f"ptx({why})" for (d1, p1, b), why in G.REFUSED.items() if (d1, p1) == (d, p)}
            kernels = {b: 1 if b in ("one", "padding") else 3 for b in G.BUILDS if b not in refused}
            hashes = {k: {n: f"{k} {d} {p} {n}" for n in ns} for k in ("rows_sha256", "answers_sha256")}
            wants.append({"data": d, "pred": p, "refused": refused, "rows": 99, "kernels": kernels, "sha256": {}, **hashes})
            ms = {"related/3": related, "closest_agg/3": agg}.get(p, (10, 10)) if d == "wide_simplewiki" else (10, 1)
            jobs.append({"kind": "gpu", "data": d, "pred": p, "commit": sha, "lower_s": dict.fromkeys(kernels, 1.5),
                         "device": "card", "torch": "2", "rows_sha256": hashes["rows_sha256"], "builds": {
                b: {"chain_s": 0.1, "tables_s": 0.1, "jit_s": [0.5] * k, "checked": 99, "wrong": 0,
                    "ms": {n: {c: [float(ms[b == "groups"])] * 15 for c in ("resident", "end_to_end")} for n in ns},
                    "answers_sha256": hashes["answers_sha256"],
                    "steps_ms": {n: {"sort": 1.0, "gather": 1.0, "scatter": 1.0} for n in ns} if k > 1 else {},
                    "rows": {n: {"start": [int(n), 0, 0], "moved_on": [0, 0, 0]} for n in ns} if k > 1 else {}}
                for b, k in kernels.items()}})
        return json.loads(json.dumps([{"kind": "gpu_start", "commit": sha, **G.DECIDES, "expected": wants}, *jobs,
                                      {"kind": "gpu_end", "done": 10, "of": 10}]))

    def said(self, recs):
        with contextlib.redirect_stdout(io.StringIO()) as out:
            fine = G.report_gpu(recs)
        return fine, out.getvalue()

    def test_the_rule_said_before(self):
        for related, agg, says in (((10, 7), (10, 10), "yes"), ((7, 10), (30, 10), "yes"), ((10, 8), (10, 9), "no")):
            fine, text = self.said(self.whole_run(related, agg))
            self.assertTrue(fine)
            self.assertIn(f": {says}.", text)

    def test_only_a_whole_default_run_decides(self):
        def spoiled(change, refused=True):
            recs = self.whole_run()
            recs = change(recs) or recs
            fine, text = self.said(recs)
            self.assertEqual(fine, not refused, text[-300:])
            self.assertNotIn("Worth keeping", text)
            self.assertNotIn(": yes", text)

        def dots(recs):                                  # [dot]'s receipt, which once said yes
            jobs = [r for r in recs[1:-1] if r["data"] == "wide_simplewiki" and r["pred"] in G.KEEP_PREDS]
            for r in jobs:
                r["commit"] = "b" * 40
                r["builds"] = {b: dict(one, wrong=1, ms={n: {k: v[:1] for k, v in ms.items()} for n, ms in one["ms"].items()})
                               for b, one in r["builds"].items() if b in ("one", "groups")}
            return [dict(recs[0], roster=[[r["data"], r["pred"]] for r in jobs]), *jobs, {"kind": "gpu_end", "done": 0, "of": 2}]
        spoiled(dots)
        groups = lambda r: r[1]["builds"]["groups"]                                         # noqa: E731
        spoiled(lambda r: r[:-1])
        spoiled(lambda r: r[1:])
        spoiled(lambda r: [r[0], *r[2:]])
        spoiled(lambda r: [r[0], r[2], r[1], *r[3:]])
        spoiled(lambda r: r[-1].update(done=9))
        spoiled(lambda r: r[-1].pop("of") and None)
        spoiled(lambda r: r[0].pop("expected") and None)
        spoiled(lambda r: r[1]["lower_s"].pop("groups") and None)
        spoiled(lambda r: r[1].update(commit="b" * 40))
        spoiled(lambda r: r[1].update(device="another card"))
        spoiled(lambda r: [x.update(device="cpu (simulator)") for x in r[1:-1]] and None)
        spoiled(lambda r: r[1]["builds"].pop("padding") and None)
        spoiled(lambda r: r[1]["rows_sha256"].update({"16384": "0"}))
        spoiled(lambda r: groups(r).update(wrong=1))
        spoiled(lambda r: groups(r).update(checked=98))
        spoiled(lambda r: groups(r)["ms"]["262144"]["end_to_end"].pop() and None)
        spoiled(lambda r: groups(r)["ms"]["262144"]["end_to_end"].__setitem__(3, float("nan")))
        spoiled(lambda r: groups(r)["ms"].pop("16384") and None)
        spoiled(lambda r: groups(r)["answers_sha256"].update({"262144": "0"}))
        spoiled(lambda r: (r[1]["builds"].pop("padding"), r[0]["expected"][0]["kernels"].pop("padding"),
                           r[0]["expected"][0]["refused"].update(padding="anything")) and None)
        near3 = [d == "wide_simplewiki" and p == "near3/8" for d, p in G.DECIDES["roster"]].index(True)
        spoiled(lambda r: r[0]["expected"][near3]["refused"].update(one="another reason"))
        # Whole, and not the default: its times show, and it decides nothing.
        fewer = lambda r: [one["ms"][n][k].pop() for x in r[1:-1] for one in x["builds"].values()      # noqa: E731
                           for n in one["ms"] for k in one["ms"][n]] and r[0].update(trials=14)
        spoiled(fewer, refused=False)
        spoiled(lambda r: [dict(r[0], roster=r[0]["roster"][:3], expected=r[0]["expected"][:3]), *r[1:4],
                           {"kind": "gpu_end", "done": 3, "of": 3}], refused=False)
        spoiled(lambda r: [x.update(commit="a" * 40 + "+") for x in r[:-1]] and None, refused=False)

    @unittest.skipIf(G.R.HAVE_TORCH and G.R.torch.cuda.is_available(), "needs no CUDA")
    def test_gpu_needs_a_gpu(self):
        with contextlib.redirect_stderr(io.StringIO()) as err, mock.patch.object(sys, "argv", ["w", "gpu"]):
            self.assertEqual(G.main(), 1)
        self.assertIn("no CUDA device", err.getvalue())


if __name__ == "__main__":
    unittest.main()
