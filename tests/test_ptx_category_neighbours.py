# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""CPU checks for examples/ptx_category_neighbours: the Python reference, plain
SWI, the oracle and the simulator agree on every row of small graphs, and the
GPU stage runs dry on CPU tensors."""

import contextlib
import io
import random
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "examples" / "ptx_category_neighbours"))

import categories as C  # noqa: E402
import run  # noqa: E402

CAP = 3
# d has a closest shared parent of CAP children, g .. j one of CAP + 1, b, c and e
# one of 2; b and c share two; k's two parents tie; m is an only child twice; n is
# p8's only child and shares p3b; r and p1 have no parent.
SMALL = """b p2|c p2|d p3|e p3|f p3|g p4|h p4|i p4|j p4|k p5|k p6|l p5|q p6|m p1|m p7
n p8|n p3b|o p3b|s p3b|b p3b2|c p3b2|p2 r|p3 r|p4 r|p5 r|p6 r|b p9|e p9"""


def graph(text, name="small"):
    ids, links = {}, []
    for link in text.replace("\n", "|").split("|"):
        c, p = link.split()
        links.append((ids.setdefault(c, len(ids) + 1), ids.setdefault(p, len(ids) + 1)))
    return C.Graph(name, list(ids), links)


def random_graph(seed, n=14, links=30, hub=False):
    """Random links; with ``hub`` most of them go to two parents."""
    rng, seen = random.Random(seed), {}
    while len(seen) < links:
        c, p = rng.randint(1, n), rng.choice((1, 2)) if hub and rng.random() < 0.6 else rng.randint(1, n)
        if c != p:
            seen[c, p] = None
    return C.Graph(f"random {seed}", [str(i) for i in range(1, n + 1)], list(seen))


def every_row(g, pred):
    xs = range(0, g.n + 2)                                # 0 and N + 1 are no categories
    return [[x, y] for x in xs for y in xs] if pred.startswith("related") else [[x] for x in xs]


class DataTest(unittest.TestCase):
    def test_slices(self):
        for name, cats, links, widest in (("wide_enwiki", 14368, 27860, 9), ("wide_simplewiki", 10396, 29818, 27)):
            g = C.load(name)
            self.assertEqual((g.n, len(g.links), g.max_parents), (cats, links, widest))
            self.assertEqual(len(set(g.links)), links)                         # no repeated link
            self.assertFalse([1 for c, p in g.links if c == p])

    def test_shuffled_is_the_same_graph(self):
        g = C.load("wide_enwiki")
        h = C.shuffled(g)
        self.assertEqual([(g.names[c - 1], g.names[p - 1]) for c, p in g.links],
                         [(h.names[c - 1], h.names[p - 1]) for c, p in h.links])
        a, b, to = C.Reference(g, 32), C.Reference(h, 32), {**h.relabel, 0: 0}
        for x in range(1, g.n + 1, 7):
            code, *flat = a.near3(x)
            self.assertEqual([code] + [to[v] if i % 2 == 0 else v for i, v in enumerate(flat)],
                             b.near3(to[x]))

    def test_shuffled_gets_the_same_rows(self):
        g = C.load("wide_enwiki")
        h = C.shuffled(g)
        for pred in ("near/4", "related/3"):
            a, b = (run.rows_for(x, pred, 500) for x in (g, h))
            self.assertEqual([[g.names[i - 1] for i in r] for r in a], [[h.names[i - 1] for i in r] for r in b])
        self.assertTrue(any(C.Reference(h, 32).related(*r) for r in b))

    def test_even_has_the_same_size(self):
        g = C.load("wide_enwiki")
        e = C.even(g, 32)
        self.assertEqual((e.n, e.max_parents, e.max_children), (g.n, 9, 32))
        self.assertEqual((len(e.up), len(e.down)), (len(g.up), len(g.down)))
        self.assertEqual(len(set(e.links)), len(g.links))                      # moved, not added
        self.assertFalse([1 for c, p in e.links if c == p])

    def test_known_answers(self):
        g = graph(SMALL)
        ref, i = C.Reference(g, CAP), {name: k for k, name in enumerate(g.names, 1)}
        self.assertEqual(ref.near(i["b"]), [C.FOUND, i["c"], 2])
        self.assertEqual(ref.near(i["d"]), [C.FOUND, i["e"], 3])               # CAP children
        self.assertEqual(ref.near(i["g"]), [C.TOO_WIDE, 0, 4])                 # CAP + 1
        self.assertEqual(ref.near(i["m"]), [C.NONE, 0, 0])                     # an only child
        self.assertEqual(ref.near(i["r"]), [C.NONE, 0, 0])                     # no parent
        self.assertEqual(ref.near(i["n"]), [C.FOUND, i["o"], 3])               # not p8's only child
        self.assertEqual(ref.near(i["k"]), [C.FOUND, i["l"], 2])               # a tie: the first link
        self.assertEqual(ref.related(i["b"], i["c"]), 5040)                    # two shared halves
        self.assertEqual(ref.near3(i["d"]), [C.FOUND, i["e"], 1680, i["f"], 1680, 0, 0])
        self.assertEqual(sum(C.coverage(g, CAP).values()), g.n)

    def test_more_parents_than_places(self):
        with self.assertRaises(ValueError):
            graph("|".join(f"a p{i}" for i in range(C.PLACES + 1))).facts(CAP)


@unittest.skipUnless(shutil.which("swipl"), "needs swipl")
class ParityTest(unittest.TestCase):
    """Every predicate on every row, unknown IDs included."""

    def check(self, g, cap=CAP, preds=run.PREDS, oracle=True):
        ref = C.Reference(g, cap)
        low = run.lower(g, cap, preds)
        for p in preds:
            rows = every_row(g, p)
            want = [run.expect(g, ref, p, r) for r in rows]
            self.assertIn("rp", low[p], low[p])
            results = [low[p]["rp"].run_cpu(rows)]
            if oracle:
                results.append(run.R.oracle([], p, low["facts"], rows, program_text=low["text"]))
            for got in results:
                for r, a, b in zip(rows, got, want):
                    self.assertTrue(run.T.same(a, b), (g.name, p, r, a, b))
            good = [r for r in rows if not run.bad_input(g, r)]
            self.assertEqual(run.swi_all(g, cap, p, good)["answers"], [ref.want(p, r) for r in good], p)

    def test_small(self):
        self.check(graph(SMALL))

    def test_even_and_hub_heavy(self):
        # Under a cap of 8 there are third picks, and picks that a later one moves down.
        for g in (random_graph(1), random_graph(2, hub=True)):
            ref = C.Reference(g, 8)
            self.assertTrue([1 for x in range(1, g.n + 1) if ref.near3(x)[5]], g.name)
            self.check(g, cap=8, oracle=False)

    def test_no_links(self):
        g = C.Graph("no links", ["a", "b", "c"], [])
        self.assertEqual((g.max_children, C.coverage(g, CAP), C.quality(g, CAP)), (0, {"no parent": 3}, {}))
        self.check(g)
        self.assertTrue(run.picked_rows(g, C.Reference(g, CAP), "related/3"))

    def test_top_three_in_any_order(self):
        # x shares its closest parent with a, b, c and d, and a further one of 6, 7
        # and 8 children with a, b and c: whatever comes first, a, b, c are the three.
        more = "|".join(f"{c} q{k}" for k, y in ((6, "a"), (7, "b"), (8, "c"))
                        for c in ["x", y] + [f"f{k}{i}" for i in range(k - 2)])
        for order in ("abcd", "dcba", "acbd", "bdca"):
            g = graph("x p|" + "|".join(f"{y} p" for y in order) + "|" + more)
            i = {name: k for k, name in enumerate(g.names, 1)}
            want = [C.FOUND] + [v for y, k in (("a", 6), ("b", 7), ("c", 8))
                                for v in (i[y], 5040 // 5 + 5040 // k)]
            self.assertEqual(C.Reference(g, 5).near3(i["x"]), want)
            rp = run.lower(g, 5, ["near3/8"])["near3/8"]["rp"]
            self.assertEqual(rp.run_cpu([[i["x"]]]), [{"status": "ok", "bad": 0, "outputs": want}])

    def test_pairs_of_forms_agree(self):
        g = random_graph(3, n=20, links=45)
        ref = C.Reference(g, 32)
        for a, b in (("closest/3", "closest_agg/3"), ("near/4", "near_join/4")):
            rows = [[x] for x in range(1, g.n + 1)]
            low = run.lower(g, 32, [a, b])
            self.assertEqual(low[a]["rp"].run_cpu(rows), low[b]["rp"].run_cpu(rows))
        self.assertIn(C.FOUND, {ref.near(x)[0] for x in range(1, g.n + 1)})

    @unittest.skipUnless(run.R.HAVE_TORCH, "needs torch")
    def test_gpu_job(self):
        g = graph(SMALL)
        for group in (("related/3", "related_facts/3"), ("near/4", "near3/8")):
            low = run.lower(g, CAP, group)
            job = run.gpu_job(g, CAP, {p: low[p]["export"] for p in group}, [4], 1, 2)
            res = run.run_job(job, 300, dry_run=True)
            self.assertNotIn("error", res)
            for p in group:
                one = res["preds"][p]
                self.assertEqual((one["wrong"], one["raw_wrong"]), (0, 0))
                self.assertEqual({one["rows"], one["raw_rows"]}, {len(job["every"])})
                self.assertEqual(set(one["ms"]["4"]), {"kernel", "op", "e2e"})
        # One wrong answer fails the job, and nothing is timed.
        job["want"]["near3/8"][0]["outputs"] = [12345] * 7
        res = run.run_job(job, 300, dry_run=True)
        self.assertIn("exit 3", res["error"])
        self.assertEqual([(one["wrong"], one["raw_wrong"], one["ms"]) for one in res["preds"].values()],
                         [(0, 0, {}), (1, 1, {})])

    @unittest.skipUnless(run.R.HAVE_TORCH, "needs torch")
    def test_split(self):
        # 7 rows in launches of 3, 3 and 1 give the one launch's answers; each
        # timing goes with its launch size, and one wrong timed answer stops it.
        g, preds = graph(SMALL), ("closest/3", "closest_agg/3")
        low = run.lower(g, CAP, preds)
        job = run.gpu_job(g, CAP, {p: low[p]["export"] for p in preds}, [3, 7], 1, 2, [3])
        self.assertEqual([len(job["timed_want"][p]) for p in preds], [7, 7])
        res = run.run_job(job, 300, dry_run=True)
        self.assertNotIn("error", res)
        for p in preds:
            one, cut = res["preds"][p], res["preds"][p]["split"]["3"]
            self.assertEqual((one["batch"], cut["launches"], cut["wrong"], cut["raw_wrong"]),
                             ({"launches": [7], "wrong": 0, "raw_wrong": 0}, [3, 3, 1], 0, 0))
            self.assertEqual((set(one["trials_ms"]), set(cut["trials_ms"])), ({"3", "7"}, {"7"}))
            self.assertEqual({k: len(v) for k, v in cut["trials_ms"]["7"].items()}, {"kernel": 2, "op": 2, "e2e": 2})
        job["timed_want"]["closest/3"][6][0] = [12345, 0]
        res = run.run_job(job, 300, dry_run=True)
        self.assertIn("exit 3", res["error"])
        self.assertEqual([(one["wrong"], one["batch"]["wrong"], one["split"]["3"]["wrong"], one["ms"])
                          for one in res["preds"].values()], [(0, 1, 1, {}), (0, 0, 0, {})])

    @unittest.skipUnless(run.R.HAVE_TORCH, "needs torch")
    def test_check_batch(self):
        # A launch that writes nothing, one launch too few, and a fraction that the
        # op's own cast hides, each in the split's last launch.
        g = graph(SMALL)
        ref, rows = C.Reference(g, CAP), run.rows_for(g, "closest/3", 7)
        op = run.R.RowPredicateOp(run.lower(g, CAP, ["closest/3"])["closest/3"]["export"])
        want = [run.as_returned(run.expect(g, ref, "closest/3", r), 2) for r in rows]
        i = next(i for i, w in enumerate(want) if w[0] != [0, 0])
        rows, want = rows[:i] + rows[i + 1:] + [rows[i]], want[:i] + want[i + 1:] + [want[i]]
        x, real = run.R.torch.tensor(rows), run.R.RowPredicateOp._launch_rows
        self.assertEqual(run.check_batch(op, x, want, 3), {"launches": [3, 3, 1], "raw_wrong": 0, "wrong": 0})

        def silent(self, kin, *a):
            if len(kin) != 1:
                real(self, kin, *a)

        def fraction(self, kin, out, *a):
            real(self, kin, out, *a)
            if len(kin) == 1:
                out[0, 0] += 0.25

        for bad, count in ((silent, 1), (fraction, 1)):
            with mock.patch.object(run.R.RowPredicateOp, "_launch_rows", bad):
                self.assertEqual(run.check_batch(op, x, want, 3)["raw_wrong"], count)
        with self.assertRaises(RuntimeError), mock.patch.object(run, "in_launches", lambda *a: [3, 4]):
            run.check_batch(op, x, want, 3)
        self.assertNotIn("_launch_rows", vars(op))

    def test_a_failed_process_stops_the_split_run(self):
        calls = []

        def failed(job, *a):
            calls.append(set(job["exports"]))
            return {"error": "exit 3: "}

        with tempfile.TemporaryDirectory() as d, mock.patch.object(run, "run_job", failed), \
                mock.patch.object(C, "load", lambda name: graph(SMALL)), \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()) as err:
            out = str(Path(d) / "s.jsonl")
            argv = ["gpu", "--dry-run", "--variants", "real", "--preds", "closest/3,related/3", "--cap", "3",
                    "--R", "7", "--split", "3", "--processes", "3", "--out", out]
            self.assertEqual((run.main(argv), len(calls)), (1, 1))
            self.assertIn("stopped", err.getvalue())
            self.assertEqual((run.main(argv), len(calls)), (1, 1))             # the file is not new
            self.assertIn("needs a new file", err.getvalue())

    def test_raw_buffers(self):
        # A fraction, an unwritten column, a status or a violation that the op's
        # own cast and masks would hide, in the kernel's buffers.
        g = graph(SMALL)
        ref, rows = C.Reference(g, CAP), [[x] for x in range(0, g.n + 2)]
        rp = run.lower(g, CAP, ["closest/3"])["closest/3"]["rp"]
        want = [run.expect(g, ref, "closest/3", r) for r in rows]
        sim = [run.simulated(rp, k) for k in run.kernel_inputs(g, rows)]
        self.assertEqual(run.wrong_raw(sim, sim, want), 0)
        found = next(i for i, w in enumerate(want) if w["outputs"])
        fails = next(i for i, w in enumerate(want) if w["status"] == "fail")
        for i, (cols, status, viol, value) in (
                (found, ([sim[found][0][0] + 0.5, *sim[found][0][1:]], *sim[found][1:])),
                (found, ([float("nan"), *sim[found][0][1:]], *sim[found][1:])),
                (found, (sim[found][0], -7, *sim[found][2:])),
                (fails, (sim[fails][0], sim[fails][1], 3, sim[fails][3])),
                (0, ([7.0, *sim[0][0][1:]], *sim[0][1:]))):             # an unknown ID's row
            got = [list(e) for e in sim]
            got[i] = [cols, status, viol, value]
            self.assertEqual(run.wrong_raw(got, sim, want), 1, got[i])
        # Past the simulated rows the answers alone still show a fraction.
        got = [list(e) for e in sim]
        got[found] = [[sim[found][0][0] + 0.5, *sim[found][0][1:]], *sim[found][1:]]
        self.assertEqual(run.wrong_raw(got, sim[:0], want), 1)

    @unittest.skipIf(run.R.HAVE_TORCH and run.R.torch.cuda.is_available(), "needs no CUDA")
    def test_gpu_needs_a_gpu(self):
        with contextlib.redirect_stderr(io.StringIO()) as err:
            self.assertEqual(run.main(["gpu"]), 1)
        self.assertIn("no CUDA device", err.getvalue())
        self.assertIn("exit", run.run_job({"exports": {}, "every": [], "R": []}, 300)["error"])


class SplitReportTest(unittest.TestCase):
    """A verdict needs three good processes that ran the same thing."""

    def records(self, one=(12.0, 12.1, 11.9), cut=(7.0, 7.1, 6.9)):
        def ms(v):
            return {k: [v, v, v] for k in ("kernel", "op", "e2e")}

        def fine(launches):
            return {"launches": launches, "wrong": 0, "raw_wrong": 0}

        return [{"data": "small", "variant": "real", "pred": "closest/3", "error": None, "commit": "abc",
                 "device": "gpu", "torch": "2", "jit_level": None, "sha256": {"export": "e"},
                 "asked": {"split": [4], "R": [4, 10], "trials": 3}, "process": i, "pid": 100 + i,
                 "batch": fine([10]), "ms": {"4": {}, "10": {}},
                 "trials_ms": {"4": ms(3.0), "10": ms(a)},
                 "split": {"4": {**fine([4, 4, 2]), "trials_ms": {"10": ms(b)}}}}
                for i, (a, b) in enumerate(zip(one, cut), 1)]

    def said(self, recs):
        with contextlib.redirect_stdout(io.StringIO()) as out:
            run.report_split(recs)
        return out.getvalue().splitlines()[-1].split(" | ")[4].rstrip(" |")

    def test_verdicts(self):
        self.assertEqual(self.said(self.records()), "helps")
        self.assertEqual(self.said(self.records(cut=(7.0, 7.0, 11.8))), "undecided")
        self.assertEqual(self.said(self.records(cut=(14.0, 14.0, 14.0))), "costs time")
        self.assertEqual(self.said(self.records(cut=(12.0 / 1.0999, 7.0, 7.0))), "undecided")    # not rounded up

    def test_inconclusive(self):
        def change(fn):
            recs = self.records()
            return fn(recs) or recs

        nan, cut = float("nan"), lambda r: r["split"]["4"]                     # noqa: E731
        for why, fn in (
                ("processes in 2", lambda rs: rs[:2]),
                ("2 processes in 3", lambda rs: [rs[0], rs[1], rs[1]]),
                ("processes in 4", lambda rs: rs + self.records()[:1]),
                ("a process failed", lambda rs: rs[2].update(error="exit 3")),
                ("differ", lambda rs: rs[2].update(commit="abd")),
                ("differ", lambda rs: rs[1].update(jit_level=1)),
                ("differ", lambda rs: rs[1].update(sha256={"export": "f"})),
                ("uncommitted", lambda rs: [r.update(commit="abc+") for r in rs] and None),
                ("wrong rows", lambda rs: cut(rs[0]).update(launches=[4, 6])),
                ("wrong rows", lambda rs: cut(rs[0]).update(raw_wrong=1)),
                ("sizes missing", lambda rs: rs[0]["trials_ms"].pop("4") and None),
                ("sizes missing", lambda rs: cut(rs[0])["trials_ms"].clear()),
                ("timings", lambda rs: cut(rs[0])["trials_ms"]["10"].pop("e2e") and None),
                ("timings", lambda rs: rs[0]["trials_ms"]["10"].update(kernel=[1.0, 2.0])),
                ("timings", lambda rs: rs[0]["trials_ms"]["10"].update(op=[1.0, nan, 1.0])),
                ("timings", lambda rs: cut(rs[2])["trials_ms"]["10"].update(kernel=[1.0, 0.0, 1.0]))):
            said = self.said(change(fn))
            self.assertTrue(said.startswith("inconclusive") and why in said, (why, said))

    def test_committed_run(self):
        # Three processes for each of nine kernels, and the page that `report` writes.
        where = Path(run.HERE) / "results"
        files = [where / f"split_{n}.jsonl" for n in ("simplewiki", "enwiki")]
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertTrue(run.report(files))
        self.assertIn(out.getvalue().strip(), (where / "SPLIT_TABLES.md").read_text())
        rows = [l.split(" | ") for l in out.getvalue().splitlines() if l.count(" | ") == 10 and "| wide" in l]
        main = [r[4] for r in rows if "secondary" not in r[3]]
        self.assertEqual([main.count(v) for v in ("helps", "undecided", "costs time")], [3, 2, 4])

    def test_predictions_are_the_committed_run(self):
        before = run.predicted()
        self.assertEqual(round(before["wide_simplewiki", "real", "closest_agg/3"], 2), 1.82)
        self.assertEqual(round(before["wide_enwiki", "real", "near/4"], 2), 1.02)


if __name__ == "__main__":
    unittest.main()
