# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""CPU checks for benchmarks/ptx_findall_trace (findall design-space doc, §7 step 3).

The trace's full-batch correctness gate compares the GPU with a Python
reference built from the facts, so the reference itself is checked here
against SWI (the oracle) and the simulator, on trees that hit each case:
empty lists, repeated witnesses, rows over M (incomplete), rows past the
walk bound (incomplete) and the widest key.
"""

import argparse
import contextlib
import io
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "benchmarks" / "ptx_findall_trace"))

import batch_split as B  # noqa: E402
import findall_trace as T  # noqa: E402
import report as RP  # noqa: E402
import workloads as W  # noqa: E402

HAVE_SWIPL = shutil.which("swipl") is not None
HAVE_TORCH = T.R.HAVE_TORCH
CUDA = HAVE_TORCH and T.R.torch.cuda.is_available()


class WorkloadTest(unittest.TestCase):
    def test_seeded(self):
        for fam in ("empty", "sparse", "dense", "repeated", "hub", "powerlaw"):
            a = W.synthetic(fam, nodes=300, width=6, seed=3)
            b = W.synthetic(fam, nodes=300, width=6, seed=3)
            self.assertEqual((a.child, a.rows), (b.child, b.rows), fam)

    def test_hub_outside_rows(self):
        w = W.synthetic("powerlaw", nodes=200, seed=1)
        h = W.add_hub(w, 40)
        self.assertEqual(h.rows, w.rows)
        self.assertEqual(h.max_per_key("child"), max(40, w.max_per_key("child")))
        self.assertEqual(h.hub, 40)

    def test_trim(self):
        w = W.trim(W.synthetic("dense", nodes=200, width=8), 3)
        self.assertEqual(w.max_per_key("child"), 3)
        self.assertEqual(w.trimmed, 3)

    def test_summary_counts_only(self):
        w = W.synthetic("powerlaw", nodes=200, seed=1)
        w.placed = [(1, 5), (1, 5), (2, 6)]
        s = W.summary(w)
        self.assertEqual(s["repeated_placements"], 1)
        flat = json.dumps(s)
        # Bins and statistics only: no per-node lists anywhere.
        self.assertNotIn("[", flat)

    def test_private_loader_renumbers(self):
        with tempfile.TemporaryDirectory() as d:
            e = Path(d) / "e.tsv"
            p = Path(d) / "p.tsv"
            e.write_text("b\ta\nc\ta\nd\tb\n")
            p.write_text("x\tb\ny\tb\nx\tc\n")
            w = W.load_private(str(e), str(p))
        self.assertEqual(w.n, 4)
        self.assertEqual(w.child, [(2, 1), (2, 3), (1, 4)])     # a=2, b=1, c=3, d=4
        self.assertEqual(w.placed, [(1, 1), (1, 2), (3, 1)])
        self.assertTrue(w.private)


@unittest.skipUnless(HAVE_SWIPL, "needs swipl")
class ReferenceTest(unittest.TestCase):
    """The reference against SWI and the simulator on every row."""

    def check(self, w, pred, m, k=0):
        s = max(1, w.max_per_key("child")) if pred == "kids" else (
            max(1, w.max_per_key("placed")) if pred == "items" else 1)
        c = {"workload": w.name, "private": False, "trimmed": None, "hub": None, "pred": pred,
             "S_declared": s, "M": m, "K": k, "M_full": m}
        pair = T.lower_pair(w, c)
        ref = T.Reference(w, pred, m, k)
        rows = list(range(1, w.n + 1))
        fpred, cpred, _ = T.PREDS[pred]
        for role, p, want in (("findall", fpred, ref.findall), ("count", cpred, ref.count)):
            got = T.R.oracle([], p, pair["facts"], [[x] for x in rows], program_text=pair["text"])
            sim = pair[role]["rp"].run_cpu([[x] for x in rows])
            for x, g, sm in zip(rows, got, sim):
                self.assertTrue(T.same(g, want(x)), (pred, role, x, g, want(x)))
                self.assertTrue(T.same(sm, want(x)), (pred, role, x, sm, want(x)))
        return pair, ref

    def test_kids(self):
        w = W.synthetic("powerlaw", nodes=40, seed=2)
        w.child.append(w.child[0])                     # a repeated witness
        widest = w.max_per_key("child")
        for m in (0, 1, 3, widest):
            pair, ref = self.check(w, "kids", m)
        self.assertEqual(pair["findall"]["S_classifier"], widest)
        self.assertEqual(pair["findall"]["slot_tables"], widest)
        self.assertTrue(any(ref.live(x) == 0 for x in range(1, w.n + 1)))

    def test_ups(self):
        w = W.synthetic("sparse", nodes=30, seed=1)
        depth = max(W.depths(w).values())
        for k, m in ((depth, depth + 1), (3, 4), (3, 2)):
            pair, ref = self.check(w, "ups", m, k)
        self.assertEqual(pair["findall"]["S_classifier"], 4)       # K + 1 levels

    def test_items(self):
        w = W.synthetic("powerlaw", nodes=20, seed=4)
        w.placed = [(1, 3), (1, 3), (2, 1), (5, 2), (1, 7)]
        self.check(w, "items", 2)
        self.check(w, "items", 3)

    def test_compare_size(self):
        # Step 4: store (findall), select and the count control on one config.
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "s.jsonl"
            with contextlib.redirect_stdout(io.StringIO()):
                T.main(["size", "--synthetic", "powerlaw:60", "--preds", "kids", "--M", "2,full",
                        "--compare", "--reads", "both", "--sample", "8", "--out", str(out)])
            recs = [json.loads(line) for line in out.read_text().splitlines()]
        recs = [r for r in recs if r["kind"] == "size"]
        self.assertEqual(len(recs), 2)
        for r in recs:
            self.assertTrue(r["parity"]["ok"], r["parity"])
            self.assertGreater(r["parity"]["select_rows"], 0)
            self.assertLess(r["findall"]["ir_ops"], r["select"]["ir_ops"])
            # The guard is a field of the read, not an op of its own.
            for role in ("findall", "select"):
                self.assertEqual(r[role]["ir_ops"], r[f"{role}_all"]["ir_ops"])
                self.assertGreater(r["parity"][f"{role}_all_rows"], 0)

    def test_consumers_size(self):
        # Step 5: a list's length and its last item, read in the row.
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "s.jsonl"
            with contextlib.redirect_stdout(io.StringIO()):
                T.main(["size", "--synthetic", "powerlaw:60", "--preds", "kids,ups", "--M", "1",
                        "--consumers", "--sample", "8", "--out", str(out)])
            recs = [json.loads(line) for line in out.read_text().splitlines()]
        recs = [r for r in recs if r["kind"] == "size"]
        self.assertEqual([r["pred"] for r in recs], ["kids", "ups"])
        for r in recs:
            self.assertTrue(r["parity"]["ok"], r["parity"])
            self.assertEqual(r["parity"]["of"], 5 * r["parity"]["rows"])
            self.assertLessEqual(r["length"]["ir_ops"], r["count"]["ir_ops"])
            self.assertEqual(r["last"]["S_classifier"], r["count"]["S_classifier"])

    def test_folds_size(self):
        # Step 5: lists of pairs and folds over them, on kids alone.
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "s.jsonl"
            with contextlib.redirect_stdout(io.StringIO()):
                T.main(["size", "--synthetic", "powerlaw:60", "--preds", "kids,ups", "--M", "1,full",
                        "--folds", "--sample", "12", "--out", str(out)])
            recs = [json.loads(line) for line in out.read_text().splitlines()]
        recs = [r for r in recs if r["kind"] == "size"]
        self.assertEqual([r["pred"] for r in recs], ["kids", "kids", "ups", "ups"])
        for r in recs:
            self.assertTrue(r["parity"]["ok"], r["parity"])
            self.assertEqual("total" in r, r["pred"] == "kids")
        for r in recs[:2]:
            self.assertEqual(r["parity"]["of"], 6 * r["parity"]["rows"])
            self.assertLess(r["sum"]["ir_ops"], r["total"]["ir_ops"])
            self.assertLess(r["total"]["ir_ops"], r["nearest"]["ir_ops"])
            self.assertEqual(r["total"]["S_classifier"], r["count"]["S_classifier"])

    def test_items_size(self):
        # Step 5: the items of a list that fit, on kids alone.
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "s.jsonl"
            with contextlib.redirect_stdout(io.StringIO()):
                T.main(["size", "--synthetic", "powerlaw:60", "--preds", "kids,ups", "--M", "full",
                        "--items", "--sample", "12", "--out", str(out)])
            recs = [json.loads(line) for line in out.read_text().splitlines()]
        kids, ups = [r for r in recs if r["kind"] == "size"]
        for r in (kids, ups):
            self.assertTrue(r["parity"]["ok"], r["parity"])
        self.assertNotIn("kept", ups)
        self.assertEqual(kids["parity"]["of"], 5 * kids["parity"]["rows"])
        self.assertLessEqual(kids["kept"]["ir_ops"], kids["scan"]["ir_ops"] + 2 * kids["kept"]["S_classifier"])

    def test_role_specs(self):
        args = argparse.Namespace(jit_levels="auto,1")
        ops = {"findall": 1235, "count": 888, "select": 62835}
        specs = T.role_specs(["findall", "count", "select"], ops, args)
        # select is already at level 1 under auto: not timed twice.
        self.assertEqual([(s["name"], s["export"], s["level"]) for s in specs],
                         [("findall", "findall", None), ("count", "count", None),
                          ("select", "select", 1), ("findall@1", "findall", 1),
                          ("count@1", "count", 1)])

    @unittest.skipUnless(HAVE_TORCH and not CUDA, "a dry run of the GPU stage on CPU torch")
    def test_gpu_stage_dry_run(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "g.jsonl"
            with contextlib.redirect_stdout(io.StringIO()):
                T.main(["gpu", "--synthetic", "powerlaw:40", "--preds", "kids", "--M", "full",
                        "--R", "8", "--check-rows", "8", "--warmups", "1", "--trials", "4",
                        "--compare", "--reads", "both", "--consumers", "--folds", "--items",
                        "--jit-levels", "auto,1", "--cold-alone",
                        "--scratch", d, "--out", str(out)])
            recs = [json.loads(line) for line in out.read_text().splitlines()]
            table = RP.compare_table(recs)
        (r,) = [r for r in recs if r["kind"] == "gpu"]
        self.assertEqual(r["outcome"], "ok", r)
        names = [f"{r}{lv}" for r in T.ROLES for lv in ("", "@1")]
        self.assertEqual(r["check"]["wrong"], {n: 0 for n in names})
        self.assertEqual({v["outcome"] for v in r["cold_alone"].values()}, {"ok"})
        self.assertEqual(sorted(r["cold_alone"]), sorted(names))
        self.assertEqual(len(table.splitlines()), 2 + len(names))

    def test_batch_split_layouts(self):
        """compact and spread hold the same rows and answers; only where the
        representatives' cells lie differs."""
        w = W.synthetic("powerlaw", nodes=60)
        kids = w.children()
        reps, rep_of = B.representatives(w, 15, 0)
        self.assertEqual((len(set(reps)), set(rep_of.values())), (15, set(reps)))
        fans = sorted(len(kids.get(x, [])) for x in range(1, 61))
        for i, fan in enumerate(sorted(len(kids.get(x, [])) for x in reps)):
            self.assertTrue(fans[4 * i] <= fan <= fans[4 * i + 3])
        for stride in (1, 4):
            lw, new = B.relabel(w, reps, stride)
            self.assertEqual(sorted(new.values()), list(range(1, 61)))
            self.assertEqual([new[x] for x in reps], [1 + stride * k for k in range(15)])
            got = lw.children()
            for x in range(1, 61):
                self.assertEqual(got.get(new[x], []), [new[y] for y in kids.get(x, [])])
                for role in ("sum", "scan"):             # the made-up distances don't change
                    self.assertEqual(T.Reference(lw, "kids", 4, 0).want(role, new[x]),
                                     T.Reference(w, "kids", 4, 0).want(role, x))
        with self.assertRaises(ValueError):
            B.representatives(w, 7, 0)

    @unittest.skipUnless(HAVE_SWIPL and HAVE_TORCH and not CUDA, "a dry run on CPU torch")
    def test_batch_split_dry_run(self):
        argv = ["run", "--workload", "powerlaw:40", "--rows", "40", "--sweep", "8,40", "--split", "16",
                "--keys", "10", "--warmups", "0", "--trials", "2", "--repeats", "1", "--kernels",
                "count,findall,count@1"]

        def report(path):
            text = io.StringIO()
            with contextlib.redirect_stdout(text):
                code = B.report(str(path))
            return code, text.getvalue()

        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "s.jsonl"
            argv += ["--scratch", d, "--out", str(out)]
            with contextlib.redirect_stdout(io.StringIO()):
                # Without CUDA the run fails unless it is asked to be dry.
                self.assertEqual(B.main(argv), 1)
            code, text = report(out)
            self.assertEqual(code, 1)
            self.assertIn("count, process 0: exit 1", text)
            out.unlink()
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(B.main(argv + ["--dry-run"]), 0)
            with self.assertRaises(SystemExit):                  # a receipt is never appended to
                B.main(argv + ["--dry-run"])
            code, text = report(out)
            self.assertEqual(code, 0, text)
            self.assertIn("| split:16 | 40 | 3 |", text)
            self.assertIn("over the same PTX at level 1**\n\n| condition | count |", text)
            lines = out.read_text().splitlines()
            recs = [json.loads(line) for line in lines]
            self.assertEqual(recs[1]["launches"], {"one:8": 1, "one:40": 1, "split:16": 3, "sorted": 1,
                                                   "compact:10": 1, "spread:10": 1})
            self.assertEqual(recs[1]["op_launches"], recs[1]["launches"])   # the op split the batch itself
            live = {c: v["live"] for c, v in recs[0]["conditions"].items()}
            self.assertEqual(live["compact:10"], live["spread:10"])
            self.assertEqual(live["sorted"], live["one:40"])
            short = json.loads(lines[2])
            short["ms"]["op"]["sorted"].pop()
            bad = [([lines[0], lines[1]], "findall, process 0: 0 records"),
                   ([lines[0], lines[1], json.dumps(short)], "sorted: 1 op trials")]
            short = json.loads(lines[1])
            del short["op_launches"]
            uncounted = [json.dumps(short)] + lines[2:]
            bad.append(([lines[0]] + uncounted, "count, process 0, one:8: None op_launches, not 1"))
            short["op_launches"] = dict(recs[1]["op_launches"], **{"split:16": 1})
            bad.append(([lines[0], json.dumps(short)] + lines[2:], "split:16: 1 op_launches, not 3"))
            # A receipt from before the op's launches were counted.
            old = {k: v for k, v in recs[0].items() if k != "schema"}
            out.write_text("\n".join([json.dumps(old)] + uncounted))
            self.assertEqual(report(out)[0], 0)
            for schema in (None, 0, 1, 3, "2"):
                bad.append(([json.dumps(dict(old, schema=schema))] + lines[1:], f"schema {schema!r}"))
            for text_lines, want in bad:
                out.write_text("\n".join(text_lines))
                code, text = report(out)
                self.assertEqual(code, 1)
                self.assertIn(want, text)
            # A child that ends well but says nothing is a failed process.
            out.unlink()
            real = subprocess.run

            def quiet(cmd, *a, **k):
                return subprocess.CompletedProcess(cmd, 0, "", "") if "child" in cmd else real(cmd, *a, **k)

            with mock.patch.object(subprocess, "run", quiet), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(B.main(argv + ["--dry-run"]), 1)
            self.assertIn("count, process 0: exit no result", report(out)[1])
            # The raw check notices one wrong answer and one wrong status.
            args = argparse.Namespace(
                workload="powerlaw:40", histogram=None, M=4, rows=40, seed=0, warmups=0, trials=2,
                kernels="count,findall", sweep=[40], split=[16], keys=[10])
            job = B.build_job(args, Path(d))
            for name in ("count", "findall"):
                b = B.Bench(job, Path(d), name, True)
                for cond, layout in (("split:16", "base"), ("compact:10", "compact:10")):
                    self.assertEqual((b.wrong(cond), b.op_wrong(cond)), (0, 0))
                    key = int(b.keys[cond][20])
                    hits = int((b.keys[cond] == key).sum())
                    for column in (0, 1):
                        b.want[layout][key - 1, column] += 1
                        self.assertEqual(b.wrong(cond), hits, (name, cond, column))
                        self.assertEqual(b.op_wrong(cond), hits, (name, cond, column))
                        b.want[layout][key - 1, column] -= 1
                # The op's path on another layout's table is noticed.
                b.tables["compact:10"] = b.tables["base"]
                self.assertGreater(b.op_wrong("compact:10"), 0, name)

    @unittest.skipUnless(HAVE_SWIPL and HAVE_TORCH and not CUDA, "a dry run on CPU torch")
    def test_batch_split_distances(self):
        """The sum and the filtered count: one kernel for every layout, right
        in each, with the answers of the graph before it was renumbered."""
        args = argparse.Namespace(workload="powerlaw:40", histogram=None, M=4, rows=40, seed=0, warmups=0,
                                  trials=2, kernels="sum,scan,scan@1", sweep=[40], split=[16], keys=[10])
        with tempfile.TemporaryDirectory() as d:
            job = B.build_job(args, Path(d))
            self.assertEqual({n: k["level"] for n, k in job["kernels"].items()},
                             {"sum": None, "scan": None, "scan@1": 1})
            for name in ("sum", "scan"):
                b = B.Bench(job, Path(d), name, True)
                got = {}
                for cond in job["conditions"]:
                    self.assertEqual((b.wrong(cond), b.op_wrong(cond)), (0, 0), (name, cond))
                    got[cond] = [p[1].tolist() for p in b.parts[cond]]
                self.assertEqual(got["compact:10"], got["spread:10"])
                self.assertEqual(list(job["paired"][name]), ["10"])
                self.assertGreater(len({v[0] for part in got["compact:10"] for v in part}), 1)
            job["roles"]["sum"]["want"]["spread:10"] = job["roles"]["scan"]["want"]["spread:10"]
            with self.assertRaises(SystemExit):
                B.paired(job, Path(d), ["sum", "scan"], [10])

    def test_batch_split_counters(self):
        """Per-row counts from an ncu log, in launch order and not file order."""
        cols = ["ID", "Kernel Name", *B.METRICS, "launch__registers",
                *(f"{B.STALL}{k}_per_issue_active.ratio" for k in ("wait", "lg_throttle"))]
        rows = [["", "", "ns"] + ["", "", "", "", "byte", "byte", "", "", ""],
                ["2", "k", "2,000,000", "800", "600", "200", "8", "6400", "0", "56", "1.5", "1,600"],
                ["0", "k", "1", "1", "1", "1", "1", "1", "1", "56", "1", "1"],
                ["1", "k", "1000000", "400", "390", "10", "4", "320", "0", "56", "0.8", "80"]]
        meta = {"kernels": ["count"], "order": ["one:4", "one:4", "one:8"],
                "conditions": {"one:4": {"rows": 4}, "one:8": {"rows": 8}}}
        with tempfile.TemporaryDirectory() as d, contextlib.redirect_stdout(io.StringIO()) as text:
            (Path(d) / "counters_order.json").write_text(json.dumps(meta))
            f = Path(d) / "counters_count.csv"
            body = [",".join(f'"{v}"' for v in r) for r in [cols, *rows]]
            f.write_text("==PROF== Connected\n" + "\n".join(body) + "\n")
            self.assertEqual(B.report_counters(d), 0)
            f.write_text("\n".join(body[:-1]) + "\n")
            self.assertEqual(B.report_counters(d), 1)
            f.write_text("\n".join(body).replace('"320"', '"n/a"') + "\n")
            self.assertEqual(B.report_counters(d), 1)
        self.assertIn("unsupported or missing: dram__bytes_read.sum", text.getvalue())
        self.assertIn("| count | one:4 | 1.000 | 100.0 | 2.5 | 1.0 | 80.0 | 0.0 |", text.getvalue())
        self.assertIn("| count | one:8 | lg_throttle 1600.0, wait 1.5 |", text.getvalue())
        self.assertIn("| count | one:8 | 2.000 | 100.0 | 25.0 | 1.0 | 800.0 | 0.0 |", text.getvalue())


if __name__ == "__main__":
    unittest.main()
