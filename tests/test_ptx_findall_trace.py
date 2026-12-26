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
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "benchmarks" / "ptx_findall_trace"))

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


if __name__ == "__main__":
    unittest.main()
