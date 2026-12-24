# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""CPU checks for benchmarks/ptx_findall_trace (findall design-space doc, §7 step 3).

The trace's full-batch correctness gate compares the GPU with a Python
reference built from the facts, so the reference itself is checked here
against SWI (the oracle) and the simulator, on trees that hit each case:
empty lists, repeated witnesses, rows over M (incomplete), rows past the
walk bound (incomplete) and the widest key.
"""

import json
import shutil
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "benchmarks" / "ptx_findall_trace"))

import findall_trace as T  # noqa: E402
import workloads as W  # noqa: E402

HAVE_SWIPL = shutil.which("swipl") is not None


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
        import tempfile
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


if __name__ == "__main__":
    unittest.main()
