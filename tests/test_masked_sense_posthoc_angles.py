# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Post-hoc angular readout (examples/masked_sense_mapping/posthoc_angles.py)
on synthetic features: the refit must reproduce the run it reads, margins have
the right sign, empirical centroids are unavailable without training rows, and
the bootstrap shares draws across arms.

Usage (from repo root; numpy):
  python3 -m unittest tests.test_masked_sense_posthoc_angles -v
"""

from __future__ import annotations

import copy
import json
import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
HERE = ROOT / "examples" / "masked_sense_mapping"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "tests"))

import locked_run as L  # noqa: E402
import posthoc_angles as P  # noqa: E402
from test_masked_sense_locked_run import synthetic_states  # noqa: E402

FAST = dict(L.LOCKED, epochs=3, bootstrap={"draws": 50, "seed": 1})


class PosthocAngles(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fz, cls.rk = L.load_locked()
        cls.states, cls.lex = synthetic_states(cls.fz, cls.rk)
        with mock.patch.object(L, "LOCKED", FAST):
            cls.v1 = json.loads(json.dumps(L.run(cls.states, cls.lex, fz=cls.fz, rk=cls.rk,
                                                 arms=("halfway", "learned"), ks=(0, 2))))

    def _run(self, v1):
        with mock.patch.object(L, "LOCKED", FAST):
            return P.run(self.states, self.lex, v1, fz=self.fz, rk=self.rk)

    def test_margin_sign_and_normalization(self):
        inv = L.inventory()
        w = "sick"
        sids = [inv.senses[i].sid for i in inv.of(w)]
        e = np.eye(3)
        cents = {sids[0]: e[0], sids[1]: e[1]}
        gold = sids[0].split("/")[1]
        m = P.sense_margin(np.array([1.0, 0.2, 0.0]), w, gold, cents, inv)
        self.assertGreater(m["margin_deg"], 0)
        self.assertAlmostEqual(m["separation_deg"], 90.0)
        self.assertAlmostEqual(m["normalized_margin"], m["margin_deg"] / 90.0)
        self.assertLess(P.sense_margin(np.array([0.2, 1.0, 0.0]), w, gold, cents, inv)["margin_deg"], 0)
        self.assertIsNone(P.sense_margin(e[0], w, gold, {sids[0]: None, sids[1]: e[1]}, inv))
        q, p, d = np.array([1.0, 0, 0]), np.array([1.0, 0.1, 0]), np.array([0, 1.0, 0])
        self.assertGreater(P.triplet_margin([q, p, d]), 0)
        self.assertIsNone(P.triplet_margin([q, None, d]))

    def test_triangle_inequality_holds_on_every_row(self):
        rep = self._run(self.v1)
        n = 0
        for c in rep["conditions"].values():
            parts = [c["empirical_state"][p]["rows"] for p in ("test", "rare_validation")]
            for a in c["arms"].values():
                for kind in ("apriori", "empirical_query"):
                    parts += [a["sense"][kind][p]["rows"] for p in ("test", "rare_validation")]
            for rows in parts:
                for r in rows:
                    m = r["m"]
                    if m is None:
                        continue
                    n += 1
                    self.assertLessEqual(abs(m["margin_deg"]), m["separation_deg"] + 1e-6)
                    if m["normalized_margin"] is not None:
                        self.assertLessEqual(abs(m["normalized_margin"]), 1 + 1e-9)
        self.assertGreater(n, 0)

    def test_reproduces_and_reads_out(self):
        rep = self._run(self.v1)
        self.assertTrue(rep["post_hoc"])
        self.assertEqual(rep["v1_primary"], self.v1["primary"])
        c = rep["conditions"]["sick/great@k=0"]
        for arm in ("halfway", "learned"):
            self.assertTrue(c["arms"][arm]["reproduced"])
        # at k = 0 the rare target has no training rows: no empirical centroid
        eq = c["arms"]["learned"]["sense"]["empirical_query"]["test"]
        self.assertIn("sick/great", eq["unavailable_centroids"])
        self.assertEqual(eq["summary"]["rare_target"]["n"], 0)
        self.assertIn("sick/great", c["empirical_state"]["test"]["unavailable_centroids"])
        ap = c["arms"]["learned"]["sense"]["apriori"]["test"]["summary"]["rare_target"]
        self.assertGreater(ap["n"], 0)
        c2 = rep["conditions"]["sick/great@k=2"]
        self.assertNotIn("sick/great",
                         c2["arms"]["learned"]["sense"]["empirical_query"]["test"]["unavailable_centroids"])
        lm = c2["learned_minus_halfway_margin"]
        self.assertEqual(set(lm), {"query", "emitted_unthresholded", "oracle"})
        self.assertEqual(lm["query"]["rank"]["groups"], self.rk["status"]["sick/great"]["rank"]["groups"])
        json.dumps(rep, allow_nan=False)

    def test_a_receipt_that_does_not_reproduce_is_refused(self):
        bad = copy.deepcopy(self.v1)
        tr = bad["conditions"]["sick/great@k=0"]["arms"]["learned"]["ranking"]["emitted"]["triplets"]
        t = next(iter(tr))
        tr[t] = "loss" if tr[t] != "loss" else "win"
        with self.assertRaises(L.LockRefused):
            self._run(bad)
        bad = copy.deepcopy(self.v1)
        bad["conditions"]["sick/great@k=0"]["arms"]["halfway"]["best_epoch"] += 1
        with self.assertRaises(L.LockRefused):
            self._run(bad)

    def test_settings_or_payload_mismatch_is_refused(self):
        bad = copy.deepcopy(self.v1)
        bad["settings"]["lr"] = 0.01
        with self.assertRaises(L.LockRefused):
            self._run(bad)
        bad = copy.deepcopy(self.v1)
        bad["locked_sha256"]["freeze"] = "0" * 64
        with self.assertRaises(L.LockRefused):
            self._run(bad)

    def test_bootstrap_shares_draws(self):
        tids = ["a", "b", "c"]
        groups = {"a": "g1", "b": "g1", "c": "g2"}
        a = {"a": 2.0, "b": 1.0, "c": 3.0}
        r = P.paired_mean_bootstrap(a, dict(a), tids, groups, draws=100, seed=0)
        self.assertEqual((r["mean_diff_deg"], r["ci95"]), (0.0, [0.0, 0.0]))
        r = P.paired_mean_bootstrap(a, {"a": 1.0, "b": None, "c": 3.0}, tids, groups, draws=100, seed=0)
        self.assertEqual(r["n"], 2)                          # only triplets available to both
        self.assertAlmostEqual(r["mean_diff_deg"], 0.5)


if __name__ == "__main__":
    unittest.main()
