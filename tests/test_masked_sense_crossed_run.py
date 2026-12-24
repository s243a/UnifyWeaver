# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Version 2 runner (examples/masked_sense_mapping/crossed_run.py) on synthetic
features: refits must reproduce v1, the separation floor holds, family
pairing and reversal are counted right, and only the CLI path is evidence.

Usage (from repo root; numpy):
  python3 -m unittest tests.test_masked_sense_crossed_run -v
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

import corpus_v2 as C  # noqa: E402
import crossed_run as XR  # noqa: E402
import crossed_v4 as X  # noqa: E402
import locked_run as L  # noqa: E402
from test_masked_sense_locked_run import synthetic_states  # noqa: E402

FAST = dict(L.LOCKED, epochs=3, bootstrap={"draws": 50, "seed": 1})


def crossed_states(hdim=24, seed=5):
    rng = np.random.default_rng(seed)
    concept = {(w, s): c for w, rows in C.INVENTORY.items() for s, c in rows}
    cdir = {c: rng.standard_normal(hdim) for c in sorted(set(concept.values()))}
    return {(s.text, s.word): cdir[concept[(s.word, s.sense)]] + 0.5 * rng.standard_normal(hdim)
            for s in X.sentences()}


class CrossedRun(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fz, cls.rk = L.load_locked()
        cls.cf = XR.load_crossed()
        cls.states, cls.lex = synthetic_states(cls.fz, cls.rk)
        cls.cstates = crossed_states()
        with mock.patch.object(L, "LOCKED", FAST):
            cls.v1 = json.loads(json.dumps(L.run(cls.states, cls.lex, fz=cls.fz, rk=cls.rk)))

    def _run(self, v1=None, cstates=None, **kw):
        with mock.patch.object(L, "LOCKED", FAST):
            return XR.run(self.states, self.cstates if cstates is None else cstates, self.lex,
                          self.v1 if v1 is None else v1, fz=self.fz, rk=self.rk, cf=self.cf,
                          require_v1_evidence=False, **kw)

    def test_family_sets_follow_the_freeze(self):
        fs = XR.family_sets(self.cf)
        self.assertEqual((len(fs["sick/great"]["reading_pass"]), len(fs["sick/great"]["matched"])), (23, 15))
        self.assertEqual((len(fs["cool/chilly"]["reading_pass"]), len(fs["cool/chilly"]["matched"])), (21, 17))

    def test_runs_reproduces_and_reports(self):
        rep = self._run()
        c = rep["conditions"]["sick/great@k=2"]
        self.assertTrue(all(a["reproduced"] for a in c["arms"].values()))
        self.assertEqual(c["arms"]["untied_sense"]["primary_centroid"], "keys")
        self.assertEqual(c["arms"]["learned"]["primary_centroid"], "apriori")
        lm = c["learned_minus_halfway"]
        self.assertEqual(set(lm), {"reading_pass", "matched"})
        if lm["matched"].get("apriori", {}).get("available"):
            self.assertEqual(lm["matched"]["apriori"]["n_families"], 15)
        self.assertFalse(rep["secondary"]["evidence"])
        self.assertTrue(rep["sick_primary"]["status"].startswith("untestable"))
        rv = c["arms"]["learned"]["sense"]["apriori"]["matched"]["reversal"]
        self.assertEqual(rv["eligible_pairs"], 2 * 15)
        self.assertEqual(rv["pairs"] + rv["unavailable_pairs"], rv["eligible_pairs"])
        json.dumps(rep, allow_nan=False)

    def test_full_arm_and_condition_inventory(self):
        rep = self._run()
        self.assertEqual(sorted(rep["conditions"]), XR.EXPECTED_CONDITIONS)
        for c in rep["conditions"].values():
            self.assertEqual(sorted(c["arms"]), sorted(L.ARMS))
            self.assertIn("sense_masked_state", c["baselines"])

    def test_word_arm_collision_gives_null_normalized_summary(self):
        rep = self._run()
        r = rep["conditions"]["sick/great@k=2"]["arms"]["word"]["sense"]["apriori"]["matched"]["rare"]
        self.assertEqual(r["n_normalized"], 0)
        self.assertIsNone(r["mean_normalized_margin"])
        self.assertLessEqual(r["top1"], 0.5 + 1e-9)

    def test_v1_evidence_receipt_required_by_default(self):
        with mock.patch.object(L, "LOCKED", FAST):
            with self.assertRaises(L.LockRefused):
                XR.run(self.states, self.cstates, self.lex, self.v1, fz=self.fz, rk=self.rk, cf=self.cf)

    def test_contrast_needs_every_eligible_family(self):
        a = {"f1": 0.5, "f2": 0.1}
        b = {"f1": 0.2, "f2": None}
        self.assertFalse(XR.paired_family_bootstrap(a, b, ["f1", "f2"], draws=50, seed=0)["available"])
        r = XR.paired_family_bootstrap(a, b, ["f1", "f2"], draws=50, seed=0, require_all=False)
        self.assertTrue(r["available"] and r["available_case"])
        self.assertEqual(r["missing"], 1)

    def test_quad_summary_counts(self):
        rep = self._run()
        q = rep["conditions"]["cool/chilly@k=2"]["arms"]["learned"]["quads"]["query"]["matched"]
        for kind in ("main", "mirror"):
            d = q[kind]
            self.assertEqual(d["wins"] + d["ties"] + d["losses"] + d["missing"], d["n"])

    def test_export_flags_are_exclusive(self):
        import contextlib
        import io
        import export_features as XF
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            XF.main(["--crossed", "--locked", "--out", "/tmp/never.npz"])

    def test_k0_empirical_centroid_unavailable_for_rare_target(self):
        rep = self._run()
        r = rep["conditions"]["sick/great@k=0"]["arms"]["learned"]["sense"]["empirical_query"]["reading_pass"]
        self.assertEqual(r["rare"]["n_margin"], 0)
        rv = rep["conditions"]["sick/great@k=0"]["arms"]["learned"]["sense"]["empirical_query"]["matched"]["reversal"]
        self.assertEqual((rv["pairs"], rv["unavailable_pairs"]), (0, 30))
        self.assertIsNone(rv["share"])

    def test_non_reproducing_receipt_is_refused(self):
        bad = copy.deepcopy(self.v1)
        bad["conditions"]["sick/great@k=2"]["arms"]["learned"]["best_epoch"] += 1
        with self.assertRaises(L.LockRefused):
            self._run(v1=bad)

    def test_missing_or_zero_crossed_features_are_refused(self):
        cs = dict(self.cstates)
        cs.pop(next(iter(cs)))
        with self.assertRaises(L.LockRefused):
            self._run(cstates=cs)
        cs = dict(self.cstates)
        k = next(iter(cs))
        cs[k] = np.zeros_like(cs[k])
        with self.assertRaises(L.LockRefused):
            self._run(cstates=cs)

    def test_separation_floor_makes_comparison_unavailable(self):
        with mock.patch.object(XR, "SEP_FLOOR_DEG", 179.0):
            rep = self._run()
        lm = rep["conditions"]["sick/great@k=2"]["learned_minus_halfway"]
        self.assertFalse(lm["matched"]["available"])
        self.assertIsNone(rep["secondary"]["supported"])

    def test_pairing_and_reversal_helpers(self):
        a = {"f1": 0.5, "f2": 0.1, "f3": None}
        b = {"f1": 0.2, "f2": 0.1, "f3": 0.4}
        r = XR.paired_family_bootstrap(a, b, ["f1", "f2", "f3"], draws=100, seed=0, require_all=False)
        self.assertEqual(r["n_families"], 2)
        self.assertAlmostEqual(r["mean_diff"], 0.15)
        self.assertTrue(XR.check_crossed_isolation(["a", "b"], ["c", "d"]))
        with self.assertRaises(ValueError):
            XR.check_crossed_isolation(["a", "b"], ["b", "c"])
        with self.assertRaises(ValueError):
            XR.check_crossed_isolation(["a"], ["c", "c"])


try:
    import torch  # noqa: F401
    import transformers  # noqa: F401
    HAVE_TORCH = True
except ImportError:
    HAVE_TORCH = False


@unittest.skipUnless(HAVE_TORCH, "torch and transformers not installed")
class CrossedExport(unittest.TestCase):
    """Export v1 and crossed items through one tiny random BERT, then check the
    tokenized crossed contexts against the v1 export's."""

    def test_tiny_crossed_export_is_isolated(self):
        import shutil
        import tempfile
        import export_features as XF
        fz, rk = L.load_locked()
        inv = L.inventory()
        v1_items = L.feature_items(fz, rk)
        c_items = XR.feature_items()
        model, tok = L.tiny_bert([t for t, _ in v1_items + c_items] + inv.words(), seed=0)
        d = Path(tempfile.mkdtemp(prefix="crossed_export_"))
        self.addCleanup(shutil.rmtree, d)
        meta = {"model": "tiny_random_bert", "revision": None, "layer": -1}
        r1 = XF.export(d / "v1.npz", model, tok, [L.Item(t, w) for t, w in v1_items], inv, meta)
        r2 = XF.export(d / "x.npz", model, tok, [L.Item(t, w) for t, w in c_items], inv, meta)
        self.assertEqual(r2["n"], 192)
        self.assertTrue(XR.check_crossed_isolation(r1["masked_seq_sha256"], r2["masked_seq_sha256"]))
        self.assertEqual(r1["E_sha256"], r2["E_sha256"])


if __name__ == "__main__":
    unittest.main()
