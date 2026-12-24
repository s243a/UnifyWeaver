# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""The locked runner (examples/masked_sense_mapping/locked_run.py), on
synthetic features only: no model and no real states.

Pins what dot asked for before any real sweep: tampered manifests, substituted
validation rows, rare-positive leakage at k = 0, a scoring example with a win,
a tie, a loss and an abstention, a paired bootstrap that uses one group draw
for every arm, and emitted-vector results kept apart from oracle routing.

Usage (from repo root; numpy):
  python3 -m unittest tests.test_masked_sense_locked_run -v
"""

from __future__ import annotations

import copy
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
HERE = ROOT / "examples" / "masked_sense_mapping"
sys.path.insert(0, str(HERE))

import corpus_v2 as C  # noqa: E402
import locked_run as L  # noqa: E402
import ranking_v1 as R  # noqa: E402


def synthetic_states(fz, rk, D=16, hdim=24, seed=0):
    """Masked states with a planted concept direction plus noise."""
    items = L.feature_items(fz, rk)
    inv = L.inventory()
    rng = np.random.default_rng(seed)
    lex = {w: rng.standard_normal(D) for w in inv.words()}
    sense_of = {(r["text"], r["word"]): r["sense"] for r in fz["rows"]}
    for t in R.build():
        for s in (t.query, t.positive, t.distractor):
            sense_of[(s.text, s.word)] = s.sense
    concept = {(w, s): c for w, rows in C.INVENTORY.items() for s, c in rows}
    cdir = {c: rng.standard_normal(hdim) for c in sorted(set(concept.values()))}
    states = {}
    for t, w in items:
        s = sense_of.get((t, w))
        base = cdir[concept[(w, s)]] if s else np.zeros(hdim)
        states[(t, w)] = base + 0.5 * rng.standard_normal(hdim)
    return states, lex


class LockedRun(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fz, cls.rk = L.load_locked()

    def _with_files(self, fz, rk):
        d = Path(tempfile.mkdtemp(prefix="locked_"))
        self.addCleanup(shutil.rmtree, d)
        (d / "f.json").write_text(json.dumps(fz))
        (d / "r.json").write_text(json.dumps(rk))
        return d / "f.json", d / "r.json"

    def test_tampered_manifests_are_refused(self):
        bad = copy.deepcopy(self.fz)
        bad["rows"][0]["part"] = "train" if bad["rows"][0]["part"] != "train" else "test"
        with self.assertRaises(L.LockRefused):
            L.load_locked(*self._with_files(bad, self.rk))
        bad["locked_sha256"] = L._canon_sha(bad)  # re-digested, still not the source
        with self.assertRaises(L.LockRefused):
            L.load_locked(*self._with_files(bad, self.rk))
        rbad = copy.deepcopy(self.rk)
        rbad["kept"] = rbad["kept"][1:]
        rbad["locked_sha256"] = L._canon_sha(rbad)
        with self.assertRaises(L.LockRefused):
            L.load_locked(*self._with_files(self.fz, rbad))

    def test_substituted_validation_rows_are_refused(self):
        bad = copy.deepcopy(self.fz)
        train_text = next(r["text"] for r in bad["rows"] if r["part"] == "train")
        bad["stages"]["selection_validation"]["texts"][0] = train_text
        with self.assertRaises(L.LockRefused):
            L.stages(bad, "sick/great", 2)
        bad = copy.deepcopy(self.fz)
        rare_val = next(r["text"] for r in bad["rows"]
                        if r["part"] == "val" and (r["word"], r["sense"]) == ("sick", "great"))
        bad["stages"]["selection_validation"]["texts"][0] = rare_val
        with self.assertRaises(L.LockRefused):
            L.stages(bad, "sick/great", 0)

    def test_rare_positive_leakage_at_k0_is_refused(self):
        bad = copy.deepcopy(self.fz)
        bad["rare"]["sick/great"]["k"]["0"] = bad["rare"]["sick/great"]["k"]["2"][:1]
        with self.assertRaises(L.LockRefused):
            L.stages(bad, "sick/great", 0)
        for t in ("sick/great", "cool/chilly"):
            st = L.stages(self.fz, t, 0)
            self.assertEqual(st["counts"]["train_rare_positives"], 0)
            self.assertEqual(st["counts"]["selection_rare_positives"], 0)
            w, s = t.split("/")
            self.assertFalse(any((r["word"], r["sense"]) == (w, s) for r in st["train"] + st["selection"]))

    def test_k_conditions_use_distinct_families_and_fixed_eval(self):
        for t in ("sick/great", "cool/chilly"):
            tests = {tuple(r["text"] for r in L.stages(self.fz, t, k)["test"]) for k in C.RARE_K}
            sels = {tuple(r["text"] for r in L.stages(self.fz, t, k)["selection"]) for k in C.RARE_K}
            self.assertEqual(len(tests), 1)
            self.assertEqual(len(sels), 1)
            for k in C.RARE_K:
                self.assertEqual(L.stages(self.fz, t, k)["counts"]["train_rare_positives"], k)

    def test_scoring_example(self):
        q = np.array([1.0, 0.0])
        self.assertEqual(L.outcome(q, np.array([1.0, 0.1]), np.array([0.0, 1.0])), "win")
        self.assertEqual(L.outcome(q, np.array([0.0, 1.0]), np.array([1.0, 0.1])), "loss")
        self.assertEqual(L.outcome(q, np.array([1.0, 1.0]), np.array([1.0, -1.0])), "tie")
        self.assertEqual(L.outcome(None, q, q), "abstain")
        s = L.summarize({"a": "win", "b": "tie", "c": "loss", "d": "abstain"}, ["a", "b", "c", "d"])
        self.assertEqual((s["win"], s["tie"], s["loss"], s["abstain"]), (1, 1, 1, 1))
        self.assertEqual(s["strict_win_rate"], 0.25)          # ties and abstentions are not wins
        self.assertEqual(s["answered_coverage"], 0.75)
        self.assertAlmostEqual(s["conditional_accuracy"], 1 / 3)

    def test_bootstrap_uses_one_group_draw_for_every_arm(self):
        tids = ["a", "b", "c", "d"]
        groups = {"a": "g1", "b": "g1", "c": "g2", "d": "g3"}
        same = {"a": "win", "b": "loss", "c": "win", "d": "tie"}
        bs = L.paired_bootstrap(same, dict(same), tids, groups, draws=200)
        self.assertEqual(bs["diff"], 0.0)
        self.assertEqual(bs["ci95"], [0.0, 0.0])             # a shared draw cancels exactly
        self.assertEqual(bs["groups"], 3)
        a = {t: "win" for t in tids}
        b = {"a": "win", "b": "loss", "c": "win", "d": "win"}  # differs only inside group g1
        bs = L.paired_bootstrap(a, b, tids, groups, draws=500)
        self.assertAlmostEqual(bs["diff"], 0.25)
        self.assertGreaterEqual(bs["ci95"][0], 0.0)

    def test_missing_features_are_refused(self):
        states, lex = synthetic_states(self.fz, self.rk)
        states.pop(next(iter(states)))
        with self.assertRaises(L.LockRefused):
            L.run(states, lex, fz=self.fz, rk=self.rk, arms=("halfway",), ks=(0,), epochs=2)

    def test_feature_isolation_checks_token_sequences(self):
        items = L.feature_items(self.fz, self.rk)
        keys = [f"k{i}" for i in range(len(items))]
        self.assertTrue(L.check_feature_isolation(self.fz, self.rk, items, keys))
        by = {it: i for i, it in enumerate(items)}
        tr = next((r["text"], r["word"]) for r in self.fz["rows"] if r["part"] == "train")
        te = next((r["text"], r["word"]) for r in self.fz["rows"] if r["part"] == "test")
        keys[by[te]] = keys[by[tr]]
        with self.assertRaises(ValueError):
            L.check_feature_isolation(self.fz, self.rk, items, keys)

    def test_zero_or_nonfinite_vectors_are_refused(self):
        with self.assertRaises(L.LockRefused):
            L.outcome(np.zeros(2), np.ones(2), np.ones(2))
        with self.assertRaises(L.LockRefused):
            L.outcome(np.array([np.nan, 1.0]), np.ones(2), np.ones(2))
        states, lex = synthetic_states(self.fz, self.rk)
        k = next(iter(states))
        states[k] = np.zeros_like(states[k])
        with self.assertRaises(L.LockRefused):
            L.run(states, lex, fz=self.fz, rk=self.rk, arms=("halfway",), ks=(0,), epochs=2)
        states, lex = synthetic_states(self.fz, self.rk)
        lex["sick"] = lex["sick"] * np.nan
        with self.assertRaises(L.LockRefused):
            L.run(states, lex, fz=self.fz, rk=self.rk, arms=("halfway",), ks=(0,), epochs=2)

    def test_only_the_pinned_model_and_last_layer_are_accepted(self):
        good = {"model": "bert-base-uncased", "revision": L.PINNED["revision"],
                "resolved_commit": L.PINNED["revision"], "layer": -1, "vocab_sha256": "a" * 64,
                "torch": "2.5.0", "transformers": "5.0.0",
                "freeze_locked_sha256": self.fz["locked_sha256"],
                "ranking_locked_sha256": self.rk["locked_sha256"]}
        self.assertTrue(L.check_pinned(good, self.fz, self.rk))
        for k, v in (("model", "tiny_random_bert"), ("resolved_commit", "0" * 40),
                     ("layer", -2), ("revision", None), ("vocab_sha256", None),
                     ("vocab_sha256", "xyz"), ("torch", None), ("transformers", ""),
                     ("freeze_locked_sha256", "0" * 64), ("ranking_locked_sha256", None)):
            with self.assertRaises(L.LockRefused):
                L.check_pinned(dict(good, **{k: v}), self.fz, self.rk)

    def test_lexical_geometry_must_match_the_frozen_preflight(self):
        import math
        import geometry as Gm
        _, lex = synthetic_states(self.fz, self.rk)
        with self.assertRaises(L.LockRefused):
            L.check_geometry(lex)          # random rows are not bert-base's
        pre = json.loads((HERE / "results" / "preflight_v2.json").read_text())
        for sid, row in pre["senses"].items():
            if "alpha_deg" in row:
                row["alpha_deg"] = round(math.degrees(Gm.angle(lex[sid.split("/")[0]], lex[row["anchor"]])), 3)
        import head as Hd
        h = Hd.Head(L.inventory(), lex, "learned", 2)
        for c, th in zip(h.rot_concepts, h.theta_prereg()):
            pre["concepts"][c]["prereg_theta_init_deg"] = round(math.degrees(th), 3)
        d = Path(tempfile.mkdtemp(prefix="pre_"))
        self.addCleanup(shutil.rmtree, d)
        (d / "p.json").write_text(json.dumps(pre))
        self.assertTrue(L.check_geometry(lex, d / "p.json"))
        lex["sick"] = lex["sick"] + 0.5 * lex["awesome"]
        with self.assertRaises(L.LockRefused):
            L.check_geometry(lex, d / "p.json")

    def test_ranking_context_repeated_across_groups_is_refused(self):
        items = L.feature_items(self.fz, self.rk)
        keys = [f"k{i}" for i in range(len(items))]
        T = {t.tid: t for t in R.build()}
        kept = [T[t] for t in self.rk["kept"]]
        a = next(t for t in kept)
        b = next(t for t in kept if self.rk["groups"][t.tid] != self.rk["groups"][a.tid])
        by = {it: i for i, it in enumerate(items)}
        keys[by[(b.query.text, b.query.word)]] = keys[by[(a.query.text, a.query.word)]]
        with self.assertRaises(ValueError):
            L.check_feature_isolation(self.fz, self.rk, items, keys)

    def test_matched_coverage_keeps_cutoff_ties_together(self):
        tids = ["a", "b", "c", "d", "e"]
        out = {"a": "win", "b": "loss", "c": "win", "d": "win", "e": "loss"}
        conf = {"a": 0.9, "b": 0.7, "c": 0.7, "d": 0.6, "e": None}
        m = L.matched_coverage(out, conf, tids, 0.4)      # needs 2: the 0.7 tie keeps 3
        self.assertEqual((m["realized"]["kept"], m["realized"]["coverage"]), (3, 0.6))
        self.assertAlmostEqual(m["realized"]["strict_win_rate"], 2 / 3)
        # exact: a (win) + one share of the {b loss, c win} tie at its mean 0.5
        self.assertEqual(m["exact"]["n"], 2)
        self.assertAlmostEqual(m["exact"]["strict_win_rate"], 0.75)
        self.assertFalse(L.matched_coverage(out, conf, tids, 1.0)["available"])

    def test_locked_settings_are_the_only_evidence(self):
        states, lex = synthetic_states(self.fz, self.rk)
        rep = L.run(states, lex, fz=self.fz, rk=self.rk, arms=("halfway", "learned"), ks=(2,), epochs=2,
                    bootstrap={"draws": 50, "seed": 1})
        self.assertFalse(rep["locked_settings"])
        self.assertFalse(rep["primary"]["evidence"])
        with self.assertRaises(ValueError):
            L.run(states, lex, fz=self.fz, rk=self.rk, arms=("halfway",), ks=(0,), learning_rate=1)
        self.assertEqual(L.LOCKED["bootstrap"]["draws"], 10000)
        json.dumps(rep, allow_nan=False)

    def test_default_config_programmatic_run_is_not_evidence(self):
        from unittest import mock
        states, lex = synthetic_states(self.fz, self.rk)
        fast = dict(L.LOCKED, epochs=2, bootstrap={"draws": 50, "seed": 1})
        with mock.patch.object(L, "LOCKED", fast):
            rep = L.run(states, lex, fz=self.fz, rk=self.rk)   # default arms, ks, settings
        self.assertTrue(rep["locked_settings"])
        self.assertFalse(rep["primary"]["evidence"])         # only main() may mark evidence
        self.assertEqual(rep["arms"], list(L.ARMS))
        self.assertEqual(len(rep["conditions"]), 6)

    def test_synthetic_run_keeps_emitted_and_oracle_apart(self):
        states, lex = synthetic_states(self.fz, self.rk)
        rep = L.run(states, lex, fz=self.fz, rk=self.rk, arms=("word", "halfway", "learned"),
                    ks=(0, 2), epochs=20, bootstrap={"draws": 200, "seed": 1})
        self.assertEqual(set(rep["conditions"]), {"sick/great@k=0", "sick/great@k=2",
                                                  "cool/chilly@k=0", "cool/chilly@k=2"})
        c = rep["conditions"]["sick/great@k=2"]
        self.assertEqual(c["counts"]["train_rare_positives"], 2)
        for arm, v in c["arms"].items():
            self.assertEqual(set(v["ranking"]), {"emitted", "oracle"})
            for mode in ("emitted", "oracle"):
                self.assertEqual(set(v["ranking"][mode]), {"rank", "control", "rank_register_matched", "triplets"})
                self.assertEqual(v["ranking"][mode]["rank"]["n"], self.rk["status"]["sick/great"]["rank"]["kept"])
        # the raw word arm has one key per word: emitted abstains, oracle ties on the control set
        w = c["arms"]["word"]["ranking"]
        self.assertEqual(w["emitted"]["control"]["abstain"], w["emitted"]["control"]["n"])
        self.assertEqual(w["oracle"]["control"]["tie"], w["oracle"]["control"]["n"])
        for mode in ("emitted", "oracle"):
            self.assertEqual(len(c["arms"]["learned"]["ranking"][mode]["triplets"]),
                             self.rk["status"]["sick/great"]["rank"]["kept"]
                             + self.rk["status"]["sick/great"]["control"]["kept"])
        self.assertEqual(set(c["baselines"]), set(L.BASELINES))
        self.assertIn("halfway_oracle", c["learned_minus"])
        ro = c["arms"]["learned"]["report_only"]
        self.assertEqual(len(ro["rare_validation"]), 15)
        self.assertEqual(ro["abstention"]["n"], len(self.fz["abstention_gold"]))
        self.assertEqual(len(ro["challenge"]), len(self.fz["challenge"]))
        self.assertIn("sick/great", c["arms"]["learned"]["per_sense_test"]["senses"])
        self.assertIn("theta_deg", c["arms"]["learned"])
        json.dumps(rep, allow_nan=False)
        p = rep["primary"]
        self.assertEqual((p["condition"], p["mode"], p["set"]), ("sick/great@k=2", "emitted", "rank"))
        self.assertIsNotNone(p["result"])
        self.assertEqual(p["result"]["groups"], self.rk["status"]["sick/great"]["rank"]["groups"])


try:
    import torch  # noqa: F401
    import transformers  # noqa: F401
    HAVE_TORCH = True
except ImportError:
    HAVE_TORCH = False


@unittest.skipUnless(HAVE_TORCH, "torch and transformers not installed")
class LockedExport(unittest.TestCase):
    """Export the locked items through a tiny random BERT, then run the
    tokenized masked-sequence isolation check on the export itself."""

    def test_tiny_export_is_isolated_and_loads(self):
        import export_features as X
        fz, rk = L.load_locked()
        inv = L.inventory()
        items = L.feature_items(fz, rk)
        model, tok = L.tiny_bert([t for t, _ in items] + inv.words(), seed=0)
        for w in inv.words():
            self.assertEqual(len(tok.tokenize(w)), 1, w)
        d = Path(tempfile.mkdtemp(prefix="locked_export_"))
        self.addCleanup(shutil.rmtree, d)
        path = d / "f.npz"
        rec = X.export(path, model, tok, [L.Item(t, w) for t, w in items], inv,
                       {"model": "tiny_random_bert", "revision": None, "layer": -1})
        self.assertEqual(rec["n"], len(items))
        self.assertTrue(L.check_feature_isolation(fz, rk, items, rec["masked_seq_sha256"]))
        H, lex, meta = X.load(path, texts=[t for t, _ in items], words=[w for _, w in items], inv=inv)
        states = {it: H[i] for i, it in enumerate(items)}
        rep = L.run(states, lex, fz=fz, rk=rk, arms=("halfway", "learned"), ks=(2,), epochs=3,
                    bootstrap={"draws": 50, "seed": 1})
        self.assertIn("sick/great@k=2", rep["conditions"])


if __name__ == "__main__":
    unittest.main()
