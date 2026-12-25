# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Grammar as soft context for filling in a missing word
(``examples/wam_circuit_grammar_register``).

The demo trains a word scorer with the toy grammar as soft evidence (A7's
default layer, learnable weights) and a register classifier over the
grammar (the softmax readout ``context_mix``), then infers with the exact
register pick. The checks are the properties the write-up relies on: on
held-out templates no top fill is rejected by the toy grammar and the
share of fills of the right class rises over the word scorer alone;
the right register beats pooling both grammars and beats the wrong one;
the register is picked on nearly every held-out sentence and always
right; and the exact Prolog circuit agrees with the Python pick and
lookup on every case.

Usage (from repo root; needs numpy, jax and swipl):
  python3 -m unittest tests.test_wam_circuit_grammar_fill -v
"""

from __future__ import annotations

import shutil
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src" / "unifyweaver" / "targets"))
sys.path.insert(0, str(ROOT / "examples" / "wam_circuit_grammar_register"))

try:
    import jax  # noqa: F401
    HAVE_JAX = True
except ImportError:  # pragma: no cover
    HAVE_JAX = False

HAVE_SWIPL = shutil.which("swipl") is not None


@unittest.skipUnless(HAVE_SWIPL, "swipl not installed")
class GrammarEvidenceTest(unittest.TestCase):
    """Inference-side evidence, on the exact tables (no training)."""

    @classmethod
    def setUpClass(cls):
        import fill_demo as fd
        cls.fd = fd
        cls.G = fd.Grammar(fd.load_tables())
        R, S, K = len(cls.G.registers), len(cls.G.states), len(cls.G.classes)
        # every default weight 1 (exact mode), grammar strength 1 per channel
        cls.p = {"w_for": np.full((R, S * K), 40.0), "w_against": np.full((R, S * K), 40.0),
                 "k_for": np.log(np.expm1(0.25)), "k_against": np.log(np.expm1(0.25))}

    def bits(self, state):
        s = np.array([self.G.states.index(state)])
        return self.G.candidate_bits(s)

    def word(self, w):
        return self.G.words.index(w)

    def test_parser_matches_the_prolog_parser(self):
        st = self.fd.parse_states([["lol", "we"], ["the", "old"], [], ["we", "sent", "it"]])
        self.assertEqual(st, ["after_subj", "after_adj", "start", "after_obj"])

    def test_picked_register_reads_its_override(self):
        B, rule = self.bits("after_subj")
        g = self.word("gonna")
        F, A, H = self.fd.grammar_evidence(self.p, B, rule, "picked", [1])
        self.assertAlmostEqual(float(F[0, g]), 1.0, places=5)
        self.assertEqual(float(A[0, g]), 0.0)
        F, A, H = self.fd.grammar_evidence(self.p, B, rule, "picked", [0])
        self.assertEqual(float(F[0, g]), 0.0)
        self.assertAlmostEqual(float(A[0, g]), 1.0, places=5)

    def test_no_pick_acts_only_on_agreed_rules(self):
        B, rule = self.bits("after_subj")
        F, A, H = self.fd.grammar_evidence(self.p, B, rule, "picked", [None])
        g, v = self.word("gonna"), self.word("will")
        self.assertEqual((float(F[0, g]), float(A[0, g])), (0.0, 0.0))   # disagreed
        self.assertAlmostEqual(float(F[0, v]), 1.0, places=5)            # agreed

    def test_pooled_gives_both_where_registers_disagree(self):
        B, rule = self.bits("start")
        F, A, H = self.fd.grammar_evidence(self.p, B, rule, "pooled")
        g = self.word("gonna")
        self.assertAlmostEqual(float(F[0, g]), 1.0, places=5)
        self.assertAlmostEqual(float(A[0, g]), 1.0, places=5)

    def scorer(self, favour=None, value=0.0):
        """A word scorer that gives one word a fixed score."""
        V = len(self.G.words)
        b = np.zeros(V)
        if favour is not None:
            b[self.word(favour)] = value
        return dict(self.p, W=np.zeros((4, V)), b=b), np.zeros((1, 4))

    def test_hard_false_removes_the_word_in_every_mode(self):
        B, rule = self.bits("after_det")
        t = self.word("the")
        # even a huge finite word score can't bring a hard-false word back
        p, Xc = self.scorer("the", 1e30)
        for mode, picks in (("picked", [0]), ("picked", [1]), ("picked", [None]), ("pooled", ())):
            ev = self.fd.grammar_evidence(p, B, rule, mode, picks)
            self.assertTrue(bool(ev[2][0, t]))
            Z = self.fd.infer_logits(p, Xc, ev)
            self.assertEqual(Z[0, t], -np.inf)
            top = self.fd.top_fill(Z)[0]
            self.assertNotEqual(top, t)
            self.assertNotEqual(self.G.truth(0, self.G.states.index("after_det"), top), "false")

    def test_all_masked_abstains(self):
        Z = np.full((2, 5), -np.inf)
        Z[1, 3] = 0.0
        self.assertEqual(self.fd.top_fill(Z).tolist(), [-1, 3])

    def test_non_finite_word_score_is_an_error(self):
        B, rule = self.bits("after_det")
        for bad in (np.nan, np.inf):
            p, Xc = self.scorer("dog", bad)
            with self.assertRaises(ValueError):
                self.fd.infer_logits(p, Xc, self.fd.grammar_evidence(p, B, rule, "picked", [0]))

    def test_nan_or_plus_inf_never_ranks(self):
        for bad in (np.nan, np.inf):
            Z = np.array([[0.0, bad, -np.inf, 1.0]])
            with self.assertRaises(ValueError):
                self.fd.top_fill(Z)
            with self.assertRaises(ValueError):
                self.fd.shortlist(Z[0])

    def test_non_finite_combined_score_is_an_error(self):
        B, rule = self.bits("after_det")
        p, Xc = self.scorer()
        p = dict(p, k_for=np.float64(1e308))          # softplus(k) * 4 overflows
        with self.assertRaises(ValueError):
            self.fd.infer_logits(p, Xc, self.fd.grammar_evidence(p, B, rule, "picked", [0]))

    def test_non_finite_register_logit_is_an_error(self):
        for bad in (np.nan, np.inf, -np.inf):
            with self.assertRaises(ValueError):
                self.fd.int_scores(np.array([[0.0, bad]]), 8)

    def test_shortlist_keeps_only_eligible_candidates(self):
        self.assertEqual(self.fd.shortlist(np.full(5, -np.inf)), [])
        z = np.array([-np.inf, 2.0, -np.inf, 5.0, -np.inf])
        self.assertEqual(self.fd.shortlist(z, 3), [3, 1])

    def test_training_target_must_survive_the_mask(self):
        B, rule = self.bits("after_det")
        with self.assertRaises(ValueError):
            self.fd.check_targets_eligible(B, np.array([self.word("the")]))
        self.fd.check_targets_eligible(B, np.array([self.word("dog")]))

    def test_hard_rows_agree_across_registers(self):
        b = self.G.bits[..., :2]
        self.assertTrue(np.array_equal(b[0], b[1]))
        self.assertGreater(int(b.sum()), 0)


@unittest.skipUnless(HAVE_JAX and HAVE_SWIPL, "jax or swipl not installed")
class FillDemoTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        import fill_demo as fd
        cls.res = fd.run()

    def test_no_held_out_fill_is_rejected(self):
        t = self.res["test"]
        self.assertEqual(t["grammar_picked"]["not_rejected"], 1.0)
        self.assertEqual(t["grammar_picked"]["abstained"], 0)
        self.assertLess(t["word_scorer_only"]["not_rejected"], 0.9)
        self.assertLess(t["grammar_pooled"]["not_rejected"], 1.0)
        v = t["grammar_picked"]["verdicts"]
        self.assertAlmostEqual(sum(v.values()), 1.0)

    def test_train_and_test_sentences_are_disjoint(self):
        self.assertEqual(self.res["masked_sentence_overlap"], 0)
        self.assertEqual(self.res["test_sentences"], 60)

    def test_evidence_does_the_work_at_inference(self):
        # the same grammar-trained scorer with the evidence taken away
        t = self.res["test"]
        self.assertLess(t["grammar_model_no_evidence"]["class_accuracy"],
                        t["grammar_picked"]["class_accuracy"])

    def test_grammar_raises_the_right_class(self):
        t = self.res["test"]
        gp = t["grammar_picked"]["class_accuracy"]
        self.assertGreaterEqual(gp, t["word_scorer_only"]["class_accuracy"] + 0.1)
        self.assertGreater(gp, t["grammar_pooled"]["class_accuracy"])
        self.assertGreater(gp, t["grammar_wrong"]["class_accuracy"])

    def test_register_is_picked_and_right(self):
        t = self.res["test"]
        self.assertGreaterEqual(t["register_picked"], 0.9)
        self.assertEqual(t["register_right_when_picked"], 1.0)

    def test_fill_loss_alone_picks_the_register_less_often(self):
        lf = self.res["test_label_free_register"]
        self.assertLess(lf["register_picked"], self.res["test"]["register_picked"])

    def test_wrong_register_breaks_the_casual_overrides(self):
        c = self.res["test_casual_overrides"]
        self.assertGreater(c["picked"]["class_accuracy"], c["wrong"]["class_accuracy"])

    def test_exact_circuit_agrees(self):
        e = self.res["exact_circuit_agreement"]
        self.assertGreater(e["cases"], 100)
        self.assertEqual(e["results"], e["cases"])
        self.assertEqual(e["agree"], e["cases"])

    def test_register_follows_the_markers(self):
        pr = {p["sentence"]: p for p in self.res["probes"]}
        self.assertEqual(pr["lol the game was _"]["picked"], "casual")
        self.assertEqual(pr["furthermore my _ is old"]["picked"], "formal")


if __name__ == "__main__":
    unittest.main()
