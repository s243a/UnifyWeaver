# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Observed word sense embedding (``examples/observed_word_sense``).

Checks without real BERT weights: the midpoint geometry and its refusals,
the corpus design (one WordPiece, exactly once, disjoint template halves,
the same sense inventory as grammar_register.pl), pooling that ignores
special tokens and padding, k-means and ARI on known cases, and an
end-to-end run on a tiny random-weight BERT.

Usage (from repo root; needs numpy, torch, transformers; swipl optional):
  python3 -m unittest tests.test_observed_word_sense -v
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "examples" / "observed_word_sense"))

import corpus as C  # noqa: E402
import observed_sense as O  # noqa: E402

try:
    import torch  # noqa: F401
    import transformers  # noqa: F401
    HAVE_TORCH = True
except ImportError:
    HAVE_TORCH = False

PL = ROOT / "examples" / "wam_circuit_grammar_register" / "grammar_register.pl"


class Midpoint(unittest.TestCase):
    def test_unit_norm_and_equal_angles(self):
        rng = np.random.default_rng(0)
        for _ in range(50):
            a, b = rng.normal(size=8) * 3, rng.normal(size=8) * 0.2
            o = O.midpoint(a, b)
            self.assertAlmostEqual(float(np.linalg.norm(o)), 1.0, places=12)
            ua, ub = a / np.linalg.norm(a), b / np.linalg.norm(b)
            self.assertAlmostEqual(float(o @ ua), float(o @ ub), places=12)
            # half the angle between â and b̂
            full = np.arccos(np.clip(ua @ ub, -1, 1))
            self.assertAlmostEqual(float(np.arccos(np.clip(o @ ua, -1, 1))), full / 2, places=9)

    def test_scale_invariant_and_identity(self):
        a, b = np.array([1.0, 2.0, 0.0]), np.array([0.0, 1.0, 1.0])
        np.testing.assert_allclose(O.midpoint(a, b), O.midpoint(7 * a, 0.01 * b), atol=1e-12)
        np.testing.assert_allclose(O.midpoint(a, a), a / np.linalg.norm(a), atol=1e-12)

    def test_refusals(self):
        with self.assertRaises(O.Refused):
            O.midpoint(np.array([1.0, 0.0]), np.array([-2.0, 0.0]))  # antipodal
        with self.assertRaises(O.Refused):
            O.midpoint(np.zeros(3), np.ones(3))
        with self.assertRaises(O.Refused):
            O.midpoint(np.array([np.nan, 1.0]), np.ones(2))
        with self.assertRaises(O.Refused):
            O.tangent(np.ones(3), 2 * np.ones(3))

    def test_tangent_orthogonal_to_midpoint(self):
        a, b = np.array([1.0, 0.2, 0.0]), np.array([0.3, 1.0, 0.5])
        self.assertAlmostEqual(float(O.tangent(a, b) @ O.midpoint(a, b)), 0.0, places=12)

    def test_make_arms_counts_refusals(self):
        A = np.array([[1.0, 0.0], [0.0, 0.0], [1.0, 0.0]])
        B = np.array([[0.0, 1.0], [1.0, 0.0], [-1.0, 0.0]])
        arms, refused = O.make_arms(A, B)
        self.assertIsNotNone(arms["o"][0])
        self.assertIsNone(arms["o"][1])
        self.assertIsNone(arms["o"][2])
        self.assertEqual(refused["o"], 2)
        for v in arms["o"]:
            if v is not None:
                self.assertTrue(np.all(np.isfinite(v)))


class Corpus(unittest.TestCase):
    def setUp(self):
        self.items = C.build_corpus()
        self.matched = C.build_matched()

    def test_target_once_and_no_filler_contains_it(self):
        for it in self.items + self.matched:
            words = re.findall(r"[a-z']+", it.text)
            self.assertEqual(words.count(it.word), 1, it.text)
            self.assertNotIn(it.word, re.findall(r"[a-z']+", it.filler), it.text)

    def test_design_counts(self):
        per = {}
        for it in self.items:
            per.setdefault((it.word, it.sense), set()).add(it.template)
        for w, senses in C.INVENTORY.items():
            for s, _ in senses:
                self.assertEqual(len(per[(w, s)]), 10, (w, s))
        self.assertEqual(len(self.items), 400)
        regs = {it.register for it in self.items if (it.word, it.sense) == ("sick", "ill")}
        self.assertEqual(regs, {"formal", "casual"})
        # anchors share no template with the targets, and frames are separate ids
        self.assertFalse({it.template for it in self.matched} & {it.template for it in self.items})
        texts = {it.text for it in self.items}
        self.assertEqual(len(texts), len(self.items), "duplicate sentence")

    def test_matched_frames_pair_the_anchors(self):
        by = {}
        for it in self.matched:
            by.setdefault((it.template, it.filler), set()).add(it.word)
        self.assertTrue(all(v == set(C.ANCHORS) for v in by.values()))

    def test_template_split_disjoint_and_half(self):
        rng = np.random.default_rng(3)
        fit = O.split_templates(self.items, rng)
        for (w, s) in {(it.word, it.sense) for it in self.items}:
            ts = {it.template for it in self.items if (it.word, it.sense) == (w, s)}
            self.assertEqual(len(ts & fit), len(ts) // 2)
        held = {it.template for it in self.items} - fit
        self.assertFalse(held & fit)

    def test_inventory_matches_grammar_register(self):
        src = PL.read_text()
        facts = dict(re.findall(r"^sense_concept\((\w+), (\w+)\)\.", src, re.M))
        anchors = dict(re.findall(r"^concept_anchor\((\w+), (\w+)\)\.", src, re.M))
        sense_of = {(w, s) for w, s in re.findall(r"^sense_of\((\w+),\s+\w+,\s+\w+,\s+(\w+)\)\.",
                                                   src, re.M)}
        for w, senses in C.INVENTORY.items():
            for s, c in senses:
                self.assertEqual(facts.get(s), c, (w, s))
                self.assertIn((w, s), sense_of)
        self.assertEqual(anchors, C.CONCEPT_ANCHOR)

    @unittest.skipUnless(shutil.which("swipl"), "swipl not installed")
    def test_inventory_matches_by_prolog(self):
        goal = ("forall(member(W,[sick,cool,can,fly,awesome,cold]),"
                "(findall(S-K,(sense_of(W,_,_,S),sense_concept(S,K)),L0),sort(L0,L),"
                "format('~w ~w~n',[W,L]))),halt.")
        out = subprocess.run(["swipl", "-q", "-g", goal, str(PL)], capture_output=True,
                             text=True, timeout=60, check=True).stdout
        got = {}
        for line in out.strip().splitlines():
            w, rest = line.split(" ", 1)
            got[w] = sorted(re.findall(r"(\w+)-(\w+)", rest))
        for w, senses in C.INVENTORY.items():
            self.assertEqual(got[w], sorted(senses), w)


class Clustering(unittest.TestCase):
    def test_ari_known_values(self):
        self.assertAlmostEqual(O.ari([0, 0, 1, 1], [5, 5, 7, 7]), 1.0)
        self.assertAlmostEqual(O.ari([0, 0, 1, 1], [0, 1, 0, 1]), -0.5)
        self.assertAlmostEqual(O.ari(list("aaabbb"), [0, 0, 1, 1, 1, 1]), 0.3243243243, places=8)
        self.assertEqual(O.purity(list("aabb"), [0, 0, 0, 1]), 0.75)

    def test_kmeans_separates_two_cones(self):
        rng = np.random.default_rng(0)
        X = np.vstack([np.array([1.0, 0, 0]) + 0.05 * rng.normal(size=(20, 3)),
                       np.array([0, 1.0, 0]) + 0.05 * rng.normal(size=(20, 3))])
        X /= np.linalg.norm(X, axis=1, keepdims=True)
        lab = O.spherical_kmeans(X, 2, np.random.default_rng(1), restarts=5)
        self.assertEqual(O.ari([0] * 20 + [1] * 20, lab), 1.0)

    def test_contrasts_signs_on_planted_geometry(self):
        """Sense vectors that sit at their concept's anchor give positive contrasts."""
        items = C.build_corpus()
        e = np.eye(6)
        place = {("awesome", "awesome_great"): e[0], ("cold", "cold_chilly"): e[1],
                 ("sick", "great"): e[0], ("cool", "excellent"): e[0],
                 ("cool", "chilly"): e[1], ("sick", "ill"): e[2],
                 ("can", "container"): e[3], ("can", "able"): e[4],
                 ("fly", "insect"): e[5], ("fly", "travel_by_air"): e[4]}
        vecs = [place[(it.word, it.sense)] for it in items]
        q = O.contrasts(items, vecs)
        self.assertAlmostEqual(q["crossed"]["cool"], 1.0)
        self.assertAlmostEqual(q["crossed"]["sick"], 1.0)
        for s in ("great", "excellent", "chilly"):
            self.assertAlmostEqual(q["margin"][s], 1.0)
            self.assertGreater(q["offset_cos"][s], 0.0)


@unittest.skipUnless(HAVE_TORCH, "torch and transformers not installed")
class TinyBert(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model, cls.tok = O.tiny_bert(seed=0)

    def test_one_wordpiece_and_refusals(self):
        enc = O.Encoder(self.model, self.tok)
        for w in C.INVENTORY:
            enc.word_id(w)
        with self.assertRaises(O.Refused):
            enc.word_id("zzzunknownzzz")
        with self.assertRaises(O.Refused):
            enc.encode(["the sick sick boy"], ["sick"])
        with self.assertRaises(O.Refused):
            enc.encode(["the boy"], ["sick"])

    def test_masking_only_changes_the_target(self):
        enc = O.Encoder(self.model, self.tok)
        text = "she was sick for most of the week and missed her classes."
        ids = self.tok([text], return_tensors="pt")["input_ids"][0]
        out = enc.encode([text], ["sick"])
        # masked and present pooled vectors differ, and the token readout
        # sits at the target's slot (re-derive it by hand)
        import torch
        pos = int((ids == enc.word_id("sick")).nonzero()[0])
        m = ids.clone()
        m[pos] = self.tok.mask_token_id
        with torch.no_grad():
            h = self.model(input_ids=m[None], attention_mask=torch.ones_like(m)[None],
                           output_hidden_states=True).hidden_states[-1][0]
        np.testing.assert_allclose(out["token"][0][0], h[pos].double().numpy(), atol=1e-5)
        inner = h[1:len(ids) - 1].double().mean(0).numpy()  # [CLS] and [SEP] left out
        np.testing.assert_allclose(out["pooled"][0][0], inner, atol=1e-5)

    def test_padding_and_batching_do_not_change_vectors(self):
        enc = O.Encoder(self.model, self.tok, batch_size=8)
        texts = ["a fly landed on my sandwich.",
                 "we decided to fly instead of driving to boston.",
                 "the doctor said he was too sick to travel abroad."]
        words = ["fly", "fly", "sick"]
        together = enc.encode(texts, words)
        for i, (t, w) in enumerate(zip(texts, words)):
            alone = enc.encode([t], [w])
            for r in O.READOUTS:
                for k in (0, 1):
                    np.testing.assert_allclose(together[r][k][i], alone[r][k][0], atol=1e-5)

    def test_end_to_end_tiny_run(self):
        d = tempfile.mkdtemp()
        try:
            out = Path(d) / "obs.json"
            args = ["--tiny", "--out", str(out), "--seeds", "0", "1", "--restarts", "3",
                    "--bootstrap", "20", "--null-seeds", "0", "1"]
            O.main(args)
            r1 = json.loads(out.read_text())
            O.main(args)
            r2 = json.loads(out.read_text())
            for r in (r1, r2):
                r.pop("runtime_s")
                for m in r["models"].values():
                    m.pop("runtime_s")
            self.assertEqual(r1, r2, "same seed, same JSON")
            rc = r1["receipt"]
            self.assertEqual(rc["n_sentences"], 400)
            self.assertEqual(rc["n_matched"], 64)
            self.assertEqual(len(rc["corpus_sha256"]), 64)
            self.assertEqual(set(r1["models"]), {"trained", "random_init_0", "random_init_1"})
            for m in r1["models"].values():
                for name in O.READOUTS:
                    rr = m["readouts"][name]
                    self.assertEqual(set(rr["arms"]), set(O.ARMS))
                    self.assertEqual(sum(rr["refused_predeclared_main"].values()), 0)
                    for arm in O.ARMS:
                        a = rr["arms"][arm]
                        for x in (a["q1_macro_ari"], a["q2_macro_acc"],
                                  *a["q3"]["crossed"].values(), *a["q3"]["margin"].values()):
                            self.assertTrue(np.isfinite(x))
                    # the masked-only vector has no own-vs-other margin with matched anchors
                    for v in rr["arms"]["a"]["q3_matched"]["margin"].values():
                        self.assertAlmostEqual(v, 0.0, places=9)
            p = r1["predeclared"]
            for k in ("M1_pass", "M2_pass", "M3_alignment_pass", "M3_trained_weight_increment_pass"):
                self.assertIn(k, p)
            # the trained-vs-null interval is over paired per-draw differences
            S = r1["o_crossed_bootstrap_samples"]
            for w in ("cool", "sick"):
                diff = np.array(S["trained"]["pooled"][w]) - np.mean(
                    [S["random_init_0"]["pooled"][w], S["random_init_1"]["pooled"][w]], axis=0)
                np.testing.assert_allclose(p["M3_trained_weight_increment"][w]["ci"],
                                           O._ci(diff), atol=1e-12)
        finally:
            shutil.rmtree(d)


class Gates(unittest.TestCase):
    def test_splits_shared_disjoint_and_checked(self):
        items = C.build_corpus()
        sp = O.make_splits(items, [0, 1, 2])
        self.assertEqual(sp, O.make_splits(items, [0, 1, 2]))
        for fit in sp.values():
            fit = set(fit)
            for f in (lambda it: it.text, O.masked_text):
                a = {f(it) for it in items if it.template in fit}
                b = {f(it) for it in items if it.template not in fit}
                self.assertFalse(a & b)
        # a duplicated sentence across templates is caught
        dup = items + [C.Item("sick", "ill", "illness", "formal", "sick/ill/99", "x", items[0].text)]
        with self.assertRaises(ValueError):
            for seed in range(20):
                O.make_splits(dup, [seed])

    def test_refused_row_fails_every_gate(self):
        items = C.build_corpus()
        e = np.eye(6)
        place = {("awesome", "awesome_great"): e[0], ("cold", "cold_chilly"): e[1],
                 ("sick", "great"): e[0], ("cool", "excellent"): e[0],
                 ("cool", "chilly"): e[1], ("sick", "ill"): e[2],
                 ("can", "container"): e[3], ("can", "able"): e[4],
                 ("fly", "insect"): e[5], ("fly", "travel_by_air"): e[4]}
        rng = np.random.default_rng(0)
        V = np.array([place[(it.word, it.sense)] for it in items]) + 1e-3 * rng.normal(size=(400, 6))
        sp, dr = O.make_splits(items, [0, 1]), O.make_draws(items, np.random.default_rng(1), 30)
        W = V + 1e-3 * rng.normal(size=V.shape)
        good, gs = O.evaluate(items, {"pooled": (V, W), "token": (V, W)}, sp, dr, restarts=3)
        g = O.gates(good, gs, [], [])
        self.assertTrue(g["M1_pass"] and g["M2_pass"] and g["M3_alignment_pass"])
        self.assertIsNone(g["M3_trained_weight_increment_pass"])
        Wb = W.copy()
        Wb[5] = -V[5]  # antipodal: the midpoint is refused for one sentence
        bad, bs = O.evaluate(items, {"pooled": (V, Wb), "token": (V, W)}, sp, dr, restarts=3)
        g = O.gates(bad, bs, [], [])
        self.assertEqual(g["refused_predeclared_rows"], 1)
        self.assertFalse(g["M1_pass"] or g["M2_pass"] or g["M3_alignment_pass"])
        self.assertIn("refused", O.summary_line("x", g) + O.summary_line("x", {
            "error": "a predeclared arm failed", "refused_predeclared_rows": 3}))

    def test_bootstrap_error_in_exploratory_arm_is_recorded(self):
        """A draw that leaves a sense with no valid row fails that arm's interval only."""
        items = C.build_corpus()
        rng = np.random.default_rng(0)
        V = rng.normal(size=(400, 6))
        W = V + 0.1 * rng.normal(size=V.shape)
        # make the tangent undefined (a = b) on sick/ill except one fitting and
        # one held-out template, so the point estimates exist
        sp, dr = O.make_splits(items, [0]), O.make_draws(items, np.random.default_rng(2), 60)
        ill = sorted({it.template for it in items if (it.word, it.sense) == ("sick", "ill")})
        keep = {next(t for t in ill if t in sp[0]), next(t for t in ill if t not in sp[0])}
        for i, it in enumerate(items):
            if (it.word, it.sense) == ("sick", "ill") and it.template not in keep:
                W[i] = 2 * V[i]
        self.assertTrue(any(all(d.get(k, 0) == 0 for k in keep) for d in dr))
        res, smp = O.evaluate(items, {"pooled": (V, W), "token": (V, W)}, sp, dr, restarts=2)
        d = res["readouts"]["pooled"]["arms"]["d"]
        self.assertIn("q3_ci_error", d)
        self.assertNotIn("q3_ci", d)
        self.assertIn("q3_ci", res["readouts"]["pooled"]["arms"]["o"])
        g = O.gates(res, smp, [], [])
        self.assertNotIn("error", g)


if __name__ == "__main__":
    unittest.main()
