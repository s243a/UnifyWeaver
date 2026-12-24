# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Masked-context sense mapping (``examples/masked_sense_mapping``).

CPU checks without real BERT weights: the rotation geometry and its
fallbacks and refusals, the pairwise confidence ceiling, finite-difference
gradients of every trainable arm, the attention head's inference contract
(inventory restriction, abstention, ties, collisions, one-sense words, no
gold inputs), a planted-signal recovery and a shuffled-label control,
family-level splits, and (with torch + transformers) the feature export
and an end-to-end run on a tiny random-weight BERT.

Usage (from repo root; numpy; torch + transformers optional):
  python3 -m unittest tests.test_masked_sense_mapping -v
"""

from __future__ import annotations

import inspect
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "examples" / "masked_sense_mapping"))

import geometry as G  # noqa: E402
import head as Hd  # noqa: E402
import splits as S  # noqa: E402

try:
    import torch  # noqa: F401
    import transformers  # noqa: F401
    HAVE_TORCH = True
except ImportError:
    HAVE_TORCH = False

D, HDIM = 6, 10


def lex(seed=0):
    rng = np.random.default_rng(seed)
    return {w: rng.normal(size=D) for w in ("sick", "cool", "awesome", "cold", "can", "fly")}


def ang(a, b):
    return G.angle(a, b)


class Geometry(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1)
        self.pairs = [(rng.normal(size=8) * 3, rng.normal(size=8) * 0.3) for _ in range(40)]

    def test_halfway_is_equidistant_unit_and_half_angle(self):
        for a, b in self.pairs:
            pl = G.plane(a, b)
            t, why = G.target(pl, "halfway")
            self.assertEqual(why, "rotated")
            self.assertAlmostEqual(float(np.linalg.norm(t)), 1.0, places=12)
            self.assertAlmostEqual(ang(t, a), ang(t, b), places=9)
            self.assertAlmostEqual(ang(t, a), pl.alpha / 2, places=9)

    def test_rotation_sign_and_endpoints(self):
        for a, b in self.pairs:
            pl = G.plane(a, b)
            v = pl.v
            c0 = float(pl.u @ v)
            self.assertGreater(float(G.rotate(pl, 0.1) @ v), c0)   # toward the anchor
            self.assertLess(float(G.rotate(pl, -0.1) @ v), c0)     # away from it
            np.testing.assert_allclose(G.rotate(pl, 0.0), pl.u, atol=1e-12)
            np.testing.assert_allclose(G.rotate(pl, pl.alpha), v, atol=1e-9)
            np.testing.assert_allclose(G.target(pl, "fraction", frac=0.5)[0],
                                       G.target(pl, "halfway")[0], atol=1e-9)
            np.testing.assert_allclose(G.target(pl, "fraction", frac=0.0)[0], pl.u, atol=1e-12)
            np.testing.assert_allclose(G.target(pl, "anchor")[0], v)

    def test_norm_preserving_output(self):
        a, b = self.pairs[0]
        pl = G.plane(a, b)
        t, _ = G.target(pl, "halfway")
        self.assertAlmostEqual(float(np.linalg.norm(pl.norm * t)), float(np.linalg.norm(a)), places=9)

    def test_fallbacks_and_refusals(self):
        a = np.array([1.0, 2.0, 0.0])
        with self.assertRaises(G.Refused):
            G.plane(np.zeros(3), a)
        with self.assertRaises(G.Refused):
            G.plane(np.array([1.0, np.nan, 0.0]), a)
        for anchor, kw, status in ((None, {}, "no_anchor"), (a, {"same_word": True}, "self_anchor"),
                                   (np.zeros(3), {}, "invalid_anchor"), (np.array([np.inf, 1.0, 0.0]), {}, "invalid_anchor"),
                                   (2 * a, {}, "near_parallel"), (-a, {}, "antipodal")):
            pl = G.plane(a, anchor, **kw)
            self.assertEqual(pl.status, status)
            for mode in ("halfway", "anchor", "learned", "fraction"):
                t, why = G.target(pl, mode, theta=0.3, frac=0.5)
                self.assertEqual(why, status)            # a fallback is never called a midpoint
                np.testing.assert_allclose(t, a / np.linalg.norm(a))
        pl = G.plane(a, np.array([0.0, 1.0, 1.0]))
        for th in (2.0, -2.0, math.nan, None):
            with self.assertRaises(G.Refused):
                G.target(pl, "learned", theta=th)
        for f in (-0.1, 1.1, math.nan):
            with self.assertRaises(G.Refused):
                G.target(pl, "fraction", frac=f)

    def test_pairwise_ceiling(self):
        c = G.pair_ceiling(np.array([1.0, 0.0]),
                           np.array([math.cos(math.radians(10)), math.sin(math.radians(10))]), 0.1)
        self.assertAlmostEqual(c["phi_deg"], 10.0, places=9)
        self.assertAlmostEqual(c["max_binary_conf"], 0.8511, places=4)
        rng = np.random.default_rng(3)
        for _ in range(20):
            k1, k2 = G.unit(rng.normal(size=5)), G.unit(rng.normal(size=5))
            bound = G.pair_ceiling(k1, k2, 0.2)["max_gap"]
            q = rng.normal(size=(2000, 5))
            q /= np.linalg.norm(q, axis=1, keepdims=True)
            self.assertLessEqual(float(np.max(q @ (k1 - k2))) / 0.2, bound + 1e-9)
            best = G.unit(k1 - k2)  # the maximiser reaches it
            self.assertAlmostEqual(float(best @ (k1 - k2)) / 0.2, bound, places=9)


def fd_check(tc, h, H, words, y, keys, eps=1e-6, rtol=1e-4, atol=1e-7):
    loss, g = h.loss_and_grads(h.params, H, words, y)
    for k in keys:
        num = np.zeros_like(h.params[k])
        it = np.nditer(num, flags=["multi_index"])
        for _ in it:
            ix = it.multi_index
            prm = {a: b.copy() for a, b in h.params.items()}
            prm[k][ix] += eps
            lp, _ = h.loss_and_grads(prm, H, words, y)
            prm[k][ix] -= 2 * eps
            lm, _ = h.loss_and_grads(prm, H, words, y)
            num[ix] = (lp - lm) / (2 * eps)
        np.testing.assert_allclose(g[k], num, rtol=rtol, atol=atol, err_msg=f"{h.arm}: {k}")


def toy_batch(inv, n=24, seed=0):
    rng = np.random.default_rng(seed)
    words = [["sick", "cool", "can", "fly"][i % 4] for i in range(n)]
    y = np.array([i % 2 for i in range(n)])
    return rng.normal(size=(n, HDIM)), words, y


class Gradients(unittest.TestCase):
    def setUp(self):
        self.inv = Hd.compat_inventory()
        self.H, self.words, self.y = toy_batch(self.inv)

    def test_finite_differences_every_arm(self):
        cases = [("halfway", {"learn_tau": True}, ["W", "b", "s"]),
                 ("learned", {"theta_init": [0.0, 0.0]}, ["W", "b", "phi"]),   # theta = 0, real planes
                 ("learned", {"learn_tau": True}, ["phi", "s"]),
                 ("fraction", {}, ["W", "psi"]),
                 ("untied_sense", {}, ["W", "b", "R"]),
                 ("untied_concept", {"learn_tau": True}, ["R", "s"]),
                 ("untied_concept", {"dk": 3}, ["W", "b", "R"])]
        for arm, kw, keys in cases:
            h = Hd.Head(self.inv, lex(), arm, HDIM, tau=0.3, seed=2, **kw)
            if arm.startswith("untied"):  # move off the init so normalisation matters
                h.params["R"] = h.params["R"] * 1.7 + 0.1
            fd_check(self, h, self.H, self.words, self.y, keys)

    def test_theta_zero_is_nondegenerate(self):
        h = Hd.Head(self.inv, lex(), "learned", HDIM, theta_init=[0.0, 0.0])
        _, g = h.loss_and_grads(h.params, self.H, self.words, self.y)
        self.assertTrue(np.all(np.abs(g["phi"]) > 0))
        self.assertTrue(all(h.planes[i].ok for i, _ in h.rot))


class HeadContract(unittest.TestCase):
    def setUp(self):
        self.inv = Hd.compat_inventory()
        self.lex = lex()

    def test_reads_only_state_and_word(self):
        self.assertEqual(list(inspect.signature(Hd.Head.predict).parameters), ["self", "h", "word"])
        self.assertEqual(list(inspect.signature(Hd.Head.distribution).parameters), ["self", "h", "word"])

    def test_inventory_restriction(self):
        h = Hd.Head(self.inv, self.lex, "halfway", HDIM, seed=1)
        x = np.random.default_rng(0).normal(size=HDIM)
        self.assertEqual(set(h.predict(x, "sick")["distribution"]), {"sick/ill", "sick/great"})
        self.assertEqual(set(h.predict(x, "cool")["distribution"]), {"cool/chilly", "cool/excellent"})
        with self.assertRaises(ValueError):
            h._labels(["sick"], ["chilly"])
        with self.assertRaises(KeyError):
            h.predict(x, "unknown")

    def test_prereg_theta_init(self):
        h = Hd.Head(self.inv, self.lex, "learned", HDIM)
        th = h.theta_prereg()
        self.assertEqual(h.rot_concepts, ["cold_temp", "praise"])
        for c, name in enumerate(h.rot_concepts):
            al = [h.planes[i].alpha for i, ci in h.rot if ci == c]
            self.assertAlmostEqual(th[c], 0.5 * np.mean(al))
            self.assertGreater(th[c], 0)
        np.testing.assert_allclose(G.THETA_MAX * np.tanh(h.params["phi"]), th)

    def test_abstention_never_emits_a_sense(self):
        h = Hd.Head(self.inv, self.lex, "halfway", HDIM, seed=1)
        x = np.random.default_rng(0).normal(size=HDIM)
        h.threshold = math.inf
        r = h.predict(x, "sick")
        self.assertEqual(r["reason"], "abstain")
        self.assertIsNone(r["sense"])
        self.assertIsNone(r["vector"])
        np.testing.assert_allclose(r["fallback"], h.U[self.inv.index["sick/ill"]])
        h.threshold = 0.0
        r = h.predict(x, "sick")
        self.assertEqual(r["reason"], "selected")
        self.assertIsNone(r["fallback"])
        self.assertFalse(np.allclose(r["vector"], r["soft"]))  # selected != weighted mixture
        r["vector"][0] += 1.0                                    # a copy, not the table
        self.assertFalse(np.allclose(r["vector"], h.values()[self.inv.index[r["sense"]]]))

    def test_one_sense_inventory(self):
        h = Hd.Head(self.inv, self.lex, "halfway", HDIM)
        r = h.predict(np.ones(HDIM), "awesome")
        self.assertEqual(r["reason"], "one_sense_inventory")
        self.assertIsNone(r["sense"])
        self.assertEqual(h.reasons["awesome/awesome_great"], "self_anchor")

    def test_collision_and_tie(self):
        h = Hd.Head(self.inv, self.lex, "halfway", HDIM, seed=1)
        # can/fly senses have no anchor: both keys are the base word, a collision.
        self.assertEqual(h.reasons["can/container"], "no_anchor")
        r = h.predict(np.ones(HDIM), "can")
        self.assertEqual(r["reason"], "collision")
        self.assertIsNone(r["sense"])
        self.assertIn("can", {w for w in h.inv.by_word if h.collisions(w)})
        # A query on the bisector of sick's two keys: an exact tie.
        K = h.keys()
        q = K[self.inv.index["sick/ill"]] + K[self.inv.index["sick/great"]]
        h.params["W"] = np.zeros((D, HDIM))
        h.params["W"][:, :D] = np.eye(D)
        x = np.zeros(HDIM)
        x[:D] = q
        r = h.predict(x, "sick")
        self.assertEqual(r["reason"], "tie")
        self.assertIsNone(r["sense"])
        # The untied sense arm gives can's senses their own keys: no collision.
        u = Hd.Head(self.inv, self.lex, "untied_sense", HDIM, seed=1)
        u.params["R"][self.inv.index["can/able"]] += 1.0
        self.assertFalse(u.collisions("can"))

    def test_untied_values_identical_and_keys_unit(self):
        a = Hd.Head(self.inv, self.lex, "untied_sense", HDIM, dk=3)
        b = Hd.Head(self.inv, self.lex, "untied_concept", HDIM, dk=3)
        np.testing.assert_array_equal(a.values(), b.values())
        np.testing.assert_array_equal(a.values(), Hd.Head(self.inv, self.lex, "halfway", HDIM).values())
        for h in (a, b):
            h.params["R"] *= 5.0
            np.testing.assert_allclose(np.linalg.norm(h.keys(), axis=1), 1.0)
        self.assertLess(b.param_counts()["trainable"], a.param_counts()["trainable"])
        self.assertEqual(a.param_counts()["key_size"], 3)
        # The concept arm shares one key between sick/great and cool/excellent.
        np.testing.assert_array_equal(b.keys()[self.inv.index["sick/great"]],
                                      b.keys()[self.inv.index["cool/excellent"]])

    def test_zero_query_refused(self):
        h = Hd.Head(self.inv, self.lex, "halfway", HDIM)
        with self.assertRaises(G.Refused):
            h.predict(np.zeros(HDIM), "sick")

    def test_ceilings_per_word(self):
        h = Hd.Head(self.inv, self.lex, "halfway", HDIM, tau=0.1)
        c = h.ceilings()
        self.assertEqual(set(c), {"sick", "cool", "can", "fly"})
        self.assertAlmostEqual(c["can"][0]["max_binary_conf"], 0.5)  # collided keys
        sick = c["sick"][0]
        K = h.keys()
        phi = G.angle(K[self.inv.index["sick/ill"]], K[self.inv.index["sick/great"]])
        self.assertAlmostEqual(sick["max_gap"], 2 * math.sin(phi / 2) / 0.1)


class Numerics(unittest.TestCase):
    def setUp(self):
        self.inv, self.lex = Hd.compat_inventory(), lex()

    def test_key_size_bounds_and_shared_projection(self):
        for bad in (0, D + 1, 2.5, True, -1):
            with self.assertRaises(ValueError):
                Hd.Head(self.inv, self.lex, "untied_sense", HDIM, dk=bad)
        with self.assertRaises(ValueError):
            Hd.Head(self.inv, self.lex, "halfway", HDIM, dk=3)
        a = Hd.Head(self.inv, self.lex, "untied_sense", HDIM, dk=3, seed=1)
        b = Hd.Head(self.inv, self.lex, "untied_concept", HDIM, dk=3, seed=2)
        self.assertEqual(a.param_counts()["proj_sha256"], b.param_counts()["proj_sha256"])
        np.testing.assert_allclose(a.P @ a.P.T, np.eye(3), atol=1e-12)
        self.assertNotIn("proj_sha256", Hd.Head(self.inv, self.lex, "untied_sense", HDIM).param_counts())

    def test_low_temperature_opposite_keys_stay_finite(self):
        h = Hd.Head(self.inv, self.lex, "untied_sense", HDIM, tau=Hd.TAU_MIN * 1.01)
        i, j = self.inv.index["sick/ill"], self.inv.index["sick/great"]
        h.params["R"][i] = np.eye(D)[0]
        h.params["R"][j] = -np.eye(D)[0]
        h.params["W"] = np.zeros((D, HDIM))
        h.params["W"][0, 0] = 1.0
        H = np.zeros((2, HDIM))
        H[:, 0] = 1.0                       # q = e0: gold "ill" is certain, "great" impossible
        loss, g = h.loss_and_grads(h.params, H, ["sick", "sick"], np.array([0, 1]))
        self.assertTrue(math.isfinite(loss))
        self.assertGreater(loss, 400)       # log p underflows; logsumexp keeps it exact
        self.assertTrue(all(np.all(np.isfinite(v)) for v in g.values()))

    def test_refuses_zero_key_and_nonfinite_state(self):
        h = Hd.Head(self.inv, self.lex, "untied_sense", HDIM)
        h.params["R"][self.inv.index["cool/chilly"]] = 0.0
        with self.assertRaises(G.Refused):
            h.keys()
        h = Hd.Head(self.inv, self.lex, "halfway", HDIM)
        H, words, y = toy_batch(self.inv)
        h.params["W"][0, 0] = np.nan
        with self.assertRaises(G.Refused):
            h.loss_and_grads(h.params, H, words, y)
        h = Hd.Head(self.inv, self.lex, "halfway", HDIM, tau=0.1)
        senses = [h.inv.senses[h.inv.of(w)[k]].name for w, k in zip(words, y)]
        with np.errstate(all="ignore"), self.assertRaises(G.Refused):
            # an exploding step is refused, not kept as the best state
            h.fit(H, words, senses, H, words, senses, epochs=3, lr=1e308)

    def test_matched_coverage_counts_only_resolved_rows(self):
        conf = np.array([0.9, 0.8, 0.7, 0.6])
        corr = np.array([1.0, 0.0, 1.0, 1.0])
        self.assertIsNone(Hd.accuracy_at_coverage(conf, corr, 0.5, np.zeros(4, bool)))  # all collided
        mixed = np.array([True, False, True, False])
        r = Hd.accuracy_at_coverage(conf, corr, 0.5, mixed)
        self.assertEqual((r["accuracy"], r["count"]), (1.0, 2.0))
        self.assertIsNone(Hd.accuracy_at_coverage(conf, corr, 0.8, mixed))
        # A tie at the cutoff gives its mean credit, not input order.
        tie = Hd.accuracy_at_coverage(np.array([0.9, 0.5, 0.5, 0.5]), np.array([1.0, 1.0, 0.0, 0.0]), 0.5)
        self.assertAlmostEqual(tie["accuracy"], (1.0 + 1 / 3) / 2)
        h = Hd.Head(self.inv, self.lex, "word", HDIM)   # every key collides: nothing answered
        H, words, y = toy_batch(self.inv)
        senses = [h.inv.senses[h.inv.of(w)[k]].name for w, k in zip(words, y)]
        r = h.evaluate(H, words, senses)
        self.assertEqual((r["answered"], r["at_coverage_0.5"]), (0, None))
        self.assertAlmostEqual(r["top1_tie_adjusted"], 0.5)

    def test_threshold_needs_support_and_is_json_safe(self):
        h = Hd.Head(self.inv, self.lex, "halfway", HDIM, seed=1)
        H, words, y = toy_batch(self.inv)
        senses = [h.inv.senses[h.inv.of(w)[k]].name for w, k in zip(words, y)]
        self.assertIsNone(h.set_threshold(H, words, senses, families=list(range(len(words))),
                                          min_rows=1000))
        self.assertEqual(h.threshold_status, "none_reached")
        self.assertEqual(h.predict(H[0], "sick")["reason"], "abstain")
        r = h.evaluate(H, words, senses)
        self.assertEqual((r["answered"], r["threshold"]), (0, None))
        json.loads(json.dumps(r, allow_nan=False))
        h.set_threshold(H, words, senses, families=["one"] * len(words), target_accuracy=0.0,
                        min_rows=1, min_families=2)
        self.assertEqual(h.threshold_status, "none_reached")  # one family is not enough support

    def test_contrastive_support(self):
        h = Hd.Head(self.inv, self.lex, "halfway", HDIM)
        words = ["sick", "cool", "cool", "awesome", "cold", "can"]
        senses = ["great", "excellent", "chilly", "awesome_great", "cold_chilly", "able"]
        sup = h.support(words, senses)
        self.assertEqual(sup["positives"]["awesome/awesome_great"], 1)
        # one-sense words and collided can/* add nothing that moves a shared key
        self.assertEqual(sup["contrastive_by_concept"], {"praise": 2, "cold_temp": 1})
        self.assertEqual(sup["rotatable_positives_by_concept"], {"praise": 2, "cold_temp": 1})
        sup = h.support(["sick", "sick"], ["ill", "great"])  # sick/ill has no anchor: no plane
        self.assertEqual(sup["contrastive_by_concept"], {"illness": 1, "praise": 1})
        self.assertEqual(sup["rotatable_positives_by_concept"], {"praise": 1})
        learned = Hd.Head(self.inv, self.lex, "learned", HDIM)
        H = np.random.default_rng(0).normal(size=(len(words), HDIM))
        g = learned.gradient_support(H, words, senses)
        self.assertEqual(set(g), {"cold_temp", "praise"})
        self.assertTrue(all(v > 0 for v in g.values()))
        g1 = learned.gradient_support(H[3:5], ["awesome", "cold"], ["awesome_great", "cold_chilly"])
        self.assertEqual(g1, {"cold_temp": 0.0, "praise": 0.0})  # singleton inventories: no signal


def planted(inv, lexv, n_per=40, noise=0.15, seed=0, words=("sick", "cool")):
    """Masked states that carry each sense's halfway target through a fixed
    linear map, plus noise: a known answer for the head to recover."""
    rng = np.random.default_rng(seed)
    probe = Hd.Head(inv, lexv, "halfway", HDIM)
    M = rng.normal(size=(HDIM, D))
    H, ws, ss, fam = [], [], [], []
    for w in words:
        for i in inv.of(w):
            s = inv.senses[i]
            for k in range(n_per):
                H.append(M @ probe.T_half[i] + noise * rng.normal(size=HDIM))
                ws.append(w)
                ss.append(s.name)
                fam.append(f"{s.sid}/{k // 4}")
    return np.array(H), ws, ss, fam, M, probe


class PlantedSignal(unittest.TestCase):
    def setUp(self):
        self.inv, self.lex = Hd.compat_inventory(), lex()
        H, ws, ss, fam, self.M, self.probe = planted(self.inv, self.lex)
        parts = np.array(S.family_split(fam, 0, strata=[f"{w}/{s}" for w, s in zip(ws, ss)]))
        self.sets = {p: (H[parts == p], [w for w, q in zip(ws, parts) if q == p],
                         [s for s, q in zip(ss, parts) if q == p]) for p in S.PARTS}

    def test_recovers_senses_and_abstains_on_an_ambiguous_cell(self):
        h = Hd.Head(self.inv, self.lex, "halfway", HDIM, tau=0.1, seed=0)
        h.fit(*self.sets["train"], *self.sets["val"], epochs=300)
        r = h.evaluate(*self.sets["test"])
        self.assertGreater(r["top1_tie_adjusted"], 0.9)
        h.set_threshold(*self.sets["val"], target_accuracy=0.95)
        self.assertLess(h.threshold, 1.0)
        i, j = self.inv.index["sick/ill"], self.inv.index["sick/great"]
        amb = self.M @ (0.5 * (self.probe.T_half[i] + self.probe.T_half[j]))
        clear = self.M @ self.probe.T_half[j]
        self.assertLess(h.predict(amb, "sick")["confidence"], h.predict(clear, "sick")["confidence"])
        self.assertEqual(h.predict(amb, "sick")["reason"], "abstain")
        self.assertEqual(h.predict(clear, "sick")["sense"], "sick/great")

    def test_shuffled_labels_stay_near_chance(self):
        tr = self.sets["train"]
        rng = np.random.default_rng(5)
        fixed = list(tr[2])
        for w in set(tr[1]):  # shuffle labels within each word, so each stays in its inventory
            ix = [k for k, x in enumerate(tr[1]) if x == w]
            for k, src in zip(ix, rng.permutation(ix)):
                fixed[k] = tr[2][src]
        h = Hd.Head(self.inv, self.lex, "halfway", HDIM, tau=0.1, seed=0)
        h.fit(tr[0], tr[1], fixed, *self.sets["val"], epochs=300)
        self.assertLess(h.evaluate(*self.sets["test"])["top1_tie_adjusted"], 0.75)

    def test_per_word_and_primary_macro(self):
        H, ws, ss, _, _, _ = planted(self.inv, self.lex, words=("sick", "cool", "can"))
        h = Hd.Head(self.inv, self.lex, "halfway", HDIM, tau=0.1, seed=0)
        h.fit(H, ws, ss, H, ws, ss, epochs=200)
        r = h.evaluate(H, ws, ss, primary_words=("sick", "cool", "fly"))
        self.assertEqual(set(r["per_word"]), {"sick", "cool", "can"})
        self.assertEqual(sum(v["n"] for v in r["per_word"].values()), r["n"])
        self.assertEqual(sum(v["unresolved"] for v in r["per_word"].values()), r["unresolved"])
        self.assertEqual(r["per_word"]["can"]["unresolved"], r["per_word"]["can"]["n"])  # collided keys
        self.assertAlmostEqual(r["per_word"]["can"]["top1_tie_adjusted"], 0.5)
        self.assertEqual(set(r["per_sense"]), {"sick/ill", "sick/great", "cool/chilly",
                                               "cool/excellent", "can/container", "can/able"})
        m = r["primary_macro"]  # fly is missing: no primary result, only a labelled partial
        self.assertFalse(m["available"])
        self.assertEqual(m["missing_words"], ["fly"])
        self.assertNotIn("top1_tie_adjusted", m)
        self.assertEqual(m["descriptive_partial"]["words"], ["sick", "cool"])
        m = h.evaluate(H, ws, ss, primary_words=("sick", "cool"))["primary_macro"]
        self.assertTrue(m["available"])
        self.assertAlmostEqual(m["top1_tie_adjusted"], np.mean([r["per_word"][w]["top1_tie_adjusted"]
                                                               for w in ("sick", "cool")]))
        self.assertGreater(m["top1_tie_adjusted"], r["top1_tie_adjusted"])  # can no longer drags it
        keep = [i for i, (w, x) in enumerate(zip(ws, ss)) if (w, x) != ("sick", "great")]
        m = h.evaluate(H[keep], [ws[i] for i in keep], [ss[i] for i in keep],
                       primary_words=("sick", "cool"))["primary_macro"]
        self.assertEqual((m["available"], m["missing_senses"]), (False, ["sick/great"]))
        json.loads(json.dumps(r, allow_nan=False))
        # A primary-only threshold is fitted on sick/cool rows alone: can's rows don't move it.
        sub = [i for i, w in enumerate(ws) if w in ("sick", "cool")]
        t_pri = h.set_threshold(H, ws, ss, target_accuracy=0.9, words=("sick", "cool"))
        t_sub = h.set_threshold(H[sub], [ws[i] for i in sub], [ss[i] for i in sub], target_accuracy=0.9)
        self.assertEqual(t_pri, t_sub)

    def test_every_arm_trains_with_one_stopping_rule(self):
        for arm in Hd.ARMS:
            h = Hd.Head(self.inv, self.lex, arm, HDIM, tau=0.1, seed=0)
            hist = h.fit(*self.sets["train"], *self.sets["val"], epochs=60)
            self.assertEqual(len(hist), 60)
            self.assertEqual(h.best_epoch, 1 + int(np.argmin([v for _, v in hist])))
            r = h.evaluate(*self.sets["test"])
            self.assertTrue(0.0 <= r["top1_tie_adjusted"] <= 1.0)
            if arm == "learned":
                self.assertTrue(np.all(np.abs(G.THETA_MAX * np.tanh(h.params["phi"])) < G.THETA_MAX))


class Splits(unittest.TestCase):
    def test_family_split_is_disjoint_and_covers_each_stratum(self):
        fam = [f"{s}/{k}" for s in ("a", "b") for k in range(10) for _ in range(3)]
        strata = [f.split("/")[0] for f in fam]
        parts = S.family_split(fam, 0, strata=strata)
        by = {}
        for f, p in zip(fam, parts):
            by.setdefault(f, set()).add(p)
        self.assertTrue(all(len(v) == 1 for v in by.values()))
        for s in ("a", "b"):
            self.assertEqual({p for p, x in zip(parts, strata) if x == s}, set(S.PARTS))
        with self.assertRaises(ValueError):  # test + val take every family: no train
            S.family_split(fam, 0, strata=strata, val=0.5, test=0.5)

    def test_multi_stratum_family_stays_whole(self):
        # pair/k holds a cue-swapped minimal pair: one row per sense, one family.
        fam, strata = [], []
        for k in range(10):
            fam += [f"pair/{k}", f"pair/{k}"]
            strata += ["sick/ill", "sick/great"]
        fam += [f"solo/{k}" for k in range(5)]
        strata += ["sick/great"] * 5
        parts = S.family_split(fam, 1, strata=strata)
        for k in range(10):
            ix = [i for i, f in enumerate(fam) if f == f"pair/{k}"]
            self.assertEqual(len({parts[i] for i in ix}), 1)
        for st in ("sick/ill", "sick/great"):
            self.assertEqual({p for p, x in zip(parts, strata) if x == st}, set(S.PARTS))

    def test_check_disjoint_refuses_shared_text(self):
        with self.assertRaises(ValueError):
            S.check_disjoint(["train", "test"], ["She was sick.", "she  was sick."], ["sick", "sick"])
        with self.assertRaises(ValueError):  # same masked frame, different words
            S.check_disjoint(["train", "test"], ["it was cool.", "it was sick."], ["cool", "sick"])
        with self.assertRaises(ValueError):
            S.masked_text("sick and sick", "sick")
        self.assertEqual(S.masked_text("Not homesick, just sick.", "sick"), "not homesick, just [MASK].")
        with self.assertRaises(ValueError):  # same tokenizer sequence, different strings
            S.check_disjoint(["train", "test"], ["it was sick.", "it  was cool!"], ["sick", "cool"],
                             seq_keys=["abc", "abc"])


@unittest.skipUnless(HAVE_TORCH, "needs torch + transformers")
class Export(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import export_features as X
        import observed_sense as O
        cls.X = X
        cls.model, cls.tok = O.tiny_bert(seed=0)
        cls.inv = Hd.compat_inventory()
        cls.items = X.compat_items()
        cls.dir = tempfile.mkdtemp(prefix="msm_")
        cls.path = str(Path(cls.dir) / "f.npz")
        cls.rec = X.export(cls.path, cls.model, cls.tok, cls.items, cls.inv, {"model": "tiny", "revision": None})

    def test_saved_arrays_and_hashes(self):
        z = np.load(self.path)
        self.assertEqual(set(z.files), {"H", "E", "meta"})  # no unmasked or pooled state
        texts, words = [it.text for it in self.items], [it.word for it in self.items]
        H, lexv, meta = self.X.load(self.path, texts=texts, words=words, inv=self.inv)
        self.assertEqual(H.shape, (len(self.items), 32))
        self.assertEqual(list(lexv), self.inv.words())
        self.assertEqual(len(meta["masked_seq_sha256"]), len(self.items))
        with self.assertRaises(ValueError):
            self.X.load(self.path, texts=["something else"])
        with self.assertRaises(ValueError):  # same texts, another target word
            self.X.load(self.path, texts=texts, words=["cool"] + words[1:])
        other = Hd.Inventory(self.inv.senses[:-1], self.inv.anchors)
        with self.assertRaises(ValueError):
            self.X.load(self.path, inv=other)
        with self.assertRaises(ValueError):
            self.X.load(self.path, revision="86b5e0934494bd15c9632b12f734a8a67f723594")
        bad = str(Path(self.dir) / "bad.npz")
        np.savez(bad, H=z["H"] + np.float32(1), E=z["E"], meta=z["meta"])
        with self.assertRaises(ValueError):
            self.X.load(bad)

    def test_masked_slot_state(self):
        import torch
        it = self.items[0]
        enc = self.tok([it.text], return_tensors="pt")
        ids = enc["input_ids"].clone()
        pos = int((ids[0] == self.X.word_id(self.tok, it.word)).nonzero()[0])
        ids[0, pos] = self.tok.mask_token_id
        with torch.no_grad():
            h = self.model(input_ids=ids, attention_mask=enc["attention_mask"],
                           output_hidden_states=True).hidden_states[-1][0, pos].numpy()
        H, _, _ = self.X.load(self.path)
        np.testing.assert_allclose(H[0], h, atol=1e-5)
        E = self.model.get_input_embeddings().weight.detach().numpy()
        _, lexv, _ = self.X.load(self.path)
        np.testing.assert_allclose(lexv["sick"], E[self.X.word_id(self.tok, "sick")], atol=1e-7)

    def test_end_to_end_run(self):
        import run as R
        H, lexv, meta = self.X.load(self.path)
        it = self.items
        res = R.run_arms(H, lexv, [i.word for i in it], [i.sense for i in it],
                         [i.template for i in it], [i.text for i in it], self.inv, epochs=20,
                         seq_keys=meta["masked_seq_sha256"])
        json.loads(json.dumps(res, allow_nan=False, default=float))
        self.assertEqual(set(res["arms"]), set(R.DEFAULT_ARMS))
        self.assertTrue(all(res["counts"][p] > 0 for p in S.PARTS))
        for r in res["arms"].values():
            self.assertTrue(0.0 <= r["top1_tie_adjusted"] <= 1.0)
        self.assertGreater(res["support"]["contrastive_by_concept"]["praise"], 0)
        self.assertEqual(res["arms"]["halfway"]["primary_macro"]["words"], ["sick", "cool"])
        self.assertEqual(res["threshold_policy"], "overall")


if __name__ == "__main__":
    unittest.main()
