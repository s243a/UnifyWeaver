# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Sense embeddings as a second layer over raw-word embeddings
(``examples/wam_circuit_grammar_register/sense_demo.py``).

Mechanism checks (no training): the plane rotation is the identity at
θ = 0, keeps the norm, and has finite outputs and gradients for a zero
base vector and for parallel and antiparallel anchors; ``plain`` is the
identity in every arm; the shuffled concept map keeps group sizes and
breaks every shared group; the held-out set doesn't depend on k. Then one
short training run per stored-delta arm, and the exact lookup of the
trained, quantized tables against the Python integer sums.

Usage (from repo root; needs numpy, jax and swipl):
  python3 -m unittest tests.test_wam_circuit_sense_embeddings -v
"""

from __future__ import annotations

import json
import shutil
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src" / "unifyweaver" / "targets"))
sys.path.insert(0, str(ROOT / "examples" / "wam_circuit_grammar_register"))

try:
    import jax
    import jax.numpy as jnp
    HAVE_JAX = True
except ImportError:  # pragma: no cover
    HAVE_JAX = False

HAVE_SWIPL = shutil.which("swipl") is not None


@unittest.skipUnless(HAVE_JAX, "jax not installed")
class PlaneRotationTest(unittest.TestCase):

    def setUp(self):
        import sense_demo as sd
        self.sd = sd

    def rot(self, e, c, th):
        return self.sd.plane_rotate(jnp.asarray(e), jnp.asarray(c), jnp.asarray(th), jnp)

    def test_identity_at_zero_angle(self):
        e = np.array([[0.3, -1.2, 0.5]])
        out = np.asarray(self.rot(e, np.array([[1.0, 0.0, 0.0]]), np.array([[0.0]])))
        np.testing.assert_allclose(out, e, atol=1e-6)

    def test_norm_kept_and_turns_toward_the_anchor(self):
        e = np.array([[1.0, 0.0, 0.0]])
        c = np.array([[0.0, 2.0, 0.0]])
        out = np.asarray(self.rot(e, c, np.array([[np.pi / 2]])))
        np.testing.assert_allclose(out, [[0.0, 1.0, 0.0]], atol=1e-5)
        out = np.asarray(self.rot(e * 3, c, np.array([[0.4]])))
        self.assertAlmostEqual(float(np.linalg.norm(out)), 3.0, places=5)
        # a negative angle turns the other way in the same plane
        out = np.asarray(self.rot(e, c, np.array([[-np.pi / 2]])))
        np.testing.assert_allclose(out, [[0.0, -1.0, 0.0]], atol=1e-5)

    def test_angle_gradient_is_live_at_zero(self):
        # e = (1, 0), anchor (0, 1), q = (0, 1): score q . rot(e) is 0 at
        # theta = 0 and its derivative is +1, so the identity start is not
        # a dead angle
        e = jnp.array([[1.0, 0.0]]); a = jnp.array([[0.0, 1.0]]); q = jnp.array([0.0, 1.0])

        def score(th):
            return jnp.sum(self.sd.plane_rotate(e, a, th, jnp) @ q)
        th0 = jnp.array([[0.0]])
        self.assertEqual(float(score(th0)), 0.0)
        self.assertAlmostEqual(float(jax.grad(score)(th0)[0, 0]), 1.0, places=6)

    def test_self_anchor_is_identity_with_zero_angle_gradient(self):
        # a word that is its concept's anchor is left as it is, by id
        E = jnp.array([[1.0, 0.0], [0.0, 1.0]])
        sense = jnp.array([[1, 1]])               # both words in sense 1
        sc = jnp.array([0, 1])                    # sense 1 -> concept 1
        anchor = jnp.array([-1, 0])               # concept 1's anchor is word 0
        q = jnp.array([0.0, 1.0])

        def score(theta):
            p = {"E": E, "theta": theta}
            e = self.sd.sense_embed("Frot", p, sense, sc, 0, jnp, anchor)
            return e[0, 0] @ q                    # word 0, its own anchor
        th = jnp.array([0.0, 0.3])
        self.assertEqual(float(score(th)), 0.0)
        self.assertEqual(float(jax.grad(score)(th)[1]), 0.0)

    def test_undefined_plane_leaves_the_word_and_stays_finite(self):
        for e, c in (([0.0, 0.0, 0.0], [1.0, 0.0, 0.0]),     # zero base
                     ([1.0, 2.0, 0.0], [0.0, 0.0, 0.0]),     # zero anchor
                     ([1.0, 2.0, 0.0], [2.0, 4.0, 0.0]),     # parallel
                     ([1.0, 2.0, 0.0], [-1.0, -2.0, 0.0])):  # antiparallel
            e = np.array([e]); c = np.array([c])
            out = np.asarray(self.rot(e, c, np.array([[0.7]])))
            np.testing.assert_array_equal(out, e.astype(out.dtype))

            def f(th, e=e, c=c):
                return jnp.sum(self.sd.plane_rotate(jnp.asarray(e), jnp.asarray(c), th, jnp) ** 2)
            g = jax.grad(f)(jnp.array([[0.7]]))
            self.assertTrue(bool(jnp.all(jnp.isfinite(g))))

            def fe(ev, c=c):
                return jnp.sum(self.sd.plane_rotate(ev, jnp.asarray(c), jnp.array([[0.7]]), jnp))
            ge = jax.grad(fe)(jnp.asarray(e))
            self.assertTrue(bool(jnp.all(jnp.isfinite(ge))))


@unittest.skipUnless(HAVE_JAX and HAVE_SWIPL, "jax or swipl not installed")
class SenseDemoTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        import fill_demo as fd
        import sense_demo as sd
        cls.fd, cls.sd = fd, sd
        cls.G = fd.Grammar(json.loads(fd._swipl("dump_tables_all")))

    def test_plain_is_identity_in_every_arm(self):
        G, sd = self.G, self.sd
        R, S, K = len(G.registers), len(G.states), len(G.classes)
        plain = G.senses.index("plain")
        sense = jnp.full((1, len(G.words)), plain)
        for arm in sd.ARMS:
            p = sd.init_params(arm, 4, 8, 8, len(G.words), R, len(G.senses),
                               len(G.t["concepts"]), S * K, 0)
            m = sd.Model(G, arm, 4, False, 0, 0)
            # perturb every second-layer parameter: plain must not move
            p = {k: (v + 0.5 if k in ("Dl", "Ul", "theta", "Si") else v) for k, v in p.items()}
            e = sd.sense_embed(arm, p, sense, jnp.asarray(m.sc), plain, jnp, jnp.asarray(m.anchor))
            np.testing.assert_allclose(np.asarray(e)[0], np.asarray(p["E"]), atol=1e-6, err_msg=arm)

    def test_shuffled_concepts_keep_sizes_and_break_groups(self):
        sc = np.array(self.G.t["sense_concept"])
        plain = int(sc[self.G.senses.index("plain")])
        sh = self.sd.shuffled_concepts(sc, plain, 0)
        self.assertEqual(sorted(np.bincount(sc)), sorted(np.bincount(sh)))
        self.assertEqual(int(sh[self.G.senses.index("plain")]), plain)
        for c in set(sc.tolist()):
            g = set(np.nonzero(sc == c)[0])
            if len(g) > 1:
                self.assertNotIn(g, [set(np.nonzero(sh == d)[0]) for d in set(sh.tolist())])

    def test_held_out_set_does_not_depend_on_k(self):
        _, te0 = self.sd.build_data(self.G, 0, 0)
        _, te2 = self.sd.build_data(self.G, 0, 2)
        self.assertEqual(te0["y"].tolist(), te2["y"].tolist())
        np.testing.assert_array_equal(te0["Xc"], te2["Xc"])

    def test_routed_rare_sense_counts_are_k(self):
        # counted by the routed sense of every training target (register,
        # parse state, word), not by template; build_data asserts it too
        for seed in (0, 1):
            for k in (0, 2, 6):
                tr, _ = self.sd.build_data(self.G, seed, k)
                routed = self.sd.routed_senses(self.G, tr)
                self.assertEqual(routed.count(("sick", "great")), k)
                self.assertEqual(routed.count(("cool", "chilly")), k)
                self.assertEqual(routed.count(("sick", "ill")), 20)
                self.assertEqual(routed.count(("cool", "excellent")), 20)
        c = tr["sense_counts"]
        self.assertEqual(c["anchored_non_self_targets"], {"praise": 26, "cold_temp": 6})
        self.assertNotIn("illness", c["anchored_non_self_targets"])     # no anchor
        tr0, _ = self.sd.build_data(self.G, 0, 0)
        self.assertEqual(tr0["sense_counts"]["anchored_non_self_targets"]["cold_temp"], 0)

    def test_training_and_exact_lookup(self):
        data = self.sd.build_data(self.G, 0, 0)
        for arm in ("S", "C"):
            res, p, model = self.sd.run_one(self.G, arm, 0, 0, D=8, steps=60, data=data)
            self.assertTrue(np.isfinite(res["train_loss"]))
            self.assertTrue(0.0 <= res["predicted"]["rare_fit_to_context"] <= 1.0)
            ex = self.sd.exact_check(model, p)
            self.assertEqual(ex["agree"], ex["cases"])

    def test_rotation_arm_trains(self):
        data = self.sd.build_data(self.G, 0, 2)
        res, p, _ = self.sd.run_one(self.G, "Frot", 2, 0, D=8, steps=60, data=data)
        self.assertTrue(np.isfinite(res["train_loss"]))
        self.assertTrue(np.all(np.isfinite(p["theta"])))
        self.assertEqual(res["second_layer_params"], 2)
        self.assertEqual(res["stored_entries"], len(self.G.t["concepts"]))


if __name__ == "__main__":
    unittest.main()
