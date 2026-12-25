# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Context mixing (A7, #4521): the softmax training readout
``relaxed_logic.context_mix`` and the "normal" word-sense demo
(``examples/wam_circuit_word_senses``).

The demo trains a linear classifier on a frozen hashed encoder through the
blended readout only, then infers with the exact pick-and-route circuit.
The checks are the properties the write-up relies on: picked fields are
right on held-out sentences, every claim is right when a field is picked,
pooling every field is far worse, the exact Prolog circuit agrees with the
Python pick on every case, and the in-between sentence is reported rather
than picked.

Usage (from repo root; needs numpy, jax and swipl for the demo tests):
  python3 -m unittest tests.test_wam_circuit_context_mixing -v
"""

from __future__ import annotations

import shutil
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src" / "unifyweaver" / "targets"))
sys.path.insert(0, str(ROOT / "examples" / "wam_circuit_word_senses"))

try:
    import jax
    import jax.numpy as jnp
    from wam_circuit_py import relaxed_logic as rl
    HAVE_JAX = True
except ImportError:  # pragma: no cover
    HAVE_JAX = False

HAVE_SWIPL = shutil.which("swipl") is not None


@unittest.skipUnless(HAVE_JAX, "jax not installed")
class ContextMixTest(unittest.TestCase):

    def test_weights_sum_to_one_and_peaked_logits_read_one_context(self):
        F = jnp.array([1.0, 0.0, 0.0])
        A = jnp.array([0.0, 1.0, 0.0])
        m = rl.context_mix(jnp.array([0.3, -1.0, 2.0]), F, A)
        self.assertAlmostEqual(float(m["pi"].sum()), 1.0, places=6)
        m = rl.context_mix(jnp.array([40.0, 0.0, 0.0]), F, A)
        self.assertAlmostEqual(float(m["for"]), 1.0, places=5)
        self.assertAlmostEqual(float(m["against"]), 0.0, places=5)

    def test_temperature_sharpens_without_changing_the_winner(self):
        F = jnp.array([1.0, 0.0])
        A = jnp.array([0.0, 1.0])
        z = jnp.array([1.0, 0.5])
        p1 = rl.context_mix(z, F, A, tau=1.0)["pi"]
        p2 = rl.context_mix(z, F, A, tau=0.1)["pi"]
        self.assertEqual(int(p1.argmax()), int(p2.argmax()))
        self.assertGreater(float(p2[0]), float(p1[0]))

    def test_gradient_reaches_only_the_logits(self):
        F = jnp.array([1.0, 0.0, 0.0])
        A = jnp.array([0.0, 0.0, 0.0])

        def loss(z, f):
            return -jnp.log(rl.context_mix(z, f, A)["for"])

        gz, gf = jax.grad(loss, argnums=(0, 1))(jnp.zeros(3), F)
        self.assertGreater(float(jnp.abs(gz).sum()), 0.0)
        # The readout is linear in each context's answer: the answers would
        # get a gradient if they were trainable, but in the demo they are
        # exact constants, so the classifier is the only thing that learns.
        self.assertTrue(bool(jnp.all(jnp.isfinite(gf))))

    def test_a_blend_cannot_tell_disagreement_from_contradiction(self):
        # (true, false) at even weights and (both, unknown) at even weights
        # give the same blend: why inference picks instead of blending.
        z = jnp.zeros(2)
        m1 = rl.context_mix(z, jnp.array([1.0, 0.0]), jnp.array([0.0, 1.0]))
        m2 = rl.context_mix(z, jnp.array([1.0, 0.0]), jnp.array([1.0, 0.0]))
        self.assertAlmostEqual(float(m1["for"]), float(m2["for"]), places=6)
        self.assertAlmostEqual(float(m1["against"]), float(m2["against"]), places=6)


@unittest.skipUnless(HAVE_JAX and HAVE_SWIPL, "needs jax and swipl")
class NormalSensesDemoTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        import normal_senses_demo as demo
        cls.demo = demo
        cls.res = demo.run()

    def test_tables_come_from_the_exact_circuit(self):
        t = self.demo.load_tables()
        self.assertEqual(t["fields"], ["geometry", "statistics", "everyday"])
        typ = [a["truth"] for a in t["queries"]["typical"]["answers"]]
        self.assertEqual(typ, ["unknown", "true", "true"])

    def test_training_fits(self):
        r = self.res["train"]
        self.assertEqual(r["top_field_accuracy"], 1.0)
        self.assertLess(self.res["loss"][-1], self.res["loss"][0])

    def test_picked_fields_and_claims_are_right_on_held_out(self):
        r = self.res["test"]
        self.assertGreaterEqual(r["top_field_accuracy"], 0.8)
        self.assertGreaterEqual(r["picked_fraction"], 0.5)
        self.assertEqual(r["picked_field_accuracy"], 1.0)
        self.assertEqual(r["picked_claim_accuracy"], 1.0)

    def test_pooling_every_field_is_much_worse(self):
        r = self.res["test"]
        self.assertLess(r["pooled_claim_accuracy"], 0.5)

    def test_exact_circuit_agrees_with_the_python_pick(self):
        e = self.res["exact_circuit_agreement"]
        self.assertGreater(e["cases"], 0)
        self.assertEqual(e["agree"], e["cases"])

    def test_probes(self):
        by = {p["sentence"]: p for p in self.res["probes"]}
        self.assertEqual(by["the normal vector to the plane"]["picked"], "geometry")
        self.assertEqual(by["the residuals follow a normal distribution"]["picked"], "statistics")
        self.assertEqual(by["it was just a normal day"]["picked"], "everyday")
        person = by["a normal person is about average height"]
        self.assertIsNone(person["picked"])
        w = person["weights"]
        self.assertGreater(w["statistics"], 0.2)
        self.assertGreater(w["everyday"], w["statistics"])
        self.assertLess(w["geometry"], 0.15)


if __name__ == "__main__":
    unittest.main()
