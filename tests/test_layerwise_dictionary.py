# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""The shared word-sense dictionary (``examples/layerwise_word_sense``).

The constructions and their identities (halfway = lambda 1, addition never
reaches the anchor, inside-the-arc bounds), finite-difference gradients of the
dictionary's own parameters, entry rules, ties between identical entries, the
temperature rule, and (with transformers) the dictionary check on a tiny
tokenizer with random vectors.

Usage (from repo root; numpy; transformers optional):
  python3 -m unittest tests.test_layerwise_dictionary -v
"""

from __future__ import annotations

import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "examples" / "layerwise_word_sense"))

import dictionary as D  # noqa: E402
import dictionary_check as DC  # noqa: E402
import geometry as G  # noqa: E402
import words as W  # noqa: E402

try:
    import transformers  # noqa: F401
    HAVE_TF = True
except ImportError:
    HAVE_TF = False

SENSES = {"sick": [("ill", "illness"), ("great", "praise")],
          "cool": [("chilly", "cold_temp"), ("excellent", "praise")],
          "sweet": [("sugary", "taste"), ("great", "praise")],
          "can": [("container", "container"), ("able", "able")]}
ANCHORS = {"praise": "awesome", "cold_temp": "cold", "illness": "ill"}
OTHERS = ("green", "old", "loud")


def lex(dim=12, seed=0):
    rng = np.random.default_rng(seed)
    base = rng.normal(size=dim)
    ws = set(SENSES) | set(ANCHORS.values()) | set(OTHERS)
    return {w: base + rng.normal(size=dim) for w in sorted(ws)}  # a shared part keeps alpha well under 90


def make(kind, **k):
    return D.Dictionary(D.make_entries(SENSES, ANCHORS, OTHERS), lex(**k), ANCHORS, kind)


class Entries(unittest.TestCase):
    def test_order_and_kinds_of_entry(self):
        ids = [e.eid for e in D.make_entries(SENSES, ANCHORS, OTHERS + ("old", "cold", "sick"))]
        self.assertEqual(ids, ["sick/ill", "sick/great", "cool/chilly", "cool/excellent", "sweet/sugary",
                               "sweet/great", "can", "cold", "ill", "awesome", "green", "old", "loud"])

    def test_two_plain_senses_beside_an_anchored_one_are_refused(self):
        with self.assertRaises(ValueError):
            D.make_entries({"w": [("a", "x"), ("b", "y"), ("c", "praise")]}, ANCHORS)
        with self.assertRaises(ValueError):
            D.make_entries({"w": [("a", "praise"), ("a", "illness")]}, ANCHORS)


class Constructions(unittest.TestCase):
    def test_every_key_is_a_unit_vector_and_plain_entries_never_move(self):
        for kind in D.KINDS:
            d = make(kind)
            K = d.keys(d.init(3))
            self.assertEqual(K.shape, ((3,) if kind == "free_per_layer" else ()) + (len(d), 12))
            np.testing.assert_allclose(np.linalg.norm(K, axis=-1), 1.0, atol=1e-12)
            plain = [i for i in range(len(d)) if i not in d.sense_rows]
            np.testing.assert_array_equal(K[..., plain, :], np.broadcast_to(d.U[plain], K[..., plain, :].shape))

    def test_addition_at_lambda_one_is_the_halfway_rotation(self):
        a, h = make("additive"), make("halfway")
        np.testing.assert_allclose(a.keys(a.init(1)), h.keys({}), atol=1e-12)
        for i, _ in h.rot:
            self.assertAlmostEqual(G.angle(h.U[i], h.halfway[i]), h.planes[i].alpha / 2, places=9)

    def test_addition_and_rotation_trace_one_arc(self):
        d = make("additive")
        for i, _ in d.rot:
            pl = d.planes[i]
            for lam in (0.0, 0.3, 1.0, 2.5, 40.0):
                th = D.lam_to_theta(lam, pl.alpha)
                s = pl.u + lam * pl.v
                np.testing.assert_allclose(s / np.linalg.norm(s), G.rotate(pl, th), atol=1e-12)
                self.assertLess(th, pl.alpha)  # never reaches the anchor
                self.assertAlmostEqual(D.theta_to_lam(th, pl.alpha), lam, places=6)
            with self.assertRaises(G.Refused):
                D.theta_to_lam(pl.alpha, pl.alpha)

    def test_one_shared_weight_is_not_one_shared_angle(self):
        d = make("additive")
        ang = d.angles({"rho": np.log(np.full(3, 2.0))})
        a, b = ang["sick/great"][0], ang["cool/excellent"][0]
        self.assertGreater(abs(a - b), 0.5)
        r = make("rotation_free")
        ang = r.angles(r.init(1))
        self.assertAlmostEqual(ang["sick/great"][0], ang["cool/excellent"][0], places=9)

    def test_inside_rotation_stays_in_every_arc_and_free_rotation_can_leave(self):
        d = make("rotation_inside")
        for psi in (-30.0, 0.0, 30.0):
            for th, alpha, past in d.angles({"psi": np.full(3, psi)}).values():
                self.assertGreaterEqual(th, -1e-9)
                self.assertLessEqual(past, 1e-9)
        f = make("rotation_free")
        self.assertGreater(max(p for _, _, p in f.angles({"phi": np.full(3, 5.0)}).values()), 0)
        for x in (d, f):
            for c, v in x.scalars(x.init(1)).items():
                self.assertAlmostEqual(v, math.degrees(x.theta_init[x.concepts.index(c)]), places=9)

    def test_free_keys_start_at_halfway(self):
        for kind in D.FREE:
            d = make(kind)
            K = d.keys(d.init(2))
            np.testing.assert_allclose(K, np.broadcast_to(d.halfway, K.shape), atol=1e-12)

    def test_gradients_match_finite_differences(self):
        rng = np.random.default_rng(3)
        for kind in D.SHARED_SCALAR + D.FREE:
            d = make(kind)
            prm = {k: v + 0.2 * rng.normal(size=v.shape) for k, v in d.init(2).items()}
            K = d.keys(prm)
            A = rng.normal(size=K.shape)
            g = d.back(prm, K, A)
            for k, v in prm.items():
                for ix in list(np.ndindex(v.shape))[::max(1, v.size // 25)]:
                    lo, hi = v.copy(), v.copy()
                    lo[ix] -= 1e-6
                    hi[ix] += 1e-6
                    num = (np.sum(A * d.keys({k: hi})) - np.sum(A * d.keys({k: lo}))) / 2e-6
                    self.assertAlmostEqual(g[k][ix], num, places=5, msg=f"{kind} {k} {ix}")


class TiesAndTemperature(unittest.TestCase):
    def test_identical_entries_share_an_alias(self):
        d = make("word")
        al = D.aliases(d.keys({}))
        self.assertEqual(al[d.index["sick/great"]], d.index["sick/ill"])
        self.assertEqual(al[d.index["old"]], d.index["old"])
        a = make("anchor")
        al = D.aliases(a.keys({}))
        self.assertEqual(al[a.index["awesome"]], a.index["sick/great"])  # the word is gone

    def test_sitting_probability_matches_a_direct_softmax(self):
        d = make("halfway")
        K = d.keys({})
        p = D.sitting_probability(K, d.n_senses, 0.1)
        i = d.index["cool/chilly"]
        z = np.exp(K @ K[i] / 0.1) / d.n_senses
        self.assertAlmostEqual(p[i], z[i] / z.sum(), places=12)

    def test_largest_qualifying_temperature_or_none(self):
        K, n = np.eye(4), np.ones(4)
        need = lambda t: math.exp(1 / t) / (math.exp(1 / t) + 3)  # noqa: E731
        self.assertGreater(need(0.1), 0.9)
        self.assertEqual(D.choose_tau(K, n, (0.025, 0.1, 5.0))[0], 0.1)
        K2 = np.vstack([K, K[:1]])  # two identical entries can never reach 0.9
        tau, rows = D.choose_tau(K2, np.ones(5))
        self.assertIsNone(tau)
        self.assertEqual(rows[0]["below"], [0, 4])


class Lists(unittest.TestCase):
    def test_word_lists(self):
        self.assertEqual(len(set(W.OTHER_WORDS)), len(W.OTHER_WORDS))
        self.assertTrue(200 <= len(W.OTHER_WORDS) <= 1000)
        for c, ws in W.CONCEPT_CANDIDATES.items():
            self.assertEqual(len(set(ws)), len(ws))
            have = [w for w, r in DC.senses().items() if any(cc == c for _, cc in r)]
            self.assertLessEqual(set(have), set(ws))

    def test_every_corpus_target_is_one_word_of_its_sentence(self):
        for text, word in DC.corpus_texts():
            self.assertEqual(DC.split_words(text).count(word), 1, text)


@unittest.skipUnless(HAVE_TF, "needs transformers")
class Check(unittest.TestCase):
    def test_tiny_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "c.json"
            self.assertEqual(DC.main(["--tiny", "--out", str(out)]), 0)
            r = json.loads(out.read_text())
        self.assertFalse(r["evidence"])
        self.assertEqual(r["input_sha256"], DC.input_sha())
        self.assertEqual(r["n_entries"], r["n_words"] + r["n_sense_entries"] // 2)
        self.assertEqual(r["splitting"]["split_words"], 2)  # "trail", split by hand in the tiny vocabulary
        self.assertIsNotNone(r["tau"]["chosen"])
        self.assertEqual(r["identical_entries"]["halfway"], [])
        # With the anchor itself as every sense vector, the words are gone.
        self.assertTrue(any(x[0] == "awesome" for x in r["identical_entries"]["anchor"]))

    def test_only_the_pinned_model_is_accepted(self):
        with self.assertRaises(SystemExit):
            DC.main(["--model", "bert-base-uncased", "--revision", "main", "--out", "/dev/null"])


if __name__ == "__main__":
    unittest.main()
