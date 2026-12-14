# SPDX-License-Identifier: MIT OR Apache-2.0
"""Tests that need only NumPy: data, privacy guard, sampler, statistics."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from tests.conftest_helpers import HERE  # noqa: F401  (sets sys.path)
from qes import data, privacy, sampler, stats, reference


class DataTests(unittest.TestCase):
    def test_tree_distance_same_and_cross_tree(self):
        # forest: 1 and 2 are roots; 3 under 1; 4 under 3; 5 under 2
        parents = [0, 0, 1, 3, 2]
        self.assertEqual(data.tree_dist(parents, 4, 4), 0)
        self.assertEqual(data.tree_dist(parents, 4, 1), 2)
        self.assertEqual(data.tree_dist(parents, 4, 3), 1)
        # cross tree: depth(4)=2, depth(5)=1 -> 2 + 1 + 2
        self.assertEqual(data.tree_dist(parents, 4, 5), 5)
        self.assertEqual(data.tree_dist(parents, 1, 2), 2)

    def test_fixture_split_distances_and_hash(self):
        f = data.synthetic_fixture(seed=3, queries=40)
        rows = {s: set(f.rows(s).tolist()) for s in data.SPLITS}
        self.assertFalse(rows["train"] & rows["validation"])
        self.assertFalse(rows["train"] & rows["heldout"])
        self.assertFalse(rows["validation"] & rows["heldout"])
        self.assertEqual(sum(map(len, rows.values())), 40)
        d = f.distances()
        self.assertEqual(d.dtype, np.int32)
        self.assertTrue((d[np.arange(40), np.array(f.true_folder) - 1] == 0).all())
        h = f.fixture_hash()
        f.split[0] = "heldout" if f.split[0] != "heldout" else "train"
        self.assertNotEqual(h, f.fixture_hash(), "the split is part of the fixture hash")

    def test_query_in_two_splits_is_an_error(self):
        f = data.synthetic_fixture()
        with self.assertRaises(ValueError):
            data.Fixture(f.parents, f.folder_titles, f.folder_contents,
                         ["a", "a"], ["x", "y"], [1, 1], ["train", "heldout"])

    def test_teacher_needs_integer_distances(self):
        with self.assertRaises(TypeError):
            data.teacher_log_probs(np.zeros((2, 3)), 1.0)
        lp = data.teacher_log_probs(np.array([[0, 1, 2]], dtype=np.int32), 1.0)
        self.assertAlmostEqual(float(np.exp(lp).sum()), 1.0)


class PrivacyTests(unittest.TestCase):
    def write(self, tmp, visibility):
        f = data.synthetic_fixture()
        obj = f.to_json()
        if visibility is None:
            obj.pop("visibility")
        else:
            obj["visibility"] = visibility
        p = Path(tmp) / f"ds_{visibility}.json"
        p.write_text(json.dumps(obj))
        return p

    def test_colab_refuses_anything_not_declared_public(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, {"QES_ASSUME_COLAB": "1"}):
            for vis in ("private", None, "Public", "synthetic"):
                with self.assertRaises(privacy.PrivateDataRefused, msg=vis):
                    data.load_fixture_json(self.write(tmp, vis))
            fx = data.load_fixture_json(self.write(tmp, "public"))
            self.assertEqual(fx.visibility, "public")
            # in-process synthetic data is always allowed
            self.assertEqual(data.fixture_from_config({"kind": "synthetic"}).visibility, "synthetic")

    def test_off_colab_private_is_allowed(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("QES_ASSUME_COLAB", None)
            if privacy.hosted_notebook():
                self.skipTest("running on a hosted notebook")
            fx = data.fixture_from_config(None, str(self.write(tmp, "private")))
            self.assertEqual(fx.visibility, "private")

    def test_no_content_scan(self):
        # A public dataset whose text looks "private" is accepted: only the flag counts.
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, {"QES_ASSUME_COLAB": "1"}):
            f = data.synthetic_fixture()
            obj = f.to_json()
            obj["visibility"] = "public"
            obj["queries"][0]["text"] = "my bank password and home address"
            p = Path(tmp) / "x.json"
            p.write_text(json.dumps(obj))
            data.load_fixture_json(p)

    def test_derived_tables_must_come_from_the_same_dataset(self):
        ref = {"sha256": "a" * 64, "visibility": "public"}
        ok = {"dataset_sha256": "a" * 64, "dataset_visibility": "public"}
        privacy.check_same_dataset(ref, {"title": ok})
        with self.assertRaises(privacy.PrivateDataRefused):
            privacy.check_same_dataset(ref, {"title": ok, "teacher": dict(ok, dataset_sha256="b" * 64)})
        with self.assertRaises(privacy.PrivateDataRefused):
            privacy.check_same_dataset(ref, {"title": dict(ok, dataset_visibility="private")})

    def test_public_and_private_outputs_are_separate(self):
        with tempfile.TemporaryDirectory() as tmp:
            pub = privacy.output_dir_for(tmp, "public")
            priv = privacy.output_dir_for(tmp, "private")
            self.assertNotEqual(pub, priv)
            (Path(tmp) / "public" / ".visibility").write_text("private\n")
            with self.assertRaises(privacy.PrivateDataRefused):
                privacy.output_dir_for(tmp, "public")


class SamplerTests(unittest.TestCase):
    def test_export_is_deterministic_hashed_and_in_range(self):
        f = data.synthetic_fixture()
        a = sampler.make_export(f, 7, 8, 50)
        b = sampler.make_export(f, 7, 8, 50)
        c = sampler.make_export(f, 8, 8, 50)
        self.assertEqual(a.rows.dtype, np.int32)
        self.assertEqual(a.rows.shape, (50, 8))
        self.assertEqual(a.export_hash(), b.export_hash())
        self.assertNotEqual(a.export_hash(), c.export_hash())
        self.assertLess(int(a.rows.max()), len(f.rows("train")))
        with tempfile.TemporaryDirectory() as tmp:
            stem = a.save(Path(tmp) / "e")
            self.assertEqual(sampler.SamplerExport.load(stem).export_hash(), a.export_hash())
            rows = np.load(stem.with_suffix(".npy"))
            rows[0, 0] = (rows[0, 0] + 1) % a.q_train
            np.save(stem.with_suffix(".npy"), rows)
            with self.assertRaises(ValueError):
                sampler.SamplerExport.load(stem)

    def test_jax_prng_is_pending(self):
        with self.assertRaises(NotImplementedError) as cm:
            sampler.export_rows(7, 10, 4, 3, prng="jax_threefry")
        self.assertIn("#4474", str(cm.exception))


class StatsTests(unittest.TestCase):
    def test_non_inferiority_needs_upper_bound_below_delta(self):
        rng = np.random.default_rng(0)
        ref = rng.random((3, 200))
        small = ref + 0.001 + rng.normal(0, 0.002, ref.shape)
        big = ref + 0.05 + rng.normal(0, 0.002, ref.shape)
        self.assertTrue(stats.non_inferior(small, ref, 0.01, resamples=2000)["passed"])
        self.assertFalse(stats.non_inferior(big, ref, 0.01, resamples=2000)["passed"])
        # interval includes zero but is wide: not enough
        noisy = ref + rng.normal(0, 0.5, ref.shape)
        r = stats.non_inferior(noisy, ref, 0.01, resamples=2000)
        self.assertLess(r["interval"]["lo"], 0)
        self.assertFalse(r["passed"])
        with self.assertRaises(ValueError):
            stats.non_inferior(small, ref, 0.0)

    def test_win_rule(self):
        rng = np.random.default_rng(1)
        base = rng.random(100)
        self.assertTrue(stats.wins(base - 0.1, base, resamples=1000)["passed"])
        self.assertFalse(stats.wins(base + rng.normal(0, 0.3, 100), base, resamples=1000)["passed"])

    def test_delta_from_validation(self):
        self.assertAlmostEqual(stats.delta_from_validation([1.0, 3.0]), 0.04)
        self.assertEqual(stats.delta_from_validation([1.0], absolute=0.5), 0.5)


class ReferenceTests(unittest.TestCase):
    def test_reference_gradient_matches_central_difference(self):
        rng = np.random.default_rng(0)
        feats = reference.clip_log(rng.uniform(-1, 1, (6, 5, 2)))
        tl = data.teacher_log_probs(rng.integers(0, 4, (6, 5)).astype(np.int32), 0.7)
        rows = np.array([[0, 3, 5, 3]], dtype=np.int32)
        w0 = np.array([0.8, 1.3])

        def loss(w):
            return reference.sgd_reference(feats, tl, rows, w, 0.7, 0.01, 0.0)[0][0]
        _, P = reference.sgd_reference(feats, tl, rows, w0, 0.7, 0.01, 1.0)
        g = w0 - P[1]
        h = 1e-6
        num = [(loss(w0 + h * e) - loss(w0 - h * e)) / (2 * h) for e in np.eye(2)]
        np.testing.assert_allclose(g, num, atol=1e-7)


if __name__ == "__main__":
    unittest.main()
