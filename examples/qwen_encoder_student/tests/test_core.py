# SPDX-License-Identifier: MIT OR Apache-2.0
"""Tests that need only NumPy: data, privacy guard, CLI checks, sampler,
statistics, the reference step."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from tests.conftest_helpers import HERE  # noqa: F401  (sets sys.path)
from qes import cli, data, privacy, reference, sampler, stats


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

    def test_vectorised_distances_equal_the_reference(self):
        f = data.synthetic_fixture(seed=5, folders=80, roots=4, max_depth=6, queries=60)
        ref = np.array([[data.tree_dist(f.parents, int(c), int(g)) for c in range(1, 81)]
                        for g in f.true_folder])
        d = f.distances()
        self.assertEqual(d.dtype, np.int32)
        np.testing.assert_array_equal(d, ref)

    def test_fixture_split_distances_and_hash(self):
        f = data.synthetic_fixture(seed=3, queries=40)
        rows = {s: set(f.rows(s).tolist()) for s in data.SPLITS}
        self.assertFalse(rows["train"] & rows["validation"])
        self.assertFalse(rows["train"] & rows["heldout"])
        self.assertFalse(rows["validation"] & rows["heldout"])
        self.assertEqual(sum(map(len, rows.values())), 40)
        d = f.distances()
        self.assertTrue((d[np.arange(40), np.array(f.true_folder) - 1] == 0).all())
        h = f.fixture_hash()
        f.split[0] = "heldout" if f.split[0] != "heldout" else "train"
        self.assertNotEqual(h, f.fixture_hash(), "the split is part of the fixture hash")

    def test_dataset_hash_does_not_depend_on_path_or_source(self):
        f = data.synthetic_fixture()
        obj = f.to_json()
        obj["visibility"] = "public"
        obj.pop("source")
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp) / "a.json", Path(tmp) / "sub" / "b.json"
            b.parent.mkdir()
            for p in (a, b):
                p.write_text(json.dumps(obj))
            fa, fb = data.load_fixture_json(a), data.load_fixture_json(b)
            self.assertEqual(fa.fixture_hash(), fb.fixture_hash())
            self.assertEqual(fa.file_sha256, fb.file_sha256)
            fa.source = {"anything": 1}
            self.assertEqual(fa.fixture_hash(), fb.fixture_hash())
            fa.visibility = "private"
            self.assertNotEqual(fa.fixture_hash(), fb.fixture_hash())

    def test_query_in_two_splits_is_an_error(self):
        f = data.synthetic_fixture()
        with self.assertRaises(ValueError):
            data.Fixture(f.parents, f.folder_titles, f.folder_contents,
                         ["a", "a"], ["x", "y"], [1, 1], ["train", "heldout"])

    def test_teacher_hand_computed(self):
        with self.assertRaises(TypeError):
            data.teacher_log_probs(np.zeros((2, 3)), 1.0)
        lp = data.teacher_log_probs(np.array([[0, 1, 2]], dtype=np.int32), 0.5)
        z = np.log(1 + np.exp(-2) + np.exp(-4))
        np.testing.assert_allclose(lp[0], [-z, -2 - z, -4 - z], rtol=0, atol=1e-15)


def _write(tmp, visibility, name=None):
    obj = data.synthetic_fixture().to_json()
    if visibility is None:
        obj.pop("visibility")
    else:
        obj["visibility"] = visibility
    p = Path(tmp) / (name or f"ds_{visibility}.json")
    p.write_text(json.dumps(obj))
    return p


class PrivacyTests(unittest.TestCase):
    def setUp(self):
        self.env = mock.patch.dict(os.environ, {}, clear=False)
        self.env.start()
        for k in ("QES_ASSUME_COLAB", "QES_ALLOW_PRIVATE_LOCAL", "COLAB_RELEASE_TAG", "COLAB_GPU",
                  "KAGGLE_KERNEL_RUN_TYPE"):
            os.environ.pop(k, None)

    def tearDown(self):
        self.env.stop()

    def test_colab_refuses_anything_not_declared_public_even_with_opt_in(self):
        with tempfile.TemporaryDirectory() as tmp:
            os.environ["QES_ASSUME_COLAB"] = "1"
            for vis in ("private", None, "Public", "synthetic"):
                with self.assertRaises(privacy.PrivateDataRefused, msg=vis):
                    data.load_fixture_json(_write(tmp, vis))
                with self.assertRaises(privacy.PrivateDataRefused, msg=vis):
                    data.load_fixture_json(_write(tmp, vis), allow_private=True)
            self.assertEqual(data.load_fixture_json(_write(tmp, "public")).visibility, "public")
            self.assertEqual(data.fixture_from_config({"kind": "synthetic"}).visibility, "synthetic")

    def test_local_private_needs_explicit_opt_in(self):
        if privacy.hosted_notebook():
            self.skipTest("running on a hosted notebook")
        with tempfile.TemporaryDirectory() as tmp:
            p = _write(tmp, "private")
            with self.assertRaises(privacy.PrivateDataRefused):
                data.fixture_from_config(None, str(p))
            self.assertEqual(data.fixture_from_config(None, str(p), allow_private=True).visibility,
                             "private")
            os.environ["QES_ALLOW_PRIVATE_LOCAL"] = "1"
            self.assertEqual(data.fixture_from_config(None, str(p)).visibility, "private")
            # A missing flag is never accepted, even with the opt-in.
            with self.assertRaises(ValueError):
                data.load_fixture_json(_write(tmp, None), allow_private=True)

    def test_colab_detection(self):
        if privacy.hosted_notebook():
            self.skipTest("running on a hosted notebook")
        os.environ["COLAB_RELEASE_TAG"] = "release-x"
        self.assertEqual(privacy.hosted_notebook(), "colab")
        del os.environ["COLAB_RELEASE_TAG"]
        os.environ["COLAB_GPU"] = "0"
        self.assertEqual(privacy.hosted_notebook(), "colab")
        del os.environ["COLAB_GPU"]
        import importlib.util as iu
        real = iu.find_spec
        with mock.patch("importlib.util.find_spec",
                        side_effect=lambda n, *a: object() if n == "google.colab" else real(n, *a)):
            self.assertEqual(privacy.hosted_notebook(), "colab")
        self.assertIsNone(privacy.hosted_notebook())

    def test_no_content_scan(self):
        # A public dataset whose text looks "private" is accepted: only the flag counts.
        with tempfile.TemporaryDirectory() as tmp:
            os.environ["QES_ASSUME_COLAB"] = "1"
            obj = data.synthetic_fixture().to_json()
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


class CliTests(unittest.TestCase):
    def test_drive_is_off_by_default_and_an_undeclared_mount_is_refused(self):
        self.assertEqual(cli.drive_state({}, ismount=lambda p: False),
                         {"declared": False, "mounted": False})
        with self.assertRaises(privacy.PrivateDataRefused):
            cli.drive_state({}, ismount=lambda p: True)
        with self.assertRaises(privacy.PrivateDataRefused):
            cli.drive_state({"colab": {"mount_drive": False}}, ismount=lambda p: True)
        self.assertEqual(cli.drive_state({"colab": {"mount_drive": True}}, ismount=lambda p: True),
                         {"declared": True, "mounted": True})

    def test_scripts_never_mount_drive(self):
        for p in list(HERE.glob("*.py")) + list((HERE / "qes").glob("*.py")):
            self.assertNotIn("drive.mount(", p.read_text().replace('drive.mount("/content/drive")\n```', ""),
                             f"{p.name} must not mount Drive itself")

    def test_spec_hash_covers_only_what_changes_fitted_values(self):
        base = {"phase": 5, "device": "cpu", "output_dir": "a", "colab": {"mount_drive": False},
                "seeds": [7], "run": {"tau": 1.0, "l2": 0.01, "batch": 8, "steps": 8,
                                      "report_every": 4, "eval_at": [0, 8],
                                      "optimizer": {"name": "sgd", "lr": 0.1}},
                "tuning": {"gradient_checkpointing": False, "rank_small": 8},
                "encoders": {"q": {"contract": {"dim": 4}}}}
        h = cli.spec_hash(base)
        same = json.loads(json.dumps(base))
        same.update(device="gpu", output_dir="b", colab={"mount_drive": True})
        same["run"]["report_every"] = 2
        same["run"]["eval_at"] = [8]
        same["tuning"]["gradient_checkpointing"] = True
        self.assertEqual(h, cli.spec_hash(same))
        for path, val in ((("run", "tau"), 0.5), (("run", "batch"), 4), (("tuning", "rank_small"), 64)):
            other = json.loads(json.dumps(base))
            other[path[0]][path[1]] = val
            self.assertNotEqual(h, cli.spec_hash(other), path)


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
        noisy = ref + rng.normal(0, 0.5, ref.shape)
        r = stats.non_inferior(noisy, ref, 0.01, resamples=2000)
        self.assertLess(r["interval"]["lo"], 0)
        self.assertFalse(r["passed"])
        with self.assertRaises(ValueError):
            stats.non_inferior(small, ref, 0.0)

    def test_chunked_bootstrap_matches_one_draw(self):
        rng = np.random.default_rng(3)
        d = rng.normal(size=50)
        ci = stats.paired_bootstrap(d, np.zeros(50), resamples=300, seed=9)
        idx = np.random.default_rng(9).integers(0, 50, size=(300, 50))
        lo, hi = np.quantile(d[idx].mean(1), [0.025, 0.975])
        self.assertAlmostEqual(ci["lo"], lo)
        self.assertAlmostEqual(ci["hi"], hi)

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


class _FakeRunner:
    def __init__(self, val, held, step=10):
        self.evals = {step: {"validation": {"kl": np.asarray(val)}, "heldout": {"kl": np.asarray(held)}}}


class DecisionTests(unittest.TestCase):
    """dot (review 2): held-out never enters a decision."""

    def setUp(self):
        try:
            from qes import decisions  # noqa: F401  (imports harness -> needs torch-free modules only)
        except ImportError as exc:
            self.skipTest(str(exc))
        rng = np.random.default_rng(0)
        self.base = rng.random(60) + 1.0
        self.bkw = {"resamples": 1000, "seed": 0}

    def runners(self, val_shift, held_shift):
        return {s: _FakeRunner(self.base + val_shift, self.base + held_shift) for s in (7, 8, 9)}

    def test_qlora_table_ignores_heldout(self):
        from qes import decisions
        def cells(nf4_nf4_val, nf4_nf4_held, nf4_base_val, nf4_base_held):
            return {("base", "base"): self.runners(0, 0),
                    ("base", "nf4"): self.runners(0, 0),
                    ("nf4", "base"): self.runners(nf4_base_val, nf4_base_held),
                    ("nf4", "nf4"): self.runners(nf4_nf4_val, nf4_nf4_held)}
        # validation: NF4/NF4 passes; held-out says it fails badly
        a, _ = decisions.qlora_table(cells(0.0, 5.0, 0.0, 5.0), 10, 0.05, **self.bkw)
        b, _ = decisions.qlora_table(cells(0.0, -5.0, 0.0, -5.0), 10, 0.05, **self.bkw)
        self.assertEqual(a, "nf4")
        self.assertEqual(a, b, "changing only held-out scores must not change the table")
        # validation: only NF4 query + base table passes
        c, _ = decisions.qlora_table(cells(1.0, -5.0, 0.0, 5.0), 10, 0.05, **self.bkw)
        self.assertEqual(c, "base")
        d, _ = decisions.qlora_table(cells(1.0, 0.0, 1.0, 0.0), 10, 0.05, **self.bkw)
        self.assertIsNone(d)

    def test_rank_gate_ignores_heldout(self):
        from qes import decisions
        small = self.runners(0, 0)
        g1, _ = decisions.rank_gate(self.runners(-0.5, +5.0), small, 10, **self.bkw)
        g2, _ = decisions.rank_gate(self.runners(-0.5, -5.0), small, 10, **self.bkw)
        self.assertTrue(g1)
        self.assertEqual(g1, g2, "changing only held-out scores must not change the gate")
        g3, _ = decisions.rank_gate(self.runners(+0.5, -5.0), small, 10, **self.bkw)
        self.assertFalse(g3)


class HandoffTests(unittest.TestCase):
    def test_handoff_must_match_dataset_and_splits(self):
        from qes.harness import HandoffRefused, check_handoff
        f = data.synthetic_fixture()
        ref = f.handoff_ref()
        check_handoff("x", ref, f)
        with self.assertRaises(HandoffRefused):
            check_handoff("x", None, f)
        g = data.synthetic_fixture(seed=8)
        with self.assertRaises(HandoffRefused):
            check_handoff("x", g.handoff_ref(), f)
        # same texts, one query moved from validation to held-out
        h = data.synthetic_fixture()
        i = h.rows("validation")[0]
        h.split[i] = "heldout"
        self.assertNotEqual(h.split_hashes()["validation"], ref["split_sha256"]["validation"])
        with self.assertRaises(HandoffRefused):
            check_handoff("x", ref, h)
