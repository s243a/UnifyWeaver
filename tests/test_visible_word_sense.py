# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Visible-word sense test (examples/visible_word_sense): the score on made-up
states with a known answer, the frozen decision rule, what the runner refuses,
and both studies end to end on tiny random BERTs (no download).

Usage (from repo root; numpy, and torch + transformers for the tiny models):
  python3 -m unittest tests.test_visible_word_sense -v
"""

from __future__ import annotations

import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent.parent / "examples" / "visible_word_sense"
sys.path.insert(0, str(HERE))

import sense_run as R  # noqa: E402
import sense_score as S  # noqa: E402

try:
    import torch  # noqa: F401
    import transformers  # noqa: F401
    HAVE_TORCH = True
except ImportError:
    HAVE_TORCH = False

LAYERS, DIM = 3, 16
BOOT = dict(draws=400, seed=3, min_groups=16)


def toy(n=20):
    """One word, n families, two reference frames."""
    fams = {f"f{i}": [(f"f{i}/literal", f"f{i}/praise")] for i in range(n)}
    refs = {role: {s: (f"{role}-{s}", [f"{role}/{s}/{k}" for k in range(2)]) for s in ("literal", "praise")}
            for role in ("main", "check")}
    keys = [(i, a) for prs in fams.values() for p in prs for i in p for a in S.ARMS]
    keys += [(i, "visible") for role in refs.values() for _, ids in role.values() for i in ids]
    return {"words": {"w": {"sets": {"main": fams}, "references": refs}}}, {k: n for n, k in enumerate(keys)}


def toy_states(index, seed, visible=0.0, masked=0.0):
    """Noise plus a pull of the given size toward the reference of the sentence's side."""
    rng = np.random.default_rng(seed)
    axis = {"literal": np.eye(DIM)[0], "praise": np.eye(DIM)[1]}
    H = np.zeros((len(index), LAYERS, DIM), np.float32)
    for (i, arm), n in index.items():
        side = "literal" if "literal" in i else "praise"
        pull = 5.0 if i.startswith(("main", "check")) else {"visible": visible, "masked": masked}[arm]
        H[n] = rng.standard_normal((LAYERS, DIM)) + pull * axis[side]
    return {"token": H, "pooled": H}


def toy_score(visible=0.0, masked=0.0, n=20, decision=True):
    study, index = toy(n)
    models = {"trained": toy_states(index, 1, visible, masked)}
    models |= {f"random_{s}": toy_states(index, 10 + s) for s in range(3)}
    return S.score(study, models, index, layer=LAYERS - 1, decision=decision, **BOOT)["w"]


def interval(low, high):
    return {"mean": [0.0], "low": [low], "high": [high]}


class Score(unittest.TestCase):
    def test_hand_worked_shift(self):
        # R_literal = e0, R_praise = e1. The states' lengths must not matter.
        H = np.array([[[3.0, 0.0]], [[0.0, 0.5]], [[2.0, 0.0]], [[0.0, 9.0]]])
        index = {("a", "visible"): 0, ("b", "visible"): 1}
        d = S.reference(H[[2]]) - S.reference(H[[3]])
        self.assertEqual(S.shifts(H, index, {"f": [("a", "b")]}, "visible", d).tolist(), [[2.0]])
        self.assertEqual(S.shifts(H, index, {"f": [("b", "a")]}, "visible", d).tolist(), [[-2.0]])
        self.assertEqual(S.shifts(H, index, {"f": [("a", "b"), ("b", "a")]}, "visible", d).tolist(), [[0.0]])

    def test_reference_weighs_frames_equally(self):
        got = S.reference(np.array([[[100.0, 0.0]], [[0.0, 1.0]]]))
        np.testing.assert_allclose(got, [[2 ** -0.5, 2 ** -0.5]])

    def test_refuses_bad_vectors(self):
        for bad in ([[0.0, 0.0]], [[np.nan, 1.0]], [[np.inf, 1.0]]):
            with self.assertRaises(ValueError):
                S.unit(bad)
        with self.assertRaises(ValueError):         # opposite references cancel
            S.reference(np.array([[[1.0, 0.0]], [[-1.0, 0.0]]]))
        with self.assertRaises(ValueError):
            S.reference(np.zeros((0, 1, 2)))

    def test_planted_effects(self):
        both = toy_score(visible=3.0, masked=1.0)
        self.assertEqual(both["decision"], {"status": "supported", "added_by_word": "confirmed"})
        same = toy_score(visible=2.0, masked=2.0)["decision"]
        self.assertEqual(same, {"status": "supported", "added_by_word": "not separated from 0"})
        less = toy_score(visible=2.0, masked=6.0)["decision"]
        self.assertEqual(less, {"status": "supported", "added_by_word": "pulls against context"})
        self.assertEqual(toy_score(visible=-3.0)["decision"]["status"], "not supported")
        self.assertEqual(toy_score()["decision"]["status"], "not supported")

    def test_too_few_families_is_untestable_not_failed(self):
        self.assertEqual(toy_score(visible=3.0, n=15)["decision"]["status"], "untestable")
        self.assertEqual(toy_score(visible=3.0, n=16)["decision"]["status"], "supported")

    def test_no_decision_unless_asked(self):
        self.assertNotIn("decision", toy_score(visible=3.0, decision=False))

    def test_decision_needs_both_intervals(self):
        base = {"visible": interval(0.1, 0.2), "visible_minus_random": interval(0.1, 0.2),
                "added_by_word": interval(0.1, 0.2)}
        self.assertEqual(S.decide(base, 20, 0, 16)["status"], "supported")
        for k in ("visible", "visible_minus_random"):
            for low in (0.0, -0.1):
                got = S.decide({**base, k: interval(low, 0.2)}, 20, 0, 16)
                self.assertEqual(got["status"], "not supported")
                self.assertEqual(got["added_by_word"], "above 0, descriptive because the primary failed")
        got = S.decide({**base, "visible": interval(-0.1, 0.2), "added_by_word": interval(-0.2, -0.1)}, 20, 0, 16)
        self.assertEqual(got["added_by_word"], "below 0, descriptive because the primary failed")

    def test_draws_are_shared_and_paired(self):
        W = S.weights(20, 50, 3)
        np.testing.assert_array_equal(W, S.weights(20, 50, 3))
        np.testing.assert_allclose(W.sum(1), 1)
        a = np.random.default_rng(0).standard_normal((20, 1))
        # Paired: a constant gap has no spread, however noisy the two sides are.
        got = S.interval((a + 0.5) - a, W)
        np.testing.assert_allclose([got["low"][0], got["high"][0]], 0.5)

    def test_random_copies_are_averaged_within_a_family(self):
        rng = np.random.default_rng(0)
        X = {m: {a: rng.standard_normal((20, 1)) for a in S.ARMS} for m in ("trained", "random_0", "random_1")}
        got = S.contrasts(X, S.weights(20, 50, 3))["visible_minus_random"]["mean"][0]
        want = X["trained"]["visible"] - (X["random_0"]["visible"] + X["random_1"]["visible"]) / 2
        self.assertAlmostEqual(got, want.mean())
        with self.assertRaises(ValueError):
            S.contrasts({"trained": X["trained"]}, S.weights(20, 50, 3))

    def test_missing_family_score_is_refused(self):
        d = np.ones((20, 1))
        d[3] = np.nan
        with self.assertRaises(ValueError):
            S.interval(d, S.weights(20, 50, 3))
        with self.assertRaises(ValueError):
            S.interval(d[:19], S.weights(20, 50, 3))


class Studies(unittest.TestCase):
    def test_frozen_study_is_the_frozen_table(self):
        z, _ = R.load_freeze()
        st = R.frozen_study()
        for word, n in (("cool", 21), ("sick", 27)):
            self.assertEqual(sorted(st["words"][word]["sets"]["main"]), sorted(z["words"][word]["families"]))
            self.assertEqual(len(st["words"][word]["sets"]["main"]), n)
            self.assertEqual(len(st["words"][word]["references"]["main"]["literal"][1]), 8)

    def test_another_freeze_is_refused(self):
        with mock.patch.object(R, "FREEZE_SHA", "0" * 64), self.assertRaises(ValueError):
            R.frozen_study()
        with mock.patch.object(R, "CROSSED_SHA", "0" * 64), self.assertRaises(ValueError):
            R.pilot_study()

    def test_the_pilot_holds_no_frozen_sentence(self):
        a, b = ({r["text"] for r in R.STUDIES[k]()["rows"]} for k in ("pilot", "frozen"))
        self.assertFalse(a & b)
        with mock.patch.object(R, "PILOT_FRAMES", R.V1.REF_FRAMES), self.assertRaises(ValueError):
            R.pilot_study()

    def test_pilot_sizes(self):
        sizes = {w: {k: len(v) for k, v in x["sets"].items()} for w, x in R.pilot_study()["words"].items()}
        self.assertEqual(sizes, {"sick": {"main": 15, "reading_pass": 23}, "cool": {"main": 17, "reading_pass": 21}})

    def test_frozen_run_waits_for_a_lock(self):
        with tempfile.TemporaryDirectory() as t, mock.patch.object(R, "LOCK", Path(t) / "none.json"), \
                mock.patch.object(R, "load_model", side_effect=AssertionError("a model was loaded")):
            with self.assertRaisesRegex(ValueError, "isn't locked"):
                R.export("frozen", Path(t) / "out")


@unittest.skipUnless(HAVE_TORCH, "needs torch and transformers")
class EndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dir = {k: Path(cls.tmp.name) / k for k in R.STUDIES}
        for k, d in cls.dir.items():
            R.export(k, d, tiny=True)
        cls.study, cls.man, cls.models, cls.metas = R.load_states(cls.dir["frozen"], "frozen")
        cls.index = R.check_manifest(cls.study, cls.man)
        cls.report = Path(cls.tmp.name) / "pilot.json"
        cls.report.write_text(json.dumps(R.score("pilot", cls.dir["pilot"])))
        cls.rehearsal_lock = R.make_lock(cls.dir["pilot"], cls.report, rehearsal=True)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def refuse_manifest(self, change, reseal=True):
        man = copy.deepcopy(self.man)
        change(man)
        if reseal:
            man["sha256"] = R.sha({k: v for k, v in man.items() if k != "sha256"})
        with self.assertRaises(ValueError):
            R.check_manifest(self.study, man)

    def edited_folder(self, name, change):
        """A copy of the frozen rehearsal with one model's file changed."""
        out = Path(tempfile.mkdtemp(dir=self.tmp.name))
        (out / "manifest.json").write_text((self.dir["frozen"] / "manifest.json").read_text())
        for n in R.MODELS:
            arrays, meta = {k: v.copy() for k, v in self.models[n].items()}, copy.deepcopy(self.metas[n])
            if n == name and change(arrays, meta) == "drop":
                continue
            np.savez(out / f"{n}.npz", meta=np.array(json.dumps(meta)), **arrays)
        return out

    def test_a_rehearsal_reports_but_never_decides(self):
        for k, d in self.dir.items():
            rep = R.score(k, d)
            self.assertEqual(rep["kind"], "rehearsal")
            self.assertNotIn("both_words", rep)
            self.assertFalse(any("decision" in w for w in rep["words"].values()))
            json.dumps(rep, allow_nan=False)

    def test_layer_0_shift_is_exactly_0_in_both_arms(self):
        for word in self.study["words"].values():
            R0 = word["references"]["main"]
            for H in (m["token"] for m in self.models.values()):
                d = np.subtract(*(S.reference(H[[self.index[i, "visible"] for i in R0[s][1]]])
                                  for s in ("literal", "praise")))
                for arm in S.ARMS:
                    got = S.shifts(H, self.index, word["sets"]["main"], arm, d)
                    self.assertTrue(np.all(got[:, 0] == 0))
                    self.assertTrue(np.any(got[:, -1] != 0))

    def test_states_match_one_sentence_at_a_time(self):
        model, tok, _ = R.load_model("trained", R.tiny_texts())
        for n in (0, 1, len(self.man["inputs"]) - 1):
            x = self.man["inputs"][n]
            text = x["text"]
            if x["arm"] == "masked":
                text = text.replace(f" {x['word']}", " [MASK]", 1)
            with torch.no_grad():
                hs = model(**tok(text, return_tensors="pt"), output_hidden_states=True).hidden_states
            want = torch.stack(hs)[:, 0]
            np.testing.assert_allclose(self.models["trained"]["token"][n], want[:, x["pos"]], atol=1e-5)
            np.testing.assert_allclose(self.models["trained"]["pooled"][n], want[:, 1:-1].mean(1), atol=1e-5)

    def test_refused_manifests(self):
        inp = lambda m: m["inputs"]   # noqa: E731
        self.refuse_manifest(lambda m: inp(m).pop())
        self.refuse_manifest(lambda m: inp(m).append(inp(m)[0]))
        self.refuse_manifest(lambda m: inp(m).reverse())
        self.refuse_manifest(lambda m: inp(m)[0].update(text="something else."))
        self.refuse_manifest(lambda m: inp(m)[0].update(pos=inp(m)[0]["pos"] + 1))
        self.refuse_manifest(lambda m: inp(m)[0]["ids"].__setitem__(1, inp(m)[0]["ids"][2]))
        self.refuse_manifest(lambda m: inp(m)[1]["ids"].__setitem__(1, inp(m)[1]["ids"][2]))
        self.refuse_manifest(lambda m: m.update(study="pilot"))
        self.refuse_manifest(lambda m: m.update(note="x"), reseal=False)

    def test_a_masked_sentence_with_another_ending_is_refused(self):
        def change(m):
            x = m["inputs"][1]
            self.assertEqual(x["arm"], "masked")
            x["ids"][x["pos"] + 1] = m["word_ids"]["dizzy"]
        self.refuse_manifest(change)

    def test_a_changed_opening_is_refused_even_if_masked_agrees(self):
        def change(m):
            for x in m["inputs"][:2]:            # the same sentence, visible and masked
                x["ids"][1] = m["word_ids"]["dizzy"]
        self.refuse_manifest(change)

    def test_refused_states(self):
        def put(value):
            def f(arrays, meta):
                arrays["token"][5, 1] = value
                meta["arrays_sha256"]["token"] = R.sha(arrays["token"])
            return f

        def altered(arrays, meta):
            arrays["token"][5, 1, 0] += 1

        def layer0(arrays, meta):
            arrays["token"][0, 0, 0] += 1e-3
            meta["arrays_sha256"]["token"] = R.sha(arrays["token"])

        def short(arrays, meta):
            arrays["token"] = arrays["token"][:-1]
            meta["arrays_sha256"]["token"] = R.sha(arrays["token"])

        def same_seed(arrays, meta):
            meta["identity"]["weights_sha256"] = self.metas["random_0"]["identity"]["weights_sha256"]

        for change in (put(0.0), put(np.nan), altered, layer0, short, same_seed, lambda a, m: "drop",
                       lambda a, m: m.update(manifest_sha256="0" * 64), lambda a, m: m.update(code_sha256={})):
            with self.assertRaises(ValueError):
                R.load_states(self.edited_folder("random_1", change), "frozen")
        with self.assertRaises(ValueError):
            R.load_states(self.dir["frozen"], "pilot")
        R.load_states(self.edited_folder("random_1", lambda a, m: None), "frozen")

    def test_tiny_models_never_pass_as_the_pinned_one(self):
        whos = {n: m["identity"] for n, m in self.metas.items()}
        with self.assertRaisesRegex(ValueError, "not the pinned model"):
            R.check_models(whos, tiny=False)

    def test_an_export_never_overwrites(self):
        with self.assertRaisesRegex(ValueError, "isn't empty"):
            R.export("pilot", self.dir["pilot"], tiny=True)

    def lock(self, **change):
        """A rehearsal lock, sealed again after the change. -> (published digest, path)"""
        body = {k: v for k, v in copy.deepcopy(self.rehearsal_lock).items() if k != "locked_sha256"} | change
        path = Path(tempfile.mkdtemp(dir=self.tmp.name)) / "lock.json"
        path.write_text(json.dumps({**body, "locked_sha256": R.sha(body)}))
        return R.sha(body), path

    def test_lock_needs_a_scored_pilot(self):
        t = Path(tempfile.mkdtemp(dir=self.tmp.name))
        with self.assertRaisesRegex(ValueError, "hasn't been scored"):
            R.make_lock(self.dir["pilot"], t / "none.json", rehearsal=True)
        rep = json.loads(self.report.read_text())
        rep["words"]["cool"]["sets"]["main"]["layers"]["visible"]["mean"][-1] += 1e-6
        (t / "changed.json").write_text(json.dumps(rep))
        with self.assertRaisesRegex(ValueError, "isn't the score"):
            R.make_lock(self.dir["pilot"], t / "changed.json", rehearsal=True)
        with self.assertRaisesRegex(ValueError, "rehearsal"):
            R.make_lock(self.dir["pilot"], self.report)
        with mock.patch.object(R, "code_sha", return_value={}), self.assertRaisesRegex(ValueError, "pilot again"):
            R.make_lock(self.dir["pilot"], self.report, rehearsal=True)

    def test_lock_binds_the_pilot(self):
        got = self.rehearsal_lock["pilot"]
        self.assertEqual(set(got["states_sha256"]), set(R.MODELS))
        self.assertEqual(got["report_sha256"], R.sha(json.loads(self.report.read_text())))

    def test_lock_must_be_the_published_one(self):
        digest, path = self.lock()
        R.read_lock(digest, path, rehearsal=True)
        for published in (None, "0" * 64):
            with self.assertRaisesRegex(ValueError, "published"):
                R.read_lock(published, path, rehearsal=True)
        with self.assertRaisesRegex(ValueError, "rehearsal"):
            R.read_lock(digest, path)
        for change in ({"code_sha256": {}}, {"freeze_locked_sha256": "0" * 64}):
            with self.assertRaisesRegex(ValueError, "changed after the lock"):
                R.read_lock(*self.lock(**change), rehearsal=True)

    def test_scoring_needs_the_locked_export(self):
        lock = self.rehearsal_lock
        metas = copy.deepcopy(self.metas)
        for m in metas.values():
            m["lock_sha256"] = lock["locked_sha256"]
        R.check_exported(lock, self.man, metas)
        for change in (lambda m: m.update(lock_sha256=None), lambda m: m.update(code_sha256={}),
                       lambda m: m["identity"].update(weights_sha256="0" * 64),
                       lambda m: m["identity"]["versions"].update(numpy="0")):
            other = copy.deepcopy(metas)
            change(other["random_2"])
            with self.assertRaises(ValueError):
                R.check_exported(lock, self.man, other)

    def test_another_grouping_of_the_same_rows_is_refused(self):
        real = R.frozen_study

        def regrouped():        # same rows, two literal endings trade families
            st = real()
            fams = st["words"]["cool"]["sets"]["broad_v1"]
            a, b = list(fams)[:2]
            (la, pa), (lb, pb) = fams[a][0], fams[b][0]
            fams[a], fams[b] = [(lb, pa)], [(la, pb)]
            return st

        def swapped_role():
            st = real()
            refs = st["words"]["sick"]["references"]
            refs["main"], refs["check"] = refs["check"], refs["main"]
            return st

        for study in (regrouped(), swapped_role()):
            self.assertEqual(study["rows"], self.study["rows"])
            with self.assertRaisesRegex(ValueError, "grouping"):
                R.check_manifest(study, self.man)
            man = {k: v for k, v in self.man.items() if k != "sha256"} | {"structure_sha256": R.structure_sha(study)}
            man["sha256"] = R.sha(man)
            R.check_manifest(study, man)        # consistent with itself, but not with the lock
            with self.assertRaisesRegex(ValueError, "grouping"):
                R.check_lock(self.rehearsal_lock, man, {})

    def test_studies_that_share_an_encoded_input_are_refused(self):
        a = json.loads((self.dir["pilot"] / "manifest.json").read_text())
        b = json.loads((self.dir["pilot"] / "frozen_manifest.json").read_text())
        R.check_overlap(a, b)
        b["inputs"][3]["ids"] = a["inputs"][7]["ids"]       # other text, same encoding
        with self.assertRaisesRegex(ValueError, "share"):
            R.check_overlap(a, b)


if __name__ == "__main__":
    unittest.main()
