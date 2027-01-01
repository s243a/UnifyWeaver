# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""The word-pair pilot's run: the pinned plan, the readouts, and a small run with known answers."""

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import numpy as np

try:
    import torch
except ImportError:
    torch = None

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples" / "word_pair_depth"))

import pair_plan as P  # noqa: E402
import pair_pool as Q  # noqa: E402
if torch is not None:
    import pair_run as R  # noqa: E402


class Plan(unittest.TestCase):
    def test_the_pinned_plan(self):
        p = P.check()
        self.assertEqual(p["sentences"], {"train": 3744, "select": 768, "score": 3600})
        self.assertEqual(len(p["fits"]), 54)

    def test_a_changed_rule_is_refused(self):
        real, P.LR = P.LR, 0.01
        try:
            with self.assertRaisesRegex(ValueError, "numbers"):
                P.check()
        finally:
            P.LR = real

    def test_a_tokenizer_that_differs_is_refused(self):
        with self.assertRaisesRegex(ValueError, "differently"):
            P.inputs(P.sentences()[:3], lambda text: [1])

    def test_the_sizes_of_the_written_plan(self):
        self.assertEqual([round(P.sd_multiplier(n), 2) for n in (13, 16)], [1.24, 1.21])
        self.assertEqual([P.families_needed(sd / P.sd_multiplier(16), 16)["families"] for sd in (0.05, 0.10, 0.15, 0.20)],
                         [43, 43, 95, 169])

    def test_the_rule_for_the_setting(self):
        self.assertEqual(P.pick_setting({"near": (0.7, 0.95), "far": (0.7, 0.78), "weak": (0.7, 0.75)})["setting"], "weak")
        self.assertEqual(P.pick_setting({"near": (0.7, 0.65), "far": (0.7, 0.75), "weak": (0.8, 0.95)})["setting"], "near")
        self.assertEqual(P.pick_setting({t: (0.55, 0.60) for t in Q.SETTINGS}),
                         {"setting": "near", "part 2": "exploratory", "qualify": []})


@unittest.skipIf(torch is None, "needs torch")
class Readouts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        fams = {}
        for s in P.sentences():                                       # a few whole families of every split
            fams.setdefault(s.split, {}).setdefault(s.family, []).append(s)
        some = [f for sp, n in (("train", 14), ("select", 3), ("score", 4)) for f in list(fams[sp])[:n]]
        cls.sents = [s for v in fams.values() for f in some for s in v.get(f, ())]
        cls.H = R.made_up(cls.sents, layers=4, width=80)
        cls.data = R.Data(cls.sents, cls.H, {"lr": 0.01, "limit": 60, "patience": 10})

    def fit(self, a, seed=0, setting="near"):
        d = self.data
        return R.fit(P.ARMS[a], seed, d.rows(setting, "train"), d.rows(setting, "select"), d.scale(setting), len(d.words), **d.settings)

    def score(self, a, prm, setting="near"):
        rows, arm = self.data.rows(setting, "score"), P.ARMS[a]
        return R.credit(R.margins(arm, prm, R.prepare(arm, rows, self.data.scale(setting)), rows)), rows

    def test_the_questions_are_the_pools(self):
        rows = self.data.rows("near", "score")
        for i, s in enumerate(rows.sents):
            want = {(x, c[k], c[1 - k]) for x, c, k in Q.queries(s)}
            got = {(x, int(rows.right[i, x]), int(rows.wrong[i, x])) for x in range(4)}
            self.assertEqual(got, want)                               # both orders of the candidates are one question here

    def test_known_answers(self):
        got = {a: self.score(a, self.fit(a)[1]["own"])[0].mean(1).numpy() for a in P.ARMS}
        self.assertGreater(got["partner"][3], 0.85)
        self.assertGreater(got["sense"][1], 0.75)
        self.assertGreater(got["role"][1], 0.85)
        for a in ("only the asker in context", "only the candidates in context"):       # the mark needs both words
            self.assertTrue(np.all(np.abs(got[a] - 0.5) < 0.08), (a, got[a]))
        for a in ("partner", "partner rank 64", "sense"):
            self.assertEqual(got[a][0], 0.5)

    def test_layer_0_is_one_half_in_every_family_and_part(self):
        for a in ("partner", "sense"):
            m, rows = self.score(a, self.fit(a)[1]["own"])
            v = m.view(len(m), len(rows.sents), -1).mean(-1).numpy()
            for frames in P.PARTS.values():
                R.check_layer0(R.by_family(rows.sents, v, frames), a)
        with self.assertRaisesRegex(ValueError, "one half"):
            R.check_layer0(np.array([[0.5, 1.0], [0.51, 1.0]]), "made up")

    def test_a_layer_does_not_depend_on_the_others(self):
        whole = self.fit("partner")
        d = R.Data(self.sents, self.H[:, :, [0, 3]], self.data.settings)
        part = R.fit(P.ARMS["partner"], 0, d.rows("near", "train"), d.rows("near", "select"), d.scale("near"), len(d.words), **d.settings)
        self.assertEqual(whole[0]["epochs"][3], part[0]["epochs"][1])
        self.assertTrue(torch.allclose(whole[1]["own"]["ask"][3], part[1]["own"]["ask"][1], atol=1e-4))

    def test_only_training_families_are_fitted(self):
        d = self.data
        with self.assertRaisesRegex(ValueError, "no other"):
            R.fit(P.ARMS["role"], 0, d.rows("near", "score"), d.rows("near", "select"), d.scale("near"), len(d.words))
        with self.assertRaisesRegex(ValueError, "training families only"):
            R.Scale(d.rows("near", "select"))
        with self.assertRaisesRegex(ValueError, "not every planned readout"):
            R.score_all(d, "/none", "x", {})

    def test_the_temperature(self):
        m = torch.tensor([[1.0, 2.0, -1.0, 3.0], [0.0, 0.0, 0.0, 0.0]])
        t = R.temperature(m)
        loss = lambda f: float(torch.nn.functional.softplus(-m[0].double() * f).mean())  # noqa: E731
        self.assertLess(loss(t[0]), min(loss(t[0] * 1.05), loss(t[0] / 1.05)))

    def test_frames_weigh_alike(self):
        rows = self.data.rows("near", "score").sents
        v = np.array([[1.0 if s.frame == Q.KNOWN[0] else 0.0 for s in rows]])
        self.assertTrue(np.allclose(R.by_family(rows, v, Q.KNOWN), 0.25))

    def test_baselines_without_bert(self):
        got = R.surface()
        self.assertEqual({got[f] for f in Q.KNOWN}, {1.0})
        self.assertEqual({v for v in got.values()}, {1.0})            # the finding the plan names: new shapes too
        role = R.role_by_place()
        self.assertEqual({role["all four places"][f] for f in P.PARTS["new shape"]}, {0.5})


@unittest.skipIf(torch is None, "needs torch")
class Run(unittest.TestCase):
    def go(self, *args):
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            return R.main(list(args))

    def test_from_receipt_to_report(self):
        """The whole made-up run with two epochs: every file, every refusal, no meaning in the scores."""
        with tempfile.TemporaryDirectory() as d:
            real, R.made_up = R.made_up, lambda sents: real(sents, width=80)
            try:
                w = Path(d) / "work"
                a = ("--made-up", "--limit", "2", "--work", str(w), "--states", f"{d}/S.npy")
                more = (*a, "--resume", "--out", f"{d}/b.json")
                self.assertEqual(self.go(*a, "--out", f"{d}/out.json"), 0)
                r = json.loads(Path(f"{d}/out.json").read_text())
                self.assertEqual((len(r["fits"]), r["rehearsal"], set(r["by setting"])), (54, True, set(Q.SETTINGS)))
                self.assertEqual(r["by setting"]["near"]["families"], 15)
                self.assertEqual(r["states"]["states"], 5 * 8112)
                self.assertIn("pair_plan", " ".join(r["receipt"]["code_sha256"]))
                self.assertEqual(r["receipt"]["bounds"], R.BOUNDS)
                with self.assertRaises(SystemExit):                   # a report is never written over
                    self.go(*a, "--resume", "--out", f"{d}/out.json")
                with self.assertRaises(SystemExit):                   # and an old work folder needs --resume
                    self.go(*a, "--out", f"{d}/b.json")
                with self.assertRaisesRegex(ValueError, "not the run"):
                    self.go(*("3" if x == "2" else x for x in more))
                next(w.glob("*.fit.npz")).unlink()
                with self.assertRaisesRegex(ValueError, "after the roster"):
                    self.go(*more)
                H = np.load(f"{d}/S.npy")
                H[0, 0, 1, 0] += 1
                np.save(f"{d}/S.npy", H)
                with self.assertRaisesRegex(ValueError, "changed"):
                    self.go(*more)
                left = json.loads((w / "incomplete1.json").read_text())
                self.assertEqual((len(left["trained"]), left["roster"], len(left["scored"])), (53, True, 54))
            finally:
                R.made_up = real

    def test_the_bounds(self):
        with self.assertRaisesRegex(R.Stopped, "memory_gb"):
            R.Guard(True, {**R.BOUNDS, "memory_gb": 0.0})()
        late = R.Guard(True)
        late.t0 -= 60 * (R.BOUNDS["minutes"] + 1)
        with self.assertRaisesRegex(R.Stopped, "minutes"):
            late("fit")
        real, R.BOUNDS["free_memory_gb"] = R.BOUNDS["free_memory_gb"], 1e9
        try:
            with self.assertRaisesRegex(R.Stopped, "free_memory_gb"):
                R.before_start(".", True)
            self.assertGreater(R.before_start(".", False)["free_memory_gb"], 0)
        finally:
            R.BOUNDS["free_memory_gb"] = real

    def test_states_are_looked_at_again(self):
        H = np.ones((2, 5, P.LAYERS, 4), dtype=np.float32)
        seqs, at = [[1, 7, 8, 9, 10, 11, 2]] * 2, [[1, 2, 3, 4, 5]] * 2
        self.assertEqual(R.check_states(H, seqs, at, 4), {"states": 10, "different at layer 0": 5})
        for bad, why in ((H.astype(np.float64), "type"), (H[:1], "shape")):
            with self.assertRaisesRegex(ValueError, why):
                R.check_states(bad, seqs, at, 4)
        off = H.copy()
        off[1, 2, 0, 0] += 1e-6
        with self.assertRaisesRegex(ValueError, "layer 0"):
            R.check_states(off, seqs, at, 4)
        off = H.copy()
        off[1, 2, 5, 0] = np.nan
        with self.assertRaises(ValueError):
            R.check_states(off, seqs, at, 4)

    def test_the_real_run_needs_its_receipt(self):
        for args in (("--work", "x", "--out", "y"), ("--start",), ("--receipt", "/none/r", "--states", "/none/s.npy", "--work", "/tmp/none_w", "--out", "/tmp/none_o"),
                     ("--receipt", "r", "--states", "s.npy", "--limit", "3", "--start"),
                     ("--made-up", "--tiny", "--work", "w", "--out", "o")):
            with self.assertRaises(SystemExit):
                self.go(*args)


@unittest.skipIf(torch is None, "needs torch")
class TinyBert(unittest.TestCase):
    def test_states_from_a_random_bert(self):
        try:
            full, tok = R.Pr.tiny(None, layers=2)
        except ImportError:
            self.skipTest("needs transformers")
        sents = P.sentences()[::97]
        seqs, at = P.inputs(sents, lambda t: tok(t, add_special_tokens=False)["input_ids"])
        H, worst = R.states(full.base_model, seqs, at, batch=16)
        self.assertEqual(H.shape, (len(sents), 5, 3, 32))
        self.assertLess(worst, 1e-5)
        i = 5                                                         # one sentence alone gives the same states
        with torch.no_grad():
            hs = full.base_model(input_ids=torch.tensor([seqs[i]]), output_hidden_states=True).hidden_states
        for k, p in enumerate(at[i]):
            self.assertEqual(tok.convert_ids_to_tokens(seqs[i][p]), sents[i].words[(sents[i].target, *sents[i].at)[k]])
            np.testing.assert_allclose(H[i, k, 2], hs[2][0, p].numpy(), atol=1e-5)


if __name__ == "__main__":
    unittest.main()
