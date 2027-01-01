# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""The shape-transfer test's run: the pinned plan, known answers on made-up states, and both stages end to end."""

import io
import json
import shutil
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

import numpy as np

try:
    import torch
except ImportError:
    torch = None

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples" / "sentence_shape_transfer"))

import shape_plan as P  # noqa: E402
import shape_pool as S  # noqa: E402
import shape_review as V  # noqa: E402
if torch is not None:
    import shape_run as T  # noqa: E402
    import shape_surface as F  # noqa: E402

HELD = ["equative restrictive", "question", "cleft", "perception", "complement"]


def setUpModule():
    """The readers' gate is slow and has its own tests, so it is asked once."""
    with redirect_stdout(io.StringIO()):
        got = V.panel(rehearsal=True)
    real = V.panel
    patch = mock.patch.object(V, "panel", lambda rehearsal=False: got if rehearsal else real())
    patch.start()
    unittest.addModuleCleanup(patch.stop)


class Plan(unittest.TestCase):
    def test_the_pinned_plan(self):
        p = P.check()
        self.assertEqual({k: v["sentences"] for k, v in p["stages"].items()},
                         {"develop": {"train": 1024, "select": 256, "develop": 256}, "held": {"held": 960, "hidden": 960}})
        self.assertEqual((p["stages"]["held"]["kinds"], len(p["fits"])), (HELD, 12))

    def test_a_changed_rule_is_refused(self):
        for name, value, why in (("LR", 0.01, "numbers"), ("HIGH", (9, 10, 11), "numbers"), ("RULES", {}, "rules")):
            with mock.patch.object(P, name, value), self.assertRaisesRegex(ValueError, why):
                P.check()

    def test_the_development_stage_holds_nothing_held_out(self):
        sents = P.sentences("develop", True)
        held = [p for p in S.load() if p.split == "held"]
        self.assertFalse({s.kind for s in sents} & set(HELD) or {s.verb for s in sents} & {p.verb for p in held})
        self.assertFalse({s.family for s in sents} & {p.sid for p in held})

    def test_no_real_run_before_the_review(self):
        self.assertFalse(V.REVIEWED)
        with redirect_stdout(io.StringIO()), self.assertRaisesRegex(SystemExit, "reviewed"):
            P.sentences("develop")


@unittest.skipIf(torch is None, "needs torch")
class KnownAnswers(unittest.TestCase):
    """Every rule on made-up states, with one seed, fewer sets and fewer epochs."""

    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        some = {p.sid for split, n in (("train", 16), ("select", 4), ("develop", 4), ("held", 24)) for p in [p for p in S.load() if p.split == split][:n]}
        cls.fit, cls.held = ([s for s in P.sentences(stage, True) if s.family in some] for stage in P.STAGES)

    def go(self, world):
        with mock.patch.object(P, "SEEDS", (0,)), tempfile.TemporaryDirectory() as w, \
                mock.patch.object(T, "text_only", lambda use: {"of": use}):
            H = T.made_up(self.fit, world, width=80)
            rows = {k: T.Rows(self.fit, H, k) for k in P.STAGES["develop"]}
            got = T.train(rows, w, "stamp", {"lr": 0.005, "limit": 40, "patience": 40}, lambda s: None)
            T.fix_roster(w, "stamp", got)
            G = T.made_up(self.held, world, width=80)
            new = {k: T.Rows(self.held, G, k) for k in P.STAGES["held"]}
            scores = {k: T.score(r, k, w, "stamp", got) for k, r in new.items()}
            return T.report(new["held"], "held", scores["held"], got, 200, "develop"), \
                T.hidden_report(new["held"], new["hidden"], scores["held"], scores["hidden"])

    def test_carried_over_by_the_high_layers_only(self):
        r, hidden = self.go("high")
        self.assertEqual((r["the rule"]["part 1"], r["the rule"]["part 2"]), (True, True))
        self.assertIn("both hold", T.outcome(r["the rule"]))
        self.assertAlmostEqual(r["the rule"]["low"], 0.5, delta=0.05)
        self.assertGreater(r["the rule"]["high, 95% interval"][1], 0.75)
        by = r["share right by layer"]
        self.assertEqual([by[a][0] for a in P.ARMS if a != "role"], [0.5] * 3)
        self.assertLess(by["only the asker in context"][9], 0.6)                         # the mark takes both states
        self.assertAlmostEqual(by["role"][4], by["role"][9], delta=0.06)
        self.assertEqual(set(r["beside the rule"]["without one kind"]), set(HELD))
        self.assertEqual(len(r["beside the rule"]["without one verb"]), 8)
        self.assertEqual({k: v["kinds"] for k, v in r["beside the rule"]["by who does it"].items()},
                         {"first and third": HELD[2:], "second and fourth": HELD[:2]})
        h = hidden["partner"]
        self.assertEqual({k: h[k]["hidden"][0] for k in T.MATCHED}, dict.fromkeys(T.MATCHED, 0.5))
        self.assertAlmostEqual((h["partner"]["hidden"][0] + h["other candidate"]["hidden"][0]) / 2, 0.5, places=4)
        self.assertGreater(h["a candidate"]["hidden"][9], 0.75)

    def test_carried_over_by_every_layer_or_by_none(self):
        for world, parts in (("everywhere", (False, True)), ("nowhere", (False, False))):
            r = self.go(world)[0]["the rule"]
            self.assertEqual((r["part 1"], r["part 2"]), parts, world)


@unittest.skipIf(torch is None, "needs torch")
class Pieces(unittest.TestCase):
    def test_the_questions(self):
        for s in P.sentences("held", True)[::97]:
            for x, right, wrong in F.asks(s):
                self.assertEqual(s.partner[x], right)
                self.assertEqual({right, wrong}, {y for y in range(4) if (y in s.doers) != (x in s.doers)})
            self.assertEqual(sorted(T.hidden_part(s, x) for x in range(4)) if s.hidden >= 0 else sorted(T.ROLES), sorted(T.ROLES))

    def test_the_weights_of_the_means(self):
        """Each set counts alike, and a missing sentence is refused."""
        sents = [s for s in P.sentences("held", True) if s.hidden < 0]
        kinds, sets = HELD, sorted({s.family for s in sents})
        v = np.array([[[kinds.index(s.kind) + 10 * sets.index(s.family) + x - 1.5 for x in range(4)] for s in sents]], dtype=float)
        np.testing.assert_allclose(T.cells(v, sents, kinds, sets)[..., 0], np.arange(5)[:, None] + 10 * np.arange(24))
        with self.assertRaisesRegex(ValueError, "missing"):
            T.cells(v[:, 1:], sents[1:], kinds, sets)
        with self.assertRaisesRegex(ValueError, "one half"):
            T.check_layer0(np.full((5, 24, 13), 0.5001), "x")

    def test_all_four_outcomes(self):
        g = np.random.default_rng(0).normal(size=(5, 24)) * .01
        said = []
        for low, high in ((.5, .8), (.8, .8), (.1, .45), (.5, .5)):
            c = np.full((5, 24, 13), 0.5)
            c[..., list(P.LOW)], c[..., list(P.HIGH)] = (low + g)[..., None], (high + g[::-1])[..., None]
            said.append(T.outcome(T.rule(c)).split(":")[0])
        self.assertEqual(said, ["both hold", "only part 2", "only part 1", "neither"])

    def test_surface_readouts_learn_their_own_shapes(self):
        simple, (strong, _), places = F.simple("develop"), F.strong("develop", seeds=1, steps=250), F.role_by_place("develop")
        fit = [k for k in simple if S.EVERY[k[0]].use == "fit"]
        self.assertEqual({simple[k] for k in fit}, {1.0})
        self.assertGreater(np.mean([strong[k] for k in fit]), 0.9)
        self.assertEqual({places["all four places"][k] for k in fit}, {1.0})
        self.assertEqual({k[0] for k in simple} & set(HELD), set())


@unittest.skipIf(torch is None, "needs torch")
class Run(unittest.TestCase):
    def go(self, *args):
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            return T.main(list(args))

    def test_both_stages_from_receipt_to_report(self):
        """Two epochs, so the scores mean nothing: every file, and every refusal."""
        small = T.made_up
        with tempfile.TemporaryDirectory() as d, mock.patch.object(T, "made_up", lambda s, w: small(s, w, width=80)), \
                mock.patch.object(T, "text_only", lambda use: {"of": use}):
            a = ("--made-up", "--limit", "2")
            dev = ("develop", *a, "--work", f"{d}/w1", "--states", f"{d}/S.npy")
            held = ("held", *a, "--work", f"{d}/w2", "--from", f"{d}/w1", "--developed", f"{d}/dev.json")
            self.assertEqual(self.go(*dev, "--out", f"{d}/dev.json"), 0)
            self.assertEqual(self.go(*held, "--out", f"{d}/held.json"), 0)
            one, two = (json.loads(Path(f"{d}/{n}.json").read_text()) for n in ("dev", "held"))
            self.assertEqual((one["kinds"], two["kinds"], len(one["fits"])), (["noun", "conditional"], HELD, 12))
            self.assertNotIn("outcome", one)
            self.assertEqual(two["without BERT"]["shapes of"], "develop")                # a rehearsal leaves the held shapes alone
            self.assertIn("shape_surface.py", " ".join(one["receipt"]["code_sha256"]))
            self.assertEqual(len(two["receipt"]["development_sha256"]), 64)
            with self.assertRaises(SystemExit):                                          # never written over
                self.go(*held, "--resume", "--out", f"{d}/held.json")
            with self.assertRaises(SystemExit):                                          # an old work folder needs --resume
                self.go(*held, "--out", f"{d}/b.json")
            again = tuple(f"{d}/w3" if x == f"{d}/w2" else x for x in held)
            other = json.loads(Path(f"{d}/dev.json").read_text())
            other["receipt"]["libraries"] = {"torch": "0"}
            Path(f"{d}/other.json").write_text(json.dumps(other))
            with self.assertRaisesRegex(ValueError, "another libraries"):
                self.go(*(f"{d}/other.json" if x == f"{d}/dev.json" else x for x in again), "--resume", "--out", f"{d}/b.json")
            fit = next(Path(f"{d}/w1").glob("partner*.fit.npz"))
            shutil.copy(next(Path(f"{d}/w1").glob("only_the_asker*.fit.npz")), fit)      # another readout in its place
            with self.assertRaisesRegex(ValueError, "not the one"):
                self.go(*again, "--resume", "--out", f"{d}/b.json")
            fit.unlink()
            with self.assertRaisesRegex(ValueError, "missing"):
                self.go(*again, "--resume", "--out", f"{d}/b.json")
            with self.assertRaisesRegex(ValueError, "after the roster"):
                self.go(*dev, "--resume", "--out", f"{d}/b.json")
            H = np.load(f"{d}/S.npy")
            H[0, 1, 1, 0] += 1
            np.save(f"{d}/S.npy", H)
            with self.assertRaisesRegex(ValueError, "changed"):
                self.go(*dev, "--resume", "--out", f"{d}/b.json")
            left = json.loads(Path(f"{d}/w1/incomplete.json").read_text())
            self.assertEqual((len(left["trained"]), left["roster"], len(left["scored"])), (11, True, 12))

    def test_what_is_refused_at_once(self):
        real = ("--receipt", "/none/r", "--states", "/none/s.npy", "--work", "/tmp/none_w", "--out", "/tmp/none_o")
        for args in (("develop", "--work", "x", "--out", "y"), ("develop", "--start"), ("develop", *real), ("held", *real),
                     ("held", *real, "--from", "x", "--developed", "y"), ("develop", *real, "--from", "x"),
                     ("develop", "--receipt", "r", "--states", "s.npy", "--limit", "3", "--start"),
                     ("held", "--made-up", "--work", "w", "--out", "o", "--from", "x"),
                     ("develop", "--made-up", "--tiny", "--work", "w", "--out", "o")):
            with self.assertRaises(SystemExit):
                self.go(*args)

    def test_states_are_looked_at_again(self):
        H = np.ones((2, 4, P.LAYERS, 4), dtype=np.float32)
        seqs, at = [[1, 7, 8, 9, 10, 2]] * 2, [[1, 2, 3, 4]] * 2
        self.assertEqual(T.check_states(H, seqs, at, 4), {"states": 8, "different at layer 0": 4})
        for bad, why in ((H.astype(np.float64), "type"), (H[:1], "shape")):
            with self.assertRaisesRegex(ValueError, why):
                T.check_states(bad, seqs, at, 4)
        H[1, 2, 0, 0] += 1e-6
        with self.assertRaisesRegex(ValueError, "layer 0"):
            T.check_states(H, seqs, at, 4)

    def test_a_random_bert_reads_every_input(self):
        """The tokenizer agrees with the word pieces, [MASK] included, and the states are those of the four people."""
        try:
            model, tok, _ = T.R.random_model(False)
        except ImportError:
            self.skipTest("needs transformers")
        sents = P.sentences("held", True)[::41]
        seqs, at = P.inputs(sents, lambda t: tok(t, add_special_tokens=False)["input_ids"])
        self.assertTrue(any(s.hidden >= 0 for s in sents))
        H, _ = T.R.states(model, seqs, at, batch=16)
        T.check_states(H, seqs, at, 32)
        for i in (0, len(sents) - 1):
            self.assertEqual(tuple(tok.convert_ids_to_tokens([seqs[i][p] for p in at[i]])), sents[i].people)


if __name__ == "__main__":
    unittest.main()
