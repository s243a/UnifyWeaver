# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Last-layer check of the visible-word sense test (layer_guess.py): made-up states
where the right reading is known, the word-guess head, and what is refused. Tiny
random BERTs only, no download.

Usage (from repo root; numpy, torch, transformers):
  python3 -m unittest tests.test_visible_word_guess -v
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

try:
    import torch
    import transformers
except ImportError:
    raise unittest.SkipTest("needs torch and transformers")

import layer_guess as G  # noqa: E402
import sense_run as R  # noqa: E402
import sense_score as S  # noqa: E402

LAYERS, DIM, N = 3, 12, 24
WORDS = ["w", "main-literal", "main-praise", "check-literal", "check-praise"]


class Tok:
    def convert_ids_to_tokens(self, ids):
        return [f"t{i}" for i in ids]


def toy(guess, seed=0):
    """N families. Dimensions 0 to 4 are the output words, 5 and 6 the directions of
    the reference states. At the last layer the masked state of family f moves by
    a[f] along the reference, and by guess(a)[f] along its output word."""
    rng = np.random.default_rng(seed)
    fams = {f"f{i}": [(f"f{i}/literal", f"f{i}/praise")] for i in range(N)}
    refs = {role: {s: (f"{role}-{s}", [f"{role}/{s}/{k}" for k in range(2)]) for s in ("literal", "praise")}
            for role in ("main", "check")}
    keys = [(i, arm) for prs in fams.values() for p in prs for i in p for arm in S.ARMS]
    keys += [(i, "visible") for role in refs.values() for _, ids in role.values() for i in ids]
    a = rng.uniform(0.5, 3.0, N)
    b = guess(a, rng)
    H = 0.02 * rng.standard_normal((len(keys), LAYERS, DIM)).astype(np.float32)
    H[..., 11] += 4.0
    for n, (i, arm) in enumerate(keys):
        praise = "praise" in i
        if i.startswith(("main", "check")):
            H[n, :, 5 + praise] += 5
        elif arm == "masked":
            f = int(i.split("/")[0][1:])
            H[n, -2, 5 + praise] += 0.4
            H[n, -1, 5 + praise] += a[f]
            H[n, -1, [1 + praise, 3 + praise]] += b[f]
    study = {"words": {"w": {"sets": {"main": fams}, "references": refs}}}
    man = {"inputs": [{"id": i, "arm": arm} for i, arm in keys], "word_ids": {w: k for k, w in enumerate(WORDS)}}
    return study, man, H


def read_toy(guess, **kw):
    study, man, H = toy(guess)
    return G.score(study, man, H, torch.nn.Identity(), Tok(), **{"min_groups": 16, "draws": 400, "seed": 3, **kw})["w"]


class Reading(unittest.TestCase):
    def test_guess_drives_the_step(self):
        got = read_toy(lambda a, rng: a)["layers"]["main"]
        self.assertTrue(got["reading"].startswith("fits"), got["reading"])
        self.assertGreater(got["tracks"]["low"], 0.9)
        self.assertLess(got["layer_before_tracks"]["mean"], 0.6)    # the same pull in every family there

    def test_guess_unrelated_to_the_step(self):
        got = read_toy(lambda a, rng: rng.permutation(a))["layers"]["main"]
        self.assertGreater(got["guess"]["masked"]["low"][-1], 0)
        self.assertTrue(got["reading"].startswith("open"), got["reading"])

    def test_no_guess(self):
        got = read_toy(lambda a, rng: 0 * a)["layers"]["main"]
        self.assertGreater(got["step"]["low"], 0)
        self.assertTrue(got["reading"].startswith("does not fit"), got["reading"])

    def test_every_branch(self):
        up, flat = {"low": 0.1}, {"low": -0.1}
        for args, want in (((up, up, up, 15), "too few"), ((flat, up, up, 16), "no step"),
                           ((up, flat, up, 16), "does not fit"), ((up, up, flat, 16), "open"),
                           ((up, up, up, 16), "fits"), (({"low": 0.0}, up, up, 16), "no step")):
            self.assertTrue(G.read(*args, 16).startswith(want), args)

    def test_guess_shift_by_hand(self):
        # The identity head: guess shift = 2 b, whatever the other words do.
        study, man, H = toy(lambda a, rng: a)
        got = read_toy(lambda a, rng: a)
        k = [(x["id"], x["arm"]) for x in man["inputs"]]
        lit, praise = H[k.index(("f4/literal", "masked")), -1], H[k.index(("f4/praise", "masked")), -1]
        want = (lit[1] - lit[2]) - (praise[1] - praise[2])
        self.assertAlmostEqual(got["layers"]["main"]["by_family"]["f4"]["guess"], want, places=5)

    def test_cosines_are_the_runners(self):
        study, man, H = toy(lambda a, rng: a)
        index = {(x["id"], x["arm"]): n for n, x in enumerate(man["inputs"])}
        w = study["words"]["w"]
        want = S.score(study, {"trained": {"token": H, "pooled": H}, "random_0": {"token": H, "pooled": H}}, index,
                       layer=2, draws=400, seed=3, min_groups=16, decision=False)["w"]["sets"]["main"]
        got = read_toy(lambda a, rng: a)["layers"]
        for arm in S.ARMS:
            self.assertEqual(got["main"]["cosine"][arm], want["layers"][arm])
            self.assertEqual(got["check"]["cosine"][arm], want["check_references"][arm])
        self.assertEqual(len(w["sets"]["main"]), N)

    def test_step_is_the_masked_jump_at_the_last_layer(self):
        got = read_toy(lambda a, rng: a)["layers"]["main"]
        m = got["cosine"]["masked"]["mean"]
        self.assertGreater(m[-2], 0.05)
        self.assertAlmostEqual(got["step"]["mean"], m[-1] - m[-2], places=12)

    def test_correlation(self):
        rng = np.random.default_rng(0)
        x, y = rng.standard_normal((2, 30))
        W = S.weights(30, 50, 1)
        self.assertAlmostEqual(G.correlation(x, y, W)["mean"], np.corrcoef(x, y)[0, 1], places=12)
        self.assertAlmostEqual(G.correlation(x, -2 * x, W)["high"], -1, places=9)
        with self.assertRaisesRegex(ValueError, "spread"):
            G.correlation(x, 0 * x, W)

    def test_overlap_and_top_words(self):
        got = read_toy(lambda a, rng: a)
        for arm in S.ARMS:
            same = got["same_guess_as_last_layer"][arm]
            self.assertAlmostEqual(same[-1], 1, places=9)
            self.assertTrue(all(0 <= v <= 1 + 1e-9 for v in same))
        for side, mine, other in (("literal", "t1", "t2"), ("praise", "t2", "t1")):
            p = dict(map(tuple, got["top_guesses"][side]))
            self.assertGreater(p[mine], 2 * p.get(other, 0))


class Head(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls.tmp.name)
        R.export("frozen", cls.dir / "states", tiny=True)
        _, cls.man, cls.models, cls.metas = R.load_states(cls.dir / "states", "frozen")
        cls.who = cls.metas["trained"]["identity"]

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def full(self):
        base, _, _ = R.load_model("trained", R.tiny_texts())
        torch.manual_seed(7)
        full = transformers.BertForMaskedLM(base.config)
        full.bert.load_state_dict({k: v for k, v in base.state_dict().items() if not k.startswith("pooler.")})
        return full.eval(), base

    def test_saved_states_give_the_models_own_guess(self):
        head, _, _ = G.load_head(self.who, tiny=True)
        full, _ = self.full()
        H = self.models["trained"]["token"]
        for n in (0, 1, 200):
            x = self.man["inputs"][n]
            with torch.no_grad():
                want = full(torch.tensor([x["ids"]])).logits[0, x["pos"]].double().softmax(-1).numpy()
            np.testing.assert_allclose(G.read_out(head, H, [n], [5])[2][0], want, atol=1e-6)

    def test_another_encoder_is_refused(self):
        full, base = self.full()
        G.check_head(full, base)
        with torch.no_grad():
            full.bert.encoder.layer[0].output.dense.bias[0] += 1
        with self.assertRaisesRegex(ValueError, "encoder"):
            G.check_head(full, base)
        with self.assertRaisesRegex(ValueError, "made the states"):
            G.load_head(dict(self.who, weights_sha256="0" * 64), tiny=True)

    def test_untied_output_words_are_refused(self):
        full, base = self.full()
        full.cls.predictions.decoder.weight = torch.nn.Parameter(full.cls.predictions.decoder.weight + 1)
        with self.assertRaisesRegex(ValueError, "output words"):
            G.check_head(full, base)

    def test_loads_a_checkpoint_laid_out_like_the_real_one(self):
        """bert-base-uncased has the old LayerNorm names and no separate output matrix."""
        from safetensors.torch import load_file, save_file
        _, tok = R.tiny_bert(R.tiny_texts(), 0)
        torch.manual_seed(5)
        full = transformers.BertForPreTraining(transformers.BertConfig(
            vocab_size=len(tok), hidden_size=16, num_hidden_layers=2, num_attention_heads=2, intermediate_size=32,
            max_position_embeddings=64))
        path = self.dir / "checkpoint"
        full.save_pretrained(path)
        tok.save_pretrained(path)
        old = {k.replace("LayerNorm.weight", "LayerNorm.gamma").replace("LayerNorm.bias", "LayerNorm.beta"): v
               for k, v in load_file(path / "model.safetensors").items() if ".decoder." not in k}
        self.assertIn("cls.predictions.bias", old)
        save_file(old, path / "model.safetensors", metadata={"format": "pt"})
        with mock.patch.object(R, "MODEL", str(path)):
            who = R.load_model("trained")[2]
            head, _, _ = G.load_head(who)
            x = torch.randn(3, 16)
            with torch.no_grad():
                torch.testing.assert_close(head(x), full.cls.predictions(x))
            del old["cls.predictions.transform.dense.weight"]
            save_file(old, path / "model.safetensors", metadata={"format": "pt"})
            with self.assertRaisesRegex(ValueError, "fill the head"):
                G.load_head(who)

    def test_rehearsal_end_to_end(self):
        out = self.dir / "guess.json"
        with mock.patch("builtins.print"):
            G.main(["--study", "frozen", "--states", str(self.dir / "states"), "--out", str(out)])
        rep = json.loads(out.read_text())
        self.assertEqual(rep["kind"], "rehearsal")
        self.assertEqual({w: v["families"] for w, v in rep["words"].items()}, {"cool": 21, "sick": 27})
        for v in rep["words"].values():
            for role in v["layers"].values():       # one word, one position: no shift before the first layer
                for arm in S.ARMS:
                    self.assertEqual(role["cosine"][arm]["mean"][0], 0)
                    self.assertAlmostEqual(role["guess"][arm]["mean"][0], 0, places=9)
        with self.assertRaises(SystemExit):
            G.main(["--study", "frozen", "--states", str(self.dir / "states"), "--out", str(out)])

    def test_only_the_published_states(self):
        metas = copy.deepcopy(self.metas)
        for m in metas.values():
            m["tiny"] = False
        with mock.patch.object(R, "load_states", return_value=(R.frozen_study(), self.man, self.models, metas)):
            with self.assertRaisesRegex(ValueError, "published lock"):
                G.run("frozen", "x", "0" * 64)
            with mock.patch.object(R, "check_exported"), mock.patch.object(R, "read_lock"), \
                    self.assertRaisesRegex(ValueError, "behind the published result"):
                G.run("frozen", "x")

    def test_the_lock_still_holds(self):
        lock = json.loads(R.LOCK.read_text())
        R.read_lock(lock["locked_sha256"])
        self.assertNotIn("visible_word_sense/layer_guess.py", lock["code_sha256"])


if __name__ == "__main__":
    unittest.main()
