# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""The word-pair readouts read from disk in chunks: the same numbers as with everything in memory."""

import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

try:
    import torch
except ImportError:
    torch = None

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples" / "word_pair_depth"))

import pair_plan as P  # noqa: E402
if torch is not None:
    import pair_chunks as C  # noqa: E402
    import pair_run as R  # noqa: E402


@unittest.skipIf(torch is None, "needs torch")
class Chunks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        fams = {}
        for s in P.sentences():
            if s.setting == "near":
                fams.setdefault(s.split, {}).setdefault(s.family, []).append(s)
        sents = [s for sp, n in (("train", 14), ("select", 3)) for f in list(fams[sp])[:n] for s in fams[sp][f]]
        H = R.made_up(sents, layers=3, width=80)
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        np.save(f"{cls.tmp.name}/H.npy", H)
        disk = np.load(f"{cls.tmp.name}/H.npy", mmap_mode="r")
        cls.words = sorted({s.words[s.target] for s in sents if s.split == "train"})
        cls.old = [R.Rows(sents, H, "near", (k,), cls.words) for k in ("train", "select")]
        cls.new = [C.Lazy(sents, disk, "near", (k,), cls.words) for k in ("train", "select")]
        cls.scale = R.Scale(cls.old[0]), C.LazyScale(cls.new[0], 50)

    def both(self, a, size):
        kw = {"lr": 0.01, "limit": 25, "patience": 5}
        return (R.fit(P.ARMS[a], 0, *self.old, self.scale[0], len(self.words), **kw),
                C.fit(P.ARMS[a], 0, *self.new, self.scale[1], len(self.words), size=size, **kw))

    def same(self, one, two):
        for k in ("epochs", "last_epoch", "one_epoch", "settled"):
            self.assertEqual(one[0][k], two[0][k])
        np.testing.assert_allclose(one[0]["selection_loss"], two[0]["selection_loss"], atol=2e-5)
        for which, ws in one[1].items():
            for k, w in ws.items():
                np.testing.assert_allclose(w.numpy(), two[1][which][k].numpy(), atol=2e-4)

    def test_the_scale(self):
        for k, pair in self.scale[0].stats.items():
            for a, b in zip(pair, self.scale[1].stats[k]):
                np.testing.assert_allclose(a.numpy(), b.numpy(), atol=1e-5)

    def test_every_arm_trains_the_same(self):
        for a in P.ARMS:
            with self.subTest(a):
                self.same(*self.both(a, 37))                                             # the last chunk is a short one

    def test_margins(self):
        arm, (_, prm) = P.ARMS["partner"], self.both("partner", 64)[0]
        whole = R.margins(arm, prm["own"], R.prepare(arm, self.old[1], self.scale[0]), self.old[1])
        np.testing.assert_allclose(whole.numpy(), C.margins(arm, prm["own"], self.new[1], self.scale[1], size=7).numpy(), atol=1e-4)

    def test_a_card_that_is_full(self):
        """No room for more than 40 sentences: the step begins again with half the chunk, and nothing counts twice."""
        real = C.Lazy.part

        def part(rows, a, b, device):
            if b - a > 40 and a:                                                          # the first chunk fitted
                raise torch.cuda.OutOfMemoryError("no room")
            return real(rows, a, b, device)
        with mock.patch.object(C.Lazy, "part", part):
            one, two = self.both("partner", 128)
        self.assertEqual(two[0]["chunk"], 32)
        self.same(one, two)

    def test_training_families_only(self):
        with self.assertRaisesRegex(ValueError, "training families"):
            C.LazyScale(self.new[1], 50)
        with self.assertRaisesRegex(ValueError, "no other"):
            C.fit(P.ARMS["role"], 0, self.new[1], self.new[0], self.scale[1], len(self.words))


if __name__ == "__main__":
    unittest.main()
