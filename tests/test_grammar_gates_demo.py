# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""What examples/grammar_rule_gates/README.md says the demo shows."""

from __future__ import annotations

import json
import shutil
import sys
import unittest
from pathlib import Path

DEMO = Path(__file__).resolve().parents[1] / "examples" / "grammar_rule_gates"
sys.path.insert(0, str(DEMO))

try:
    import torch
except ImportError:
    torch = None


@unittest.skipUnless(torch is not None and shutil.which("swipl"), "needs torch and swipl")
class DemoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        import demo

        cls.demo, cls.saved = demo, json.loads((DEMO / "results.json").read_text())

    def assertClose(self, got, want, places: int = 2) -> None:
        if isinstance(want, dict):
            self.assertEqual(set(got), set(want))
            for key in want:
                self.assertClose(got[key], want[key], places)
        else:
            self.assertAlmostEqual(got, want, places=places)

    def test_types_carry_over_to_new_nouns(self) -> None:
        self.assertFalse(set(self.demo.SEEN) & set(self.demo.NEW))
        got = self.demo.new_nouns()
        self.assertEqual(got["with_types"]["correct"], 1)
        self.assertEqual(got["without_types"]["correct"], 0.6)
        for which in ("trust_when_right", "trust_when_wrong"):
            self.assertAlmostEqual(got["without_types"][which], 0.4, places=3)
        self.assertClose(got, self.saved["new_nouns"])

    def test_unseen_rules_inherit(self) -> None:
        got = self.demo.inheritance()
        passive, purpose = ([got[how][rule] for how in ("none", "soft", "hard")] for rule in ("passive", "motion_purpose"))
        self.assertAlmostEqual(passive[0], 0.5)
        self.assertAlmostEqual(purpose[0], 0.5)
        self.assertTrue(passive[0] < passive[1] < passive[2] < got["hard"]["transitive"])
        self.assertTrue(purpose[0] > purpose[1] > purpose[2] > got["hard"]["motion"])
        self.assertClose(got, self.saved["inheritance"])

    def test_training_is_checked(self) -> None:
        grammar = self.demo.GateGrammar("[nested(true)]")
        self.demo.check_training(grammar, ["the cat chased the dog"], ("passive",))
        for texts, unseen in ((["the cat was chased by the dog"], ("passive",)), (["the cat chased"], ()),
                              (["the dog went to the cat that went to the store to buy some milk"], ())):
            with self.assertRaises(ValueError):
                self.demo.check_training(grammar, texts, unseen)

    def test_words_foresee_the_place(self) -> None:
        got = self.demo.basis_and_link()
        for key in ("learned_from", "asked"):
            self.assertEqual(got[key], self.saved["basis_and_link"][key])
        for key in ("share_of_variation", "foreseen_on_new_sentences"):
            self.assertEqual(len(got[key]), 3)
            self.assertEqual(len(self.saved["basis_and_link"][key]), 3)
            for a, b in zip(got[key], self.saved["basis_and_link"][key]):
                self.assertAlmostEqual(a, b, places=2)


if __name__ == "__main__":
    unittest.main()
