# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Crossed-context evaluation sets (examples/masked_sense_mapping/crossed_v*.py):
design checks and complete blind reviews for every revision.

Usage (from repo root; numpy):
  python3 -m unittest tests.test_masked_sense_crossed -v
"""

from __future__ import annotations

import importlib
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HERE = ROOT / "examples" / "masked_sense_mapping"
sys.path.insert(0, str(HERE))

VERSIONS = (1, 2, 3, 4)


def load(name):
    with open(HERE / name) as f:
        return [json.loads(line) for line in f if line.strip()]


class Crossed(unittest.TestCase):
    def test_every_revision_passes_the_design_checks(self):
        for v in VERSIONS:
            X = importlib.import_module(f"crossed_v{v}")
            out = X.check()
            self.assertEqual((out["sentences"], out["families"]), (192, 48), v)
            self.assertEqual(len(X.pairs()), 96)
            q = X.quads()
            self.assertEqual(len(q), 192)
            self.assertEqual(sum(x.kind == "main" for x in q), 96)
            for x in q:
                self.assertEqual({x.query.word, x.positive.word, x.distractor.word}, {x.word})
                self.assertEqual(x.query.sense, x.positive.sense)
                self.assertNotEqual(x.query.sense, x.distractor.sense)
                self.assertEqual(x.query.topic, x.distractor.topic)
                self.assertNotEqual(x.query.topic, x.positive.topic)

    def test_revisions_have_distinct_family_ids(self):
        ids = [{s.family for s in importlib.import_module(f"crossed_v{v}").sentences()} for v in VERSIONS]
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                self.assertFalse(ids[i] & ids[j])

    def test_blind_reviews_cover_each_revision_exactly(self):
        for v in VERSIONS:
            texts = sorted(s.text for s in importlib.import_module(f"crossed_v{v}").sentences())
            self.assertEqual(sorted(r["text"] for r in load(f"crossed_review_v{v}_claude.jsonl")), texts, v)
            if v > 1:
                self.assertEqual(sorted(r["text"] for r in load(f"crossed_context_v{v}_claude.jsonl")), texts, v)


if __name__ == "__main__":
    unittest.main()


class CrossedFreeze(unittest.TestCase):
    def test_freeze_recomputes_from_the_reviews(self):
        import crossed_freeze as F
        stored = json.loads((HERE / "results" / "crossed_freeze_v4.json").read_text())
        self.assertEqual(F.freeze(), stored)
        self.assertEqual(stored["targets"]["sick"]["register_controlled"], "untestable")
        self.assertEqual(stored["targets"]["cool"]["register_controlled"], "testable")

    def test_gate_rules(self):
        import crossed_freeze as F
        import crossed_v4 as X
        fam = [s for s in X.sentences() if s.family == "cool/w01"]
        full = {s.text: {"reading": s.sense, "natural": "yes", "register": "casual"} for s in fam}
        ctx = lambda regs: {s.text: {"register": r} for s, r in zip(fam, regs)}  # noqa: E731
        st, _ = F.gate(fam, {"claude": (full, ctx(["casual"] * 4)), "gemini": (full, ctx(["casual"] * 4))})
        self.assertEqual(st["cool/w01"], "matched")
        st, _ = F.gate(fam, {"claude": (full, ctx(["casual"] * 4)), "gemini": (full, ctx(["neutral"] * 4))})
        self.assertEqual(st["cool/w01"], "disputed")
        st, _ = F.gate(fam, {"claude": (full, ctx(["casual"] * 3 + ["neutral"])), "gemini": (full, ctx(["casual"] * 4))})
        self.assertEqual(st["cool/w01"], "unmatched")
        bad = dict(full)
        bad[fam[0].text] = {"reading": fam[0].sense, "natural": "awkward", "register": "casual"}
        st, _ = F.gate(fam, {"claude": (bad, ctx(["casual"] * 4)), "gemini": (full, ctx(["casual"] * 4))})
        self.assertEqual(st["cool/w01"], "reading_fail")
        with self.assertRaises(ValueError):
            F.gate(fam, {"claude": (full, ctx(["casual"] * 4))})
        with self.assertRaises(ValueError):
            F.gate(fam, {"claude": (full, ctx(["casual"] * 4)), "gemini": (full, ctx(["loud"] * 4))})
        empty = {s.text: {} for s in fam}
        with self.assertRaises(ValueError):
            F.gate(fam, {"claude": (empty, ctx(["casual"] * 4)), "gemini": (full, ctx(["casual"] * 4))})
