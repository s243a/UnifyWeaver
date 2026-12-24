# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Fresh corpus for the masked-context sense mapping (``corpus_v2.py``).

Checks the corpus design and the blind review bookkeeping, no model needed:
one target occurrence and no other inventory word per sentence, every
sentence reviewed, whole-family eligibility, a family split that keeps
cue-swapped pairs together, and the primary cells' surviving support.

Usage (from repo root; numpy):
  python3 -m unittest tests.test_masked_sense_corpus_v2 -v
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HERE = ROOT / "examples" / "masked_sense_mapping"
sys.path.insert(0, str(HERE))

import corpus_v2 as C  # noqa: E402
import splits as S  # noqa: E402


class CorpusV2(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.items = C.build_corpus()
        cls.review = C.load_review(HERE / "review_v1.jsonl")

    def test_design(self):
        self.assertTrue(C.check(self.items))
        for w in C.PRIMARY_WORDS + C.COLD_DONORS + C.EXPLORATORY_WORDS + C.POS_CONTROLS:
            self.assertEqual(len(C.INVENTORY[w]), 2)
        for w, s in C.RARE_TARGETS:
            self.assertIn(s, [x for x, _ in C.INVENTORY[w]])
        # every anchored concept has at least two donor words besides the rare targets
        for concept in ("praise", "cold_temp"):
            donors = {w for w, rows in C.INVENTORY.items() for s, c in rows
                      if c == concept and (w, s) not in C.RARE_TARGETS}
            self.assertGreaterEqual(len(donors), 2, concept)
        self.assertEqual(set(C.REVIEW_GLOSS), set(C.INVENTORY))
        for w in C.INVENTORY:
            self.assertEqual(set(C.REVIEW_GLOSS[w]), {s for s, _ in C.INVENTORY[w]})

    def test_every_sentence_reviewed_blind(self):
        texts = {it.text for it in self.items} | {a["text"] for a in C.build_ambiguous()}
        self.assertEqual(texts, set(self.review))
        for r in self.review.values():
            self.assertIn(r["natural"], {"yes", "awkward", "no"})
            self.assertIn(r["reading"], set(C.REVIEW_GLOSS[r["word"]]) | {"both", "neither"})

    def test_whole_family_eligibility(self):
        table, failures = C.support(self.items, self.review)
        keep = C.surviving_items(self.items, self.review)
        fam_rows = {}
        for it in self.items:
            fam_rows.setdefault((it.word, it.sense, it.register, it.family), []).append(it.text)
        kept = {it.text for it in keep}
        for rows in fam_rows.values():  # a family is kept or dropped whole
            self.assertIn(sum(t in kept for t in rows), (0, len(rows)))
        for f in failures:
            self.assertNotIn(f["text"], kept)
        self.assertEqual(sum(v["surviving"] for v in table.values()),
                         len({(it.word, it.sense, it.register, it.family) for it in keep}))

    def test_primary_support_after_review(self):
        table, _ = C.support(self.items, self.review)
        for w in C.PRIMARY_WORDS:
            for s, _ in C.INVENTORY[w]:
                n = sum(v["surviving"] for (ww, ss, _), v in table.items() if (ww, ss) == (w, s))
                self.assertGreaterEqual(n, 8, f"{w}/{s}")

    def test_split_keeps_pairs_together(self):
        keep = C.surviving_items(self.items, self.review)
        parts = S.family_split([it.family for it in keep], 0,
                               strata=[f"{it.word}/{it.sense}" for it in keep])
        S.check_disjoint(parts, [it.text for it in keep], [it.word for it in keep])
        side = {}
        for it, p in zip(keep, parts):
            self.assertEqual(side.setdefault(it.family, p), p)

    def test_manifest_hash_is_stable(self):
        a = C.manifest(C.surviving_items(self.items, self.review))["sha256"]
        b = C.manifest(C.surviving_items(C.build_corpus(), self.review))["sha256"]
        self.assertEqual(a, b)


if __name__ == "__main__":
    unittest.main()
