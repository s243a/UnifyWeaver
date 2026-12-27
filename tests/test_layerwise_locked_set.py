# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""The 48 families of the locked test: the fixed order, the amendment, the side set."""
import json
import sys
import unittest
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent / "examples" / "layerwise_word_sense"
sys.path.insert(0, str(HERE))

import dev_pool as P  # noqa: E402
import locked_pool as T  # noqa: E402
import locked_set as S  # noqa: E402

GATE = json.loads((HERE / "results" / "locked_pool_freeze_v1.json").read_text())
FIDS = [f.fid for f in T.load()]
MAIN, HELD, ODD = S.load_set()   # raises if the committed file is not what the reviews give


class Set(unittest.TestCase):
    def test_three_families_for_every_word(self):
        self.assertEqual(Counter(f.word for f in MAIN), dict.fromkeys(P.SENSES, 3))
        self.assertEqual((len(MAIN), len(HELD), len(ODD)), (48, 47, 14))

    def test_no_dropped_family_is_in_the_main_set_and_the_three_parts_share_none(self):
        parts = [{f.fid for f in MAIN}, set(HELD), {f.fid for f in ODD}]
        self.assertFalse((parts[0] | parts[1]) & set(GATE["dropped"]))
        self.assertEqual(sum(map(len, parts)), len(set().union(*parts)))
        self.assertEqual(len(parts[0] | parts[1]), GATE["eligible"])

    def test_the_order_is_the_one_fixed_before_the_reviews(self):
        for w in P.SENSES:
            ok = [f for f in FIDS if f.startswith(w + "/") and f not in GATE["dropped"]]
            self.assertEqual([f.fid for f in MAIN if f.word == w], T.order(ok)[:3])

    def test_the_side_set_failed_for_awkwardness_only(self):
        for f in ODD:
            self.assertEqual({r.split(": ")[1] for v in GATE["dropped"][f.fid].values() for r in v}, {S.AWKWARD})

    def test_a_short_word_and_an_unknown_family_are_refused(self):
        with self.assertRaisesRegex(ValueError, "icy: only 2"):
            S.split(FIDS, dict.fromkeys([f for f in FIDS if f.startswith("icy/")][:5], {}), [])
        with self.assertRaisesRegex(ValueError, "not in the pool"):
            S.split(FIDS, {"icy/nowhere": {}}, [])

    def test_one_sentence_of_each_awkward_family_is_the_flagged_one(self):
        got = json.loads(S.OUT.read_text())["awkward_sentences"]
        self.assertEqual({f.fid: 1 for f in ODD}, {k: len(v) for k, v in got.items()})
        for f in ODD:
            self.assertIn(got[f.fid][0], P.SENSES[f.word])

    def test_a_manifest_refuses_held_missing_and_repeated_families(self):
        main, odd = [f.fid for f in MAIN], [f.fid for f in ODD]
        self.assertEqual(S.manifest(main, odd), {"main": main, "awkward": odd})
        for bad in ((main[1:] + HELD[:1], ()), (main, odd + HELD[:1])):
            with self.assertRaisesRegex(ValueError, "stay unread"):
                S.manifest(*bad)
        for bad in (main[1:], main + main[:1], main[1:] + odd[:1]):
            with self.assertRaisesRegex(ValueError, "exactly the 48"):
                S.manifest(bad)
        with self.assertRaisesRegex(ValueError, "side look"):
            S.manifest(main, odd[1:])

    def test_every_main_family_keeps_a_clue(self):
        self.assertFalse(P.mask_count(MAIN)["ineligible_families"])


if __name__ == "__main__":
    unittest.main()
