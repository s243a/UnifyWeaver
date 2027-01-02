# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""The candidate families of the locked test: rules, reviews and the fixed choice."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parents[1] / "examples" / "layerwise_word_sense"
sys.path.insert(0, str(HERE))

import dev_pool as P  # noqa: E402
import dev_review as R  # noqa: E402
import locked_pool as T  # noqa: E402
import locked_review as L  # noqa: E402

F = T.load()


class Candidates(unittest.TestCase):
    def test_the_committed_candidates_keep_every_rule(self):
        out = T.check(F)
        self.assertEqual((out["families"], out["sentences"]), (112, 336))
        self.assertEqual(set(out["by_word"].values()), {T.CANDIDATES})
        self.assertEqual(T.TARGET, 80)

    def test_an_earlier_sentence_or_scene_is_refused(self):
        dev = P.load()
        own = next(i for i, f in enumerate(F) if f.word == dev[0].word)
        with self.assertRaisesRegex(ValueError, "repeats an earlier (sentence|scene)"):
            T.check([*F[:own], dev[0], *F[own + 1:]])

    def test_a_missing_family_is_refused(self):
        with self.assertRaisesRegex(ValueError, "7 candidate"):
            T.check(F[1:])

    def test_the_visible_word_test_is_really_read(self):
        texts, scenes = T.visible_test()
        self.assertIn("treehouse", scenes)
        self.assertGreater(len(texts), 300)


class Choice(unittest.TestCase):
    fids = [f.fid for f in F]

    def test_five_per_word_whatever_the_order_they_come_in(self):
        a, b = T.choose(self.fids), T.choose(reversed(self.fids))
        self.assertEqual(a, b)
        self.assertEqual((len(a["chosen"]), len(a["reserves"])), (80, 32))
        self.assertFalse(set(a["chosen"]) & set(a["reserves"]))
        for w in P.SENSES:
            self.assertEqual(sum(x.startswith(w + "/") for x in a["chosen"]), T.PER_WORD)

    def test_a_reserve_moves_up_only_when_a_chosen_family_is_lost(self):
        full = T.choose(self.fids)
        lost = full["chosen"][0]
        w = lost.split("/")[0]
        now = T.choose([f for f in self.fids if f != lost])
        first = next(f for f in full["reserves"] if f.startswith(w + "/"))
        self.assertEqual(set(now["chosen"]), set(full["chosen"]) - {lost} | {first})

    def test_one_short_word_means_no_set(self):
        out = T.choose([f for f in self.fids if not f.startswith("cool/")] + ["cool/grotto"])
        self.assertEqual((out["chosen"], out["short"]), ([], {"cool": 1}))


class Reviews(unittest.TestCase):
    def test_readers_never_see_a_sense_or_a_mark(self):
        for kind, xs in R.items(F).items():
            for _, x in xs:
                self.assertNotRegex(x["text"], r"\^|\[(?!\?)")
                self.assertLessEqual(set(x), {"id", "text", "word", "options"})

    def test_the_committed_claude_pass_covers_every_item(self):
        L.load_reviews("claude", F)
        self.assertEqual(sum(sum(v.values()) for v in L.score_masked("claude", F).values()), 112)

    def test_two_reviewers_are_needed(self):
        with self.assertRaisesRegex(ValueError, "two reviewers"):
            L.freeze(["claude"], F)

    def test_the_committed_freeze_is_what_the_two_reviews_give(self):
        want = json.loads((HERE / "results" / "locked_pool_freeze_v1.json").read_text())
        got = json.loads(json.dumps(L.freeze(R.REVIEWERS, F)))
        self.assertEqual(got, want)

    def test_the_first_round_left_three_words_short_and_chose_nothing(self):
        want = json.loads((HERE / "results" / "locked_pool_freeze_v1.json").read_text())
        self.assertEqual((want["eligible"], want["go_on"], want["chosen"]), (95, False, []))
        self.assertEqual(want["short"], {"chilly": 3, "icy": 4, "green": 3})

    def test_sheets_are_written_for_every_kind(self):
        with tempfile.TemporaryDirectory() as d:
            L.write_sheets(d, F)
            self.assertEqual({p.name.split("_")[0] for p in Path(d).iterdir()}, set(L.KINDS))


if __name__ == "__main__":
    unittest.main()
