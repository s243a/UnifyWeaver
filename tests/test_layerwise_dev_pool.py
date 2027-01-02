# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""The development pool of the layer-wise design: rules, shared words, masks, reviews.

No model and no network: WordPieces come from the committed vocabulary.
"""

import copy
import json
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "examples" / "layerwise_word_sense"))

try:
    import dev_pool as P
    import dev_review as R
    import dictionary_check as DC
    import masking as M
except ImportError as e:
    raise unittest.SkipTest(f"needs numpy: {e}")


class Vocabulary(unittest.TestCase):
    def test_it_is_the_checked_tokenizer(self):
        receipt = json.loads((P.HERE / "results" / "dictionary_check_v1.json").read_text())
        self.assertEqual(DC.sha(sorted(P.vocabulary().items())), receipt["vocab_sha256"])

    def test_wordpiece_is_greedy(self):
        v = {"un": 0, "##aff": 1, "##able": 2, "unaff": 3}
        self.assertEqual(P.wordpiece("unaffable", v), ["unaff", "##able"])
        self.assertEqual(P.wordpiece("xyz", v), ["[UNK]"])

    def test_every_sense_word_and_neighbour_is_one_piece(self):
        for w in {*P.SENSES, *P.ANCHOR.values(), *P.CLOSE.values(), *P.CLOSE_FOR.values()}:
            self.assertEqual(P.wordpiece(w, P.vocabulary()), [w])


class Pool(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fams = P.load()

    def test_the_committed_pool_keeps_every_rule(self):
        s = P.check(self.fams)
        self.assertEqual((s["families"], s["sentences"]), (128, 384))
        self.assertEqual(set(s["by_word"].values()), {P.PER_WORD})

    def test_context_masked_and_layer_0_inputs_are_the_same_for_both_senses(self):
        """The two exact controls: C6 hides all but the target, and at layer 0 only
        the target's own piece and position count."""
        for f in self.fams:
            seen = set()
            for r in f.rows:
                p = P.pieces(r)
                ids = [t for w in r.words for t in P.wordpiece(w, P.vocabulary())]
                hid = set(M.apply(r, p, "C6", None).hidden)
                seen.add(tuple("[MASK]" if i in hid else t for i, t in enumerate(ids)))
            self.assertEqual(len(seen), 1, f.fid)

    def test_shared_words_give_one_input_for_both_senses(self):
        for f in self.fams:
            seen = set()
            for r, keep in zip(f.rows, P.shared(f)):
                self.assertIn(r.target, keep)
                self.assertFalse(any(set(c) <= keep for c in r.clue_sets), f.fid)
                seen.add(tuple(t if i in keep else "[MASK]" for i, w in enumerate(r.words)
                               for t in P.wordpiece(w, P.vocabulary())))
            self.assertEqual(len(seen), 1, f.fid)

    def test_broken_rules_are_named(self):
        f = self.fams[0]
        a, b = f.rows
        def bad(row):
            return " ".join(P.problems(P.Family(f.fid, f.word, (row, b), f.neighbour)))
        self.assertIn("length differs", bad(replace(a, words=(*a.words, "today"))))
        self.assertIn("share no word", bad(replace(a, clue_sets=(a.clue_sets[0],) * 2)))
        self.assertIn("no clue set lies outside", bad(replace(a, clue_sets=(a.clue_sets[1], (a.phrases[0][0] + 1,)))))
        self.assertIn("phrase contains the target", bad(replace(a, phrases=((a.target, a.target + 3),))))
        with self.assertRaises(ValueError):
            P.check([f, f])
        blocked = replace(a, words=("cold", *a.words[1:]))
        with self.assertRaisesRegex(ValueError, "other target or anchor words"):
            P.check([P.Family(f.fid, f.word, (blocked, b), f.neighbour)])

    def test_a_malformed_line_is_refused(self):
        for line in ("great: no target here [ at all ] .", "great: so COOL and COOL [ a b ] .", "great: so COOL ."):
            with self.assertRaises(ValueError):
                P.parse_line(line, "cool/x", "cool")

    def test_neighbours(self):
        by = {f.fid: f for f in self.fams}
        cool = [f.neighbour.word for f in self.fams if f.word == "cool"]
        self.assertEqual((cool[0], cool[1], cool[6]), ("awesome", "great", "cold"))
        self.assertEqual(by["faint/opera"].neighbour.word, "dizzy")     # picked by hand
        for f in self.fams:
            self.assertIsNone(f.neighbour.sense)


class Masks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fams = P.load()[::8]
        cls.rows = [r for f in cls.fams for r in f.rows]
        cls.ps = [P.pieces(r) for r in cls.rows]

    def test_family_streams_hide_the_same_positions_in_c3(self):
        t = M.fixed_tests(self.rows, self.ps, 0, 2, by_family=True)
        for rate in M.TEST_RATES:
            by = {}
            for x in t[("C3", rate)]:
                by.setdefault((x.row.family, x.draw), set()).add(x.mask.hidden)
            self.assertTrue(all(len(v) == 1 for v in by.values()))

    def test_row_streams_are_unchanged_by_default(self):
        a = M.fixed_tests(self.rows, self.ps, 0, 2)
        b = M.fixed_tests(self.rows[::-1], self.ps[::-1], 0, 2)
        key = lambda t: {(k, x.key): x.mask.hidden for k, v in t.items() for x in v}  # noqa: E731
        self.assertEqual(key(a), key(b))
        self.assertNotEqual(key(a), key(M.fixed_tests(self.rows, self.ps, 0, 2, by_family=True)))

    def test_evidence_is_judged_on_the_input_first(self):
        f = self.fams[0]
        gone = P.differing(f)
        for r in f.rows:
            p = P.pieces(r)
            m = M.Masked(r.rid, "C3", gone, True, False, False)
            self.assertEqual(P.evidence(f, r, m), "indistinguishable")
            # Identical inputs hold no answer, whatever a mark claims.
            self.assertEqual(P.evidence(f, r, replace(m, clue_visible=True)), "indistinguishable")
            self.assertEqual(P.evidence(f, r, replace(m, hidden=gone[1:])), "unknown")
            self.assertEqual(P.evidence(f, r, M.apply(r, p, "C1", None)), "clue")
            self.assertEqual(P.evidence(f, r, M.apply(r, p, "C6", None)), "indistinguishable")

    def test_designed_pairs_encode_to_one_input(self):
        got = P.designed_pairs(self.fams)
        self.assertEqual(len(got), 2 * len(self.fams))
        v = P.vocabulary()
        for (fid, _), (hidden, x) in got.items():
            word = fid.split("/")[0]
            self.assertEqual(x["input_ids"][x["target"]], v[word])
            self.assertEqual(x["input_ids"].count(v["[MASK]"]), len(hidden))
            self.assertEqual({len(x[k]) for k in ("attention_mask", "token_type_ids", "position_ids")},
                             {len(x["input_ids"])})
        f = self.fams[0]
        a, b = f.rows
        moved = replace(b, words=(*b.words, "today"))
        for other in (moved, replace(b, words=("the", *b.words[:-1]), target=b.target + 1)):
            with self.assertRaisesRegex(ValueError, "not the same"):
                P.designed_pairs([P.Family(f.fid, f.word, (a, other), f.neighbour)])

    def test_count(self):
        c = P.mask_count(self.fams)
        self.assertEqual(c["eligible_families"], len(self.fams))
        self.assertEqual(c["cells"]["C5"]["clue_kept"], len(self.rows))
        share = c["cells"]["C3@0.15"]["cuts_a_word"]
        self.assertEqual(c["c3_and_c4_stay_separate"], share >= 0.5)


class Reviews(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fams = P.load()
        cls.rv = R.load_reviews("claude", cls.fams)

    def test_the_committed_claude_pass_covers_the_pool(self):
        res = R.judge(self.fams, self.rv)
        self.assertEqual(sum(not v for v in res.values()), 122)

    def test_the_committed_freeze_is_what_the_two_reviews_give(self):
        z = R.freeze(["claude", "gemini"], self.fams)
        kept = json.loads((R.HERE / "results" / "dev_pool_freeze_v1.json").read_text())
        self.assertEqual(json.loads(json.dumps(z)), kept)
        self.assertEqual((len(z["families"]), min(z["words"].values()), z["go_on"]), (108, 4, True))
        self.assertEqual(z["masks"]["eligible_families"], 108)

    def test_readers_never_see_a_sense_or_a_mark(self):
        for kind, xs in R.items(self.fams).items():
            for _, x in xs:
                self.assertEqual(set(x) - {"id", "text", "word", "options"}, set())
                self.assertNotIn("^", x["text"])
                self.assertNotIn("[", x["text"])

    def test_the_gate_catches_each_kind_of_failure(self):
        f = self.fams[0]
        a = f.rows[0]
        def reasons(kind, text, **change):
            rv = copy.deepcopy(self.rv)
            rv[kind][R.item_id(kind, text)].update(change)
            return " ".join(R.judge([f], rv)[f.fid])
        self.assertEqual(R.judge([f], self.rv)[f.fid], [])
        self.assertIn("read as low in temperature", reasons("reading", R.show(a), reading="low in temperature"))
        self.assertIn("natural awkward", reasons("reading", R.show(a), natural="awkward"))
        self.assertIn("neighbour", reasons("reading", R.show(f.neighbour), natural="no"))
        self.assertIn("clue set 1", reasons("clue", R.show(a, set(a.clue_sets[0])), reading=R.CANNOT))
        self.assertIn("register differs", reasons("blank", R.show(a, target=False), register="casual"))
        # A leaning on the shared words alone is reported elsewhere and fails nothing.
        self.assertEqual(reasons("clue", R.views(f)[None], reading="very good"), "")

    def test_the_new_words_mean_what_their_anchors_mean(self):
        self.assertTrue(all(v["holds"] for v in R.check_words("claude").values()))

    def test_the_masked_sample_repeats_no_family_and_agrees_with_the_marks(self):
        sample = R.masked_sample(self.fams)
        self.assertEqual(len({f.fid for _, f, *_ in sample}), 5 * R.SAMPLE)
        for g, s in R.score_masked("claude", self.fams).items():
            self.assertEqual(s["wrong"], 0)
            if g != "no marked clue":
                self.assertEqual(s["right"], R.SAMPLE)

    def test_masked_text_shows_exactly_the_visible_pieces(self):
        for _, _, row, x in R.masked_sample(self.fams)[:20]:
            self.assertEqual(R.show_masked(row, set()).lower(), " ".join(row.words))
            self.assertIn(row.word.upper(), x["text"].split())

    def test_the_shared_view_is_one_text_for_both_senses(self):
        for f in self.fams:
            self.assertEqual(R.views(f)[None].split().count(R.BLANK), len(P.differing(f)), f.fid)

    def test_freeze_needs_two_reviewers_and_recounts_what_is_kept(self):
        for names in (["claude", "claude"], ["claude"], ["claude", "someone"]):
            with self.assertRaisesRegex(ValueError, "two reviewers"):
                R.freeze(names)
        ok = {w: {"holds": True} for w in R.PHRASES}
        second = copy.deepcopy(self.rv)
        for f in [f for f in self.fams if f.word == "raw"][:5]:      # leaves raw with three
            second["reading"][R.item_id("reading", R.show(f.rows[0]))]["natural"] = "no"
        bad_word = {**ok, "funny": {"holds": False}}
        with mock.patch.object(R, "load_reviews", lambda n, f: self.rv if n == "claude" else second), \
                mock.patch.object(R, "check_words", lambda n: ok if n == "claude" else bad_word), \
                mock.patch.object(R, "score_masked", lambda n, f: {}):
            z = R.freeze(["claude", "gemini"])
        self.assertEqual((z["words_off_by_meaning"], z["words_with_too_few_families"]), (["funny"], ["raw"]))
        self.assertEqual(len(z["families"]), 122 - 8 - 8)
        self.assertEqual(z["masks"]["families"], len(z["families"]))
        self.assertEqual(z["go_on"], len(z["families"]) >= R.MIN_KEPT)
        self.assertNotEqual(z["masks"]["test_masks_sha256"], P.mask_count(self.fams)["test_masks_sha256"])

    def test_a_pass_must_cover_the_items_exactly(self):
        want = {x["id"]: x for _, x in R.items(self.fams[:1])["clue"]}
        good = [{"id": i, "reading": R.CANNOT} for i in want]
        def run(rows):
            with tempfile.NamedTemporaryFile("w", suffix=".jsonl") as g:
                g.write("".join(json.dumps(r) + "\n" for r in rows))
                g.flush()
                return R.read_pass(g.name, "clue", want)
        self.assertEqual(set(run(good)), set(want))
        for rows in (good[1:], good + good[:1], good + [{"id": "zz", "reading": R.CANNOT}],
                     [{**good[0], "reading": "maybe"}, *good[1:]]):
            with self.assertRaises(ValueError):
                run(rows)


if __name__ == "__main__":
    unittest.main()
