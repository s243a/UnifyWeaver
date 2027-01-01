# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""The shape-transfer sentences: rules, balance, hidden names, the review gate and the interval."""

import csv
import json
import sys
import tempfile
import unittest
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples" / "sentence_shape_transfer"))

import interval as I  # noqa: E402
import shape_pool as S  # noqa: E402
import shape_review as V  # noqa: E402


class Pool(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sets = S.load()

    def test_no_rule_is_broken_and_halves_are_exact(self):
        self.assertEqual(S.problems(self.sets), [])
        r = S.report(self.sets)
        self.assertEqual(r["sentences"], {"train": 1024, "select": 256, "develop": 256, "held": 1152})
        self.assertEqual(r["unique"], 2688)
        self.assertEqual(len(r["balance"]), 18)
        self.assertEqual(set(r["balance"].values()), {(0.5, 1.0)})

    def test_the_partner_is_who_the_text_says(self):
        p = next(x for x in self.sets if x.split == "held")
        a, b, c, d = p.people
        for kind, v in S.KINDS.items():
            if v.use != "held":
                continue
            first = v.doers == S.FIRST
            side = {a: b, c: d} if first else {b: a, d: c}
            nested = {a: d, c: b} if first else {b: c, d: a}
            for shape, want in (("side", side), ("nested", nested)):
                s = S.sentence(p, kind, shape, 0)
                self.assertEqual(s.people, p.people)
                self.assertEqual({s.people[x]: s.people[s.partner[x]] for x in s.doers}, want, (kind, shape))

    def test_a_broken_set_is_caught(self):
        held = next(i for i, p in enumerate(self.sets) if p.split == "held")
        bad = list(self.sets)
        bad[held] = replace(bad[held], people=(self.sets[0].people[0], *bad[held].people[1:]))
        self.assertTrue(any("share" in x for x in S.problems(bad)))
        bad[held] = replace(bad[held], people=self.sets[held + 1].people)
        self.assertTrue(any("is in 2 sets" in x for x in S.problems(bad)))

    def test_one_shape_alone_gives_the_answer_away(self):
        sents = [s for p in self.sets for s in S.sentences(p) if s.kind == "cleft" and s.shape == "side"]
        self.assertEqual(S.balance(sents)[0], 1.0)

    def test_hidden_names_are_matched_within_twins(self):
        h = S.hidden_copies(self.sets)
        self.assertEqual(len(h), 1152)
        self.assertTrue(all(Counter(s.words)["[MASK]"] == 1 and s.words[s.at[s.hidden]] == "[MASK]" for s in h))
        twins = {}
        for s in h:
            twins.setdefault((s.family, s.kind, s.order), set()).add(s.hidden)
        self.assertEqual({len(x) for x in twins.values()}, {1})
        self.assertEqual(set(Counter((s.kind, s.shape, s.hidden) for s in h).values()), {24})


class Review(unittest.TestCase):
    def answers(self, folder, change=lambda f, n, who: (who, "yes")):
        right = {i["id"]: r for _, i, r, _ in V.items()}
        for name, rows in V.packets()[1].items():
            with open(Path(folder) / f"{name}_out.csv", "w", newline="", encoding="utf-8") as fh:
                w = csv.writer(fh)
                w.writerow(["n", "who", "natural", "note"])
                for n, i in enumerate(rows, 1):
                    w.writerow([n, *change(name, n, "AB"[i["who"].index(right[i["id"]])]), ""])

    def test_every_shape_is_spread_over_the_files(self):
        got = Counter((f, s.kind, s.shape) for f, _, _, s in V.items())
        for k, v in S.KINDS.items():
            for shape in S.SHAPES:
                per = [got[f, k, shape] for f in range(V.FILES)]
                self.assertGreaterEqual(min(per), 2, (k, shape, per))
                self.assertLessEqual(max(per), 5, (k, shape, per))

    def test_answers_come_back_to_their_sentences(self):
        with tempfile.TemporaryDirectory() as t:
            self.answers(t, lambda f, n, who: ("T" if (f, n) == ("shapes2", 3) else who, "yes"))
            rows = V.read_answers(t)
            right = [r for _, _, r, _ in V.items()]
            self.assertEqual([r["who"] == x for r, x in zip(rows, right)].count(False), 1)
            (Path(t) / "shapes1_out.csv").write_text("n,who,natural,note\n1,A,yes,\n")
            with self.assertRaises(ValueError):
                V.read_answers(t)

    def test_no_name_or_kind_of_the_study_reaches_a_reader(self):
        for text in V.packets()[0].values():
            for word in ("BERT", "layer", "nested", "side by side", "held", "develop", "UnifyWeaver"):
                self.assertNotIn(word, text.split("n,passage")[0], word)

    def test_the_lock_and_the_kept_reading_fit_the_sentences(self):
        self.assertEqual(json.loads((V.HERE / "shape_packets_v1.json").read_text()), V.digests())
        table, failed, sets, _ = V.gate("claude")
        self.assertEqual((failed, sets, sum(x[0] for x in table.values())), ([], {}, 512))


class Interval(unittest.TestCase):
    def test_by_hand(self):
        x = np.zeros((6, 4)) + np.arange(6)[:, None]
        mean, low, high = I.interval(x)
        self.assertAlmostEqual(mean, 2.5)
        self.assertAlmostEqual(high - mean, 2.57058 * (3.5 / 6) ** .5)
        self.assertAlmostEqual(mean - low, high - mean)

    def test_nothing_is_decided_without_enough_numbers(self):
        for bad in (np.zeros((3, 4)), np.zeros((6, 1)), np.full((6, 4), np.nan)):
            with self.assertRaises(ValueError):
                I.interval(bad)

    def test_both_parts_are_needed(self):
        g = np.random.default_rng(0).normal(size=(6, 24)) * .01
        self.assertTrue(I.holds(.3 + g, .8 + g))
        self.assertFalse(I.holds(.3 + g, .45 + g))
        self.assertFalse(I.holds(g - g.mean(), .8 + g))

    def test_no_effect_rarely_holds(self):
        self.assertLess(I.simulate(6, 24, 0.0, 0.15, runs=400)["part 1"], 0.06)


if __name__ == "__main__":
    unittest.main()
