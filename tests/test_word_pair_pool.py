# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""The word-pair pilot's sentences: the rules, the balance and the review gate."""

import sys
import tempfile
import unittest
from collections import Counter
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples" / "word_pair_depth"))

import pair_packets as K  # noqa: E402
import pair_pool as Q  # noqa: E402
import pair_review as V  # noqa: E402
import pair_set as S  # noqa: E402


class Pool(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fams = Q.load()

    def test_no_rule_is_broken(self):
        self.assertEqual(Q.problems(self.fams), [])

    def test_counts_and_exact_halves(self):
        r = Q.report(self.fams)
        self.assertEqual(r["sentences"], {"train": 3840, "select": 768, "score": 3840})
        self.assertEqual(r["unique"], 8448)
        self.assertEqual(len(r["balance"]), 15)
        for name, b in r["balance"].items():
            self.assertEqual(b["partner from names and places"], 0.5, name)
            self.assertEqual(b["sense from names and places"], 0.5, name)
            self.assertEqual(b["partner from frame and places"], 1.0, name)

    def test_the_partner_is_who_the_text_says(self):
        f = next(x for x in self.fams if x.fid == "cool/lighthouse")
        a, b, c, d = f.people
        want = {"active side": {a: b, c: d}, "active nested": {a: d, c: b},
                "passive side": {b: a, d: c}, "passive nested": {b: c, d: a}}
        for frame, pairs in want.items():
            s = Q.sentence(f, "excellent", "near", frame, 0)
            got = {s.people[x]: s.people[s.partner[x]] for x in s.doers}
            self.assertEqual(got, pairs, frame)
        s = Q.sentence(f, "excellent", "near", "active nested", 0)
        self.assertIn(f"the {a} , after the {b} was {f.verb} by the {c} , {f.verb} the {d} .", s.text)

    def test_near_and_far_hold_the_same_words(self):
        for f in self.fams:
            for sense, *_ in f.clues:
                near, far = (Q.opening(f, sense, s) for s in ("near", "far"))
                self.assertEqual(Counter(near), Counter(far))
                self.assertNotEqual(near, far)

    def test_a_dropped_frame_and_a_shared_person_are_caught(self):
        sents = [s for s in Q.sentences(self.fams[0]) if s.frame != "active side"]
        self.assertGreater(Q.balance(sents)["partner from names and places"], 0.5)
        k = next(i for i, f in enumerate(self.fams) if f.split == "score")
        bad = list(self.fams)
        bad[k] = replace(bad[k], people=(self.fams[0].people[0], *bad[k].people[1:]))
        self.assertTrue(any("share" in p for p in Q.problems(bad)))
        bad[k] = replace(self.fams[k], clues=(("x", "one two", "one two three"), self.fams[k].clues[1]))
        self.assertTrue(any("places move" in p for p in Q.problems(bad)))


class Review(unittest.TestCase):
    def test_what_is_read_is_even(self):
        c = V.chosen()
        self.assertEqual(len(c), 448)
        self.assertEqual(set(Counter(x for *_, x in c).values()), {112})
        self.assertEqual(set(Counter(s.order for _, s, _ in c).values()), {112})
        self.assertEqual(set(Counter(s.frame for f, s, _ in c if f.split == "score").values()), {16})
        by = {}
        for f, s, _ in c:
            by.setdefault(f.fid, set()).add((s.sense, s.setting))
        self.assertEqual({len(v) for v in by.values()}, {6})

    def test_the_right_answer_is_offered_and_not_given_away(self):
        first = Counter()
        for _, i, right, _, s in V.items():
            self.assertIn(right["who"], i["who"][:2])
            self.assertIn(right["meaning"], i["meaning"][:2])
            self.assertNotIn(right["who"], i["question"])
            first[i["who"].index(right["who"])] += 1
        self.assertLess(abs(first[0] - first[1]), 60)

    def test_claude_gate(self):
        self.assertEqual(set(V.gate("claude")), {"hard/camp"})
        self.assertFalse(any(w.startswith("who") for v in V.gate("claude").values() for w in v))

    def test_the_fixed_set(self):
        fams = S.families()
        self.assertEqual(Counter(f.split for f in fams), {"train": 39, "select": 8, "score": 15})
        self.assertEqual({f.fid for f in Q.load()} - {f.fid for f in fams}, {"hard/camp", "wicked/costumes"})
        self.assertEqual(V.settle(fams), [])
        self.assertEqual(sum(len(Q.sentences(f)) for f in fams), 8112)

    def test_a_changed_answer_is_refused(self):
        real = V.gate
        V.gate = lambda r: {**real(r), "cool/lighthouse": ["made up"]}
        try:
            with self.assertRaises(ValueError):
                S.families()
        finally:
            V.gate = real

    def test_the_rule_for_what_stays(self):
        fams = Q.load()
        self.assertEqual(V.settle(V.kept(("claude",))), [])
        score = [f for f in fams if f.split == "score"]
        gone = {f.fid for f in score[:4]}
        self.assertEqual(V.settle([f for f in fams if f.fid not in gone]), ["score: 12 families, fewer than 13"])
        w = score[0].word
        self.assertIn(f"{w} is scored but never trained",
                      V.settle([f for f in fams if f.word != w or f.split == "score"]))

    def test_the_posted_files_are_pinned(self):
        K.check_lock()
        old = K.Q.POOL
        with tempfile.TemporaryDirectory() as d:
            K.Q.POOL = Path(d) / "p.txt"
            K.Q.POOL.write_text(old.read_text().replace("kept cheering", "kept laughing"))
            try:
                with self.assertRaises(ValueError):
                    K.check_lock()
            finally:
                K.Q.POOL = old

    def test_answers_come_back_to_their_sentences(self):
        right = {i["id"]: r for _, i, r, *_ in V.items()}
        with tempfile.TemporaryDirectory() as d:
            for name, rows in K.packets()[1].items():
                lines = [f"{n},{'AB'[r['who'].index(right[r['id']]['who'])]},"
                         f"{'AB'[r['meaning'].index(right[r['id']]['meaning'])]},yes," for n, r in enumerate(rows, 1)]
                (Path(d) / f"{name}_out.csv").write_text("n,who,meaning,natural,note\n" + "\n".join(lines) + "\n")
            got = K.read_answers(d)
            self.assertTrue(all(g["who"] == right[g["id"]]["who"] for g in got))
            self.assertTrue(all(g["meaning"] == right[g["id"]]["meaning"].lower() for g in got))
            p = Path(d) / "pairs1_out.csv"
            p.write_text("\n".join(p.read_text().splitlines()[:-1]) + "\n")
            with self.assertRaises(ValueError):
                K.read_answers(d)


if __name__ == "__main__":
    unittest.main()
