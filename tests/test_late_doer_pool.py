# SPDX-License-Identifier: MIT OR Apache-2.0
"""The late-doer sentences keep their rules, and a broken rule is seen."""
import dataclasses
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples" / "late_doer"))

import late_pool as L  # noqa: E402
import late_review as R  # noqa: E402


class Pool(unittest.TestCase):
    def test_every_rule_holds(self):
        self.assertEqual(L.problems(), [])

    def test_the_lists_are_the_frozen_ones(self):
        self.assertEqual(json.loads(L.FROZEN.read_text(encoding="utf-8")), L.digests())

    def test_sizes_and_no_sentence_twice(self):
        one, two = ([s.text for _, s in L.sentences(k)] for k in ("one", "two"))
        self.assertEqual((len(one), len(two)), (7 * 4 * 2 * 8 * 4, 8 * 2 * 8 * 4))
        self.assertEqual(len(set(one + two)), len(one + two))

    def test_names_and_places_give_one_half_in_every_wording(self):
        for part in L.LISTS:
            rows = L.sentences(part)
            for w in L.LISTS[part]:
                self.assertEqual(L.balance([x for x in rows if x[0] == w]), (0.5, 1.0), w.name)

    def test_g_would_give_its_answer_away_if_both_outer_people_were_asked(self):
        """Why only the first person is asked: the last one is asked about the {v} event in one twin only."""
        rows = []
        for w, s in L.sentences("one"):
            if w.cell == "G":
                outer = {0, s.partner[0]}
                rows.append((dataclasses.replace(w, asked=tuple(sorted(outer))), s))
        self.assertGreater(L.balance(rows)[0], 0.5)

    def test_the_partners_swap_between_twins_and_the_doers_do_not(self):
        p = next(p for p in L.load() if p.split == "one")
        for w in L.LISTS["one"]:
            a, b = (L.sentence(p, w, s, 0) for s in ("side", "nested"))
            self.assertEqual((a.partner, b.partner), ((1, 0, 3, 2), (3, 2, 1, 0)))
            self.assertEqual((a.doers, a.people), (b.doers, b.people))

    def test_broken_rules_are_seen(self):
        sets = L.load()
        twice = [dataclasses.replace(p, people=sets[0].people) if p.sid == "two-01" else p for p in sets]
        self.assertTrue(any("met before" in x for x in L.problems(twice)))
        longer = tuple(dataclasses.replace(w, nested=w.nested.replace(" .", " indeed .")) if w.name == "E5" else w for w in L.PART_TWO)
        self.assertTrue(any("E5" in x for x in L.problems(sets, {"one": L.LISTS["one"], "two": longer})))


class Review(unittest.TestCase):
    def test_the_right_answers_pass_and_a_wrong_one_is_counted(self):
        for part in L.LISTS:
            rows = [[n, "AB"[q[2:].index(right)], "yes", ""] for n, (q, right, *_) in enumerate(R.items(part), 1)]
            text = lambda rows: "n,who,natural,note\n" + "".join(",".join(map(str, r)) + "\n" for r in rows)  # noqa: E731
            self.assertEqual(R.check(text(rows), part), ([], []))
            rows[0][1], rows[1][2] = "BA"["AB".index(rows[0][1])], "awkward"
            self.assertEqual(tuple(map(len, R.check(text(rows), part))), (1, 1))
            with self.assertRaises(ValueError):
                R.check(text(rows[1:]), part)

    def test_every_wording_is_read_in_both_shapes(self):
        for part, wordings in L.LISTS.items():
            self.assertEqual({(n, s) for *_, n, s in R.items(part)}, {(w.name, s) for w in wordings for s in L.S.SHAPES})


if __name__ == "__main__":
    unittest.main()
