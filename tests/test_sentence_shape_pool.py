# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""The shape-transfer sentences: rules, balance, hidden names, the review gate and the interval."""

import contextlib
import io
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
import shape_read as R  # noqa: E402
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
    def work(self, folder, change=lambda name, n, line: line, receipt=lambda name, r: r, reader="gemini"):
        """A folder as shape_read.py leaves it, with the right answers."""
        right, w = {i["id"]: r for _, i, r, _ in V.items()}, Path(folder)
        for d in ("setup", "replies", "receipts"):
            (w / d).mkdir(exist_ok=True)
        setup = {"program": reader, "version": "1", "model": "m", "session": "probe", "tools_offered": 0}
        (w / "setup" / f"{reader}.json").write_text(json.dumps(setup))
        bound = R.sha((w / "setup" / f"{reader}.json").read_bytes())
        for name, rows in V.packets()[1].items():
            lines = [change(name, n, f"{n},{'AB'[i['who'].index(right[i['id']])]},yes,") for n, i in enumerate(rows, 1)]
            reply = ("\n".join([R.HEAD, *lines]) + "\n").encode()
            (w / "replies" / f"{name}_{reader}.txt").write_bytes(reply)
            r = {"packet": name, "reader": reader, "version": "1", "model": "m", "session": name, "started": "", "try": 1, "setup": bound, "tools_offered": 0,
                 "tool_calls": 0, "sent": V.digests()["files"][name], "reply": R.sha(reply), "log": "", "attest": "", "first_try": None}
            (w / "receipts" / f"{name}_{reader}.json").write_text(json.dumps(receipt(name, r)))

    def test_every_shape_is_spread_over_the_files(self):
        got = Counter((f, s.kind, s.shape) for f, _, _, s in V.items())
        for k, v in S.KINDS.items():
            for shape in S.SHAPES:
                per = [got[f, k, shape] for f in range(V.FILES)]
                self.assertGreaterEqual(min(per), 2, (k, shape, per))
                self.assertLessEqual(max(per), 5, (k, shape, per))

    def test_answers_come_back_to_their_sentences(self):
        with tempfile.TemporaryDirectory() as t:
            self.work(t, lambda f, n, x: x.replace(",A,", ",T,").replace(",B,", ",T,").replace("yes,", "awkward,a note, with a comma") if (f, n) == ("shapes2", 3) else x)
            rows = V.read_answers(t, "gemini")
            odd = [r for r, (_, _, x, _) in zip(rows, V.items()) if r["who"] != x]
            self.assertEqual([(r["who"], r["natural"], r["note"]) for r in odd], [("cannot tell", "awkward", "a note, with a comma")])

    def test_what_does_not_fit_is_refused(self):
        edit = lambda **k: lambda name, r: {**r, **k} if name == "shapes4" else r  # noqa: E731
        for bad in (edit(sent="0"), edit(reply="0"), edit(setup="0"), edit(tool_calls=1), edit(model="other"), edit(session="shapes1"),
                    edit(session="probe"), edit(packet="shapes1"), edit(extra=1), edit(first_try="0")):
            with tempfile.TemporaryDirectory() as t, self.assertRaises(ValueError):
                self.work(t, receipt=bad)
                V.read_answers(t, "gemini")
        with tempfile.TemporaryDirectory() as t, self.assertRaises(ValueError):
            self.work(t, lambda f, n, x: "" if (f, n) == ("shapes6", 85) else x)                     # a partial reply
            V.read_answers(t, "gemini")

    def test_the_form_of_a_reply(self):
        good = "n,who,natural,note\n1,A,yes,\n2,T,awkward,odd, really\n"
        self.assertEqual(R.answers(good, 2), [("A", "yes", ""), ("T", "awkward", "odd, really")])
        self.assertEqual(R.answers(f"```csv\n{good}```", 2), R.answers(good, 2))
        for bad in ("", good + "3,A,yes,\n", good.replace("2,T", "3,T"), good.replace("awkward", "fine"), good[19:], "Here it is:\n" + good,
                    good + "continue from row 3"):
            self.assertIsNone(R.answers(bad, 2), bad)

    def test_packets_are_written_once_and_checked(self):
        with tempfile.TemporaryDirectory() as t, contextlib.redirect_stdout(io.StringIO()):
            V.main(["make", f"{t}/packets"])
            R.check(t)
            self.assertEqual(R.rows(R.packet(t, "shapes2").decode()), len(V.packets()[1]["shapes2"]))
            with self.assertRaises(FileExistsError):
                V.main(["make", f"{t}/packets"])
            p = Path(t) / "packets" / "shapes3.txt"
            p.write_bytes(p.read_bytes().replace(b"\n", b"\r\n"))
            for call in (lambda: R.check(t), lambda: R.packet(t, "shapes3")):
                with self.assertRaises(SystemExit):
                    call()

    def test_a_packet_is_never_sent_twice_and_gemini_comes_first(self):
        with tempfile.TemporaryDirectory() as t, contextlib.redirect_stdout(io.StringIO()):
            V.main(["make", f"{t}/packets"])
            for x in R.READERS:
                R.new(f"{t}/setup/{x}.json", {"version": "1", "model": "m", "session": "probe", "tools_offered": 0})
            with self.assertRaises(SystemExit):
                R.begin(t, "shapes1", "claude")
            sent, row = R.begin(t, "shapes1", "gemini")
            with self.assertRaises(SystemExit):
                R.begin(t, "shapes1", "gemini")
            said = {"version": "1", "model": "m", "session": "s1", "tools_offered": 0, "tool_calls": 0, "attest": ""}
            R.put(t, row, "not a table", b"", said)
            _, again = R.begin(t, "shapes1", "gemini")                                    # the one retry
            self.assertEqual(again["try"], 2)
            R.put(t, again, "not a table", b"", {**said, "session": "s2"})
            with self.assertRaises(SystemExit):
                R.begin(t, "shapes1", "gemini")
            _, row = R.begin(t, "shapes2", "gemini")
            with self.assertRaises(SystemExit):
                R.put(t, row, "x", b"", {**said, "session": "s3", "tool_calls": 1})
            with self.assertRaises(SystemExit):                                            # a tool call stops everything
                R.begin(t, "shapes3", "gemini")

    def test_no_name_or_kind_of_the_study_reaches_a_reader(self):
        for text in V.packets()[0].values():
            for word in ("BERT", "layer", "nested", "side by side", "held", "develop", "UnifyWeaver"):
                self.assertNotIn(word, text.split("n,passage")[0], word)

    def test_the_lock_and_the_development_reading_fit_the_sentences(self):
        self.assertEqual(json.loads((V.HERE / "shape_packets_v1.json").read_text()), V.digests())
        table, failed, sets, _ = V.gate("development")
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
        said = lambda low, high: tuple(map(bool, I.parts(low + g, high + g[::-1])))  # noqa: E731
        self.assertEqual(said(.5, .8), (True, True))
        self.assertEqual(said(.1, .45), (True, False))
        self.assertEqual(said(.8, .8), (False, True))
        self.assertEqual(said(.75, .8), (False, True))                                # above 0, but too small to count

    def test_no_effect_and_its_weak_spot(self):
        even = I.shares(6, .75, .75, 1.5, 1.5, 0.0, runs=4000)
        uneven = I.shares(6, .75, .75, .3, 3, 0.0, runs=4000)
        self.assertLess(even["part 1"], 0.035)
        self.assertGreater(uneven["part 1"], 0.08)                                    # known and stated in the README


if __name__ == "__main__":
    unittest.main()
