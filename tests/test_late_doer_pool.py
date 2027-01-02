# SPDX-License-Identifier: MIT OR Apache-2.0
"""The late-doer sentences keep their rules, and a broken rule is seen."""
import contextlib
import dataclasses
import io
import json
import sys
import tempfile
import unittest
import unittest.mock
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples" / "late_doer"))

import late_pool as L  # noqa: E402
import late_review as R  # noqa: E402

S = R.R.R            # the reading script, a copy of shape_read.py with these packets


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
        again = (*L.PART_TWO[:-1], dataclasses.replace(L.PART_TWO[-1], side=L.LISTS["one"][0].side))
        self.assertTrue(any("is there 2 times" in x for x in L.problems(sets, {"one": L.LISTS["one"], "two": again})))
        longer = tuple(dataclasses.replace(w, nested=w.nested.replace(" .", " indeed .")) if w.name == "E5" else w for w in L.PART_TWO)
        self.assertTrue(any("E5" in x for x in L.problems(sets, {"one": L.LISTS["one"], "two": longer})))


class Review(unittest.TestCase):
    def setUp(self):
        quiet = contextlib.redirect_stdout(io.StringIO())
        quiet.__enter__()
        self.addCleanup(quiet.__exit__, None, None, None)

    def reply(self, part, change=lambda n, line: line):
        rows = [f"{n},{'AB'[q[2:].index(right)]},yes," for n, (q, right, *_) in enumerate(R.items(part), 1)]
        return "\n".join([S.HEAD, *(change(n, x) for n, x in enumerate(rows, 1))])

    def work(self, t, change=lambda reader, name, n, line: line):
        """A folder as both readers leave it, filed by the reading script itself, with the right answers."""
        R.main(["make", f"{t}/packets"])
        fixed = {r: {**x, "version": "1"} for r, x in R.R.readers().items()}
        word = lambda reader, other: S.BY_PROGRAM if reader == "claude" else other  # noqa: E731
        for reader in S.READERS:
            log = f"logs/setup_{reader}.log"
            S.new(f"{t}/{log}", b"{}")
            S.new(f"{t}/setup/{reader}.json", {**fixed[reader], "program": reader, "session": f"probe {reader}", "given": "g",
                                               "evidence": {log: S.sha(b"{}")}, "attest": word(reader, S.BY_READER_OF_SETUP)})
        for reader in S.READERS:
            f = fixed[reader]
            for name, part in R.PACKETS.items():
                sent, row = S.begin(t, name, reader)
                session, reply = f"{reader} {name}", self.reply(part, lambda n, x: change(reader, name, n, x))  # noqa: B023
                events = [{"text": sent.decode()}, {"text": reply}] if reader == "gemini" else [
                    {"type": "system", "subtype": "init", "session_id": session, "tools": [], "mcp_servers": [], "model": f["model"], "claude_code_version": "1"},
                    {"type": "assistant", "message": {"model": f["model"], "content": [{"type": "text", "text": reply}]}}, {"type": "result", "result": reply}]
                S.put(t, row, reply, "\n".join(map(json.dumps, events)).encode(),
                      {"version": "1", "model": f["model"], "tools_offered": f["tools_offered"], "session": session, "tool_calls": 0, "attest": word(reader, S.BY_READER_OF_LOG)})
        S.finish(t)

    def test_every_pair_of_every_passage_is_asked_about(self):
        for part, wordings in L.LISTS.items():
            seen = defaultdict(set)
            for q, right, name, shape, x in R.items(part):
                seen[name, shape].add(frozenset((x, {"side": (1, 0, 3, 2), "nested": (3, 2, 1, 0)}[shape][x])))
            self.assertEqual(set(seen), {(w.name, s) for w in wordings for s in L.S.SHAPES})
            for (name, _), pairs in seen.items():
                self.assertEqual(len(pairs), 1 if name[0] == "G" else 2, name)
        self.assertEqual([len(R.items(p)) for p in ("one", "two")], [104, 32])
        self.assertEqual({x for *_, name, _, x in R.items("one") if name[0] == "G"}, {0})

    def test_the_packets_are_pinned_and_say_nothing_of_the_study(self):
        R.pinned()
        for part in L.LISTS:
            self.assertFalse(any(x in R.packet(part).lower() for x in ("nested", "late doer", "bert", "family", "twin")))

    def test_nothing_pinned_is_written_over(self):
        for call in (lambda: R.main(["pin"]), lambda: L.main(["freeze"])):
            with self.assertRaises(FileExistsError):
                call()

    def test_a_row_that_is_wrong_unclear_or_odd_is_found_and_a_broken_table_refused(self):
        for part in L.LISTS:
            self.assertEqual(R.check(self.reply(part), part), ([], []))
            flip = lambda n, x: f"{n},{'BA'['AB'.index(x.split(',')[1])]},yes," if n == 1 else f"{n},T,yes," if n == 2 else x.replace("yes", "awkward") if n == 3 else x  # noqa: E731
            self.assertEqual(tuple(map(len, R.check(self.reply(part, flip), part))), (2, 1))
            for bad in (self.reply(part).rsplit("\n", 1)[0], self.reply(part, lambda n, x: x.replace("yes", "perhaps") if n == 1 else x), "Here you are."):
                with self.assertRaises(ValueError):
                    R.check(bad, part)

    def test_a_whole_reading_comes_back_and_the_gate_fails_closed(self):
        unsure = lambda reader, name, n, x: f"{n},T,yes," if (reader, name, n) == ("gemini", "late2", 5) else x  # noqa: E731
        for change, want in ((lambda reader, name, n, x: x, 0), (unsure, 1)):
            with tempfile.TemporaryDirectory() as t, unittest.mock.patch.object(R, "BACK", Path(t) / "back.json"):
                self.work(f"{t}/work", change)
                R.main(["import", f"{t}/work"])
                self.assertEqual(R.main(["gate"]), want)
                with self.assertRaises(FileExistsError):
                    R.main(["import", f"{t}/work"])
                back = json.loads(R.BACK.read_text(encoding="utf-8"))
                back["replies/late1_claude.txt"] = back["replies/late1_claude.txt"].replace("yes", "no", 1)
                R.BACK.write_text(json.dumps(back), encoding="utf-8")
                with self.assertRaises(SystemExit):                          # an answer changed on the way
                    R.main(["gate"])

    def test_the_rule_of_the_last_reading(self):
        """One reader's "awkward" leaves a family out of the second count; both readers', or anything worse by one, stops the list."""
        rows = [x for x in R.items("one") if x[2][0] != "G"]
        first = rows[0]
        same = [n for n, x in enumerate(R.items("one"), 1) if x[2:4] == first[2:4]]
        other = next(n for n, x in enumerate(R.items("one"), 1) if x[2:4] != first[2:4])
        self.assertEqual(len(same), 2)
        mark = lambda at, word="awkward": lambda n, x: x.replace("yes,", f"{word},odd") if n == at else x  # noqa: E731

        def said(**by):
            return {r: {"late1": self.reply("one", by.get(r, lambda n, x: x)), "late2": self.reply("two")} for r in S.READERS}

        family = int(first[2][1:])
        self.assertEqual(R.verdict(said(), "one"), ([], []))
        self.assertEqual(R.verdict(said(claude=mark(same[0])), "one"), ([], [family]))
        self.assertEqual(R.verdict(said(claude=mark(same[0]), gemini=mark(other)), "one")[0], [])
        for case in (said(claude=mark(same[0]), gemini=mark(same[1])),                                         # the same passage, asked about twice
                     said(gemini=mark(same[0], "no")), said(claude=lambda n, x: f"{n},T,yes," if n == other else x)):
            self.assertTrue(R.verdict(case, "one")[0])
            self.assertEqual(R.verdict(case, "two"), ([], []))                                              # each list has its own verdict
            self.assertFalse(R.gate(case))
        self.assertTrue(R.gate(said(claude=mark(same[0]))))

    def test_the_two_failed_versions_are_kept_with_what_their_readers_said(self):
        """Their gates can be run again at commits a4b2c1d72 and 632b88682; here, that nothing was written over and the README's counts."""
        sha = {"late_lists_v1.json": "6ea1d66744844e6ff606402ad01165cafbc5459dfe1cef2cfc484993de96f609",
               "late_packets_v1.json": "14c6e3cf30bd16f86d6aac4648beccfd7f8fd96d1a56972c0065dcf4e3d26379",
               "late_readings_v1.json": "0759389d666e84da3c58c7d28180aed872425be4e7774363f91d7043583e2388",
               "late_lists_v2.json": "74cc672c776e4d74d962b077c45339278d9bc2dcbf6298d6e586dff9c97559f7",
               "late_packets_v2.json": "706b5d9c6c1330e51ed64903039d361aed1419ca1f3a88f6056182e276b47e4e",
               "late_readings_v2.json": "16ee8df4f3215dc9c11f97d4f7db228f93f5c41c1984123931687fcb996bdd72"}
        for name, want in sha.items():
            self.assertEqual(S.sha((L.HERE / name).read_bytes()), want, name)
        for version, want in ((1, [18, 18, 0, 16]), (2, [0, 0, 4, 6])):
            back = json.loads((L.HERE / f"late_readings_v{version}.json").read_text(encoding="utf-8"))
            rows = [S.answers(back[f"replies/{k}_{r}.txt"], n) for r in ("gemini", "claude") for k, n in (("late1", 104), ("late2", 32))]
            self.assertEqual([sum(x[1] != "yes" for x in v) for v in rows], want)
            self.assertFalse(any(x[0] == "T" or x[1] == "no" for v in rows for x in v))

    def test_the_last_reading_passes_without_a_mark_or_a_note(self):
        said = R.replies()
        for reader in S.READERS:
            for k, part in R.PACKETS.items():
                self.assertEqual(R.check(said[reader][k], part), ([], []))
                self.assertEqual({x[2] for x in S.answers(said[reader][k], len(R.items(part)))}, {""})
        self.assertEqual([R.verdict(said, p) for p in L.LISTS], [([], []), ([], [])])
        self.assertEqual(R.main(["gate"]), 0)

    def test_the_shapes_test_keeps_its_own_lock(self):
        import shape_read
        self.assertIsNot(shape_read, S)
        self.assertIsNot(shape_read.lock, R.R.lock)


if __name__ == "__main__":
    unittest.main()
