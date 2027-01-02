# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""The shape-transfer sentences: rules, balance, hidden names, the review gate and the interval."""

import contextlib
import io
import json
import os
import shutil
import sys
import tempfile
import unittest
from collections import Counter
from dataclasses import replace
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples" / "sentence_shape_transfer"))

import interval as I  # noqa: E402
import shape_pool as S  # noqa: E402
import shape_read as R  # noqa: E402
import shape_review as V  # noqa: E402

PINNED = json.loads((V.HERE / "shape_packets_v1.json").read_text())["files"]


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
        for kind, v in S.EVERY.items():
            if v.use != "held":
                continue
            first = v.doers == S.FIRST
            side = {a: b, c: d} if first else {b: a, d: c}
            nested = {a: d, c: b} if first else {b: c, d: a}
            for shape, want in (("side", side), ("nested", nested)):
                s = S.sentence(p, kind, shape, 0)
                self.assertEqual(s.people, p.people)
                self.assertEqual({s.people[x]: s.people[s.partner[x]] for x in s.doers}, want, (kind, shape))

    def test_the_amended_panel_keeps_every_rule(self):
        self.assertEqual([k for k in S.PANEL if k not in S.KINDS], list(S.ADDED))
        self.assertEqual([k for k in S.KINDS if k not in S.PANEL], ["equative", "absolute"])
        self.assertEqual([v.doers for v in S.PANEL.values()], [v.doers for v in S.KINDS.values()])
        self.assertEqual(S.problems(self.sets, S.PANEL), [])
        r = S.report(self.sets, S.PANEL)
        self.assertEqual((r["unique"], set(r["balance"].values()), len(r["balance"])), (2688, {(0.5, 1.0)}, 18))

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
    def work(self, t, change=lambda reader, name, n, line: line, bad=(), reading="v1"):
        """A folder as both readers leave it, filed by shape_read.py itself, with the right answers. In `bad`, the first reply is no table."""
        right, count = {i["id"]: r for _, i, r, _ in V.items(reading)}, iter(range(99))
        V.main(["make", f"{t}/packets", reading])
        fixed = {r: json.loads((V.HERE / f"shape_packets_{reading}.json").read_text()).get("readers", {}).get(r, {"version": "1", "model": "m", "tools_offered": 0, "command": "c"}) for r in R.READERS}
        for reader in R.READERS:
            log = f"logs/setup_{reader}.log"
            R.new(f"{t}/{log}", b"{}")
            R.new(f"{t}/setup/{reader}.json", {**fixed[reader], "program": reader, "session": f"probe {reader}", "given": "g",
                                               "evidence": {log: R.sha(b"{}")}, "attest": self.word(reader, R.BY_READER_OF_SETUP)})
        for reader in R.READERS:
            for name, rows in V.packets(reading)[1].items():
                lines = [change(reader, name, n, f"{n},{'AB'[i['who'].index(right[i['id']])]},yes,") for n, i in enumerate(rows, 1)]
                for reply in ["Here are my answers."] * ((reader, name) in bad) + ["\n".join([R.HEAD, *lines])]:
                    sent, row = R.begin(t, name, reader)
                    session = f"s{next(count)}"
                    said = {**{k: fixed[reader][k] for k in ("version", "model", "tools_offered")}, "session": session, "tool_calls": 0, "attest": self.word(reader, R.BY_READER_OF_LOG)}
                    R.put(t, row, reply, self.log(reader, session, sent.decode(), reply, fixed[reader]), said)

    @staticmethod
    def word(reader, other):
        return R.BY_PROGRAM if reader == "claude" else other

    @staticmethod
    def log(reader, session, sent, reply, fixed):
        if reader == "gemini":
            events = [{"text": sent}, {"text": reply}]
        else:
            events = [{"type": "system", "subtype": "init", "session_id": session, "tools": [], "mcp_servers": [], "model": fixed["model"], "claude_code_version": fixed["version"]},
                      {"type": "assistant", "message": {"model": fixed["model"], "content": [{"type": "text", "text": reply}]}}, {"type": "result", "result": reply}]
        return "\n".join(map(json.dumps, events)).encode()

    def setUp(self):
        quiet = contextlib.redirect_stdout(io.StringIO())
        quiet.__enter__()
        self.addCleanup(quiet.__exit__, None, None, None)

    def test_every_shape_is_spread_over_the_files(self):
        got = Counter((f, s.kind, s.shape) for f, _, _, s in V.items())
        for k, v in S.KINDS.items():
            for shape in S.SHAPES:
                per = [got[f, k, shape] for f in range(V.FILES)]
                self.assertGreaterEqual(min(per), 2, (k, shape, per))
                self.assertLessEqual(max(per), 5, (k, shape, per))

    def test_answers_come_back_to_their_sentences(self):
        def change(reader, f, n, x):
            return f"{n},T,awkward,a note, with a comma" if (reader, f, n) == ("gemini", "shapes2", 3) else x
        with tempfile.TemporaryDirectory() as t:
            self.work(t, change, bad={("gemini", "shapes5"), ("claude", "shapes1")})
            with self.assertRaises((SystemExit, FileNotFoundError)):                                # not without the last check
                V.read_answers(t)
            R.finish(t)
            shutil.rmtree(f"{t}/logs")
            got = V.read_answers(t)[1]
            odd = {k: [(r["who"], r["natural"], r["note"]) for r, (_, _, x, _) in zip(v, V.items()) if r["who"] != x] for k, v in got.items()}
            self.assertEqual(odd, {"claude": [], "gemini": [("cannot tell", "awkward", "a note, with a comma")]})

    def test_what_does_not_fit_is_refused(self):
        def edit(path, change, then=None):
            def go(t):
                p = Path(t) / path
                x = json.loads(p.read_bytes())
                x.update(change)
                p.write_text(json.dumps(x))
                if then:                                                                            # also make the claimed hash fit
                    then(t)
            return go

        def write(path, text):
            return lambda t: (Path(t) / path).write_bytes(text)

        def reply(name, text):
            """Another reply, with its hash put into the receipt."""
            return lambda t: (write(f"replies/{name}.txt", text)(t), edit(f"receipts/{name}.json", {"reply": R.sha(text)})(t))
        table = (R.HEAD + "\n").encode() + b"".join(b"%d,A,yes,\n" % n for n in range(1, 86))
        faults = {
            "a changed packet": write("packets/shapes3.txt", b"x"), "a packet too many": write("packets/shapes7.txt", b"x"),
            "a stop": write("STOPPED", b"x"), "a file too many": write("receipts/shapes9_gemini.json", b"{}"), "a reply too many": write("replies/x.txt", b"x"),
            "no first try": lambda t: os.remove(f"{t}/receipts/shapes2_claude.try1.json"), "no receipt": lambda t: os.remove(f"{t}/receipts/shapes2_claude.json"),
            "no bad reply": lambda t: os.remove(f"{t}/replies/shapes1_gemini.bad.txt"), "no setup": lambda t: os.remove(f"{t}/setup/claude.json"),
            "a bad reply that was fine": reply("shapes1_gemini.bad", table), "a partial reply": reply("shapes4_gemini", table[:-12]),
            "a changed reply": write("replies/shapes4_gemini.txt", table), "another try": edit("receipts/shapes4_gemini.try1.json", {"started": "x"}),
            "a tool call": edit("receipts/shapes4_gemini.json", {"tool_calls": 1}), "another model": edit("receipts/shapes4_claude.json", {"model": "n"}),
            "the session of a failed try": edit("receipts/shapes4_gemini.json", {"session": "s0"}), "the session of a setup": edit("receipts/shapes4_gemini.json", {"session": "probe claude"}),
            "nobody read the log": edit("receipts/shapes4_gemini.json", {"attest": "no"}), "another setup": edit("setup/gemini.json", {"given": "more"}),
            "no first receipt": edit("receipts/shapes1_gemini.json", {"first_try": None}), "a changed log": write("logs/shapes5_claude.log", b"{}"),
            "changed evidence": write("logs/setup_gemini.log", b"x")}
        with tempfile.TemporaryDirectory() as top:
            self.work(f"{top}/good", bad={("gemini", "shapes1")})
            for k, (what, fault) in enumerate(faults.items()):
                with self.subTest(what):
                    t = shutil.copytree(f"{top}/good", f"{top}/{k}")
                    fault(t)
                    with self.assertRaises(SystemExit):
                        R.finish(t)
            R.finish(f"{top}/good")                                                                 # and after the way back, without logs
            shutil.rmtree(f"{top}/good/logs")
            faults["the manifest"] = edit("manifest.json", {"attest": "no"})
            faults["a log that the manifest doesn't know"] = edit("receipts/shapes4_gemini.json", {"log": "0"})
            for k, (what, fault) in enumerate(faults.items()):
                if "changed log" not in what and "evidence" not in what:
                    with self.subTest(f"back: {what}"):
                        t = shutil.copytree(f"{top}/good", f"{top}/back{k}")
                        fault(t)
                        with self.assertRaises(SystemExit):
                            V.read_answers(t)
            self.assertEqual(set(V.read_answers(f"{top}/good")[1]), {"claude", "gemini"})

    def test_the_clean_readings_pass_the_audit_again(self):
        V.bound("v1")
        for path in ("/tmp/x", "../x", "replies/../../x", "replies/..", "logs/x"):
            with mock.patch.object(V, "stored", lambda _, p=path: {p: "x"}), self.assertRaisesRegex(SystemExit, "not a file of a reading"):
                V.bound("v1")
        kinds, sets = V.kept()
        self.assertEqual([k for k in S.KINDS if k not in kinds], ["equative", "absolute"])
        self.assertEqual(len(sets), 80)

    def test_the_second_reading(self):
        rows = V.items("v2")
        self.assertEqual(set(Counter((s.kind, s.shape) for *_, s in rows if s.kind in S.ADDED).values()), {24})
        first, anchors = {i["id"]: i for _, i, *_ in V.items()}, [i for _, i, _, s in rows if s.kind not in S.ADDED]
        self.assertEqual(len(anchors), 80)
        self.assertTrue(all(first[i["id"]] == i for i in anchors))                                 # the very rows of the first reading
        new = {i["id"]: s for _, i, _, s in rows if s.kind in S.ADDED}

        def verdict(odd=lambda s: False, anchor=0, wrong=(), then=None):
            """What the gate says if Gemini finds these odd, and this many anchors."""
            seen = iter(range(99))

            def change(reader, name, n, x):
                i = V.packets("v2")[1][name][n - 1]
                if reader == "gemini" and (odd(new[i["id"]]) if i["id"] in new else next(seen) < anchor):
                    return x.replace("yes", "awkward")
                return f"{n},T,yes," if reader == "claude" and i["id"] in wrong else x
            with tempfile.TemporaryDirectory() as t, tempfile.TemporaryDirectory() as here:
                shutil.copytree(V.HERE / "results", f"{here}/results", ignore=shutil.ignore_patterns("*v2*"))
                self.work(t, change, reading="v2")
                R.finish(t)
                shutil.rmtree(f"{t}/logs")
                for f in ("shape_packets_v1.json", "shape_packets_v2.json", "shape_review_v1_claude.jsonl", "shape_review_v1_gemini.jsonl"):
                    shutil.copy(V.HERE / f, here)
                with mock.patch.object(V, "HERE", Path(here)):
                    if then == "one is there":
                        (Path(here) / "shape_review_v2_gemini.jsonl").write_bytes(b"")
                        with self.assertRaises(SystemExit):
                            V.main(["import", t])
                        return sorted(p.name for p in Path(here).rglob("*v2*"))
                    V.main(["import", t])
                    if then == "an answer is changed":
                        p = Path(here) / "shape_review_v2_gemini.jsonl"
                        p.write_bytes(p.read_bytes().replace(b"yes", b"awkward", 1))
                        return self.assertRaises(SystemExit, V.amended)
                    anchors, why, left = V.amended()
                    V.main(["amended"])
                    self.assertRaises(SystemExit, V.main, ["amended", "claude"])                    # no decision by one reader
                    if why:
                        self.assertIsNone(left)
                        if why != ["claude: exceptive, nested fails", "gemini: exceptive, nested fails"]:
                            self.assertRaises(SystemExit, V.five)
                        return anchors, why, None
                    self.assertRaises(SystemExit, V.five)                                           # John decided on another outcome
            return anchors, why, 80 - len(left)
        self.assertEqual(verdict(then="one is there"), ["shape_packets_v2.json", "shape_review_v2_gemini.jsonl"])
        verdict(then="an answer is changed")
        four = {s.id for s in [s for s in new.values() if (s.kind, s.shape) == ("exceptive", "nested")][:4]}
        self.assertEqual(verdict(), ({"claude": [80, 0, 0], "gemini": [80, 0, 0]}, [], 0))
        self.assertEqual(verdict(lambda s: s.id in four, 12)[1], ["gemini: exceptive, nested fails"])   # 3 of 24 are allowed, and 12 of 80
        self.assertEqual(verdict(anchor=13)[1], ["gemini: the anchors fail, so this reading decides nothing"])
        self.assertEqual(verdict(wrong=list(new)[:1])[1:], ([], 1))                                 # a wrong partner takes the set of people

    def test_the_second_reading_stops_everything(self):
        anchors, why, left = V.amended()
        self.assertEqual(anchors, {"claude": [80, 0, 0], "gemini": [80, 0, 2]})
        self.assertEqual(why, ["claude: exceptive, nested fails", "gemini: exceptive, nested fails"])
        self.assertIsNone(left)
        with mock.patch.object(V, "gate_of", return_value=None):                                    # John opened it on Jan 1, 2027
            self.assertRaises(SystemExit, V.panel, "held")

    def test_going_on_with_five(self):
        kinds, sets = V.panel("develop", rehearsal=True)
        self.assertEqual([k for k, v in kinds.items() if v.use == "held"],
                         ["equative restrictive", "question", "cleft", "perception", "complement"])
        self.assertEqual((len(kinds), len(sets)), (11, 80))
        anchors, why, left = V.second()
        for other in ([], why[:1], [*why, "claude: the anchors fail, so this reading decides nothing"], [*why, "gemini: equative restrictive, side fails"]):
            with mock.patch.object(V, "second", return_value=(anchors, other, left)), self.assertRaises(SystemExit):
                V.five()

    def test_each_stage_has_its_own_gate(self):
        def gates(**now):
            (Path(t) / "shape_gate.json").write_text(json.dumps({"develop": None, "held": None, **now}))
        opened, held = {"reviewed": "x"}, {"approved": "x", "development_sha256": "0", "commit": "1"}
        with tempfile.TemporaryDirectory() as t, mock.patch.object(V, "HERE", Path(t)), mock.patch.object(V, "five", return_value="five"):
            gates()
            for stage in ("develop", "held"):
                self.assertRaises(SystemExit, V.panel, stage)
                self.assertEqual(V.panel(stage, rehearsal=True), "five")
            gates(develop=opened)
            self.assertEqual(V.panel("develop"), "five")
            self.assertRaises(SystemExit, V.panel, "held")
            gates(held=held)
            self.assertEqual(V.panel("held"), "five")
            self.assertRaises(SystemExit, V.panel, "develop")
            for bad in ({}, {"approved": "x"}, {**held, "commit": ""}, {**held, "more": "x"}, {**held, "approved": True}):
                gates(held=bad)
                self.assertRaises(SystemExit, V.panel, "held")

    def test_the_second_reading_is_by_the_same_programs_in_new_sessions(self):
        first = V.stored("v1")
        with tempfile.TemporaryDirectory() as t:
            self.work(t, reading="v2")
            old = json.loads(first["receipts/shapes1_gemini.json"])["session"]
            p, m = Path(t) / "receipts" / "added1_gemini.json", json.loads((Path(t) / "receipts" / "added1_gemini.json").read_bytes())
            p.write_text(json.dumps({**m, "session": old}))
            with self.assertRaisesRegex(SystemExit, "a session of the first reading"):
                R.finish(t)
        with tempfile.TemporaryDirectory() as t:
            V.main(["make", f"{t}/packets", "v2"])
            row = json.loads(first["setup/gemini.json"])
            for n, x in (("log", '{"a": "hi"}\n{"b": "ho"}'), ("sent", "hi"), ("reply", "ho")):
                (Path(t) / n).write_text(x)
                row[f"probe_{n}"] = f"{t}/{n}"
            R.new(f"{t}/logs/x", b"x")
            row["evidence"] = {"logs/x": R.sha(b"x")}
            for k, v in (("version", "1.6.8"), ("model", "another"), ("tools_offered", 61), ("command", "agy")):
                (Path(t) / "found.json").write_text(json.dumps({**row, k: v}))
                with self.assertRaisesRegex(SystemExit, "ask first"):
                    R.setup(t, "gemini", f"{t}/found.json")
            (Path(t) / "found.json").write_text(json.dumps(row))
            R.setup(t, "gemini", f"{t}/found.json")
            with self.assertRaisesRegex(SystemExit, "both setups come first"):                       # Claude's is seen before Gemini's first packet goes
                R.send(t, "added1")

    def test_the_form_of_a_reply(self):
        good = "n,who,natural,note\n1,A,yes,\n2,T,awkward,odd, really\n"
        self.assertEqual(R.answers(good, 2), [("A", "yes", ""), ("T", "awkward", "odd, really")])
        self.assertEqual(R.answers(f"```csv\n{good}```", 2), R.answers(good, 2))
        for bad in ("", good + "3,A,yes,\n", good.replace("2,T", "3,T"), good.replace("awkward", "fine"), good[19:], "Here it is:\n" + good,
                    good + "continue from row 3"):
            self.assertIsNone(R.answers(bad, 2), bad)

    def test_packets_are_written_once_and_checked(self):
        with tempfile.TemporaryDirectory() as t:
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

    def test_nothing_is_sent_twice_or_after_trouble(self):
        said = {"version": "1", "model": "m", "session": "s1", "tools_offered": 0, "tool_calls": 0, "attest": ""}

        def refused(t, *names, reader="gemini"):
            for n in names:
                with self.assertRaises(SystemExit):
                    R.begin(t, n, reader)
        with tempfile.TemporaryDirectory() as t:
            V.main(["make", f"{t}/packets"])
            for x in R.READERS:
                R.new(f"{t}/setup/{x}.json", {"version": "1", "model": "m", "session": "probe", "tools_offered": 0})
            refused(t, "shapes1", reader="claude")                                                 # Gemini comes first
            _, row = R.begin(t, "shapes1", "gemini")
            refused(t, "shapes1", "shapes2")                                                       # no receipt yet: nothing else either
            R.put(t, row, "not a table", b"", said)
            refused(t, "shapes2")                                                                  # the one retry comes first
            _, again = R.begin(t, "shapes1", "gemini")
            self.assertEqual(again["try"], 2)
            shutil.copytree(t, f"{t}/b")
            R.put(t, again, "not a table", b"", {**said, "session": "s2"})
            refused(t, "shapes1", "shapes2")                                                       # twice in a wrong form
            with self.assertRaises(SystemExit):
                R.put(f"{t}/b", again, "x", b"", {**said, "session": "s3", "tool_calls": 1})
            self.assertTrue(os.path.exists(f"{t}/b/STOPPED"))                                      # a tool call stops everything
            refused(f"{t}/b", "shapes2")

    def test_claude_code_is_asked_without_anything_else(self):
        """With a stand-in for the program, which shows its input and where it ran."""
        with tempfile.TemporaryDirectory() as t:
            V.main(["make", f"{t}/w/packets"])
            stand_in = Path(t) / "claude"
            stand_in.write_text("#!" + sys.executable + "\nimport json, os, sys\nsent = sys.stdin.read()\n"
                                "s = {'session_id': os.urandom(4).hex()}\nr = 'ready' if len(sent) < 99 else 'no table'\n"
                                "assert not os.listdir('.')\n"
                                "for e in ({'type': 'system', 'subtype': 'init', 'tools': [], 'mcp_servers': [], 'model': 'm', 'claude_code_version': '1'},\n"
                                "          {'type': 'assistant', 'message': {'model': 'm', 'content': [{'type': 'text', 'text': r}]}}, {'type': 'result', 'result': r}):\n"
                                "    print(json.dumps({**e, **s}))\n")
            stand_in.chmod(0o755)
            with mock.patch.object(R, "CLAUDE", [str(stand_in)]), mock.patch.object(R, "READERS", ("claude",)), mock.patch.object(R, "pinned", lambda _, p=PINNED: p):
                R.setup(f"{t}/w", "claude")
                for n in PINNED:
                    R.new(f"{t}/w/receipts/{n}_gemini.json", {})
                R.claude(f"{t}/w", "shapes1")
            got = json.loads(R.data(f"{t}/w/receipts/shapes1_claude.bad.json"))
            self.assertEqual((got["sent"], got["tool_calls"], got["try"]), (PINNED["shapes1"], 0, 1))

    def test_no_name_or_kind_of_the_study_reaches_a_reader(self):
        for text in V.packets()[0].values():
            for word in ("BERT", "layer", "nested", "side by side", "held", "develop", "UnifyWeaver"):
                self.assertNotIn(word, text.split("n,passage")[0], word)

    def test_the_lock_and_the_development_reading_fit_the_sentences(self):
        for reading in ("v1", "v2"):
            self.assertEqual(json.loads((V.HERE / f"shape_packets_{reading}.json").read_text()), V.digests(reading))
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

    def test_five_kinds(self):
        x = np.zeros((5, 4)) + np.arange(5)[:, None]
        mean, low, high = I.interval(x)
        self.assertAlmostEqual(high - mean, 2.77645 * (2.5 / 5) ** .5)
        kept = json.loads((V.HERE / "results" / "interval_v2.json").read_bytes())["rule"]
        again = I.shares(5, *I.NO_GAIN["both 0.75, high layers much more uneven"], 0.8)
        self.assertEqual(kept["no gain: both 0.75, high layers much more uneven, alike 0.8"], again)

    def test_no_effect_and_its_weak_spot(self):
        even = I.shares(6, .75, .75, 1.5, 1.5, 0.0, runs=4000)
        uneven = I.shares(6, .75, .75, .3, 3, 0.0, runs=4000)
        self.assertLess(even["part 1"], 0.035)
        self.assertGreater(uneven["part 1"], 0.08)                                    # known and stated in the README


if __name__ == "__main__":
    unittest.main()
